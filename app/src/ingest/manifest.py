from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from ingest.log_vocab import LEVEL_KEYWORDS, UNKNOWN

_TIMESTAMP_PATTERNS = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"),
    re.compile(r"\b\d{4}/\d{2}/\d{2}[ T]\d{2}:\d{2}:\d{2}\b"),
)

_COMPONENT_HINTS = {
    "sensor": "sensor",
    "network": "network",
    "net": "network",
    "db": "database",
    "database": "database",
    "ui": "ui",
    "gateway": "gateway",
    "controller": "controller",
    "agent": "agent",
}


@dataclass
class ManifestRecord:
    relative_path: str
    size_bytes: int
    extension: str
    is_binary: bool
    component: str
    sample_head: list[str]
    sample_tail: list[str]
    time_range_start: str
    time_range_end: str
    level_counts: dict[str, int]
    line_count_estimate: int

    def to_dict(self) -> dict:
        return asdict(self)


def generate_manifest_records(root_dir: Path, sample_lines: int = 5) -> list[dict]:
    root_dir = root_dir.resolve()
    records: list[dict] = []
    for file_path in _iter_files(root_dir):
        record = _build_record(root_dir, file_path, sample_lines=sample_lines)
        records.append(record.to_dict())
    return records


def write_manifest_json(records: list[dict], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    return output_path


def _iter_files(root_dir: Path):
    for path in root_dir.rglob("*"):
        if path.is_file():
            yield path


def _build_record(root_dir: Path, file_path: Path, sample_lines: int) -> ManifestRecord:
    rel_path = str(file_path.relative_to(root_dir))
    extension = file_path.suffix.lower() if file_path.suffix else UNKNOWN
    size_bytes = file_path.stat().st_size
    component = infer_component_from_path(rel_path)

    is_binary = _is_binary(file_path)
    level_counts = {k: 0 for k in LEVEL_KEYWORDS}
    line_count = 0
    head: list[str] = []
    tail: deque[str] = deque(maxlen=sample_lines)
    start_ts = UNKNOWN
    end_ts = UNKNOWN

    if not is_binary:
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                stripped = line.rstrip("\n")
                line_count += 1

                if len(head) < sample_lines:
                    head.append(stripped)
                tail.append(stripped)

                upper_line = stripped.upper()
                for level, words in LEVEL_KEYWORDS.items():
                    if any(word in upper_line for word in words):
                        level_counts[level] += 1

                if start_ts == UNKNOWN:
                    maybe_start = extract_timestamp(stripped)
                    if maybe_start != UNKNOWN:
                        start_ts = maybe_start

                maybe_end = extract_timestamp(stripped)
                if maybe_end != UNKNOWN:
                    end_ts = maybe_end

    return ManifestRecord(
        relative_path=rel_path,
        size_bytes=size_bytes,
        extension=extension,
        is_binary=is_binary,
        component=component,
        sample_head=head,
        sample_tail=list(tail),
        time_range_start=start_ts,
        time_range_end=end_ts,
        level_counts=level_counts,
        line_count_estimate=line_count,
    )


def infer_component_from_path(relative_path: str) -> str:
    lower_path = relative_path.lower()
    for hint, component in _COMPONENT_HINTS.items():
        if hint in lower_path:
            return component
    return UNKNOWN


def extract_timestamp(line: str) -> str:
    for pattern in _TIMESTAMP_PATTERNS:
        match = pattern.search(line)
        if match:
            return match.group(0)
    return UNKNOWN


def _is_binary(file_path: Path, sniff_bytes: int = 1024) -> bool:
    with open(file_path, "rb") as f:
        chunk = f.read(sniff_bytes)
    if not chunk:
        return False
    return b"\x00" in chunk
