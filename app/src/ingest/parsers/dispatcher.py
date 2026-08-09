from __future__ import annotations

from itertools import islice
from pathlib import Path

from .base import UNKNOWN, LogFormatClassifier, NormalizedLogRecord
from .freeform_parser import FreeformLineParser
from .json_parser import JsonLineParser
from .regex_parser import RegexLineParser


JSON = "json"
REGEX = "regex"
FREEFORM = "freeform"


def _build_parser(fmt: str):
    if fmt == JSON:
        return JsonLineParser()
    if fmt == REGEX:
        return RegexLineParser()
    return FreeformLineParser()


def _parser_matches_sample(fmt: str, sample_lines: list[str]) -> bool:
    """A classifier verdict is only trustworthy if its own parser can actually
    read the sample: JSON/REGEX parsers silently return None line-by-line on a
    mismatch (no exception), so a wrong LLM guess otherwise indexes a real,
    non-empty file as zero rows forever. FREEFORM never rejects a non-blank
    line, so it always passes trivially."""
    non_blank = [line for line in sample_lines if line.strip()]
    if not non_blank:
        return True
    parser = _build_parser(fmt)
    return any(
        parser.parse_line(line, source_file="", line_no=idx, default_component=UNKNOWN) is not None
        for idx, line in enumerate(sample_lines, start=1)
    )


def detect_log_format(sample_lines: list[str], classifier: LogFormatClassifier | None, source_file: str) -> str:
    if classifier is not None:
        predicted = classifier.classify(sample_lines, source_file)
        if predicted in {JSON, REGEX, FREEFORM} and _parser_matches_sample(predicted, sample_lines):
            return predicted

    json_hits = sum(1 for line in sample_lines if line.lstrip().startswith("{"))
    if json_hits >= max(1, len(sample_lines) // 2):
        return JSON

    regex_parser = RegexLineParser()
    regex_hits = 0
    for idx, line in enumerate(sample_lines, start=1):
        if regex_parser.parse_line(line, source_file=source_file, line_no=idx, default_component=UNKNOWN):
            regex_hits += 1
    if regex_hits >= max(1, len(sample_lines) // 2):
        return REGEX

    return FREEFORM


def parse_file_to_records(
    file_path: Path,
    source_file: str,
    component_hint: str,
    classifier: LogFormatClassifier | None = None,
) -> list[NormalizedLogRecord]:
    """Parse one file into normalized records while preserving source line numbers."""
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        sample_lines = list(islice(f, 20))
        fmt = detect_log_format(sample_lines=sample_lines, classifier=classifier, source_file=source_file)
        parser = _build_parser(fmt)

        records: list[NormalizedLogRecord] = []
        for idx, line in enumerate(sample_lines, start=1):
            parsed = parser.parse_line(line, source_file=source_file, line_no=idx, default_component=component_hint)
            if parsed is not None:
                records.append(parsed)

        for idx, line in enumerate(f, start=len(sample_lines) + 1):
            parsed = parser.parse_line(line, source_file=source_file, line_no=idx, default_component=component_hint)
            if parsed is not None:
                records.append(parsed)

    return records
