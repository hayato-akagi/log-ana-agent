from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import shutil
import zipfile


MAX_ZIP_SIZE_GB = 5
DEFAULT_MAX_ZIP_SIZE_BYTES = MAX_ZIP_SIZE_GB * 1024 * 1024 * 1024
_COPY_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ExtractionResult:
    zip_path: Path
    extract_root: Path
    file_count: int


def build_extract_dir(base_dir: Path, zip_path: Path, run_id: str | None = None) -> Path:
    """Create a deterministic extraction directory for one zip run."""
    stamp = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_name = zip_path.stem.replace(" ", "_")
    extract_dir = base_dir / f"{safe_name}_{stamp}"
    extract_dir.mkdir(parents=True, exist_ok=True)
    return extract_dir


def extract_zip(
    zip_path: Path,
    extract_dir: Path,
    max_zip_size_bytes: int = DEFAULT_MAX_ZIP_SIZE_BYTES,
) -> ExtractionResult:
    """Extract zip contents while preventing zip-slip and large input misuse."""
    zip_path = zip_path.resolve()
    extract_dir = extract_dir.resolve()

    if not zip_path.exists():
        raise FileNotFoundError(f"zip file not found: {zip_path}")
    if zip_path.stat().st_size > max_zip_size_bytes:
        raise ValueError(f"zip file exceeds limit: {zip_path.stat().st_size} bytes")

    file_count = 0

    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            if member.is_dir():
                _safe_target_path(extract_dir, member.filename).mkdir(parents=True, exist_ok=True)
                continue

            target = _safe_target_path(extract_dir, member.filename)
            target.parent.mkdir(parents=True, exist_ok=True)

            with zf.open(member, "r") as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst, length=_COPY_CHUNK_BYTES)

            file_count += 1

    return ExtractionResult(zip_path=zip_path, extract_root=extract_dir, file_count=file_count)


def _safe_target_path(root: Path, relative_name: str) -> Path:
    candidate = (root / relative_name).resolve()
    root_resolved = root.resolve()
    if candidate != root_resolved and root_resolved not in candidate.parents:
        raise ValueError(f"zip entry escapes extraction root: {relative_name}")
    return candidate
