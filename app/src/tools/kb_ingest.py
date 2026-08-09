from __future__ import annotations

from pathlib import Path
import re

from storage.index_db import IndexDB


_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")


def chunk_paragraphs(text: str) -> list[str]:
    """Split text into paragraph chunks (blank-line separated), stripped, empties dropped."""
    return [chunk.strip() for chunk in _PARAGRAPH_SPLIT.split(text) if chunk.strip()]


def ingest_kb_file(index_db: IndexDB, file_path: Path, source_file: str) -> int:
    """Chunk a KB text file by paragraph and register it into index_db's chunk index."""
    text = Path(file_path).read_text(encoding="utf-8", errors="replace")
    chunks = chunk_paragraphs(text)
    return index_db.insert_kb_chunks(source_file, chunks)
