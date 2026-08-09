from __future__ import annotations

from builders import index_db as new_index_db

from pathlib import Path

from tools.kb_ingest import chunk_paragraphs, ingest_kb_file


def test_chunk_paragraphs_splits_on_blank_lines_and_drops_empties():
    text = "First paragraph.\nstill first.\n\n\nSecond paragraph.\n\n   \n\nThird.\n"
    chunks = chunk_paragraphs(text)
    assert chunks == ["First paragraph.\nstill first.", "Second paragraph.", "Third."]


def test_chunk_paragraphs_single_block_with_no_blank_lines():
    text = "Just one block of notes with no blank lines at all."
    assert chunk_paragraphs(text) == [text]


def test_ingest_kb_file_inserts_sequential_one_based_chunk_index(tmp_path: Path):
    kb_path = tmp_path / "notes.txt"
    kb_path.write_text("Para one.\n\nPara two.\n\nPara three.\n", encoding="utf-8")

    db = new_index_db(tmp_path)

    inserted = ingest_kb_file(db, kb_path, source_file="notes.txt")
    assert inserted == 3

    result = db.kb_search("Para", limit=10)
    indices = sorted(chunk["chunk_index"] for chunk in result["chunks"])
    assert indices == [1, 2, 3]
    assert all(chunk["source_file"] == "notes.txt" for chunk in result["chunks"])
