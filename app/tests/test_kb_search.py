from __future__ import annotations

from builders import index_db as new_index_db

from pathlib import Path

from storage.index_db import IndexDB, kb_source_files_for
from tools.kb_ingest import ingest_kb_file
from tools.kb_search import build_kb_search_tool


def test_kb_search_returns_verbatim_excerpt_and_citation(tmp_path: Path):
    kb_path = tmp_path / "device_notes.txt"
    kb_path.write_text(
        "\n\n".join(
            [
                "General maintenance schedule is quarterly.",
                "The gateway unit has a known firmware bug causing watchdog resets under heavy load.",
                "Sensor calibration should be checked after any firmware update.",
            ]
        ),
        encoding="utf-8",
    )

    db = new_index_db(tmp_path)
    ingest_kb_file(db, kb_path, source_file="device_notes.txt")

    tool = build_kb_search_tool(db)
    result = tool.run({"query": "watchdog"})

    assert result["total_matches"] == 1
    chunk = result["chunks"][0]
    assert chunk["source_file"] == "device_notes.txt"
    assert chunk["chunk_index"] == 2
    assert chunk["line_no"] == 2
    assert "watchdog resets" in chunk["excerpt"]


def test_ingested_kb_files_can_be_listed_back(tmp_path: Path):
    """KBチャンクは chunk_index を line_no として返し、ログ行と出典契約を共有する。
    そのぶん引用だけでは両者を区別できないので、UIが描き分けるにはこの一覧が要る。"""
    db = new_index_db(tmp_path)
    assert db.kb_source_files() == set()

    for name in ("past_cases.txt", "device_info.txt"):
        path = tmp_path / name
        path.write_text("なんらかの記述。", encoding="utf-8")
        ingest_kb_file(db, path, source_file=name)

    assert db.kb_source_files() == {"past_cases.txt", "device_info.txt"}


def test_kb_source_files_for_reads_the_db_without_the_caller_needing_a_handle(tmp_path: Path):
    """結果画面はセッションのwork_dirしか持たないので、IndexDBを自分で開かずに
    パスだけ渡せる形が要る。"""
    db_path = tmp_path / "index.sqlite3"
    db = IndexDB(db_path)
    db.initialize()
    ingest_kb_file(db, _write(tmp_path, "notes.txt"), source_file="notes.txt")

    assert kb_source_files_for(db_path) == {"notes.txt"}


def test_kb_source_files_for_is_empty_when_the_db_does_not_exist(tmp_path: Path):
    """索引DBを持たない（古い／KB未取り込みの）セッションでも結果画面を落とさない。"""
    assert kb_source_files_for(tmp_path / "does_not_exist.sqlite3") == set()


def _write(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_text("なんらかの記述。", encoding="utf-8")
    return path


def test_kb_search_respects_limit(tmp_path: Path):
    kb_path = tmp_path / "notes.txt"
    kb_path.write_text("\n\n".join(f"Paragraph {i} mentions overheating." for i in range(5)), encoding="utf-8")

    db = new_index_db(tmp_path)
    ingest_kb_file(db, kb_path, source_file="notes.txt")

    tool = build_kb_search_tool(db)
    result = tool.run({"query": "overheating", "limit": 2})
    assert result["total_matches"] == 5
    assert len(result["chunks"]) == 2
