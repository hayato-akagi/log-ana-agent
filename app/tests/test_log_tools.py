from __future__ import annotations

from pathlib import Path

import pytest

from ingest.manifest import generate_manifest_records
from tools.log_tools import build_log_tools
from agent.format_classifier import LlmFormatClassifier
from agent.tools_base import ToolRegistry, ToolError, resolve_safe_path
from builders import CLASSIFICATION_RESPONSE, index_db as new_index_db, trace_store as new_trace_store
from fakes import ScriptedLlmClient


def _build_registry(tmp_path: Path) -> tuple[ToolRegistry, Path]:
    extract_root = tmp_path / "extracted"
    extract_root.mkdir()
    (extract_root / "logs").mkdir()
    (extract_root / "logs" / "network.log").write_text(
        "2026-01-01 10:00:00 [ERROR] [network] timeout\n", encoding="utf-8"
    )
    (extract_root / "binary.bin").write_bytes(b"\x00\x01\x02binarydata")

    manifest_records = generate_manifest_records(extract_root)

    index_db = new_index_db(tmp_path)
    trace_store = new_trace_store(tmp_path)

    llm_client = ScriptedLlmClient([CLASSIFICATION_RESPONSE] * 5)
    classifier = LlmFormatClassifier(llm_client, trace_store, session_id="test")

    registry = ToolRegistry()
    for tool in build_log_tools(
        index_db=index_db,
        manifest_records=manifest_records,
        extract_root=extract_root,
        classifier=classifier,
        trace_store=trace_store,
    ):
        registry.register(tool)

    return registry, extract_root


def test_open_file_indexes_and_reports_source_file_and_line_no(tmp_path: Path):
    registry, _ = _build_registry(tmp_path)
    result = registry.dispatch("open_file", {"relative_path": "logs/network.log"})
    assert result["source_file"] == "logs/network.log"
    assert result["line_no"] == 1
    assert result["format"] == "regex"
    assert result["newly_indexed_rows"] == 1
    assert result["already_indexed"] is False


def test_open_file_is_idempotent(tmp_path: Path):
    registry, _ = _build_registry(tmp_path)
    registry.dispatch("open_file", {"relative_path": "logs/network.log"})
    second = registry.dispatch("open_file", {"relative_path": "logs/network.log"})
    assert second["already_indexed"] is True
    assert second["newly_indexed_rows"] == 0


def test_open_file_skips_binary(tmp_path: Path):
    registry, _ = _build_registry(tmp_path)
    result = registry.dispatch("open_file", {"relative_path": "binary.bin"})
    assert result["skipped"] is True
    assert result["source_file"] == "binary.bin"
    assert result["line_no"] == 1


def test_list_all_files_returns_every_manifest_record_unfiltered(tmp_path: Path):
    registry, _ = _build_registry(tmp_path)
    result = registry.dispatch("list_all_files", {})
    paths = {f["source_file"] for f in result["files"]}
    assert paths == {"logs/network.log", "binary.bin"}
    assert all(f["line_no"] == 1 for f in result["files"])


def test_context_requires_file_to_be_opened_first(tmp_path: Path):
    registry, _ = _build_registry(tmp_path)
    result = registry.dispatch("context", {"source_file": "logs/network.log", "line_no": 1})
    assert "error" in result

    registry.dispatch("open_file", {"relative_path": "logs/network.log"})
    result_after_open = registry.dispatch("context", {"source_file": "logs/network.log", "line_no": 1})
    assert result_after_open["lines"][0]["source_file"] == "logs/network.log"


def test_query_window_tool_filters_by_level(tmp_path: Path):
    registry, _ = _build_registry(tmp_path)
    registry.dispatch("open_file", {"relative_path": "logs/network.log"})

    result = registry.dispatch("query_window", {"level": "error"})
    assert result["row_count"] == 1
    assert result["rows"][0]["level"] == "error"

    no_match = registry.dispatch("query_window", {"level": "warn"})
    assert no_match["row_count"] == 0


def test_query_window_hints_when_no_file_opened_yet(tmp_path: Path):
    registry, _ = _build_registry(tmp_path)

    result = registry.dispatch("query_window", {"level": "error"})
    assert result["row_count"] == 0
    assert "logs/network.log" in result["hint"]


def test_query_window_omits_hint_once_matching_files_are_opened(tmp_path: Path):
    registry, _ = _build_registry(tmp_path)
    registry.dispatch("open_file", {"relative_path": "logs/network.log"})

    no_match = registry.dispatch("query_window", {"level": "warn"})
    assert no_match["row_count"] == 0
    assert "hint" not in no_match


@pytest.mark.parametrize(
    "tool,tool_input",
    [
        ("search", {"query": "timeout"}),
        ("aggregate", {"group_by": "level"}),
        (
            "correlate",
            {"components": ["network"], "start_ts": "2026-01-01 00:00:00", "end_ts": "2026-01-02 00:00:00"},
        ),
    ],
)
def test_empty_results_hint_at_files_not_opened_yet(tmp_path: Path, tool: str, tool_input: dict):
    """空振りは「本当にデータが無い」のか「まだ open_file していない」のかで
    打つ手が違う。結果が空になり得るツールはすべて同じ説明責任を負う。"""
    registry, _ = _build_registry(tmp_path)

    result = registry.dispatch(tool, tool_input)
    assert "logs/network.log" in result["hint"]


def test_unknown_tool_returns_error_not_exception(tmp_path: Path):
    registry, _ = _build_registry(tmp_path)
    result = registry.dispatch("does_not_exist", {})
    assert "error" in result


def test_resolve_safe_path_rejects_escape(tmp_path: Path):
    extract_root = tmp_path / "extracted"
    extract_root.mkdir()
    with pytest.raises(ToolError):
        resolve_safe_path(extract_root, "../outside.txt")
