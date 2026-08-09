from __future__ import annotations

from builders import trace_store as new_trace_store

from pathlib import Path

from storage.trace_store import TraceStore, list_sessions_across_runs


def test_get_latest_session_returns_the_single_session(tmp_path: Path):
    store = new_trace_store(tmp_path)
    assert store.get_latest_session() is None

    store.create_session("s1", "no_method", "demo.zip", "entry.log")
    latest = store.get_latest_session()
    assert latest["session_id"] == "s1"
    assert latest["rca_method_id"] == "no_method"


def test_list_sessions_across_runs_aggregates_and_tags_trace_path(tmp_path: Path):
    runs_root = tmp_path / "runs"

    run_a = runs_root / "run_a"
    store_a = TraceStore(run_a / "trace.sqlite3")
    store_a.initialize()
    store_a.create_session("s1", "no_method", "a.zip", "entry.log")

    run_b = runs_root / "run_b"
    store_b = TraceStore(run_b / "trace.sqlite3")
    store_b.initialize()
    store_b.create_session("s2", "5whys", "b.zip", "entry.log")

    sessions = list_sessions_across_runs(runs_root)
    assert len(sessions) == 2
    by_id = {s["session_id"]: s for s in sessions}
    assert by_id["s1"]["rca_method_id"] == "no_method"
    assert by_id["s1"]["trace_db_path"] == str(run_a / "trace.sqlite3")
    assert by_id["s2"]["trace_db_path"] == str(run_b / "trace.sqlite3")


def test_list_sessions_across_runs_handles_missing_root(tmp_path: Path):
    assert list_sessions_across_runs(tmp_path / "does_not_exist") == []
