from __future__ import annotations

from pathlib import Path

from storage.feedback_store import FeedbackStore


def test_record_and_list_feedback(tmp_path: Path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    store.initialize()

    store.record_feedback(
        session_id="s1", rca_method_id="no_method", trace_db_path="/runs/a/trace.sqlite3",
        rating="good", comment="worked great",
    )
    store.record_feedback(
        session_id="s2", rca_method_id="5whys", trace_db_path="/runs/b/trace.sqlite3",
        rating="bad", comment="",
    )

    all_rows = store.list_feedback()
    assert len(all_rows) == 2
    assert all_rows[0]["session_id"] == "s2"  # newest first

    filtered = store.list_feedback("no_method")
    assert len(filtered) == 1
    assert filtered[0]["comment"] == "worked great"


def test_list_feedback_empty(tmp_path: Path):
    store = FeedbackStore(tmp_path / "feedback.sqlite3")
    store.initialize()
    assert store.list_feedback() == []
