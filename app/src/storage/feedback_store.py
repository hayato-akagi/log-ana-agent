from __future__ import annotations

from storage.sqlite_base import SqliteStore, utc_now_iso


class FeedbackStore(SqliteStore):
    """Global feedback store (spans all investigation runs), always linked to an
    RCA method id and the specific trace it was given for."""

    def initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def record_feedback(
        self,
        session_id: str,
        rca_method_id: str,
        trace_db_path: str,
        rating: str,
        comment: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback (session_id, rca_method_id, trace_db_path, rating, comment, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, rca_method_id, trace_db_path, rating, comment, utc_now_iso()),
            )

    def list_feedback(self, rca_method_id: str | None = None) -> list[dict]:
        with self._connect() as conn:
            if rca_method_id is not None:
                rows = conn.execute(
                    "SELECT * FROM feedback WHERE rca_method_id = ? ORDER BY id DESC",
                    (rca_method_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM feedback ORDER BY id DESC").fetchall()
        return [dict(row) for row in rows]


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    rca_method_id TEXT NOT NULL,
    trace_db_path TEXT NOT NULL,
    rating TEXT NOT NULL,
    comment TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_feedback_method ON feedback(rca_method_id);
"""
