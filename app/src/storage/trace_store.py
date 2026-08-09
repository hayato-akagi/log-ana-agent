from __future__ import annotations

import json
from pathlib import Path
import sqlite3

from storage.sqlite_base import SqliteStore, connect, utc_now_iso


class TraceStore(SqliteStore):
    """Persists ReAct session traces, per-step full prompts, and the
    format-classification cache/log (never re-judged once cached)."""

    def initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)
            _migrate(conn)

    def create_session(self, session_id: str, rca_method_id: str, zip_name: str, entry_file: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (session_id, rca_method_id, zip_name, entry_file, started_at, status)
                VALUES (?, ?, ?, ?, ?, 'running')
                """,
                (session_id, rca_method_id, zip_name, entry_file, utc_now_iso()),
            )

    def record_step(
        self,
        session_id: str,
        step_no: int,
        thought: str,
        tool: str,
        tool_input: dict,
        observation: dict,
        full_prompt_sent: str,
        llm_response: str,
        is_duplicate: bool = False,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO trace_steps (
                    session_id, step_no, thought, tool, tool_input_json,
                    observation_json, full_prompt_sent, llm_response, is_duplicate, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    step_no,
                    thought,
                    tool,
                    json.dumps(tool_input, ensure_ascii=False),
                    json.dumps(observation, ensure_ascii=False),
                    full_prompt_sent,
                    llm_response,
                    1 if is_duplicate else 0,
                    utc_now_iso(),
                ),
            )

    def finish_session(
        self,
        session_id: str,
        status: str,
        final_result: dict | None,
        method_progress: dict | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET status = ?, finished_at = ?, final_result_json = ?, method_progress_json = ?
                WHERE session_id = ?
                """,
                (
                    status,
                    utc_now_iso(),
                    json.dumps(final_result, ensure_ascii=False) if final_result is not None else None,
                    json.dumps(method_progress, ensure_ascii=False) if method_progress is not None else None,
                    session_id,
                ),
            )

    def get_session_steps(self, session_id: str) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trace_steps WHERE session_id = ? ORDER BY step_no",
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_session(self, session_id: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_latest_session(self) -> dict | None:
        """The most recently created session in this trace store.

        Each investigation run gets its own trace.sqlite3 with exactly one
        session by construction, so this lets a caller (e.g. the UI, polling
        for progress) find it without knowing the session_id in advance.
        """
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions ORDER BY id DESC LIMIT 1").fetchone()
        return dict(row) if row else None

    def get_classification(self, source_file: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM classification_log WHERE source_file = ?",
                (source_file,),
            ).fetchone()
        return dict(row) if row else None

    def record_classification(
        self,
        source_file: str,
        format: str,
        llm_format_label: str,
        rationale: str,
        session_id: str | None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO classification_log (
                    source_file, format, llm_format_label, rationale, session_id, classified_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (source_file, format, llm_format_label, rationale, session_id, utc_now_iso()),
            )


def _migrate(conn: sqlite3.Connection) -> None:
    """CREATE TABLE IF NOT EXISTS never adds columns to a table that already
    exists, and the admin screen reads every past run's trace.sqlite3 — so
    columns added after a run's DB was created have to be backfilled here."""
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(sessions)")}
    if "method_progress_json" not in existing:
        conn.execute("ALTER TABLE sessions ADD COLUMN method_progress_json TEXT")


def list_sessions_across_runs(runs_root: Path) -> list[dict]:
    """Aggregate the sessions table from every run's trace.sqlite3 under runs_root.

    Each row is tagged with trace_db_path so a caller can link straight back to
    the specific trace. There is no central session registry, so this scans.
    """
    runs_root = Path(runs_root)
    if not runs_root.exists():
        return []

    sessions: list[dict] = []
    for trace_db_path in sorted(runs_root.glob("*/trace.sqlite3")):
        conn = connect(trace_db_path)
        try:
            rows = conn.execute("SELECT * FROM sessions ORDER BY id").fetchall()
        except sqlite3.OperationalError:
            rows = []
        finally:
            conn.close()

        for row in rows:
            row_dict = dict(row)
            row_dict["trace_db_path"] = str(trace_db_path)
            sessions.append(row_dict)

    return sessions


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT UNIQUE NOT NULL,
    rca_method_id TEXT NOT NULL,
    zip_name TEXT NOT NULL,
    entry_file TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    status TEXT NOT NULL DEFAULT 'running',
    final_result_json TEXT,
    method_progress_json TEXT
);

CREATE TABLE IF NOT EXISTS trace_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    step_no INTEGER NOT NULL,
    thought TEXT NOT NULL,
    tool TEXT NOT NULL,
    tool_input_json TEXT NOT NULL,
    observation_json TEXT NOT NULL,
    full_prompt_sent TEXT NOT NULL,
    llm_response TEXT NOT NULL DEFAULT '',
    is_duplicate INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    UNIQUE (session_id, step_no)
);

CREATE TABLE IF NOT EXISTS classification_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT UNIQUE NOT NULL,
    format TEXT NOT NULL,
    llm_format_label TEXT NOT NULL,
    rationale TEXT NOT NULL,
    session_id TEXT,
    classified_at TEXT NOT NULL
);
"""
