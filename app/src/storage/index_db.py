from __future__ import annotations

from pathlib import Path
import re
import sqlite3

from ingest.parsers import LogFormatClassifier, NormalizedLogRecord, parse_file_to_records
from storage.sqlite_base import SqliteStore


def _fts5_phrase(text: str) -> str:
    """Escape free text as a literal FTS5 phrase query.

    FTS5's MATCH syntax treats characters like /, :, (, ), -, * and keywords
    like AND/OR/NOT specially, so raw log content (file paths, timestamps,
    etc.) passed straight through routinely raises "fts5: syntax error".
    Wrapping in double quotes (with embedded quotes doubled) makes almost any
    text searchable literally.
    """
    return '"' + text.replace('"', '""') + '"'


def _where(
    *,
    component: str | None = None,
    start_ts: str | None = None,
    end_ts: str | None = None,
    level: str | list[str] | None = None,
    extra: list[str] | None = None,
    extra_params: list | None = None,
) -> tuple[str, list]:
    """絞り込み条件を WHERE 句とパラメータに組む。

    時間窓・コンポーネント・レベルの3つは、query_window / aggregate /
    keyword_search が同じ意味で受ける。3箇所で組み立てていたので、たとえば
    `timestamp <= ?` を `<` に変えるつもりが1箇所だけ直る、という形で
    ツールによって結果が違う状態になりやすかった。
    """
    clauses = list(extra or [])
    params: list = list(extra_params or [])
    if component is not None:
        clauses.append("component = ?")
        params.append(component)
    if start_ts is not None:
        clauses.append("timestamp >= ?")
        params.append(start_ts)
    if end_ts is not None:
        clauses.append("timestamp <= ?")
        params.append(end_ts)
    if level is not None:
        levels = [level] if isinstance(level, str) else list(level)
        if levels:
            placeholders = ", ".join("?" for _ in levels)
            clauses.append(f"level IN ({placeholders})")
            params.extend(levels)
    return (f"WHERE {' AND '.join(clauses)}" if clauses else ""), params


class IndexDB(SqliteStore):
    def initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def insert_records(self, records: list[NormalizedLogRecord]) -> int:
        if not records:
            return 0
        payload = [
            (
                rec.timestamp,
                rec.component,
                rec.level,
                rec.raw_message,
                rec.source_file,
                rec.line_no,
            )
            for rec in records
        ]
        with self._connect() as conn:
            cur = conn.executemany(
                """
                INSERT INTO normalized_logs (
                    timestamp,
                    component,
                    level,
                    raw_message,
                    source_file,
                    line_no
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
            return cur.rowcount if cur.rowcount is not None else 0

    def count_rows(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS count FROM normalized_logs").fetchone()
            return int(row["count"])

    def is_file_indexed(self, source_file: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM normalized_logs WHERE source_file = ? LIMIT 1",
                (source_file,),
            ).fetchone()
            return row is not None

    def ensure_file_indexed(
        self,
        file_path: Path,
        source_file: str,
        component_hint: str,
        classifier: LogFormatClassifier | None = None,
    ) -> int:
        """Idempotently parse+insert one file on demand. Returns rows newly inserted (0 if already indexed)."""
        if self.is_file_indexed(source_file):
            return 0
        records = parse_file_to_records(
            file_path=file_path,
            source_file=source_file,
            component_hint=component_hint,
            classifier=classifier,
        )
        return self.insert_records(records)

    def query_window(
        self,
        start_ts: str | None = None,
        end_ts: str | None = None,
        component: str | None = None,
        level: str | list[str] | None = None,
        limit: int = 200,
    ) -> list[dict]:
        where, params = _where(
            component=component, start_ts=start_ts, end_ts=end_ts, level=level
        )
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT source_file, line_no, timestamp, component, level, raw_message
                FROM normalized_logs
                {where}
                ORDER BY timestamp
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def aggregate(
        self,
        group_by: str,
        component: str | None = None,
        start_ts: str | None = None,
        end_ts: str | None = None,
    ) -> list[dict]:
        if group_by not in ("level", "component"):
            raise ValueError(f"group_by must be 'level' or 'component', got {group_by!r}")

        where, params = _where(component=component, start_ts=start_ts, end_ts=end_ts)

        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {group_by} AS key, COUNT(*) AS count,
                       MIN(source_file) AS source_file, MIN(line_no) AS line_no
                FROM normalized_logs
                {where}
                GROUP BY {group_by}
                ORDER BY count DESC
                """,
                params,
            ).fetchall()
        return [dict(row) for row in rows]

    def correlate(
        self,
        components: list[str],
        start_ts: str,
        end_ts: str,
        limit_per_component: int = 50,
    ) -> dict[str, list[dict]]:
        result: dict[str, list[dict]] = {}
        with self._connect() as conn:
            for component in components:
                rows = conn.execute(
                    """
                    SELECT source_file, line_no, timestamp, level, raw_message
                    FROM normalized_logs
                    WHERE component = ? AND timestamp >= ? AND timestamp <= ?
                    ORDER BY timestamp
                    LIMIT ?
                    """,
                    (component, start_ts, end_ts, limit_per_component),
                ).fetchall()
                result[component] = [dict(row) for row in rows]
        return result

    def context(self, source_file: str, line_no: int, before: int = 5, after: int = 5) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT source_file, line_no, timestamp, component, level, raw_message
                FROM normalized_logs
                WHERE source_file = ? AND line_no BETWEEN ? AND ?
                ORDER BY line_no
                """,
                (source_file, line_no - before, line_no + after),
            ).fetchall()
        return [dict(row) for row in rows]

    def resolve_line(self, source_file: str, line_no: int) -> dict | None:
        """正規化済みログ行を1行だけ引く。無ければ None。

        因果連鎖のノードが「実際にログから抽出された行」であることの担保。
        引用が実在するかを確かめると同時に、ノードに載せる本文をここで取る
        ——モデルの書き写しを信じると、原文と1文字違う要約が図に載る。
        """
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT source_file, line_no, timestamp, component, level, raw_message
                FROM normalized_logs
                WHERE source_file = ? AND line_no = ?
                """,
                (source_file, line_no),
            ).fetchone()
        return dict(row) if row is not None else None

    def keyword_search(
        self,
        query: str,
        is_regex: bool = False,
        component: str | None = None,
        limit: int = 20,
        max_hits_before_fallback: int = 200,
    ) -> dict:
        def too_many(total: int) -> dict:
            """ヒットが多すぎるときは行を返さず集計だけ返す。正規表現とFTSの
            どちらの経路でも同じ形で返さないと、モデルから見て挙動が変わる。"""
            return {
                "mode": "aggregate_only",
                "hits": [],
                "aggregate": self.aggregate("component", component=component),
                "total_matches": total,
            }

        with self._connect() as conn:
            if is_regex:
                conn.create_function("REGEXP", 2, lambda pattern, value: re.search(pattern, value or "") is not None)
                where, params = _where(
                    component=component, extra=["raw_message REGEXP ?"], extra_params=[query]
                )

                total = conn.execute(
                    f"SELECT COUNT(*) AS count FROM normalized_logs {where}", params
                ).fetchone()["count"]

                if total > max_hits_before_fallback:
                    return too_many(total)

                rows = conn.execute(
                    f"""
                    SELECT source_file, line_no, timestamp, component, level, raw_message
                    FROM normalized_logs
                    {where}
                    ORDER BY timestamp
                    LIMIT ?
                    """,
                    [*params, limit],
                ).fetchall()
                return {
                    "mode": "hits",
                    "hits": [dict(row) for row in rows],
                    "aggregate": [],
                    "total_matches": total,
                }

            escaped_query = _fts5_phrase(query)
            fts_query = escaped_query if component is None else f'{escaped_query} AND component:"{component}"'
            total = conn.execute(
                "SELECT COUNT(*) AS count FROM logs_fts WHERE logs_fts MATCH ?",
                (fts_query,),
            ).fetchone()["count"]

            if total > max_hits_before_fallback:
                return too_many(total)

            rows = conn.execute(
                """
                SELECT n.source_file, n.line_no, n.timestamp, n.component, n.level, n.raw_message
                FROM logs_fts f
                JOIN normalized_logs n ON n.id = f.rowid
                WHERE logs_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
            return {
                "mode": "hits",
                "hits": [dict(row) for row in rows],
                "aggregate": [],
                "total_matches": total,
            }

    def insert_kb_chunks(self, source_file: str, chunks: list[str]) -> int:
        if not chunks:
            return 0
        payload = [(source_file, idx, text) for idx, text in enumerate(chunks, start=1)]
        with self._connect() as conn:
            cur = conn.executemany(
                "INSERT INTO kb_chunks (source_file, chunk_index, text) VALUES (?, ?, ?)",
                payload,
            )
            return cur.rowcount if cur.rowcount is not None else 0

    def kb_source_files(self) -> set[str]:
        """取り込み済みナレッジベースのファイル名。

        KBチャンクは chunk_index を line_no として返し、ログ行と
        (source_file, line_no) の出典契約を共有している。おかげで引用の扱いは
        統一されるが、引用だけを見てもログ行なのかKBなのか判別できない。
        UIが両者を描き分けるための唯一の決定的な手がかりがこの集合。
        """
        with self._connect() as conn:
            rows = conn.execute("SELECT DISTINCT source_file FROM kb_chunks").fetchall()
        return {row["source_file"] for row in rows}

    def kb_search(self, query: str, limit: int = 10) -> dict:
        fts_query = _fts5_phrase(query)
        with self._connect() as conn:
            total = conn.execute(
                "SELECT COUNT(*) AS count FROM kb_chunks_fts WHERE kb_chunks_fts MATCH ?",
                (fts_query,),
            ).fetchone()["count"]

            rows = conn.execute(
                """
                SELECT k.source_file, k.chunk_index, k.text
                FROM kb_chunks_fts f
                JOIN kb_chunks k ON k.id = f.rowid
                WHERE kb_chunks_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()

        chunks = [
            {
                "source_file": row["source_file"],
                "chunk_index": row["chunk_index"],
                "line_no": row["chunk_index"],
                "excerpt": row["text"],
            }
            for row in rows
        ]
        return {"chunks": chunks, "total_matches": total}


def kb_source_files_for(db_path: Path) -> set[str]:
    """`IndexDB.kb_source_files()` を、DBがまだ無い（KB未取り込みのセッション、
    このUI機能より前に作られたセッション等）場合でも画面を落とさずに呼べる形にした
    ラッパー。結果画面は「読めなければ空集合」で構わない——KB由来の出典を
    ログと描き分けられなくなるだけで、出典そのものは表示され続ける。
    """
    if not db_path.exists():
        return set()
    try:
        return IndexDB(db_path).kb_source_files()
    except sqlite3.Error:
        return set()


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS normalized_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    component TEXT NOT NULL,
    level TEXT NOT NULL,
    raw_message TEXT NOT NULL,
    source_file TEXT NOT NULL,
    line_no INTEGER NOT NULL,
    UNIQUE (source_file, line_no, raw_message)
);

CREATE INDEX IF NOT EXISTS idx_logs_timestamp ON normalized_logs(timestamp);
CREATE INDEX IF NOT EXISTS idx_logs_component ON normalized_logs(component);
CREATE INDEX IF NOT EXISTS idx_logs_level ON normalized_logs(level);
CREATE INDEX IF NOT EXISTS idx_logs_source_line ON normalized_logs(source_file, line_no);

CREATE VIRTUAL TABLE IF NOT EXISTS logs_fts USING fts5(
    raw_message,
    component,
    level,
    source_file,
    content='normalized_logs',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS logs_ai AFTER INSERT ON normalized_logs BEGIN
  INSERT INTO logs_fts(rowid, raw_message, component, level, source_file)
  VALUES (new.id, new.raw_message, new.component, new.level, new.source_file);
END;

CREATE TRIGGER IF NOT EXISTS logs_ad AFTER DELETE ON normalized_logs BEGIN
  INSERT INTO logs_fts(logs_fts, rowid, raw_message, component, level, source_file)
  VALUES('delete', old.id, old.raw_message, old.component, old.level, old.source_file);
END;

CREATE TRIGGER IF NOT EXISTS logs_au AFTER UPDATE ON normalized_logs BEGIN
  INSERT INTO logs_fts(logs_fts, rowid, raw_message, component, level, source_file)
  VALUES('delete', old.id, old.raw_message, old.component, old.level, old.source_file);
  INSERT INTO logs_fts(rowid, raw_message, component, level, source_file)
  VALUES (new.id, new.raw_message, new.component, new.level, new.source_file);
END;

CREATE TABLE IF NOT EXISTS kb_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_file TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    UNIQUE (source_file, chunk_index)
);

CREATE VIRTUAL TABLE IF NOT EXISTS kb_chunks_fts USING fts5(
    text,
    source_file,
    content='kb_chunks',
    content_rowid='id',
    tokenize='unicode61'
);

CREATE TRIGGER IF NOT EXISTS kb_chunks_ai AFTER INSERT ON kb_chunks BEGIN
  INSERT INTO kb_chunks_fts(rowid, text, source_file)
  VALUES (new.id, new.text, new.source_file);
END;

CREATE TRIGGER IF NOT EXISTS kb_chunks_ad AFTER DELETE ON kb_chunks BEGIN
  INSERT INTO kb_chunks_fts(kb_chunks_fts, rowid, text, source_file)
  VALUES('delete', old.id, old.text, old.source_file);
END;

CREATE TRIGGER IF NOT EXISTS kb_chunks_au AFTER UPDATE ON kb_chunks BEGIN
  INSERT INTO kb_chunks_fts(kb_chunks_fts, rowid, text, source_file)
  VALUES('delete', old.id, old.text, old.source_file);
  INSERT INTO kb_chunks_fts(rowid, text, source_file)
  VALUES (new.id, new.text, new.source_file);
END;
"""
