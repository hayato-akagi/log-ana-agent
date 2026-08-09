"""3つのSQLiteストア（インデックス・トレース・フィードバック）の共通土台。

接続設定は3ストアで同一でなければ困る。WALと synchronous=NORMAL は、UIが
調査中のトレースを別スレッドから読みながら書き込みが続く構成のために入って
いる。片方のストアだけ設定が抜けると、そのDBだけ読み取りがブロックされる形で
症状が出る——3箇所に手で書いていると起こる。ここが唯一の定義。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3


def utc_now_iso() -> str:
    """レコードの時刻。ストア間で表記を揃えるため、UTCのISO文字列に固定する。"""
    return datetime.now(timezone.utc).isoformat()


def connect(db_path: Path) -> sqlite3.Connection:
    """行を dict 風に読める接続を開く。クラス外（DBファイルを直接走査する
    `list_sessions_across_runs` など）からも同じ設定で開けるように関数で公開する。"""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


class SqliteStore:
    """`db_path` を持ち、`_connect()` で開くだけの基底。

    サブクラスは `initialize()` で自分のスキーマを流す。
    """

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    def _connect(self) -> sqlite3.Connection:
        return connect(self.db_path)
