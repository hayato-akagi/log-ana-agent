"""画面が読み書きするディレクトリとファイルの場所。

一般ユーザー画面と管理画面は同じ `app/data` を見る（フィードバックDB・共有
ナレッジベース・接続先設定・runの保存先）。片方だけ場所がずれると、管理画面に
保存した設定が調査に効かない・フィードバックが2つのDBに散る、という形で壊れる。
ここが唯一の定義。
"""

from __future__ import annotations

from pathlib import Path


DATA_ROOT = Path(__file__).resolve().parents[2] / "data"
KB_DIR = DATA_ROOT / "kb"
FEEDBACK_DB = DATA_ROOT / "feedback.sqlite3"
SETTINGS_PATH = DATA_ROOT / "settings.json"
RUNS_ROOT = DATA_ROOT / "runs"
