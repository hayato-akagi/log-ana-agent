"""ログ行を読むときの共通語彙。

マニフェスト生成（`manifest.py`）と自由形式パーサー（`parsers/freeform_parser.py`）は
どちらも「行からレベルを読む」ことをする。同じキーワード表を両方に書くと、
片方だけに新しい綴り（"CRIT" 等）を足したときマニフェストの集計と正規化行の
レベルが食い違う——利用者には「ERRORが3件と出ているのに絞り込むと1件」に見える。
表はここが唯一の定義。
"""

from __future__ import annotations


UNKNOWN = "unknown"

# 値は正規化後のレベル名（小文字）。キーワードは行を大文字化して部分一致で探す。
LEVEL_KEYWORDS = {
    "fatal": ("FATAL",),
    "error": ("ERROR", "ERR"),
    "warn": ("WARN", "WARNING"),
    "info": ("INFO",),
    "debug": ("DEBUG",),
}


def detect_level(line: str) -> str:
    """行のレベルを1つに決める。最初に当たったものを採る。

    マニフェストの集計は1行が複数レベルに当たれば両方数えるが（`level_counts`）、
    正規化行は1行1レベルなのでここで打ち切る。
    """
    upper_line = line.upper()
    for level, words in LEVEL_KEYWORDS.items():
        if any(word in upper_line for word in words):
            return level
    return UNKNOWN
