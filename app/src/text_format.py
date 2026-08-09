"""プロンプトと画面に載せる文字列の整形。

長さの詰め方と出典の書き方は、エージェント側（プロンプトに載せる観測行）と
UI側（図のラベル・一覧）で同じでなければ困る。片方だけ「…」の付け方や区切り文字が
違うと、同じログ行が図とトレースで別の文字列に見える。ここが唯一の定義。
"""

from __future__ import annotations


def clip(text: str, max_chars: int) -> str:
    """`max_chars` を超えたら末尾を「…」に置き換えて詰める。

    「…」自体が1文字を占めるので、返る文字列は常に `max_chars` 以内。
    """
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


# ログ行・KBチャンクの出典は (source_file, line_no) の対で表す。KBは chunk_index を
# line_no として返すので、両者はこの1つの表記を共有する。
NO_MESSAGE = "（本文なし）"


def citation(node: dict) -> str:
    """`ファイル名:行番号`。プロンプト・図のラベル・一覧・却下メッセージで共通。

    区切りが `:` であることは、モデルに「連鎖に載っている (source_file, line_no)
    をそのまま使え」と指示している契約の一部でもある。
    """
    return f"{node.get('source_file')}:{node.get('line_no')}"
