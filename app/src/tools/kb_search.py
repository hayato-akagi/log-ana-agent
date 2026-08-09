from __future__ import annotations

from agent.tools_base import FunctionTool, Tool, given_args
from storage.index_db import IndexDB


def build_kb_search_tool(index_db: IndexDB) -> Tool:
    """Keyword search over the KB chunk index (FTS5, no vector search).

    Returns verbatim chunk excerpts + (source_file, chunk_index) citations only —
    never an LLM-generated summary in the evidence path.
    """

    def kb_search(tool_input: dict) -> dict:
        return index_db.kb_search(query=tool_input.get("query", ""), **given_args(tool_input, "limit"))

    return FunctionTool(
        name="kb_search",
        description=(
            "装置固有情報・過去事例のテキストファイルをキーワード検索する。"
            "チャンク原文の抜粋と (source_file, chunk_index) の出典を返す。"
        ),
        fn=kb_search,
    )
