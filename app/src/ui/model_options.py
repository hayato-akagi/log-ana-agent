"""LLMサーバーの `/models` からモデル候補を引く部分。

一般ユーザー画面（使用モデルの選択）と管理画面（model の上書き）が同じことを
する。ウィジェットのラベルとフォールバックの見せ方は画面ごとに違ってよいが、
「一覧をキャッシュして引く」「保存済みの値を先頭に寄せて既定にする」は同じで
なければならない——片方だけ保存済みの値を候補に含めないと、その画面を開いた
だけで設定が別のモデルに変わる。
"""

from __future__ import annotations

import streamlit as st

from agent.llm_client import HttpLlmClient, LlmConfig


def fetch_models_cached(config: LlmConfig, cache_prefix: str) -> tuple[list[str], str]:
    """`/models` の結果をセッション内でキャッシュして返す。

    戻り値の2つめはキャッシュキー。呼び出し側が「一覧を再取得」で捨てられるように
    返す。一覧が取れないサーバーでは空リストになり、画面はそのまま動く。
    """
    cache_key = f"{cache_prefix}::{config.base_url}"
    if cache_key not in st.session_state:
        st.session_state[cache_key] = HttpLlmClient(config).list_models()
    return st.session_state[cache_key], cache_key


def options_with_saved_first(available: list[str], saved: str | None) -> tuple[list[str], int]:
    """選択肢と既定インデックス。

    保存済みの値がサーバーの一覧に無い場合（モデルを入れ替えた後など）でも
    選択肢の先頭に残す。黙って別のモデルに切り替わるより、設定が見えている方がよい。
    """
    options = list(available)
    if saved and saved not in options:
        options.insert(0, saved)
    default_index = options.index(saved) if saved in options else 0
    return options, default_index
