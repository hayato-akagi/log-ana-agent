"""テストが使う小道具。

同じ形の入力（正規化済みログ行・因果の辺・ストアの初期化・調査1回の起動）を
テストファイルごとに手で組んでいると、実装側の契約が変わったときに直す箇所が
テストの数だけ増える。実際に `record_link` の引数名を変えたときは5つの
ヘルパーを別々に直すことになっていた。ここが唯一の組み立て場所。
"""

from __future__ import annotations

from pathlib import Path

from agent.react_loop import ReactLoopConfig, ReactLoopResult, run_investigation
from storage.index_db import IndexDB
from storage.trace_store import TraceStore


# 形式判定（LlmFormatClassifier）が最初に1回呼ばれる。判定結果はキャッシュされる
# ので、ログを読ませるテストはどれも先頭にこれが要る。
CLASSIFICATION_RESPONSE = {"format": "fixed_format", "rationale": "timestamp + bracketed level"}

# finish の契約を満たす最小の tool_input。中身を問わないテストはこれを使う。
VALID_FINISH = {
    "root_cause": "network timeout",
    "evidence": [{"source_file": "a.log", "line_no": 1}],
    "summary": "network timeout preceded the failure",
    "solution": "increase the network timeout threshold",
}


# --- ストア ----------------------------------------------------------------


def trace_store(tmp_path: Path, name: str = "trace.sqlite3") -> TraceStore:
    store = TraceStore(tmp_path / name)
    store.initialize()
    return store


def index_db(tmp_path: Path, name: str = "index.sqlite3") -> IndexDB:
    db = IndexDB(tmp_path / name)
    db.initialize()
    return db


# --- ログ行と因果の辺 ------------------------------------------------------


def log_row(source_file: str, line_no: int, **overrides) -> dict:
    """正規化済みログ行1行。`IndexDB.resolve_line` が返す形と同じ。

    既定で ERROR・時刻つきにしてある。時刻が無いと 5whys の「まだ遡れるか」判定が
    候補を作れず、レベルが無いと `collect_trouble_rows` が異常行として拾わない
    ——どちらもテストがすぐ意図と違う経路に落ちる。
    """
    return {
        "source_file": source_file,
        "line_no": line_no,
        "timestamp": f"2026-01-01T10:00:{line_no:02d}",
        "level": "error",
        "raw_message": f"failure at {source_file}:{line_no}",
        **overrides,
    }


def log_node(source_file: str, line_no: int, level: str, message: str) -> dict:
    """連鎖のノード（`CausalChain` が resolve 済みの行として持つ形）。

    `log_row` と違ってこちらは `message`（表示用に詰めた本文）を持つ。図と結果画面が
    読むのはこちらで、`raw_message` は見ない。
    """
    return {"source_file": source_file, "line_no": line_no, "level": level, "message": message}


def causal_link(cause: dict, effect: dict, **overrides) -> dict:
    """記録済みの辺1本（`CausalChain.snapshot()` が返す形）。図と結果画面の入力。"""
    return {"cause": cause, "effect": effect, "reason": "時刻が先行しているため", **overrides}


def record_link_call(cause: dict, effect: dict, **overrides) -> dict:
    """`record_link` を1回呼ぶモデル応答。ノードは (source_file, line_no) で指す。"""
    return {
        "thought": f"link {cause['line_no']}->{effect['line_no']}",
        "tool": "record_link",
        "tool_input": {
            "cause_file": cause["source_file"],
            "cause_line": cause["line_no"],
            "effect_file": effect["source_file"],
            "effect_line": effect["line_no"],
            "reason": "先行しているため",
            **overrides,
        },
    }


# --- 調査1回 --------------------------------------------------------------


def investigate(
    *,
    llm_client,
    tool_registry,
    trace_store: TraceStore,
    session_id: str,
    rca_method_id: str = "no_method",
    config: ReactLoopConfig | None = None,
    system_prompt: str = "system",
    **overrides,
) -> ReactLoopResult:
    """`run_investigation` を既定の入り口条件で1回。

    zip名・起点ファイル・初期観測はどのテストでも同じで、テストごとに変わるのは
    scripted な応答・ツール・手法・config だけ。31箇所に同じ11行を書いていたので、
    `run_investigation` の引数が1つ増えるたびに31箇所を直すことになっていた。
    """
    kwargs: dict = {
        "zip_name": "demo.zip",
        "entry_file": "entry.log",
        "entry_observation": {"source_file": "entry.log", "line_no": 1},
    }
    kwargs.update(overrides)
    return run_investigation(
        session_id=session_id,
        rca_method_id=rca_method_id,
        system_prompt=system_prompt,
        tool_registry=tool_registry,
        llm_client=llm_client,
        trace_store=trace_store,
        config=config or ReactLoopConfig(max_steps=5),
        **kwargs,
    )
