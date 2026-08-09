from __future__ import annotations

import json
from pathlib import Path

from agent.llm_client import LlmProtocolError
from agent.rca_finish import is_valid_finish
from agent.react_loop import MIN_OBSERVATION_CHARS, ReactLoopConfig, compute_observation_budget
from agent.tools_base import FunctionTool, ToolRegistry
from builders import investigate, log_row, record_link_call, trace_store as new_trace_store
from fakes import ScriptedLlmClient


def _lookup_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        FunctionTool(
            name="lookup",
            description="test lookup tool",
            fn=lambda tool_input: {"source_file": "a.log", "line_no": 1, "value": tool_input.get("x")},
        )
    )
    return registry


def _big_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        FunctionTool(
            name="lookup",
            description="test lookup tool",
            fn=lambda tool_input: {
                "source_file": "a.log",
                "line_no": 1,
                "value": tool_input.get("x"),
                "bulk": "x" * 5000,
            },
        )
    )
    return registry


def _input_invariant_tool_registry(call_log: list) -> ToolRegistry:
    registry = ToolRegistry()

    def _dump_everything(tool_input: dict) -> dict:
        call_log.append(tool_input)
        return {"source_file": "a.log", "line_no": 1, "files": ["a", "b", "c"]}

    registry.register(
        FunctionTool(
            name="dump_everything",
            description="ignores tool_input, always returns everything",
            fn=_dump_everything,
            takes_input=False,
        )
    )
    return registry


def test_completes_and_persists_full_prompt_per_step(tmp_path: Path):
    llm_client = ScriptedLlmClient(
        [
            {"thought": "look around", "tool": "lookup", "tool_input": {"x": 1}},
            {
                "thought": "done",
                "tool": "finish",
                "tool_input": {
                    "root_cause": "network timeout",
                    "evidence": [{"source_file": "a.log", "line_no": 1}],
                    "summary": "network timeout preceded the failure, confirmed via lookup",
                    "solution": "increase the network timeout threshold",
                },
            },
        ]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s1",
        rca_method_id="no_method",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=5),
    )

    assert result.status == "completed"
    assert result.final_result["root_cause"] == "network timeout"
    assert result.final_result["summary"]
    assert result.steps_executed == 2

    steps = trace_store.get_session_steps("s1")
    assert len(steps) == 2
    assert all(step["full_prompt_sent"] for step in steps)
    assert all(step["llm_response"] for step in steps)

    session = trace_store.get_session("s1")
    assert session["status"] == "completed"
    assert session["rca_method_id"] == "no_method"


def test_finish_without_summary_is_rejected_and_loop_continues(tmp_path: Path):
    llm_client = ScriptedLlmClient(
        [
            {
                "thought": "premature",
                "tool": "finish",
                "tool_input": {"root_cause": "network timeout", "evidence": [{"source_file": "a.log", "line_no": 1}]},
            },
            {
                "thought": "done",
                "tool": "finish",
                "tool_input": {
                    "root_cause": "network timeout",
                    "evidence": [{"source_file": "a.log", "line_no": 1}],
                    "summary": "network timeout preceded the failure",
                    "solution": "increase the network timeout threshold",
                },
            },
        ]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s4",
        rca_method_id="no_method",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=5),
    )

    assert result.status == "completed"
    assert result.steps_executed == 2


_BASE_FINISH = {
    "root_cause": "network timeout",
    "evidence": [{"source_file": "a.log", "line_no": 1}],
    "summary": "network timeout preceded the failure",
    "solution": "increase the network timeout threshold",
}


# 連鎖のノードは実在のログ行なので、フィクスチャも file:line で組む。
# 番号が小さいほど原因側。
def _record_link(cause: int, effect: int, **overrides) -> dict:
    return record_link_call(
        {"source_file": f"c{cause}.log", "line_no": cause},
        {"source_file": f"c{effect}.log", "line_no": effect},
        **overrides,
    )


def _record_link_rows(*, cause: int, effect: int) -> dict:
    """`_three_row_registry` が観測させる controller.log の行どうしを繋ぐ。

    5whys の終了判定は行の時刻を見るので、時刻を持つ行で組む必要がある。
    """
    return record_link_call(
        {"source_file": "controller.log", "line_no": cause},
        {"source_file": "controller.log", "line_no": effect},
    )


# 時刻の異なる異常行3件。5whys の「まだ遡れるか」判定は行の時刻を見る。
_THREE_ROWS = {
    4: ("10:00:00.000", "Control loop overrun"),
    2: ("10:00:00.300", "Servo command delayed"),
    7: ("10:00:00.600", "Joint load exceeded limit"),
}


def _three_row_resolver(source_file: str, line_no: int) -> dict | None:
    if source_file != "controller.log" or line_no not in _THREE_ROWS:
        return None
    timestamp, message = _THREE_ROWS[line_no]
    return log_row(source_file, line_no, timestamp=timestamp, raw_message=message)


def _three_row_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        FunctionTool(
            name="lookup",
            description="test lookup tool",
            fn=lambda tool_input: {
                "rows": [_three_row_resolver("controller.log", line_no) for line_no in _THREE_ROWS]
            },
        )
    )
    return registry


# 打ち切り後に要求される finish（会話履歴を減らしての再試行で返るもの）。
_PROVISIONAL_FINISH = {
    "thought": "cut off, diagnosing from what was seen",
    "tool": "finish",
    "tool_input": {
        "root_cause": "provisional: network timeout",
        "evidence": [{"source_file": "a.log", "line_no": 1}],
        "summary": "based on observations so far, a network timeout is the most likely cause",
        "solution": "increase the network timeout threshold",
    },
}

_END_CHAIN = {"thought": "これ以上遡れない", "tool": "end_chain", "tool_input": {}}
_ROOT_CAUSE_FINISH = {
    "thought": "連鎖の起点から推定する",
    "tool": "finish",
    "tool_input": {
        "root_cause": "電源ユニットの劣化",
        "evidence": [{"source_file": "c0.log", "line_no": 0}],
        "summary": "連鎖の最も原因側が電源側であり、過去事例が劣化を示唆する",
        "solution": "電源ユニットを交換する",
    },
}


def _five_whys_chain() -> list[dict]:
    """3本繋いだ連鎖。ノードに時刻が無いフィクスチャなので、5whys の
    「起点より前に未接続の行があるか」判定は材料が無く end_chain を通す。"""
    return [_record_link(3, 4), _record_link(2, 3), _record_link(1, 2)]


# 連鎖が固まったあと、ノード1行ずつの意味を言葉にする呼び出しが1回入る。
_EXPLAIN_NODES = {
    "thought": "各行が何を示しているかを言葉にする",
    "tool": "explain_nodes",
    "tool_input": {
        "c1.log:1": "電源電圧が規定を下回った",
        "c2.log:2": "サーボ指令が遅延した",
        "c3.log:3": "制御周期が上限を超えた",
        "c4.log:4": "関節が定格を超える負荷を受けた",
    },
}


def test_the_chain_phase_cannot_conclude_and_the_root_cause_phase_cannot_search(
    tmp_path: Path,
):
    """段階を分ける意味は、証拠集めの最中に結論を書かせないこと。
    フェーズ1の文法に finish は載らず、フェーズ2の文法に探索ツールは載らない。"""
    llm_client = ScriptedLlmClient(
        [*_five_whys_chain(), _END_CHAIN, dict(_EXPLAIN_NODES), dict(_ROOT_CAUSE_FINISH)]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s9",
        rca_method_id="5whys",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=8),
    )

    assert result.status == "completed"
    assert result.final_result["root_cause"] == "電源ユニットの劣化"
    # 連鎖はモデルに書き直させず、フェーズ1で検証しながら記録したものが載る。
    assert len(result.final_result["causal_chain"]) == 3
    assert result.method_progress["records"] == 3

    chain_grammar = llm_client.grammars[0]
    assert '"\\"end_chain\\""' in chain_grammar
    assert '"\\"finish\\""' not in chain_grammar
    assert '"\\"record_link\\""' in chain_grammar

    root_cause_grammar = llm_client.grammars[-1]
    assert '"\\"finish\\""' in root_cause_grammar
    assert '"\\"lookup\\""' not in root_cause_grammar


def test_the_root_cause_phase_starts_from_the_chain_not_the_conversation(tmp_path: Path):
    """フェーズ1の履歴はセッション中で最大の payload であり、それが入らなく
    なることが最終まとめ失敗の主因だった。フェーズ2は連鎖だけを持って始める。"""
    llm_client = ScriptedLlmClient(
        [*_five_whys_chain(), _END_CHAIN, dict(_EXPLAIN_NODES), dict(_ROOT_CAUSE_FINISH)]
    )

    investigate(
        session_id="s9b",
        rca_method_id="5whys",
        system_prompt="chain phase system prompt",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=new_trace_store(tmp_path),
        config=ReactLoopConfig(max_steps=8),
    )

    final_request = llm_client.received_messages[-1]
    assert len(final_request) == 2
    assert final_request[0]["content"] != "chain phase system prompt"
    payload = json.loads(final_request[1]["content"])
    assert len(payload["causal_chain"]) == 3
    assert payload["chain_origin"]["source_file"] == "c1.log"


def test_each_chain_node_gets_a_natural_language_reading(tmp_path: Path):
    """連鎖の形だけでは「どのログ行がどのログ行を引き起こしたか」しか読めない。

    ノードに載っているのはログの原文なので、なぜなぜ分析として何がどう連なって
    いるのかは、読み手が毎行それを解読して初めて分かる。連鎖が固まったところで
    1行ずつの意味を言葉にする。
    """
    llm_client = ScriptedLlmClient(
        [*_five_whys_chain(), _END_CHAIN, dict(_EXPLAIN_NODES), dict(_ROOT_CAUSE_FINISH)]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s9d",
        rca_method_id="5whys",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=8),
    )

    chain = result.final_result["causal_chain"]
    meanings = {
        f"{node['source_file']}:{node['line_no']}": node.get("meaning")
        for link in chain
        for node in (link["cause"], link["effect"])
    }
    assert meanings["c1.log:1"] == "電源電圧が規定を下回った"
    assert meanings["c4.log:4"] == "関節が定格を超える負荷を受けた"

    explained = next(s for s in trace_store.get_session_steps("s9d") if s["tool"] == "explain_nodes")
    assert json.loads(explained["observation_json"])["explained"] == 6  # 辺3本ぶんの出現


def test_the_analysis_survives_when_the_reading_of_each_line_fails(tmp_path: Path):
    """解釈は読みやすさのためのもの。連鎖と結論はこれが無くても成り立つ。"""
    llm_client = ScriptedLlmClient(
        [*_five_whys_chain(), _END_CHAIN, _CONTEXT_OVERFLOW, dict(_ROOT_CAUSE_FINISH)]
    )

    result = investigate(
        session_id="s9e",
        rca_method_id="5whys",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=new_trace_store(tmp_path),
        config=ReactLoopConfig(max_steps=8),
    )

    assert result.status == "completed"
    assert len(result.final_result["causal_chain"]) == 3
    assert result.final_result["root_cause"] == "電源ユニットの劣化"


def test_ending_the_chain_is_refused_while_an_unexplored_earlier_line_remains(
    tmp_path: Path,
):
    """5whys の終わりどきは段数ではなく「因果が確認できなくなったか」。

    起点より前に観測済みで未接続の異常行が残っている間は、その行を名指しで
    差し戻す。段数で切ると、その数に届いた瞬間に探索が止まる。
    """
    # lookup が controller.log:4(10:00:00.000) と :7(10:00:00.600) を観測させる。
    # まず 7 → 4 を繋いだ時点の起点は :4 で、その前に未接続の行は無い。
    llm_client = ScriptedLlmClient(
        [
            {"thought": "異常行を見る", "tool": "lookup", "tool_input": {"x": 1}},
            _record_link_rows(cause=2, effect=7),  # 起点 = controller.log:2（未接続の :4 が前に残る）
            dict(_END_CHAIN),  # 却下される
            _record_link_rows(cause=4, effect=2),
            dict(_END_CHAIN),  # もう前に未接続の行は無い
            dict(_EXPLAIN_NODES),
            dict(_ROOT_CAUSE_FINISH),
        ]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s9c",
        rca_method_id="5whys",
        tool_registry=_three_row_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=8),
        # 実機と同じく、連鎖のノードはインデックス由来（時刻を持つ）。時刻が無いと
        # 「起点より前の行」を判断できず、この終了判定そのものが働かない。
        resolve_line=_three_row_resolver,
    )

    assert result.status == "completed"
    steps = trace_store.get_session_steps("s9c")
    refused = json.loads(steps[2]["observation_json"])
    assert "controller.log:4" in refused["error"]  # どの行を見ればよいか名指しする
    # 差し戻しの後に繋いだ辺まで連鎖に入っている
    assert len(result.final_result["causal_chain"]) == 2


def test_method_progress_hint_rides_along_with_every_observation(tmp_path: Path):
    llm_client = ScriptedLlmClient(
        [
            _record_link(3, 4),
            {"thought": "look around", "tool": "lookup", "tool_input": {"x": 1}},
            _record_link(2, 3),
            _record_link(1, 2),
            dict(_END_CHAIN),
            dict(_EXPLAIN_NODES),
            dict(_ROOT_CAUSE_FINISH),
        ]
    )

    investigate(
        session_id="s10",
        rca_method_id="5whys",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=new_trace_store(tmp_path),
        config=ReactLoopConfig(max_steps=8),
    )

    # 探索ツールの観察結果にも手法の進捗が乗り、次に説明すべき行を名指しする。
    after_lookup = json.loads(llm_client.received_messages[2][-1]["content"])
    assert after_lookup["method_progress"]["links"] == 1
    assert after_lookup["method_progress"]["deepest_so_far"] == "c3.log:3"


def test_a_chain_phase_cut_short_still_reaches_the_root_cause_phase(tmp_path: Path):
    """ステップ上限で打ち切られても、そこまでに組んだ連鎖は捨てない。"""
    llm_client = ScriptedLlmClient(
        [_record_link(3, 4), _record_link(2, 3), dict(_EXPLAIN_NODES), dict(_ROOT_CAUSE_FINISH)]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s11",
        rca_method_id="5whys",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=2),
    )

    assert result.status == "inconclusive_step_limit"
    assert len(result.final_result["causal_chain"]) == 2
    assert result.final_result["root_cause"] == "電源ユニットの劣化"


def test_ending_the_chain_on_the_last_step_is_not_blocked_by_the_gate(tmp_path: Path):
    """最後の1手まで却下すると、予算を却下だけで使い切って連鎖が宙に浮く。"""
    llm_client = ScriptedLlmClient(
        [
            {"thought": "look around", "tool": "lookup", "tool_input": {"x": 1}},
            # 深さ2段しかないが、これがフェーズ1の最後の1手。
            _record_link(3, 4),
            dict(_END_CHAIN),
            dict(_EXPLAIN_NODES),
            dict(_ROOT_CAUSE_FINISH),
        ]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s12",
        rca_method_id="5whys",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=3),
    )

    assert result.status == "completed"
    assert result.final_result["root_cause"] == "電源ユニットの劣化"
    assert len(result.final_result["causal_chain"]) == 1


def test_ecfc_conditions_from_the_finish_are_carried_into_the_final_result(tmp_path: Path):
    """ECFC だけ finish に conditions（イベントを成立させていた状態・前提）も
    求める。文法に載っていることと、モデルが返した内容がそのまま final_result
    まで届くことを確かめる。他手法（5whysなど）にはこのキー自体が無い。"""
    ecfc_finish = {
        "thought": "条件も含めて結論を出す",
        "tool": "finish",
        "tool_input": {
            "root_cause": "電源ユニットの劣化",
            "evidence": [{"source_file": "c1.log", "line_no": 1}],
            "summary": "連鎖の起点が電源側であり、過去事例が劣化を示唆する",
            "solution": "電源ユニットを交換する",
            "conditions": [
                {
                    "text": "リトライ回数=0",
                    "source": "config.yaml",
                    "event_file": "c1.log",
                    "event_line": 1,
                }
            ],
        },
    }
    llm_client = ScriptedLlmClient([*_five_whys_chain(), _END_CHAIN, dict(_EXPLAIN_NODES), ecfc_finish])
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="secfc",
        rca_method_id="ecfc",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=8),
    )

    assert result.status == "completed"
    assert result.final_result["conditions"] == [
        {
            "text": "リトライ回数=0",
            "source": "config.yaml",
            "event_file": "c1.log",
            "event_line": 1,
        }
    ]
    # フェーズ2の finish 文法に conditions が載っている（ECFC専用）。
    assert '\\"conditions\\"' in llm_client.grammars[-1]


def _trouble_row_registry() -> ToolRegistry:
    """A tool that returns normalized log rows, the shape the fallback
    diagnosis mines when the LLM can't produce a finish."""
    registry = ToolRegistry()
    registry.register(
        FunctionTool(
            name="lookup",
            description="test lookup tool",
            fn=lambda tool_input: {
                "rows": [
                    {
                        "source_file": "controller.log",
                        "line_no": 4,
                        "timestamp": "10:00:00.000",
                        "level": "error",
                        "raw_message": "Control loop overrun",
                    },
                    {
                        "source_file": "controller.log",
                        "line_no": 7,
                        "timestamp": "10:00:00.600",
                        "level": "error",
                        "raw_message": "Joint load exceeded limit",
                    },
                ]
            },
        )
    )
    return registry


_CONTEXT_OVERFLOW = LlmProtocolError(
    "LLM request failed: HTTP 400 Bad Request: "
    "request (7842 tokens) exceeds the available context size (4096 tokens)"
)


def _kb_registry(kb_queries: list[str]) -> ToolRegistry:
    """The trouble-row registry plus a knowledge base, as the real app wires
    it — error lines carrying codes, and device docs indexed on those codes."""
    registry = ToolRegistry()
    registry.register(
        FunctionTool(
            name="lookup",
            description="test lookup tool",
            fn=lambda tool_input: {
                "rows": [
                    {
                        "source_file": "controller.log",
                        "line_no": 4,
                        "timestamp": "10:00:00.000",
                        "level": "error",
                        "raw_message": "WARN WRN-CTL-OVR Control loop overrun period=56.5ms",
                    }
                ]
            },
        )
    )

    def kb_search(tool_input: dict) -> dict:
        kb_queries.append(tool_input.get("query", ""))
        return {
            "chunks": [
                {
                    "source_file": "past_cases.md",
                    "chunk_index": 2,
                    "excerpt": "WRN-CTL-OVR は制御周期の超過。過去事例では減速機の摩耗が起因だった。",
                }
            ]
        }

    registry.register(FunctionTool(name="kb_search", description="KB検索", fn=kb_search))
    return registry


_EVIDENCE_ONLY_FINISH = {
    "thought": "証拠と過去事例から連鎖を組み立てる",
    "tool": "finish",
    "tool_input": {
        "root_cause": "減速機の摩耗により制御周期が超過した",
        "evidence": [{"source_file": "controller.log", "line_no": 4}],
        "summary": "制御周期の超過が関節の過負荷を招いた。past_cases.md の事例が減速機の摩耗を示唆する。",
        "solution": "減速機を交換する",
    },
}


def test_the_chain_is_explained_from_the_evidence_when_the_conversation_no_longer_fits(
    tmp_path: Path,
):
    kb_queries: list[str] = []
    llm_client = ScriptedLlmClient(
        [
            {"thought": "step 1", "tool": "lookup", "tool_input": {"x": 1}},
            {"thought": "step 2", "tool": "lookup", "tool_input": {"x": 2}},
            _CONTEXT_OVERFLOW,  # the history ladder can't fit any more
            _CONTEXT_OVERFLOW,
            _CONTEXT_OVERFLOW,
            dict(_EVIDENCE_ONLY_FINISH),  # but the evidence on its own does
        ]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s3f",
        rca_method_id="no_method",
        tool_registry=_kb_registry(kb_queries),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=2),
    )

    assert result.status == "inconclusive_step_limit"
    assert result.final_result["root_cause"] == "減速機の摩耗により制御周期が超過した"
    assert result.final_result["diagnosis_source"] == "evidence_only_llm"

    # The KB was consulted on the error code the observed lines carried, without
    # spending an LLM turn on deciding what to look up.
    assert kb_queries == ["WRN-CTL-OVR"]

    # The request that succeeded is the small one: no system prompt from the
    # run, no history, just the lines and the excerpts.
    final_request = llm_client.received_messages[-1]
    assert len(final_request) == 2
    payload = json.loads(final_request[1]["content"])
    assert payload["observed_trouble_lines"][0]["line_no"] == 4
    assert "減速機の摩耗" in payload["kb_excerpts"][0]["excerpt"]

    steps = trace_store.get_session_steps("s3f")
    assert "evidence_only" in steps[-1]["observation_json"]


def test_forced_finish_is_retried_on_a_shorter_history_before_giving_up(tmp_path: Path):
    llm_client = ScriptedLlmClient(
        [
            {"thought": "step 1", "tool": "lookup", "tool_input": {"x": 1}},
            {"thought": "step 2", "tool": "lookup", "tool_input": {"x": 2}},
            _CONTEXT_OVERFLOW,  # the full-history forced finish doesn't fit
            dict(_PROVISIONAL_FINISH),  # a shorter one does
        ]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s3c",
        rca_method_id="no_method",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=2),
    )

    assert result.status == "inconclusive_step_limit"
    assert result.final_result["root_cause"] == "provisional: network timeout"
    # The retry really did send less history than the first attempt.
    assert len(llm_client.received_messages[-1]) < len(llm_client.received_messages[-2])


def test_when_every_forced_finish_fails_the_diagnosis_is_built_from_observed_rows(tmp_path: Path):
    llm_client = ScriptedLlmClient(
        [
            {"thought": "step 1", "tool": "lookup", "tool_input": {"x": 1}},
            {"thought": "step 2", "tool": "lookup", "tool_input": {"x": 2}},
            _CONTEXT_OVERFLOW,
            _CONTEXT_OVERFLOW,
            _CONTEXT_OVERFLOW,
            _CONTEXT_OVERFLOW,  # the evidence-only attempt fails too
        ]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s3d",
        rca_method_id="no_method",
        tool_registry=_trouble_row_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=2),
    )

    # A cut-off run still reports a most-likely cause instead of nothing.
    assert result.status == "inconclusive_step_limit"
    # 断り書きではなく、いまある情報からの推定として出す。
    assert "Control loop overrun" in result.final_result["root_cause"]
    assert "特定できていません" not in result.final_result["root_cause"]
    assert result.final_result["diagnosis_source"] == "fallback_heuristic"
    assert result.final_result["evidence"][0]["source_file"] == "controller.log"

    # And the failure is visible in the trace rather than silently absent.
    steps = trace_store.get_session_steps("s3d")
    assert steps[-1]["tool"] == "finish"
    assert "context size" in steps[-1]["observation_json"]
    assert "fallback_used" in steps[-1]["observation_json"]


def test_duplicate_cutoff_also_falls_back_when_the_llm_cannot_finish(tmp_path: Path):
    same_call = {"thought": "repeat", "tool": "lookup", "tool_input": {"x": 1}}
    llm_client = ScriptedLlmClient(
        [same_call] * 4 + [_CONTEXT_OVERFLOW] * 4
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s3e",
        rca_method_id="no_method",
        tool_registry=_trouble_row_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=10, duplicate_strike_limit=2),
    )

    assert result.status == "inconclusive_duplicate"
    assert result.final_result["diagnosis_source"] == "fallback_heuristic"
    # 打ち切り理由は status に残す。summary は観測と判断の根拠だけを書く。
    assert "最も重大度が高く" in result.final_result["summary"]


def test_the_initial_observation_is_capped_so_it_cannot_dominate_the_context(tmp_path: Path):
    llm_client = ScriptedLlmClient([dict(_PROVISIONAL_FINISH)])
    trace_store = new_trace_store(tmp_path)

    entry_observation = {
        "level_counts": {"counts": [{"key": "error", "count": 40}]},
        "errors_and_warnings": {
            "rows": [
                {
                    "source_file": "entry.log",
                    "line_no": i,
                    "timestamp": f"10:00:{i:02d}",
                    "level": "error",
                    "raw_message": "とても長いエラーメッセージ" * 10,
                }
                for i in range(60)
            ]
        },
    }

    investigate(
        session_id="s3f",
        rca_method_id="no_method",
        entry_observation=entry_observation,
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=2, max_observation_chars=600),
    )

    # It rides in every request for the whole session, so an uncapped one
    # eventually pushes the forced finish past the context window.
    initial = json.loads(llm_client.received_messages[0][1]["content"])["initial_observation"]
    assert len(json.dumps(initial, ensure_ascii=False)) <= 600 * 3

    # ...but it stays structured, not a truncated JSON string: the level counts
    # and the first error rows must still be readable as the agent's start point.
    assert initial["level_counts"] == {"counts": [{"key": "error", "count": 40}]}
    rows = initial["errors_and_warnings"]["rows"]
    assert 0 < len(rows) < 60
    assert rows[0]["line_no"] == 0
    assert initial["errors_and_warnings"]["rows_omitted"] == 60 - len(rows)


def test_step_cap_with_invalid_provisional_diagnosis_and_no_trouble_lines_yields_nothing(tmp_path: Path):
    llm_client = ScriptedLlmClient(
        [
            {"thought": "step 1", "tool": "lookup", "tool_input": {"x": 1}},
            {"thought": "step 2", "tool": "lookup", "tool_input": {"x": 2}},
            # Missing evidence — the provisional diagnosis must not be trusted.
            {
                "thought": "guessing",
                "tool": "finish",
                "tool_input": {"root_cause": "a guess", "summary": "no evidence collected"},
            },
        ]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s3b",
        rca_method_id="no_method",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=2),
    )

    # The model's unevidenced guess is rejected, and nothing is invented in its
    # place: this run never observed a single error/warning line, so there is
    # genuinely no candidate cause to fall back to.
    assert result.status == "inconclusive_step_limit"
    assert result.final_result is None


_TRUNCATED_JSON = LlmProtocolError(
    "LLM output hit the 512-token limit and was cut off mid-JSON: "
    '\'{"thought": "…", "tool": "list_all_files", "tool_input": {"}} ))} ))} ))}\'...（全1043文字）'
)


def test_one_unreadable_completion_costs_a_turn_not_the_session(tmp_path: Path):
    llm_client = ScriptedLlmClient(
        [
            {"thought": "step 1", "tool": "lookup", "tool_input": {"x": 1}},
            _TRUNCATED_JSON,
            {"thought": "shorter this time", "tool": "finish", "tool_input": dict(_BASE_FINISH)},
        ]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s5",
        rca_method_id="no_method",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=5),
    )

    assert result.status == "completed"

    # The failed turn is in the trace, and what it fed back told the model how
    # to answer differently rather than just restating the parse error.
    steps = trace_store.get_session_steps("s5")
    assert steps[1]["tool"] == "llm_error"
    assert "有効なJSON" in steps[1]["observation_json"]
    retry_prompt = json.loads(llm_client.received_messages[-1][-1]["content"])
    assert "llm_error" in retry_prompt


def test_repeated_unreadable_completions_still_yield_a_provisional_diagnosis(tmp_path: Path):
    llm_client = ScriptedLlmClient(
        [
            {"thought": "step 1", "tool": "lookup", "tool_input": {"x": 1}},
            _TRUNCATED_JSON,
            _TRUNCATED_JSON,
            _TRUNCATED_JSON,
            _TRUNCATED_JSON,  # neither the forced finish nor the evidence-only
            _TRUNCATED_JSON,  # attempt after it can get through
            _TRUNCATED_JSON,
            _TRUNCATED_JSON,
        ]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s5b",
        rca_method_id="no_method",
        tool_registry=_trouble_row_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=8, llm_error_strike_limit=2),
    )

    # The rows observed before the model started failing are still diagnosed on,
    # instead of the run ending with a raw parse error and nothing else.
    assert result.status == "inconclusive_llm_error"
    assert result.final_result["diagnosis_source"] == "fallback_heuristic"
    assert "最も重大度が高く" in result.final_result["summary"]
    assert trace_store.get_session("s5b")["status"] == "inconclusive_llm_error"


def test_a_first_step_failure_does_not_stay_pinned_in_every_later_request(tmp_path: Path):
    llm_client = ScriptedLlmClient(
        [
            _TRUNCATED_JSON,  # nowhere to merge the notice but the pinned turn
            {"thought": "recovered", "tool": "lookup", "tool_input": {"x": 1}},
            {"thought": "done", "tool": "finish", "tool_input": dict(_BASE_FINISH)},
        ]
    )

    investigate(
        session_id="s5d",
        rca_method_id="no_method",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=new_trace_store(tmp_path),
        config=ReactLoopConfig(max_steps=5),
    )

    # Once answered properly, the pinned turn is back to exactly what it was:
    # the notice does not keep riding along with every later request. (That it
    # was delivered at all is covered above — the notice is cleared in place, so
    # the fake's shallow snapshots can't show the intermediate state.)
    assert json.loads(llm_client.received_messages[-1][1]["content"]) == {
        "initial_observation": {"source_file": "entry.log", "line_no": 1},
        "entry_file": "entry.log",
    }


def test_the_llm_error_is_surfaced_when_there_is_nothing_to_diagnose_on(tmp_path: Path):
    llm_client = ScriptedLlmClient([_CONTEXT_OVERFLOW] * 6)
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s5c",
        rca_method_id="no_method",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=5, llm_error_strike_limit=2),
    )

    # Nothing was ever observed, so there is no provisional diagnosis to give —
    # the reason the run died has to be what the user sees instead.
    assert result.status == "error"
    assert "context size" in result.final_result["error"]
    assert trace_store.get_session("s5c")["status"] == "error"


def test_message_history_sent_to_llm_is_windowed(tmp_path: Path):
    llm_client = ScriptedLlmClient(
        [
            {"thought": f"step {i}", "tool": "lookup", "tool_input": {"x": i}}
            for i in range(1, 5)
        ]
        + [
            {
                "thought": "done",
                "tool": "finish",
                "tool_input": {
                    "root_cause": "x",
                    "evidence": [{"source_file": "a.log", "line_no": 1}],
                    "summary": "x",
                    "solution": "x",
                },
            }
        ]
    )
    trace_store = new_trace_store(tmp_path)

    investigate(
        session_id="s6",
        rca_method_id="no_method",
        tool_registry=_lookup_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=10, max_history_turns=2),
    )

    # last call (the "finish" step) should only see: system + initial observation
    # + the last 2 turn-pairs (4 messages) = 6 messages total, not the full history.
    last_call_messages = llm_client.received_messages[-1]
    assert len(last_call_messages) == 6
    assert last_call_messages[0]["role"] == "system"
    assert "initial_observation" in last_call_messages[1]["content"]


def test_large_observation_is_truncated_for_llm_but_kept_full_in_trace(tmp_path: Path):
    llm_client = ScriptedLlmClient(
        [
            {"thought": "look around", "tool": "lookup", "tool_input": {"x": 1}},
            {
                "thought": "done",
                "tool": "finish",
                "tool_input": {
                    "root_cause": "x",
                    "evidence": [{"source_file": "a.log", "line_no": 1}],
                    "summary": "x",
                    "solution": "x",
                },
            },
        ]
    )
    trace_store = new_trace_store(tmp_path)

    investigate(
        session_id="s7",
        rca_method_id="no_method",
        tool_registry=_big_tool_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=5, max_observation_chars=200),
    )

    # The second call (finish step) is where the big observation from step 1
    # would show up in the conversation history sent to the LLM.
    second_call_messages = llm_client.received_messages[1]
    observation_message = second_call_messages[-1]["content"]
    assert "truncated" in observation_message
    assert len(observation_message) < 1000  # truncated, not the full 5000-char "bulk"

    # But trace_store keeps the full, untruncated observation for evidence/audit.
    steps = trace_store.get_session_steps("s7")
    first_step_observation = steps[0]["observation_json"]
    assert "x" * 5000 in first_step_observation


def test_input_invariant_tool_with_varying_fake_params_is_still_caught_as_duplicate(tmp_path: Path):
    call_log: list = []
    llm_client = ScriptedLlmClient(
        [
            {"thought": "look at everything", "tool": "dump_everything", "tool_input": {"file_pattern": "a*"}},
            # Different (ignored) tool_input each time -- naive dedup would miss this.
            {"thought": "look again", "tool": "dump_everything", "tool_input": {"file_pattern": "b*"}},
            {"thought": "and again", "tool": "dump_everything", "tool_input": {"file_pattern": "c*"}},
            {"thought": "one more time", "tool": "dump_everything", "tool_input": {"file_pattern": "d*"}},
            dict(_PROVISIONAL_FINISH),
        ]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s8",
        rca_method_id="no_method",
        tool_registry=_input_invariant_tool_registry(call_log),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=10, duplicate_strike_limit=2),
    )

    assert result.status == "inconclusive_duplicate"
    # The tool itself should only have actually run once -- every later call,
    # despite different fake tool_input, must be recognized as a duplicate.
    assert len(call_log) == 1


def test_compute_observation_budget_scales_up_for_larger_context():
    small = compute_observation_budget(context_size=4096, system_prompt_chars=1470)
    large = compute_observation_budget(context_size=32768, system_prompt_chars=1470)
    assert large > small * 5  # roughly proportional to the 8x larger context


def test_compute_observation_budget_shrinks_with_bigger_system_prompt():
    with_small_prompt = compute_observation_budget(context_size=4096, system_prompt_chars=500)
    with_large_prompt = compute_observation_budget(context_size=4096, system_prompt_chars=3000)
    assert with_large_prompt < with_small_prompt


def test_compute_observation_budget_reserves_room_for_the_method_progress_hint():
    without_hint = compute_observation_budget(context_size=32768, system_prompt_chars=2000)
    with_hint = compute_observation_budget(
        context_size=32768, system_prompt_chars=2000, method_progress_chars=420
    )
    assert with_hint == without_hint - 420


def test_compute_observation_budget_never_below_floor_even_for_tiny_context():
    budget = compute_observation_budget(context_size=512, system_prompt_chars=2000)
    assert budget == MIN_OBSERVATION_CHARS


_INFERRED_LINKS = {
    "thought": "時刻とコンポーネントから因果を判断する",
    "tool": "record_links",
    "tool_input": {
        "links": [
            {
                "cause_file": "controller.log",
                "cause_line": 4,
                "effect_file": "controller.log",
                "effect_line": 7,
                "reason": "0.6秒先行しており、過負荷は周期超過の帰結として説明できる",
            }
        ]
    },
}

_NATURAL_LANGUAGE_FINISH = {
    "thought": "種別まで言い切る",
    "tool": "finish",
    "tool_input": {
        "root_cause": "減速機の摩耗による機械的な抵抗の増大",
        "evidence": [{"source_file": "controller.log", "line_no": 4}],
        "summary": "周期超過が関節の過負荷を招いており、過去事例が摩耗を示唆する",
        "solution": "減速機を交換する",
    },
}


def test_a_run_with_no_recorded_links_gets_its_causality_inferred(tmp_path: Path):
    """時刻順に並べただけで終わらせると、どの事象がどれを引き起こしたのかという
    調査の本体が読み手に丸投げになる。観測行を渡して因果を判断させる。"""
    same_call = {"thought": "同じ所を見る", "tool": "lookup", "tool_input": {"x": 1}}
    llm_client = ScriptedLlmClient(
        [same_call] * 4 + [dict(_INFERRED_LINKS), dict(_EXPLAIN_NODES), dict(_NATURAL_LANGUAGE_FINISH)]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s15",
        rca_method_id="5whys",
        tool_registry=_trouble_row_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=10, duplicate_strike_limit=2),
    )

    chain = result.final_result["causal_chain"]
    assert len(chain) == 1
    # 1本ずつ確かめた辺ではないので、区別できるよう印を付ける。
    assert chain[0]["inferred"] is True
    assert chain[0]["cause"]["line_no"] == 4
    assert result.final_result["root_cause"] == "減速機の摩耗による機械的な抵抗の増大"
    # 因果が付いたので、時刻順の代替は出さない。
    assert "observed_lines" not in result.final_result

    steps = trace_store.get_session_steps("s15")
    assert any(step["tool"] == "record_links" for step in steps)


def test_links_are_read_whether_the_model_wraps_them_or_returns_a_bare_array(tmp_path: Path):
    """文法は tool_input を任意のJSON値として許すので、指示した `{"links": [...]}`
    ではなく配列そのものが返ってくる（実機で観測）。読める形はすべて読む。
    ここで取りこぼすと、推定できていた連鎖が丸ごと消えて図の無い結果になる。"""
    bare_array = {
        "thought": "時刻とコンポーネントから因果を判断する",
        "tool": "record_links",
        "tool_input": _INFERRED_LINKS["tool_input"]["links"],
    }
    same_call = {"thought": "同じ所を見る", "tool": "lookup", "tool_input": {"x": 1}}
    llm_client = ScriptedLlmClient(
        [same_call] * 4 + [bare_array, dict(_EXPLAIN_NODES), dict(_NATURAL_LANGUAGE_FINISH)]
    )

    result = investigate(
        session_id="s15c",
        rca_method_id="5whys",
        tool_registry=_trouble_row_registry(),
        llm_client=llm_client,
        trace_store=new_trace_store(tmp_path),
        config=ReactLoopConfig(max_steps=10, duplicate_strike_limit=2),
    )

    chain = result.final_result["causal_chain"]
    assert len(chain) == 1
    assert chain[0]["inferred"] is True
    assert chain[0]["cause"]["line_no"] == 4


def test_a_non_object_tool_input_costs_a_turn_instead_of_killing_the_run(tmp_path: Path):
    """文法上 tool_input は任意のJSON値。配列や文字列が来てもツール実行・終了審査は
    オブジェクトを前提にしているので、通すと調査全体が例外で落ちる（実機で発生）。
    却下して形を指示し、調査は続ける。"""
    malformed = {"thought": "行を見る", "tool": "lookup", "tool_input": ["a.log", 4]}
    good_call = {"thought": "行を見る", "tool": "lookup", "tool_input": {"x": 1}}
    llm_client = ScriptedLlmClient(
        [malformed, good_call, dict(_INFERRED_LINKS), dict(_EXPLAIN_NODES), dict(_NATURAL_LANGUAGE_FINISH)]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s15d",
        rca_method_id="5whys",
        tool_registry=_trouble_row_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=2, duplicate_strike_limit=2),
    )

    # 落ちずに結論まで到達する
    assert result.final_result["root_cause"] == "減速機の摩耗による機械的な抵抗の増大"
    steps = trace_store.get_session_steps("s15d")
    rejected = json.loads(steps[0]["observation_json"])
    assert "JSONオブジェクト" in rejected["error"]


def test_a_finish_that_is_not_an_object_is_rejected_rather_than_crashing():
    assert is_valid_finish(["root_cause", "summary"]) is False
    assert is_valid_finish("原因はこれです") is False
    assert is_valid_finish(None) is False


def test_calls_that_write_a_whole_chain_or_conclusion_get_a_bigger_output_budget(tmp_path: Path):
    """実機（llama.cpp / n_ctx=4096）で、連鎖の推定が512トークンの出力上限に当たり
    2本目の effect_file を書いている途中でJSONが切れ、連鎖が0本＝図なしで終わった。
    探索の1手と、連鎖や結論をまとめて書く呼び出しでは必要な出力量が桁で違う。"""
    same_call = {"thought": "同じ所を見る", "tool": "lookup", "tool_input": {"x": 1}}
    llm_client = ScriptedLlmClient(
        [same_call] * 4 + [dict(_INFERRED_LINKS), dict(_EXPLAIN_NODES), dict(_NATURAL_LANGUAGE_FINISH)]
    )
    config = ReactLoopConfig(max_steps=10, duplicate_strike_limit=2)

    investigate(
        session_id="s15b",
        rca_method_id="5whys",
        tool_registry=_trouble_row_registry(),
        llm_client=llm_client,
        trace_store=new_trace_store(tmp_path),
        config=config,
    )

    # 探索フェーズの4手（ツール1回分の tool_input だけ）
    assert llm_client.max_tokens[:4] == [config.action_completion_tokens] * 4
    # 連鎖の推定（links配列）・各行の解釈（行数ぶんの説明）・結論（root_cause +
    # summary + evidence配列）。どれも1手ぶんの予算では書き切れない。
    assert llm_client.max_tokens[4:] == [config.summary_completion_tokens] * 3
    assert config.summary_completion_tokens > config.action_completion_tokens


def test_the_control_group_never_gets_its_causality_inferred(tmp_path: Path):
    """推定して繋ぐこと自体が手順の足場なので、対照群には与えない。"""
    same_call = {"thought": "同じ所を見る", "tool": "lookup", "tool_input": {"x": 1}}
    llm_client = ScriptedLlmClient([same_call] * 4 + [_CONTEXT_OVERFLOW] * 4)

    result = investigate(
        session_id="s16",
        rca_method_id="no_method",
        tool_registry=_trouble_row_registry(),
        llm_client=llm_client,
        trace_store=new_trace_store(tmp_path),
        config=ReactLoopConfig(max_steps=10, duplicate_strike_limit=2),
    )

    assert "causal_chain" not in result.final_result


def test_a_root_cause_that_only_quotes_a_log_line_is_sent_back(tmp_path: Path):
    """ログ行を root_cause に置くと、形は埋まるのに「何が悪かったのか」を
    何も言っていない状態になる。その行は連鎖と evidence に既に載っている。"""
    quoted = {
        "thought": "行をそのまま出す",
        "tool": "finish",
        "tool_input": {
            "root_cause": "Control loop overrun",  # 観測行の丸写し
            "evidence": [{"source_file": "controller.log", "line_no": 4}],
            "summary": "周期超過が起きていた",
            "solution": "減速機を交換する",
        },
    }
    same_call = {"thought": "同じ所を見る", "tool": "lookup", "tool_input": {"x": 1}}
    llm_client = ScriptedLlmClient(
        [same_call] * 4
        + [dict(_INFERRED_LINKS), dict(_EXPLAIN_NODES), quoted, dict(_NATURAL_LANGUAGE_FINISH)]
    )
    trace_store = new_trace_store(tmp_path)

    result = investigate(
        session_id="s17",
        rca_method_id="5whys",
        tool_registry=_trouble_row_registry(),
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=10, duplicate_strike_limit=2),
    )

    assert result.final_result["root_cause"] == "減速機の摩耗による機械的な抵抗の増大"
    rejection = next(
        step for step in trace_store.get_session_steps("s17")
        if "ログ行の写し" in step["observation_json"]
    )
    assert "部品の故障なのか" in rejection["observation_json"]


def test_the_analysis_survives_even_when_the_root_cause_step_fails(tmp_path: Path):
    """原因の種別まで届かなくても、組み上げたなぜなぜ分析は結果に残す。"""
    same_call = {"thought": "同じ所を見る", "tool": "lookup", "tool_input": {"x": 1}}
    llm_client = ScriptedLlmClient(
        [same_call] * 4 + [dict(_INFERRED_LINKS)] + [_CONTEXT_OVERFLOW] * 6
    )

    result = investigate(
        session_id="s18",
        rca_method_id="5whys",
        tool_registry=_trouble_row_registry(),
        llm_client=llm_client,
        trace_store=new_trace_store(tmp_path),
        config=ReactLoopConfig(max_steps=10, duplicate_strike_limit=2),
    )

    assert len(result.final_result["causal_chain"]) == 1
    assert result.final_result["diagnosis_source"] == "fallback_heuristic"
    # 連鎖を遡り切った先の行が、この経路で言える最善の推定。
    assert "特定できていません" not in result.final_result["root_cause"]
    assert "遡り切った先" in result.final_result["summary"]


def test_every_free_text_generating_system_prompt_demands_japanese():
    """実機で、ログ本文が英語のとき root_cause/summary/solution まで英語で
    返る事例が観測された。自由記述を書かせる会話の入り口（フェーズ2・
    explain_nodes・因果推定）はどれも独立したシステムプロンプトを持つので、
    それぞれに日本語で書く指示が要る。"""
    from agent.react_loop import (
        EXPLAIN_NODES_SYSTEM_PROMPT,
        INFER_LINKS_SYSTEM_PROMPT,
        ROOT_CAUSE_SYSTEM_PROMPT,
    )

    for prompt in (ROOT_CAUSE_SYSTEM_PROMPT, EXPLAIN_NODES_SYSTEM_PROMPT, INFER_LINKS_SYSTEM_PROMPT):
        assert "回答は日本語で書くこと" in prompt
