from __future__ import annotations

import json

from agent.fallback_diagnosis import (
    MAX_KB_QUERY_TERMS,
    build_evidence_only_messages,
    build_fallback_diagnosis,
    collect_kb_excerpts,
    collect_trouble_rows,
    error_code_terms,
    format_trouble_lines,
)
from agent.method_progress import build_method_progress


def _row(line_no: int, level: str, timestamp: str, message: str = "msg", source: str = "a.log") -> dict:
    return {
        "source_file": source,
        "line_no": line_no,
        "timestamp": timestamp,
        "level": level,
        "raw_message": message,
    }


# 連鎖1本。原因側が psu.log:8、結果側が起点の症状行。
_LINK_TO_PSU = {
    "cause_file": "psu.log",
    "cause_line": 8,
    "effect_file": "a.log",
    "effect_line": 2,
    "reason": "電源側が先行しているため",
}


def _diagnose(observations: list[dict], method_id: str = "no_method", **overrides):
    progress = build_method_progress(method_id)
    for record in overrides.pop("records", []):
        progress.record(record)
    return build_fallback_diagnosis(
        observations=observations,
        tool_calls=overrides.pop("tool_calls", ["query_window"]),
        progress=progress,
        steps_executed=overrides.pop("steps_executed", 5),
    )


def test_rows_are_found_in_every_container_shape_the_tools_use():
    rows = collect_trouble_rows(
        [
            {"rows": [_row(1, "error", "10:00:01")]},  # query_window
            {"hits": [_row(2, "warn", "10:00:02")]},  # search
            {"lines": [_row(3, "fatal", "10:00:03")]},  # context
            {"errors_and_warnings": {"rows": [_row(4, "error", "10:00:04")]}},  # initial observation
        ]
    )

    assert [row["line_no"] for row in rows] == [3, 1, 4, 2]  # fatal, then errors by time, then warn


def test_info_lines_and_non_row_payloads_are_ignored():
    rows = collect_trouble_rows(
        [
            {"lines": [_row(1, "info", "10:00:01")]},
            {"counts": [{"key": "info", "count": 24, "source_file": "a.log", "line_no": 1}]},
            {"duplicate": True, "message": "重複したツール呼び出しです"},
        ]
    )

    assert rows == []


def test_the_same_line_seen_by_two_tools_is_counted_once():
    rows = collect_trouble_rows(
        [{"rows": [_row(7, "error", "10:00:00")]}, {"hits": [_row(7, "error", "10:00:00")]}]
    )

    assert len(rows) == 1


def test_the_earliest_line_at_the_highest_severity_becomes_the_root_cause():
    result = _diagnose(
        [
            {
                "rows": [
                    _row(9, "error", "10:00:09", "後続のエラー"),
                    _row(2, "error", "10:00:01", "最初のエラー"),
                    _row(5, "warn", "10:00:00", "もっと早いが軽い警告"),
                ]
            }
        ]
    )

    # 連鎖が無いので、いちばん確からしい起点候補をそのまま推定として出す。
    # 「特定できていません」という断り書きは書かない——出すのは、いまある情報から
    # の最善の推定。
    assert result["root_cause"] == "最初のエラー"
    assert result["evidence"][0]["line_no"] == 2
    assert "最も早い時刻" in result["summary"]
    assert result["diagnosis_source"] == "fallback_heuristic"


def test_a_recorded_chain_outranks_the_mechanical_rule():
    result = _diagnose(
        [{"rows": [_row(2, "error", "10:00:01", "ログから拾った行")]}],
        method_id="5whys",
        records=[_LINK_TO_PSU],
    )

    # 連鎖を遡り切った先の行。機械的な規則より、実際に組んだ連鎖が優先される。
    assert "psu.log:8" in result["summary"]
    assert "遡り切った先" in result["summary"]


def test_the_reading_of_the_origin_line_is_the_best_estimate_this_path_can_give():
    """LLM抜きの経路でも、連鎖の起点に解釈が付いていればそれが答えになる。

    ログ行の原文を「推定した根本原因」として出すと、読み手が毎回それを解読する
    ことになる。`explain_nodes` が付けた言葉があるなら、それを使う。
    """
    progress = build_method_progress("5whys")
    progress.record(_LINK_TO_PSU)
    progress.chain.annotate({"psu.log:8": "電源ユニットの出力電圧が規定を下回っていた"})

    result = build_fallback_diagnosis(
        observations=[{"rows": [_row(2, "error", "10:00:01", "ログから拾った行")]}],
        tool_calls=["query_window"],
        progress=progress,
        steps_executed=5,
    )

    assert result["root_cause"] == "電源ユニットの出力電圧が規定を下回っていた"


def test_the_summary_states_what_was_looked_at_and_why_this_line_was_picked():
    """summary に書くのは、何を見て何を根拠にそう判断したかだけ。

    どの内部経路で組み立てたか（打ち切り理由・LLMを使えなかったこと）は書かない。
    調査は経路によらず「抽出 → 整理 → 最善の推定」の一本であり、経路の断り書きは
    結論の読み方を変えないまま画面上の注記を繰り返すだけになる。経路は
    `diagnosis_source` に残る。
    """
    result = _diagnose(
        [{"rows": [_row(1, "error", "10:00:00")]}],
        tool_calls=["query_window", "query_window", "query_window", "context"],
        steps_executed=12,
    )

    assert "query_window×3 → context" in result["summary"]
    assert "12ステップ" in result["summary"]
    assert "最も重大度が高く" in result["summary"]
    assert "自動で組み立て" not in result["summary"]
    assert "失敗" not in result["summary"]


def test_nothing_is_invented_when_no_trouble_line_was_ever_observed():
    assert _diagnose([{"files": [{"source_file": "a.log", "line_no": 1}]}]) is None


_CODED_ROWS = [
    _row(4, "error", "10:00:00.000", "WARN WRN-CTL-OVR Control loop overrun period=56.5ms"),
    _row(7, "error", "10:00:00.600", "ERROR ALM-JNT-OVR Joint load exceeded limit at axis=J1"),
    _row(8, "error", "10:00:00.600", "ERROR ALM-JNT-OVR Joint load exceeded limit at axis=J2"),
]


def test_error_codes_are_what_the_knowledge_base_is_searched_with():
    # Deduplicated (J1 and J2 raise the same alarm) and worst-and-earliest first.
    assert error_code_terms(_CODED_ROWS) == ["WRN-CTL-OVR", "ALM-JNT-OVR"]


def test_no_kb_lookup_is_made_for_lines_that_carry_no_code():
    searched: list[str] = []
    rows = [_row(1, "error", "10:00:00", "something went wrong while grasping")]

    assert collect_kb_excerpts(lambda query: searched.append(query) or {}, rows) == []
    assert searched == []


def test_the_term_budget_bounds_how_much_of_the_kb_is_pulled_in():
    rows = [
        _row(i, "error", f"10:00:0{i}", f"ERROR ALM-CODE-{i} something failed")
        for i in range(1, 9)
    ]
    assert len(error_code_terms(rows)) == MAX_KB_QUERY_TERMS


def test_a_failing_kb_search_costs_the_excerpts_not_the_diagnosis():
    def exploding_search(query: str) -> dict:
        raise RuntimeError("index is gone")

    assert collect_kb_excerpts(exploding_search, _CODED_ROWS) == []


def test_the_chain_request_carries_the_lines_and_the_kb_but_no_conversation():
    def fake_search(query: str) -> dict:
        return {
            "chunks": [
                {"source_file": "past_cases.md", "chunk_index": 3, "excerpt": f"{query}: 減速機の摩耗事例"}
            ]
        }

    excerpts = collect_kb_excerpts(fake_search, _CODED_ROWS)
    messages = build_evidence_only_messages(_CODED_ROWS, excerpts, build_method_progress("no_method"))

    assert [message["role"] for message in messages] == ["system", "user"]
    payload = json.loads(messages[1]["content"])
    assert [line["line_no"] for line in payload["observed_trouble_lines"]] == [4, 7, 8]
    assert payload["kb_excerpts"][0]["source_file"] == "past_cases.md"
    assert payload["kb_excerpts"][0]["matched_code"] == "WRN-CTL-OVR"
    # The point of this request is that it shares nothing with the conversation
    # whose size is what made the earlier attempts fail.
    assert "連鎖" in payload["instruction"]


def test_kb_excerpts_carry_a_line_no_so_they_can_be_copied_straight_into_evidence():
    """index_db.kb_search() はチャンク位置を line_no としても返し、ログ行と
    (source_file, line_no) の出典契約を共有している。collect_kb_excerpts が
    落としてしまうと、モデルは evidence にKBの出典をそのまま書けない。"""

    def fake_search(query: str) -> dict:
        return {"chunks": [{"source_file": "past_cases.md", "chunk_index": 3, "excerpt": "減速機の摩耗事例"}]}

    excerpts = collect_kb_excerpts(fake_search, _CODED_ROWS)

    assert excerpts[0]["line_no"] == 3
    assert excerpts[0]["line_no"] == excerpts[0]["chunk_index"]


def test_the_chain_request_passes_on_what_the_method_had_concluded():
    progress = build_method_progress("5whys")
    progress.record(_LINK_TO_PSU)

    messages = build_evidence_only_messages(_CODED_ROWS, [], progress)

    assert "psu.log:8" in json.loads(messages[1]["content"])["recorded_conclusion"]


def test_trouble_lines_are_formatted_in_time_order_for_the_inference_request():
    """因果を推定させるための材料。時刻順に並べるのは、時刻の前後が因果の向きを
    判断する主要な手がかりだからで、時刻順そのものが結論なのではない。"""
    lines = format_trouble_lines(
        [
            _row(7, "error", "10:00:00.600", "ALM-JNT-OVR joint load"),
            _row(4, "error", "10:00:00.000", "WRN-CTL-OVR loop overrun"),
        ]
    )

    assert [line["line_no"] for line in lines] == [4, 7]
    assert lines[0]["message"] == "WRN-CTL-OVR loop overrun"
    assert lines[0]["level"] == "ERROR"


def test_the_evidence_only_system_prompt_demands_japanese():
    """実機で、ログ本文が英語のとき root_cause/summary まで英語で返る事例が
    観測された。この経路は会話を丸ごと捨てて投げ直す独立したリクエストなので、
    ここにも指示が要る。"""
    from agent.fallback_diagnosis import EVIDENCE_ONLY_SYSTEM_PROMPT

    assert "回答は日本語で書くこと" in EVIDENCE_ONLY_SYSTEM_PROMPT
