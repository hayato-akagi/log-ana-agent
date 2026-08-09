from __future__ import annotations

from agent.method_progress import RECORD_TOOL_NAME, build_method_progress
from builders import log_row


def _link(cause: int, effect: int, **overrides) -> dict:
    """段番号だけで因果を1本作る。番号が小さいほど原因側。"""
    return {
        "cause_file": f"c{cause}.log",
        "cause_line": cause,
        "effect_file": f"c{effect}.log",
        "effect_line": effect,
        "reason": "先行しているため",
        **overrides,
    }


def _built(method_id: str, links: list[dict]):
    progress = build_method_progress(method_id)
    observations = [progress.record(link) for link in links]
    return progress, observations


def _timestamped(source_file: str, line_no: int) -> dict:
    """段番号を時刻に写す resolver。番号が小さいほど早い時刻＝原因側。

    5whys の終了判定は「起点より前に未接続の異常行が残っているか」を見るので、
    行に時刻が無いと判定材料そのものが無くなる。
    """
    return log_row(
        source_file, line_no, timestamp=f"10:00:0{line_no}.000", raw_message=f"line {line_no}"
    )


def test_no_method_gets_no_scaffolding_at_all():
    """対照群。記録ツールを与えると「手順の足場」を与えたことになり、
    手法ありとの比較が成立しなくなる。"""
    progress = build_method_progress("no_method")

    assert progress.has_record_tool is False
    assert progress.tool_names() == []
    assert progress.catalog_line() == ""
    assert progress.instructions() == ""
    assert progress.hint() is None
    assert progress.check_ready() == (True, "")
    assert progress.renders_diagram is False
    assert progress.record({})["error"]


def test_an_unknown_method_falls_back_to_the_no_op_control():
    progress = build_method_progress("does_not_exist")

    assert progress.has_record_tool is False
    assert progress.check_ready()[0] is True


def test_every_real_method_records_into_the_same_chain_and_draws_a_diagram():
    """手法ごとに出力の形が違うと、DESIGN.md §5 の比較で同じ物差しが使えない。"""
    for method_id in ("5whys", "fault_tree", "fishbone", "ecfc"):
        progress = build_method_progress(method_id)
        assert progress.has_record_tool is True
        assert progress.tool_names() == [RECORD_TOOL_NAME]
        assert progress.renders_diagram is True
        assert progress.record(_link(1, 2))["recorded"] is True


def test_only_ecfc_wants_conditions_in_the_finish():
    """ログに現れない事実（設定値・未適用の修正など）を扱えるのはフェーズ2だけ。
    条件を求めるのは Events and Causal Factors Chart を作る ECFC だけでよい。"""
    for method_id in ("5whys", "fault_tree", "fishbone", "no_method"):
        assert build_method_progress(method_id).wants_conditions is False
    assert build_method_progress("ecfc").wants_conditions is True


def test_5whys_ends_when_causality_can_no_longer_be_confirmed_not_at_a_depth():
    """終了条件は段数ではない。段数で切ると、その数に届いた瞬間にモデルが
    end_chain を出して探索をやめる（実機で depth=5 で停止した）。見るのは
    「まだ遡れる先が残っているか」という証拠。"""
    progress = build_method_progress("5whys", _timestamped)
    progress.record(_link(2, 3))
    progress.record(_link(1, 2))

    # 起点 c1.log:1 より前に、まだ繋いでいない異常行が観測されている
    progress.note_observed_rows([_timestamped("c0.log", 0), _timestamped("c1.log", 1), _timestamped("c2.log", 2)])
    ok, reason = progress.check_ready()
    assert ok is False
    assert "c0.log:0" in reason  # どの行を見ればよいかまで名指しする

    # その行を繋いだら、起点より前の未接続行はもう無い＝そこが到達できた限界
    progress.record(_link(0, 1))
    assert progress.check_ready() == (True, "")


def test_5whys_stops_rejecting_before_it_burns_the_whole_step_budget():
    """同じ候補を示しても繋がらないことはある。却下だけで予算を食い潰さない。"""
    progress = build_method_progress("5whys", _timestamped)
    progress.record(_link(1, 2))
    progress.note_observed_rows([_timestamped("c0.log", 0), _timestamped("c1.log", 1)])

    for _ in range(progress.max_rejections):
        assert progress.check_ready()[0] is False
    assert progress.check_ready() == (True, "")


def test_5whys_does_not_claim_more_digging_is_possible_without_evidence():
    """時刻が無い行は前後を判断できない。憶測で「まだ遡れる」と言わせない。"""
    progress, _ = _built("5whys", [_link(1, 2)])
    progress.note_observed_rows([{"source_file": "c0.log", "line_no": 0, "level": "error"}])

    assert progress.check_ready() == (True, "")


def test_5whys_points_at_the_line_to_explain_next():
    progress, _ = _built("5whys", [_link(1, 2)])

    hint = progress.hint()
    assert hint["depth"] == 2
    assert hint["deepest_so_far"] == "c1.log:1"
    assert "c1.log:1" in hint["next_action"]


def test_fault_tree_demands_a_refuted_candidate():
    progress, _ = _built("fault_tree", [_link(1, 2), _link(2, 3)])
    ok, reason = progress.check_ready()

    assert ok is False
    assert "否定（refuted）した候補が1つもありません" in reason

    progress.record(_link(9, 3, verdict="refuted"))
    assert progress.check_ready() == (True, "")


def test_fishbone_demands_breadth_across_categories():
    progress, _ = _built(
        "fishbone",
        [_link(1, 2, category="ハードウェア"), _link(2, 3, category="ネットワーク")],
    )
    ok, reason = progress.check_ready()

    assert ok is False
    assert "要因カテゴリが2件しかありません" in reason

    progress.record(_link(3, 4, category="環境"))
    assert progress.check_ready() == (True, "")


def test_ecfc_demands_crossing_components():
    """同じファイルの中だけで連鎖を組むと、波及の起点を見落とす。"""
    same_file = [
        {
            "cause_file": "a.log",
            "cause_line": index,
            "effect_file": "a.log",
            "effect_line": index + 1,
            "reason": "先行しているため",
        }
        for index in (1, 2)
    ]
    progress, _ = _built("ecfc", same_file)
    ok, reason = progress.check_ready()

    assert ok is False
    assert "1個のファイルに閉じています" in reason

    progress.record(_link(0, 1))
    assert progress.check_ready() == (True, "")


def test_the_provisional_conclusion_is_the_deepest_line_reached():
    progress, _ = _built("5whys", [_link(1, 2), _link(0, 1)])

    assert "c0.log:0" in progress.provisional_conclusion()


def test_nothing_recorded_means_no_provisional_conclusion():
    assert build_method_progress("5whys").provisional_conclusion() is None


def test_the_snapshot_carries_the_links_for_method_comparison():
    progress, _ = _built("5whys", [_link(1, 2)])

    snapshot = progress.snapshot()
    assert snapshot["method_id"] == "5whys"
    assert snapshot["record_tool"] == RECORD_TOOL_NAME
    assert snapshot["records"] == 1
    assert snapshot["detail"][0]["cause"]["source_file"] == "c1.log"
