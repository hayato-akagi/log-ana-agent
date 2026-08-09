from __future__ import annotations

from agent.causal_chain import CausalChain
from builders import log_row


def _row(source_file: str, line_no: int, timestamp: str, message: str, level: str = "error") -> dict:
    return log_row(source_file, line_no, timestamp=timestamp, level=level, raw_message=message)


_LOG = {
    ("controller/main.log", 4): _row(
        "controller/main.log", 4, "10:00:00.000", "Control loop overrun period=56.5ms"
    ),
    ("controller/main.log", 7): _row(
        "controller/main.log", 7, "10:00:00.600", "Joint load exceeded limit at axis=J1"
    ),
    ("servo/amp.log", 12): _row("servo/amp.log", 12, "09:59:58.000", "Amplifier temperature high"),
    ("psu/power.log", 3): _row(
        "psu/power.log", 3, "09:59:50.000", "DC bus voltage sagging", level="warn"
    ),
}


def _resolver(source_file: str, line_no: int) -> dict | None:
    return _LOG.get((source_file, line_no))


def _chain() -> CausalChain:
    return CausalChain(_resolver)


def _link(cause: tuple, effect: tuple, **overrides) -> dict:
    return {
        "cause_file": cause[0],
        "cause_line": cause[1],
        "effect_file": effect[0],
        "effect_line": effect[1],
        "reason": "時刻が先行し、同じ軸の話であるため",
        **overrides,
    }


def test_a_link_carries_the_verbatim_log_text_not_the_models_wording():
    """ノードの本文はインデックスから取る。モデルの書き写しを信じると、
    原文と1文字違う要約が図と結果に載る。"""
    chain = _chain()

    observation = chain.record(_link(("servo/amp.log", 12), ("controller/main.log", 7)))

    assert observation["recorded"] is True
    link = chain.links[0]
    assert link["cause"]["message"] == "Amplifier temperature high"
    assert link["cause"]["level"] == "error"
    assert link["cause"]["timestamp"] == "09:59:58.000"


def test_a_citation_that_is_not_in_the_index_is_refused():
    """連鎖のノードは「ログから抽出したエラー」でなければならない。
    実在しない行を指せてしまうと、その保証がただの言葉になる。"""
    chain = _chain()

    observation = chain.record(_link(("servo/amp.log", 999), ("controller/main.log", 7)))

    assert observation["recorded"] is False
    # 「行が無い」と「ファイルをまだ開いていない」は打つ手が違うので両方挙げる。
    assert "読み込み済みのログ行として見つかりません" in observation["error"]
    assert "open_file" in observation["error"]
    assert chain.links == []


def test_a_link_needs_a_stated_reason():
    chain = _chain()

    observation = chain.record(
        _link(("servo/amp.log", 12), ("controller/main.log", 7), reason="  ")
    )

    assert observation["recorded"] is False
    assert "reason" in observation["error"]


def test_a_line_cannot_cause_itself():
    chain = _chain()

    observation = chain.record(_link(("controller/main.log", 7), ("controller/main.log", 7)))

    assert observation["recorded"] is False
    assert chain.links == []


def test_a_link_that_would_close_a_loop_is_refused():
    """因果が輪になると、どこが起点なのかが決まらなくなる。"""
    chain = _chain()
    chain.record(_link(("servo/amp.log", 12), ("controller/main.log", 7)))

    observation = chain.record(_link(("controller/main.log", 7), ("servo/amp.log", 12)))

    assert observation["recorded"] is False
    assert "循環" in observation["error"]
    assert len(chain.links) == 1


def test_re_recording_the_same_pair_updates_it_instead_of_duplicating():
    chain = _chain()
    chain.record(_link(("servo/amp.log", 12), ("controller/main.log", 7)))

    chain.record(_link(("servo/amp.log", 12), ("controller/main.log", 7), reason="言い直し"))

    assert len(chain.links) == 1
    assert chain.links[0]["reason"] == "言い直し"


def test_depth_and_origin_follow_the_longest_supported_path():
    chain = _chain()
    chain.record(_link(("controller/main.log", 4), ("controller/main.log", 7)))
    chain.record(_link(("servo/amp.log", 12), ("controller/main.log", 4)))
    chain.record(_link(("psu/power.log", 3), ("servo/amp.log", 12)))

    assert chain.depth() == 4
    assert chain.origin()["source_file"] == "psu/power.log"
    assert [node["source_file"] for node in chain.deepest_path()] == [
        "controller/main.log",
        "controller/main.log",
        "servo/amp.log",
        "psu/power.log",
    ]


def test_a_refuted_branch_is_kept_but_never_deepens_the_chain():
    """否定した候補は「切り捨てた根拠」として残すが、連鎖の一部ではない。"""
    chain = _chain()
    chain.record(_link(("controller/main.log", 4), ("controller/main.log", 7)))
    chain.record(
        _link(("psu/power.log", 3), ("controller/main.log", 4), verdict="refuted")
    )

    assert len(chain.links) == 2
    assert chain.depth() == 2
    assert chain.origin()["source_file"] == "controller/main.log"
    assert len(chain.refuted()) == 1


def test_an_unknown_verdict_is_refused():
    chain = _chain()

    observation = chain.record(
        _link(("servo/amp.log", 12), ("controller/main.log", 7), verdict="maybe")
    )

    assert observation["recorded"] is False
    assert "verdict" in observation["error"]


def test_components_and_categories_come_from_what_was_actually_linked():
    chain = _chain()
    chain.record(
        _link(("servo/amp.log", 12), ("controller/main.log", 7), category="ハードウェア")
    )
    chain.record(_link(("psu/power.log", 3), ("servo/amp.log", 12), category="環境"))

    assert chain.components() == {"controller/main.log", "servo/amp.log", "psu/power.log"}
    assert chain.categories() == ["ハードウェア", "環境"]


def test_without_a_resolver_the_citation_is_taken_at_face_value():
    """インデックスを持たない経路（テストや過去データの読み直し）でも動く。"""
    chain = CausalChain()

    observation = chain.record(_link(("a.log", 1), ("b.log", 2)))

    assert observation["recorded"] is True
    assert chain.links[0]["cause"] == {"source_file": "a.log", "line_no": 1}


def test_line_numbers_given_as_strings_are_accepted():
    chain = _chain()

    chain.record(
        {
            "cause_file": "servo/amp.log",
            "cause_line": "12",
            "effect_file": "controller/main.log",
            "effect_line": "7",
            "reason": "先行しているため",
        }
    )

    assert chain.links[0]["cause"]["line_no"] == 12
