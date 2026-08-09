from __future__ import annotations

from agent.rca_finish import attach_chain, is_valid_finish, quotes_a_log_line


_BASE = {
    "root_cause": "減速機の摩耗",
    "evidence": [{"source_file": "a.log", "line_no": 1}],
    "summary": "周期超過が過負荷を招いた",
    "solution": "減速機を交換する",
}

_MESSAGES = [
    "Control loop overrun at t=0 phase=APPROACH: period=56.5ms exceeds limit=25.0ms",
    "ALM-JNT-OVR Joint load exceeded limit at axis=J1",
    "connection timeout to gateway",
]


def test_a_finish_needs_all_base_fields():
    assert is_valid_finish(_BASE) is True
    for missing in ("root_cause", "evidence", "summary", "solution"):
        assert is_valid_finish({**_BASE, missing: ""}) is False
    assert is_valid_finish({**_BASE, "evidence": [{"source_file": "a.log"}]}) is False


def test_a_natural_language_cause_is_not_treated_as_a_quote():
    """求めているのは「何が悪かったのか」であって、ログ行ではない。"""
    for cause in (
        "減速機の摩耗による機械的な抵抗の増大",
        "速度リミッタの設定値の誤り",
        "制御周期の実装上の見積もり誤り",
        "ゲートウェイのtimeout設定の誤り",  # 一般語の一致だけでは引用にしない
    ):
        assert quotes_a_log_line(cause, _MESSAGES) is False


def test_copying_a_log_line_is_caught_whole_or_in_part():
    assert quotes_a_log_line(_MESSAGES[0], _MESSAGES) is True
    assert quotes_a_log_line("Control loop overrun at t=0 phase=APPROACH", _MESSAGES) is True
    assert quotes_a_log_line("ALM-JNT-OVR Joint load exceeded limit", _MESSAGES) is True


def test_a_short_cause_is_never_treated_as_a_quote():
    """短い一致は偶然でも起きる。ここで弾くと正当な短い結論まで巻き込む。"""
    assert quotes_a_log_line("過熱", _MESSAGES) is False
    assert quotes_a_log_line("timeout", _MESSAGES) is False


def test_nothing_to_compare_against_means_nothing_is_a_quote():
    assert quotes_a_log_line(_MESSAGES[0], []) is False


def test_the_chain_is_attached_by_the_loop_not_written_by_the_model():
    links = [{"cause": {"source_file": "a.log", "line_no": 1}}]

    assert attach_chain(dict(_BASE), links)["causal_chain"] == links
    # 連鎖が無い調査（no_method や、1本も繋げなかった調査）には付けない。
    assert "causal_chain" not in attach_chain(dict(_BASE), [])
