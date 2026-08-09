from __future__ import annotations

from agent.grammar import (
    MAX_STRING_CHARS,
    MAX_THOUGHT_CHARS,
    MAX_WHITESPACE_CHARS,
    build_action_grammar,
    build_classification_grammar,
)


def test_action_grammar_contains_tool_enum_and_finish():
    grammar = build_action_grammar(["open_file", "search"])
    assert '"\\"open_file\\""' in grammar
    assert '"\\"search\\""' in grammar
    assert '"\\"finish\\""' in grammar
    assert "root ::=" in grammar
    assert "json-value ::=" in grammar


def test_strings_are_length_bounded_so_a_repetition_loop_cannot_run_forever():
    """An unbounded `char*` lets a stuck model fill a string until it runs out
    of completion budget, and the reply then comes back truncated mid-string —
    unparseable. Every string rule has to terminate on its own."""
    for grammar in (build_action_grammar(["open_file"]), build_classification_grammar()):
        assert f"char{{0,{MAX_STRING_CHARS}}}" in grammar
        assert "char*" not in grammar

    action_grammar = build_action_grammar(["open_file"])
    assert f"thought-string ::= \"\\\"\" char{{0,{MAX_THOUGHT_CHARS}}}" in action_grammar
    assert MAX_THOUGHT_CHARS < MAX_STRING_CHARS


def test_whitespace_is_bounded_too():
    """実機で `  \\n  \\n  \\n …` が出力上限まで走り、JSONが始まる前に切れた。
    空白も繰り返しなので、文字列と同じく有界にしないと止まらない。"""
    grammar = build_action_grammar(["open_file"])
    assert f"ws         ::= [ \\t\\n]{{0,{MAX_WHITESPACE_CHARS}}}" in grammar
    assert "[ \\t\\n]*" not in grammar


def test_the_shape_of_the_finish_payload_is_forced_by_the_grammar():
    """`tool_input` を任意のJSON値にしていたとき、実機のモデルは結論を配列や
    文字列で返し、3回差し戻しても直せずに調査が結論なしで終わった（そのときの
    thought には答えが書いてあった）。唯一の成果物の形は生成できなくしておく。"""
    grammar = build_action_grammar(["kb_search"], "finish")

    assert "finish-input   ::=" in grammar
    assert 'finish-action ::= "\\"tool\\"" ws ":" ws "\\"finish\\""' in grammar
    for key in ("root_cause", "evidence", "summary", "solution", "source_file", "line_no"):
        assert f'\\"{key}\\"' in grammar
    # evidence は1件以上（空リストは finish の契約を満たさない）
    assert "evidence-array ::= \"[\" ws evidence-item" in grammar
    # 観察ツールの tool_input は形がツールごとに違うので json-value のまま
    assert 'tool-action ::= "\\"tool\\"" ws ":" ws tool-enum' in grammar


def test_a_phase_that_cannot_conclude_has_no_finish_shape_at_all():
    """連鎖構築フェーズの文法に finish は載らない＝結論を生成できない。"""
    grammar = build_action_grammar(["context", "search"], "end_chain")

    assert "finish-input" not in grammar
    assert '"\\"finish\\""' not in grammar
    assert '"\\"end_chain\\""' in grammar


def test_the_forced_finish_grammar_can_only_produce_a_conclusion():
    grammar = build_action_grammar([])

    assert "tool-action" not in grammar
    assert "finish-input   ::=" in grammar


def test_finish_conditions_adds_the_conditions_field_only_when_requested():
    """ECFC だけが finish に conditions を求める。既定（finish_conditions=False）
    ではキー自体が文法に存在しないままにする——他手法のプロンプトやテストに
    影響させないため。"""
    without = build_action_grammar([], finish_conditions=False)
    with_conditions = build_action_grammar([], finish_conditions=True)

    assert "conditions" not in without
    assert '\\"conditions\\"' in with_conditions
    assert "condition-array ::=" in with_conditions
    assert "condition-item  ::=" in with_conditions
    for key in ("text", "source", "event_file", "event_line"):
        assert f'\\"{key}\\"' in with_conditions
    # 条件は思い当たらなければ空リストでよい（evidence-array と違い1件以上を強制しない）。
    assert 'condition-array ::= "[" ws (condition-item' in with_conditions


def test_classification_grammar_contains_format_enum():
    grammar = build_classification_grammar()
    assert '"\\"structured\\""' in grammar
    assert '"\\"fixed_format\\""' in grammar
    assert '"\\"freeform\\""' in grammar
    assert "rationale" in grammar
