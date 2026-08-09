from __future__ import annotations

from agent.prompt_loader import available_rca_methods, build_system_prompt
from agent.tools_base import FunctionTool, ToolRegistry


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(FunctionTool(name="search", description="search tool", fn=lambda x: {}))
    return registry


def test_all_five_rca_methods_are_available():
    assert available_rca_methods() == ["5whys", "ecfc", "fault_tree", "fishbone", "no_method"]


def test_every_method_builds_a_system_prompt_with_shared_tool_catalog():
    registry = _registry()
    for method_id in available_rca_methods():
        prompt = build_system_prompt(method_id, registry)
        assert "search tool" in prompt
        assert prompt.count("search tool") == 1


def test_a_method_prompt_ends_the_chain_phase_never_the_investigation():
    """フェーズ1では結論を出させない。文法に finish が載らないので、
    プロンプト側も終わらせ方を end_chain に揃えておく必要がある。"""
    registry = _registry()
    for method_id in ("5whys", "fault_tree", "fishbone", "ecfc"):
        prompt = build_system_prompt(method_id, registry)
        assert '"end_chain"' in prompt
        assert '"record_link"' in prompt
        assert 'tool="finish" は使えません' in prompt


def test_no_method_stays_a_single_phase_control_group():
    """段階分けそのものが手順の足場なので、対照群には与えない。"""
    prompt = build_system_prompt("no_method", _registry())

    assert '"finish"' in prompt
    assert "end_chain" not in prompt
    assert "record_link" not in prompt


def test_every_method_is_told_to_answer_in_japanese():
    """実機で、ログ本文が英語のとき root_cause/summary/solution まで英語で
    返る事例が観測された。日本語で書く指示が全手法の初期システムプロンプトに
    乗っていること。"""
    registry = _registry()
    for method_id in available_rca_methods():
        prompt = build_system_prompt(method_id, registry)
        assert "回答は日本語で書くこと" in prompt
