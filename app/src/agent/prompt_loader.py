from __future__ import annotations

from pathlib import Path

from agent.method_progress import MethodProgress, build_method_progress
from agent.rca_finish import FINISH_RULES, FINISH_SCHEMA, JAPANESE_OUTPUT_INSTRUCTION
from agent.tools_base import END_CHAIN_TOOL, ToolRegistry


PROMPTS_DIR = Path(__file__).parent / "prompts"

# 連鎖構築フェーズの共通枠。手法プロンプトはこの上に「探し方の制約」だけを乗せる。
_CHAIN_PHASE_CONTRACT = (
    'このフェーズでは結論を出しません。tool="finish" は使えません。\n'
    "やることは1つだけです：ログから抽出したエラー行どうしを「これがあれを引き起こした」という形で"
    "繋ぎ、これ以上原因側に遡れなくなるまで連鎖を伸ばすこと。\n"
    "連鎖のノードは必ず実在するログ行です。ツールで実際に観測した行を (source_file, line_no) で指すこと。"
    "推測した事実や、ログに現れない原因（設定値・未適用の修正・部品の劣化など）をノードにしてはいけません。"
    "それらは連鎖が出揃ったあとの推定フェーズで扱います。\n"
    f'これ以上繋げないと判断したら tool="{END_CHAIN_TOOL}" で連鎖構築を終えること。'
)


def load_method_framing(rca_method_id: str) -> str:
    path = PROMPTS_DIR / f"{rca_method_id}.md"
    if not path.exists():
        raise ValueError(f"unknown RCA method id: {rca_method_id}")
    return path.read_text(encoding="utf-8").strip()


def available_rca_methods() -> list[str]:
    return sorted(path.stem for path in PROMPTS_DIR.glob("*.md"))


def render_shared_instructions(registry: ToolRegistry, progress: MethodProgress) -> str:
    """ツールカタログと行動スキーマの契約。

    観察ツールのカタログは全手法で共通（手法プロンプト側でツールを説明し直さない）。
    手法が足すのは記録ツール1つと、そのフェーズを終える条件だけ。
    """
    catalog = [f'- "{tool["name"]}": {tool["description"]}' for tool in registry.describe_all()]
    if progress.catalog_line():
        catalog.append(progress.catalog_line())
    tool_lines = "\n".join(catalog)

    if progress.has_record_tool:
        terminal_block = (
            f'- "{END_CHAIN_TOOL}": 連鎖構築を終える。tool_input は {{}} でよい。\n\n'
            f"{_CHAIN_PHASE_CONTRACT}\n\n"
            f"{progress.instructions()}\n"
        )
    else:
        terminal_block = (
            '- "finish": 調査を終了する。tool_input は次の形式にすること：\n'
            f"  {FINISH_SCHEMA}\n{FINISH_RULES}\n"
        )

    return (
        "利用可能なツール:\n"
        f"{tool_lines}\n"
        f"{terminal_block}\n"
        "各ターン、必ず次の1つのJSONオブジェクトのみで応答すること：\n"
        '{"thought": string, "tool": <上記いずれかのツール名>, "tool_input": <object>}\n\n'
        "調査は必ずトラブルの兆候（エラー・警告）から始めること。最初に渡される initial_observation には、"
        "調査起点ファイルのレベル別集計（level_counts）とエラー・警告行（errors_and_warnings）が既に含まれている。"
        "まずそれらの行について context で前後を確認し、query_window や correlate で時系列の因果を追うこと。\n\n"
        "根拠として用いるすべての観察は、必ず (source_file, line_no) まで遡れなければならない。\n\n"
        f"{JAPANESE_OUTPUT_INSTRUCTION}"
    )


def build_system_prompt(rca_method_id: str, registry: ToolRegistry) -> str:
    progress = build_method_progress(rca_method_id)
    framing = load_method_framing(rca_method_id)
    return f"{framing}\n\n{render_shared_instructions(registry, progress)}"
