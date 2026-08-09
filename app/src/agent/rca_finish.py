"""フェーズ2「根本原因推定」が返す finish の契約。

手法ごとに違っていた出力構造（why_chain / fault_tree / categories / ecf_chart）は
無くなった。成果物は全手法共通で、

- フェーズ1が組んだログ行どうしの因果グラフ（`causal_chain`）
- そこから推定した根本原因（`root_cause` / `summary` / `evidence`）
- 根本原因に対する対処の提案（`solution`）

の3つだけになる。連鎖は**モデルに書かせない**。フェーズ1で1本ずつ検証しながら
記録したものが正であり、フェーズ2に書き直させれば引用がずれるだけで得るものが無い。
ループが `attach_chain()` で添付する。
"""

from __future__ import annotations

import json
import re


# 実機で、ログ本文が英語のとき LLM が root_cause/summary/solution まで英語で
# 返す事例が観測された。プロンプト全体が日本語でも、直前の文脈（英語のログ行や
# エラーコード）に引っ張られるらしい。日本語で書く指示は、自由記述を書かせる
# 全てのシステムプロンプト（フェーズ1・フェーズ2・explain_nodes・因果推定・
# 打ち切り時の再依頼）に個別に置く必要があり、ここが唯一の文言のもと。
JAPANESE_OUTPUT_INSTRUCTION = (
    "回答は日本語で書くこと。ログの原文が英語であっても、thought・reason・meaning・"
    "root_cause・summary・solution 等、あなたが書く説明文はすべて日本語にすること"
    "（ログ行の引用やエラーコードなど、原文そのものを写す部分は英語のままでよい）。"
)

# 自由記述を書かせる全てのシステムプロンプトが共有する前置き。
INVESTIGATOR_ROLE = "あなたは装置ログの原因究明を行う調査エージェントです。"


def system_prompt(situation: str) -> str:
    """役割 → 今どういう状況か → 日本語で書くこと、の3点で組む。

    フェーズ1・フェーズ2・explain_nodes・因果推定・証拠のみの再依頼で、変わるのは
    真ん中の1文だけ。前置きと日本語指示を各所に手で書いていると、日本語指示を
    足し忘れた経路だけ英語で返ってくる（実機で観測した壊れ方）。
    """
    return f"{INVESTIGATOR_ROLE}{situation}\n{JAPANESE_OUTPUT_INSTRUCTION}"


def request_messages(system: str, payload: dict) -> list[dict]:
    """会話を引き継がない単発の要求。

    連鎖推定・ノード解釈・根本原因推定・証拠のみの再依頼はすべてこの形で、
    payload をJSONにして user 発話1つに載せる。`ensure_ascii=False` を1箇所でも
    落とすと、そのプロンプトだけ日本語がエスケープ表記に膨らんでコンテキストを食う。
    """
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


CHAIN_FIELD = "causal_chain"

FINISH_SCHEMA = (
    '{"root_cause": string, "evidence": [{"source_file": string, "line_no": int, "note": string}], '
    '"summary": string, "solution": string}'
)

# --- finish の各フィールドに課すルール ------------------------------------
#
# これらは finish を要求する2つの経路が共有する。no_method（1フェーズで直接
# finish させるベースライン）はシステムプロンプトに `FINISH_RULES` として、
# 手法あり（連鎖構築のあとの根本原因推定フェーズ）は `react_loop` の
# `ROOT_CAUSE_INSTRUCTION` として載る。文面を両方に書いていたとき、同じルールが
# 2箇所にあり、片方だけ緩めれば手法によって結論の質が変わる状態だった。
# `quotes_a_log_line()` が機械的に見張っているのも同じルールなので、出どころは1つ。

ROOT_CAUSE_EXAMPLES = (
    "「サーボアンプの故障」「速度リミッタの設定値の誤り」「制御周期の実装上の見積もり誤り」"
    "「冷却不足による過熱」「手順を外れた操作」"
)

ROOT_CAUSE_RULE = (
    f"root_cause は**何が悪かったのかを自然言語で**書くこと（例：{ROOT_CAUSE_EXAMPLES}）。"
    "ログ行の引用やエラーメッセージの写しを root_cause にしてはいけません"
    "（それは連鎖と evidence に既に載っており、原因の説明になっていません）。"
)

SOLUTION_RULE = (
    "solution には root_cause に対して有効と考えられる具体的な対処・再発防止策を書くこと"
    "（例：「サーボアンプを交換する」「速度リミッタの設定値を仕様値まで見直す」"
    "「制御周期の実装を見直す」）。装置固有情報・過去事例に対処法の記載があれば、それに基づいて書くこと。"
    "root_cause や evidence の言い換えにしてはいけません。"
)

# KBチャンクは chunk_index を line_no としても返し、ログ行と (source_file, line_no)
# の出典契約を共有している。モデルがそれを知らないと、KBを根拠にしたのに evidence に
# 載せられず出典が消える。
KB_CITATION_NOTE = (
    "kb_search で得た装置固有情報・過去事例の抜粋を判断の根拠にした場合は、それも "
    "(source_file, line_no) で加えること"
    "（kb_search の返り値はチャンク位置を line_no としても返すので、ログ行と同じ形でそのまま使える）。"
)

FINISH_RULES = (
    "  evidence は空であってはならない。連鎖に含まれる行のうち、根本原因の判断に効いた行を挙げること。"
    f"{KB_CITATION_NOTE}\n"
    f"  {ROOT_CAUSE_RULE}\n"
    "  summary はそこに至った筋道の説明とする。\n"
    f"  {SOLUTION_RULE}\n"
    "  因果の連鎖そのものは記録済みのものが自動的に添付されるため、書き直す必要はない。"
)

# これ以上短い一致は偶然（「timeout」「エラー」等の一般語）でも起きるため、
# 引用とみなさない。長くすると、短いログ行の丸写しを取り逃がす。
_QUOTE_MIN_CHARS = 12
_NOISE = re.compile(r"[\s\[\]()（）:：=,、。]")


def quotes_a_log_line(root_cause: str, messages: list[str]) -> bool:
    """root_cause がログ行の写しになっていないか。

    ログ行を root_cause に置くと、形は埋まるのに「何が悪かったのか」は何も
    言っていない状態になる。その行は連鎖と evidence に既に載っており、利用者が
    知りたいのは部品の故障なのか設定の誤りなのか実装の誤りなのか、である。
    """
    folded = _NOISE.sub("", root_cause).casefold()
    if len(folded) < _QUOTE_MIN_CHARS:
        return False
    for message in messages:
        other = _NOISE.sub("", message).casefold()
        if len(other) < _QUOTE_MIN_CHARS:
            continue
        if folded in other or other in folded:
            return True
    return False


def is_valid_finish(tool_input: object) -> bool:
    # 文法は tool_input を任意のJSON値として許しているので、配列や文字列も来る。
    # ここは結論の契約を判定する唯一の場所なので、形から確かめる。
    if not isinstance(tool_input, dict):
        return False
    root_cause = tool_input.get("root_cause")
    evidence = tool_input.get("evidence")
    summary = tool_input.get("summary")
    solution = tool_input.get("solution")
    if not root_cause or not isinstance(root_cause, str):
        return False
    if not summary or not isinstance(summary, str):
        return False
    if not solution or not isinstance(solution, str):
        return False
    if not evidence or not isinstance(evidence, list):
        return False
    for item in evidence:
        if not isinstance(item, dict) or "source_file" not in item or "line_no" not in item:
            return False
    return True


def attach_chain(tool_input: dict, links: list[dict]) -> dict:
    """記録済みの連鎖を finish の結果に添える。連鎖が空なら何も足さない
    （記録ツールを持たない no_method や、1本も繋げずに終わった調査）。"""
    if not links:
        return tool_input
    return {**tool_input, CHAIN_FIELD: links}
