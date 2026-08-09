"""What a cut-off investigation still gets to say.

When an investigation is cut off (step limit / duplicate strikes / unreadable
replies), the loop asks the model for one last finish over the conversation so
far. If even that fails — the request no longer fits the context window, the
server is down, the reply doesn't parse — the user used to get nothing at all
but "診断結果を生成できませんでした", despite the run having collected plenty of
evidence along the way.

Two fallbacks live here, in the order the loop tries them:

1. `build_evidence_only_messages` — a fresh, self-contained request carrying
   only the trouble lines the run actually observed, plus device documentation
   and past cases matching their error codes. The conversation is what made the
   previous attempts overflow, so dropping it entirely is what makes this one
   fit; and the model is asked for the *links between* the observed lines,
   because a bare list of error lines is not a causal chain a reader can follow.
2. `build_fallback_diagnosis` — the same evidence assembled into a diagnosis
   without the LLM at all. The floor: something is always returned, with the
   rule that picked the line stated so the reader can judge it, and
   `diagnosis_source` marking how it was produced.
"""

from __future__ import annotations

import re
from typing import Callable

from agent.method_progress import MethodProgress
from agent.rca_finish import request_messages, system_prompt
from text_format import citation, clip


# Only levels that indicate trouble are candidates. Ranked: a FATAL outranks an
# ERROR outranks a WARN regardless of when each occurred.
_SEVERITY_RANK = {"fatal": 3, "error": 2, "warn": 1, "warning": 1}

# Observation keys whose value is a list of normalized log rows. Different tools
# name their payload differently (query_window → rows, search → hits,
# context → lines), and the initial observation nests one level deeper.
_ROW_CONTAINERS = ("rows", "hits", "lines")

MAX_EVIDENCE = 5
_MESSAGE_EXCERPT_CHARS = 160

# Codes like WRN-CTL-OVR / ALM-JNT-OVR are the one part of an error line worth
# searching the knowledge base with: the device documentation and past-case
# files are written around them, while the free-text wording varies per
# component and matches nothing. If a run's lines carry no code, no KB lookup
# is made — searching on prose would return noise, and noise in this prompt
# costs the context room the evidence itself needs.
_ERROR_CODE = re.compile(r"\b[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+\b")
MAX_KB_QUERY_TERMS = 3
MAX_KB_CHUNKS = 4
_KB_EXCERPT_CHARS = 300
# How many observed lines the chain request carries. More than the evidence
# list, because the links between lines are what is being asked for and a
# too-short list has no links left to explain; still bounded, because this
# request exists precisely to be small enough to fit.
MAX_CHAIN_ROWS = 8

EVIDENCE_ONLY_SYSTEM_PROMPT = system_prompt(
    "打ち切られた調査が実際に観測した異常行と、装置固有情報・過去事例からの抜粋だけが与えられます。"
)

EVIDENCE_ONLY_INSTRUCTION = (
    "観測された異常行が互いにどう繋がって故障に至ったのかを、summary で連鎖として説明してください。"
    "最も重大で最も早い時刻の行を連鎖の起点の候補として検討し、"
    "エラーコードや内容からどのような起因が考えられるかを述べること。"
    "装置固有情報・過去事例の抜粋がその起因を裏付ける場合は、どの抜粋がそう言えるのかを summary に明記すること。"
    'tool="finish" で root_cause・summary・evidence・solution を返し、evidence の各要素の '
    "(source_file, line_no) には下記の行、または判断の決め手にした装置固有情報・過去事例の抜粋の "
    "(source_file, line_no) をそのまま使うこと。"
    "solution には root_cause に対して有効と考えられる具体的な対処を書くこと。"
    "装置固有情報・過去事例の抜粋に対処法の記載があれば、それに基づいて書くこと。"
    "与えられた行と抜粋に無い内容を推測で書いてはいけません。"
)


def _rank(row: dict) -> tuple[int, str]:
    """Sort key: severity descending, then timestamp ascending. The earliest
    line at the highest severity is the closest thing to the start of the
    failure chain that a purely mechanical rule can identify."""
    level = str(row.get("level", "")).lower()
    return (-_SEVERITY_RANK.get(level, 0), str(row.get("timestamp") or ""))


def _is_log_row(candidate: object) -> bool:
    return (
        isinstance(candidate, dict)
        and "source_file" in candidate
        and "line_no" in candidate
        and str(candidate.get("level", "")).lower() in _SEVERITY_RANK
    )


def collect_trouble_rows(observations: list[dict]) -> list[dict]:
    """Every error/warning log line the run actually observed, deduplicated by
    (source_file, line_no) and ranked worst-and-earliest first."""
    found: dict[tuple, dict] = {}

    def visit(node: object) -> None:
        if isinstance(node, dict):
            if _is_log_row(node):
                found.setdefault((node["source_file"], node["line_no"]), node)
            for key, value in node.items():
                # Recurse into row containers and into the initial observation's
                # nested sections; skip scalars, which can never hold rows.
                if isinstance(value, (dict, list)) or key in _ROW_CONTAINERS:
                    visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    for observation in observations:
        visit(observation)

    return sorted(found.values(), key=_rank)


def error_code_terms(rows: list[dict]) -> list[str]:
    """Error codes carried by the observed lines, worst-and-earliest first and
    deduplicated — the search terms the knowledge base is actually indexed on."""
    terms: list[str] = []
    for row in rows:
        for code in _ERROR_CODE.findall(str(row.get("raw_message", ""))):
            if code not in terms:
                terms.append(code)
            if len(terms) >= MAX_KB_QUERY_TERMS:
                return terms
    return terms


def collect_kb_excerpts(kb_search: Callable[[str], dict], rows: list[dict]) -> list[dict]:
    """Device documentation and past cases matching the observed error codes.

    Deterministic on purpose: the codes come out of the lines the run really
    saw, so this reads the knowledge base without spending an LLM turn deciding
    what to look up — which matters because by this point the run has no turns
    left to spend. Any search failure is skipped rather than raised: this is
    supporting material for a last-resort diagnosis, and losing it is much
    better than losing the diagnosis.
    """
    excerpts: list[dict] = []
    seen: set[tuple] = set()
    for term in error_code_terms(rows):
        try:
            result = kb_search(term)
        except Exception:  # noqa: BLE001 - supporting material only, never fatal
            continue
        for chunk in result.get("chunks", []) if isinstance(result, dict) else []:
            key = (chunk.get("source_file"), chunk.get("chunk_index"))
            if key in seen:
                continue
            seen.add(key)
            excerpts.append(
                {
                    "matched_code": term,
                    "source_file": chunk.get("source_file"),
                    "chunk_index": chunk.get("chunk_index"),
                    # index_db.kb_search() は chunk_index を line_no としても返し、
                    # ログ行と (source_file, line_no) の出典契約を共有している。
                    # ここでも同じ形にしておくと、モデルはそのまま evidence に写せる。
                    "line_no": chunk.get("chunk_index"),
                    "excerpt": clip(str(chunk.get("excerpt", "")), _KB_EXCERPT_CHARS),
                }
            )
            if len(excerpts) >= MAX_KB_CHUNKS:
                return excerpts
    return excerpts


def format_trouble_lines(
    rows: list[dict], *, timestamp_fallback: str = "", sort_by_time: bool = True
) -> list[dict]:
    """観測できた異常行を、プロンプトに載せる形に整える。

    因果を推定させるための材料。既定で時刻順に並べるのは、時刻の前後が因果の
    向きを判断する主要な手がかりだからであって、時刻順そのものが結論なのでは
    ない。証拠のみのフォールバックは重大度順（`collect_trouble_rows` の並び）を
    保ったまま渡すので `sort_by_time=False` で呼ぶ。
    """
    ordered = rows[:MAX_CHAIN_ROWS]
    if sort_by_time:
        ordered = sorted(ordered, key=lambda row: str(row.get("timestamp") or "~"))
    return [
        {
            "source_file": row["source_file"],
            "line_no": row["line_no"],
            "timestamp": row.get("timestamp") or timestamp_fallback,
            "level": str(row.get("level", "")).upper(),
            "message": _excerpt(row),
        }
        for row in ordered
    ]


def build_evidence_only_messages(
    rows: list[dict], kb_excerpts: list[dict], progress: MethodProgress
) -> list[dict]:
    """A self-contained request for the causal chain between the observed lines.

    It deliberately shares nothing with the conversation the run built up: that
    conversation is what stopped fitting in the context window, so carrying any
    of it forward would reproduce the failure this attempt exists to survive.
    """
    payload: dict = {
        "observed_trouble_lines": format_trouble_lines(
            rows, timestamp_fallback="時刻不明", sort_by_time=False
        ),
        "instruction": EVIDENCE_ONLY_INSTRUCTION,
    }
    if kb_excerpts:
        payload["kb_excerpts"] = kb_excerpts
    recorded = progress.provisional_conclusion()
    if recorded:
        payload["recorded_conclusion"] = recorded
    return request_messages(EVIDENCE_ONLY_SYSTEM_PROMPT, payload)


def _excerpt(row: dict) -> str:
    return clip(str(row.get("raw_message", "")).strip(), _MESSAGE_EXCERPT_CHARS)


def _noted(row: dict) -> str:
    """根拠行の表示用テキスト。レベルを前置するが、パーサーが raw_message に
    元の行をそのまま残している場合は既に行頭にあるので重ねない。"""
    level = str(row.get("level", "")).upper()
    excerpt = _excerpt(row)
    if not level or excerpt.upper().startswith(f"[{level}]"):
        return excerpt
    return f"[{level}] {excerpt}"


def _tool_trail(tool_calls: list[str]) -> str:
    """A compact "what was actually tried" trail, collapsing consecutive repeats
    (a cut-off run is usually full of them, and that itself is worth showing)."""
    collapsed: list[str] = []
    for tool in tool_calls:
        if collapsed and collapsed[-1].startswith(tool):
            head, _, count = collapsed[-1].partition("×")
            collapsed[-1] = f"{head}×{int(count or 1) + 1}"
        else:
            collapsed.append(tool)
    return " → ".join(collapsed)


def build_fallback_diagnosis(
    *,
    observations: list[dict],
    tool_calls: list[str],
    progress: MethodProgress,
    steps_executed: int,
) -> dict | None:
    """Finish-shaped provisional diagnosis, or None when the run observed no
    trouble line at all (there is then genuinely nothing to report)."""
    rows = collect_trouble_rows(observations)
    if not rows:
        return None

    top = rows[0]
    evidence = [
        {
            "source_file": row["source_file"],
            "line_no": row["line_no"],
            "note": _noted(row),
        }
        for row in rows[:MAX_EVIDENCE]
    ]

    # 出せるのは「いまある情報からの最善の推定」。断り書きではない。
    #
    # 連鎖を遡り切った先の行に `explain_nodes` が付けた自然言語の解釈があれば、
    # それがこの経路で言える最良の答え（「制御周期が上限の2.3倍に伸びていた」）。
    # 解釈が無ければログの原文までしか出せないが、その場合も推定として書く。
    reading = progress.origin_reading()
    if reading is not None:
        root_cause, citation_text = reading
        reason = (
            f"組み立てた因果連鎖を遡り切った先が {citation_text} でした。"
            "この行より前に、これを引き起こしたと言える行は見つかっていません。"
        )
    else:
        root_cause = _excerpt(top)
        citation_text = citation(top)
        reason = (
            f"観測できた異常行のうち、最も重大度が高く（{str(top.get('level', '')).upper()}）、"
            f"その中で最も早い時刻（{top.get('timestamp') or '時刻不明'}）の "
            f"{citation_text} を、連鎖の起点に最も近いものとして採用しました。"
        )

    levels = sorted({str(row.get("level", "")).lower() for row in rows})
    components = sorted({str(row["source_file"]) for row in rows})

    # どの経路で組み立てたかの断り書きは書かない。調査は経路によらず「ログから
    # 情報を抽出し、整理し、そこから最善の推定を出す」の一本であり、内部でどの
    # 段に落ちたかは読み手の判断材料ではない（機械生成であることは
    # `diagnosis_source` に残り、管理画面から辿れる）。ここに書くのは、
    # 何を見て何を根拠にそう判断したかだけ。
    summary = (
        f"■ 解析過程: {steps_executed}ステップを実行し、{_tool_trail(tool_calls) or 'ツール呼び出しなし'} "
        f"の順にログを参照しました。その結果、{len(components)}ファイルから "
        f"{len(rows)}件の異常行（レベル: {' / '.join(levels)}）を観測しています。\n\n"
        f"■ この原因を選んだ理由: {reason}"
    )

    # LLMを介さない機械的な組み立てのため、root_cause に対して有効な対処を
    # 判断する材料が無い。断定的な対処を書くと機械生成であることが伝わらないまま
    # 信頼されてしまうため、確認を促す文言に留める。
    solution = (
        "機械的な推定のため、有効な対処までは特定できていません。"
        "上記の根本原因について、装置固有情報・過去事例を確認のうえ対処を判断してください。"
    )

    return {
        "root_cause": root_cause,
        "evidence": evidence,
        "summary": summary,
        "solution": solution,
        "diagnosis_source": "fallback_heuristic",
    }
