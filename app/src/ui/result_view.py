"""結果画面の描画。一般ユーザー画面と管理画面で共通に使う。

上から「結果（何が原因か・どう対処するか）→ 根拠（なぜそう言えるか）→
分析トレース（どう調べたか）」の順に読ませる。結論を先に置き、確かめた過程は
後ろへ回す。図の描画が失敗しても
連鎖と出典が読めなくならないよう、一覧とMermaidソースは退避経路として残すが、
通常時は図と重複するので expander に畳んである。
"""

from __future__ import annotations

import json

import streamlit as st
from streamlit_mermaid import st_mermaid

from text_format import citation
from ui.causal_chain_diagram import (
    build_causal_chain_mermaid,
    build_chain_outline,
    build_evidence_only_mermaid,
    estimate_evidence_only_height,
    estimate_height,
    outline_heading,
)


_VERDICT_LABELS = {"supported": "✅ 支持", "refuted": "❌ 否定"}

# 図の見出しは手法名で呼ぶ。成果物のデータ（ログ行どうしの因果グラフ）は全手法
# 共通だが、描画は `causal_chain_diagram.py` 側で手法ごとに組み方を変えている
# （5whys=一本道／fault_tree=OR分岐／fishbone=カテゴリの骨／ecfc=時系列＋条件の
# Events and Causal Factors Chart）ため、見出しだけでなく図の形そのものが
# 手法によって違う。
#
# 図に添えるテキストの読み下しも同じく手法ごとに違う（見出しと段の呼び名は
# `causal_chain_diagram.OUTLINE_HEADINGS` / 各 `_outline_*` が持つ）。
METHOD_DIAGRAM_NAMES = {
    "5whys": "なぜなぜ分析図",
    "fault_tree": "フォールトツリー図",
    "fishbone": "特性要因図",
    "ecfc": "ECFC図",
}
_DEFAULT_DIAGRAM_NAME = "分析図（因果連鎖）"

_FALLBACK_EXPANDER_LABEL = "図が表示されない場合（因果の一覧・Mermaidソース）"

# 情報収集がどこで終わったか。これは結果ではなく調査の経過なので、結果セクション
# ではなく分析トレースに置く。「同じ呼び出しが繰り返された」は原因の説明にならず、
# 結論の上に置くと結論そのものに見えてしまう。
_GATHERING_END_NOTES = {
    "inconclusive_step_limit": "ステップ上限に達したため、情報収集をここで終了しました。",
    "inconclusive_duplicate": (
        "同じツール呼び出しが繰り返され新しい情報が得られなくなったため、情報収集をここで終了しました。"
    ),
    "inconclusive_llm_error": (
        "LLMが有効なJSONを返せない状態が続いたため、情報収集をここで終了しました。"
    ),
}


def _link_line(link: dict) -> str:
    """1本の因果を1行のテキストにする。図が描けなかった場合の退避経路であり、
    出典と根拠がここだけで読めるようにしてある。"""
    cause, effect = link.get("cause", {}), link.get("effect", {})
    verdict = _VERDICT_LABELS.get(link.get("verdict", "supported"), link.get("verdict", ""))
    category = f"［{link['category']}］" if link.get("category") else ""
    return (
        f"- {verdict}{category} "
        f"`{citation(effect)}` ←なぜ← `{citation(cause)}` — {link.get('reason', '')}"
    )


def _chain_origin_note(links: list[dict]) -> str:
    """連鎖の出どころを図の下で一度だけ断る。

    調査中に1本ずつ確かめた連鎖と、打ち切り後に観測行から推定した連鎖では
    確からしさが違う。ただしこれは連鎖全体の性質なので、辺ごとに注記すると
    図も一覧も注釈だらけになって肝心の連鎖が読めなくなる。
    """
    if links and all(link.get("inferred") for link in links):
        return "観測できたエラー行から推定した因果です。"
    return "調査中に1本ずつ確かめた因果です。"


def _diagram_name(method_id: str | None) -> str:
    return METHOD_DIAGRAM_NAMES.get(method_id or "", _DEFAULT_DIAGRAM_NAME)


def _render_chain_outline(
    links: list[dict], method_id: str | None, conditions: list[dict] | None = None
) -> None:
    """同じ連鎖を、その手法の読み方で読み下したテキストとして出す。

    図は関係を一目で見せるのに向くが、その手法が何を問い何に答えたのかは図からは
    追いにくい。段の呼び名・見出し・接続語はすべて `build_chain_outline` が
    手法ごとに決めるので、ここは並べるだけ（画面側に手法の分岐を持たない）。
    """
    outline = build_chain_outline(links, method_id, conditions)
    if not outline:
        return

    st.write(f"**{outline_heading(method_id)}**")
    for row in outline:
        indent = "　" * row["depth"]
        mark = "❌ " if row["verdict"] == "refuted" else ""
        if row["reason"]:
            st.caption(f"{indent}　└ {row['connector']}: {row['reason']}")
        st.write(f"{indent}**{mark}{row['label']}** {row['text']}")
        node = row["node"]
        # 要因カテゴリの見出しやECFCの条件はログ行を持たない（出典行を出さない）。
        if node is not None:
            st.caption(
                f"{indent}　`{citation(node)}` "
                f"{node.get('timestamp') or ''} {str(node.get('level') or '').upper()} "
                f"{node.get('message') or ''}"
            )


def _condition_line(condition: dict) -> str:
    """1件の条件を1行のテキストにする。図の退避経路であり、event_file/event_line
    が連鎖に無い（描かれなかった）条件もここでは全件読めるようにしてある。"""
    source = f"（{condition.get('source')}）" if condition.get("source") else ""
    event = f"`{condition.get('event_file')}:{condition.get('event_line')}`"
    return f"- {condition.get('text', '')}{source} — {event} を成立させていた条件"


def _render_causal_chain(
    links: list[dict], root_cause: str, method_id: str | None, conditions: list[dict] | None = None
) -> None:
    """因果連鎖を図で見せ、一覧とMermaidソースは退避経路として畳んでおく。

    一覧とソースは装飾ではない。図はカスタムコンポーネント越しに描かれるため、
    描画に失敗しても連鎖と出典が読めなくならないようにしておく。ソースは、
    そのまま設計資料や報告書に貼れるようにするためでもある。
    """
    _render_chain_outline(links, method_id, conditions)

    st.write(f"**{_diagram_name(method_id)}**")
    diagram = build_causal_chain_mermaid(links, root_cause, method_id, conditions)
    st_mermaid(diagram, height=estimate_height(links, root_cause, method_id, conditions))
    st.caption(_chain_origin_note(links))

    with st.expander(_FALLBACK_EXPANDER_LABEL):
        for link in links:
            st.write(_link_line(link))
            for node in (link.get("effect", {}), link.get("cause", {})):
                if node.get("message"):
                    st.caption(f"　`{citation(node)}` {node.get('message')}")
        if conditions:
            st.write("**条件**")
            for condition in conditions:
                st.write(_condition_line(condition))
        st.code(diagram, language="text")


def _render_evidence_only_diagram(evidence: list[dict]) -> None:
    """連鎖の記録にも打ち切り後の推定にも至らなかった調査向けの図。

    causal_chain が無くても evidence（根拠として挙げた行）は必ずある。図を
    丸ごと省くと「何も調べていない」ように見えてしまうので、代わりにこれを
    出す。因果は主張しない——それが言えるなら causal_chain に載っているはず
    なので、ここにあるのは「根拠として挙げた」という事実だけ。矢印を使わない
    のはそのため（他の図の「なぜ」矢印と紛れないように）。
    """
    diagram = build_evidence_only_mermaid(evidence)
    if not diagram:
        return
    st.write("**根拠として挙げた行**")
    st_mermaid(diagram, height=estimate_evidence_only_height(evidence))
    st.caption("連鎖の記録・推定のどちらにも至らなかった調査です。因果関係は主張せず、根拠として挙げた行を並べています。")

    with st.expander(_FALLBACK_EXPANDER_LABEL):
        for item in evidence:
            st.write(_evidence_line(item))
        st.code(diagram, language="text")


def _evidence_line(item: dict) -> str:
    return f"- `{citation(item)}` — {item.get('note', '')}"


def _render_evidence(evidence: list[dict], kb_source_files: set[str] | None) -> None:
    """出典を、ログ由来とナレッジベース由来に分けてリストする。

    kb_search はチャンク位置を line_no としても返すため、evidence の
    (source_file, line_no) だけを見てもログ行かKBチャンクかは区別できない
    （`storage.index_db.IndexDB.kb_source_files` 参照）。取り込み済みKBの
    ファイル名集合と突き合わせて初めて描き分けられる。
    kb_source_files が渡されなかった（呼び出し側がKBの索引を読めなかった）
    場合は、区別せず全件をログ扱いの一覧に出す——出典そのものは失わない。
    """
    kb_source_files = kb_source_files or set()
    log_items = [item for item in evidence if item.get("source_file") not in kb_source_files]
    kb_items = [item for item in evidence if item.get("source_file") in kb_source_files]

    def _section(heading: str, items: list[dict]) -> None:
        st.write(heading)
        for item in items:
            st.write(_evidence_line(item))

    _section("**出典（ログ、ファイル:行番号）**" if kb_items else "**出典（ファイル:行番号）**", log_items)
    if kb_items:
        _section("**出典（ナレッジベース、ファイル:チャンク番号）**", kb_items)


def render_result(
    status: str,
    final_result: dict | None,
    method_id: str | None = None,
    kb_source_files: set[str] | None = None,
) -> None:
    """「結果」と「根拠」の2セクション。見出しはここで出す（画面間で揃えるため）。"""
    st.subheader("結果")

    if status == "error":
        error_text = (final_result or {}).get("error", "")
        st.error(f"LLMとの通信でエラーが発生し、調査を継続できませんでした: {error_text}")
        return

    if status == "running":
        st.info("実行中（または中断された）セッションです。最終結果はまだ記録されていません。")
        return

    if not final_result:
        st.error(
            "診断結果を生成できませんでした。観測できた異常行が1件も無かったか、"
            "調査が最初のステップに到達する前に終了しています。"
            "下の分析トレースで、どこまで進んだかをご確認ください。"
        )
        return

    # どの内部経路（通常のfinish／観測行だけの再依頼／LLM抜きの組み立て）を通ったかは
    # ここでは断らない。調査は経路によらず「ログから情報を抽出し、整理し、そこから
    # 最善の推定を出す」の一本であり、経路の注記は結論の読み方を変えないまま
    # 同じ内容を繰り返すだけになる。経路は `diagnosis_source` に残り管理画面から辿れる。
    root_cause = final_result.get("root_cause") or ""
    st.write("**推定した根本原因**")
    st.write(root_cause)

    solution = final_result.get("solution") or ""
    if solution:
        st.write("**提案する対処**")
        st.write(solution)

    st.subheader("根拠")
    st.write(final_result.get("summary", ""))

    evidence = final_result.get("evidence", [])
    if final_result.get("causal_chain"):
        _render_causal_chain(
            final_result["causal_chain"], root_cause, method_id, final_result.get("conditions")
        )
    else:
        _render_evidence_only_diagram(evidence)

    _render_evidence(evidence, kb_source_files)


def _observation_error(step: dict) -> str:
    """観察結果が却下・エラーだった場合の一文。要約トレースで、ここだけは省けない。"""
    try:
        observation = json.loads(step.get("observation_json") or "{}")
    except (TypeError, ValueError):
        return ""
    return str(observation.get("error", "")) if isinstance(observation, dict) else ""


def _step_summary_line(step: dict) -> str:
    marks = []
    if step.get("is_duplicate"):
        marks.append("（重複）")
    error = _observation_error(step)
    if error:
        marks.append(f"⚠ {error}")
    tail = " ".join(marks)
    return f"{step['step_no']}. `{step['tool']}` — {step['thought']}{(' ' + tail) if tail else ''}"


def render_trace_steps(steps: list[dict], status: str = "") -> None:
    """トレース。各ステップをアコーディオンにし、その中でLLMへの送信プロンプト
    全文と応答を読めるようにする（一般ユーザー画面・管理画面で共通）。

    情報収集がどこで終わったか（`status`）もここに出す。それは調査の経過であって
    結果ではない。
    """
    st.subheader(f"分析トレース（{len(steps)}ステップ）")
    if _GATHERING_END_NOTES.get(status):
        st.caption(_GATHERING_END_NOTES[status])

    for step in steps:
        with st.expander(_step_summary_line(step)):
            st.write("**送信プロンプト全文:**")
            st.code(step["full_prompt_sent"], language="json")
            st.write("**LLMからの応答:**")
            st.code(step["llm_response"], language="json")
            st.write("**ツール入力:**")
            st.json(step["tool_input_json"])
            st.write("**観察結果:**")
            st.json(step["observation_json"])
