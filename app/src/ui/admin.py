from __future__ import annotations

import json
from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import streamlit as st  # noqa: E402

from agent.llm_client import LlmConfig  # noqa: E402
from agent.prompt_loader import PROMPTS_DIR, available_rca_methods  # noqa: E402
from storage.feedback_store import FeedbackStore  # noqa: E402
from storage.index_db import kb_source_files_for  # noqa: E402
from storage.trace_store import TraceStore, list_sessions_across_runs  # noqa: E402
from ui.model_options import fetch_models_cached, options_with_saved_first  # noqa: E402
from ui.paths import FEEDBACK_DB, KB_DIR, RUNS_ROOT, SETTINGS_PATH  # noqa: E402
from ui.result_view import render_result, render_trace_steps  # noqa: E402

st.set_page_config(page_title="装置ログ調査エージェント — 管理画面")
st.title("装置ログ調査エージェント — 管理画面")

tab_feedback, tab_prompts, tab_kb, tab_experiments, tab_settings = st.tabs(
    ["フィードバック", "プロンプト管理", "ナレッジベース", "実験結果", "接続先設定"]
)

with tab_feedback:
    st.header("フィードバック")
    feedback_store = FeedbackStore(FEEDBACK_DB)
    feedback_store.initialize()
    method_filter = st.selectbox("RCA手法で絞り込み", ["（すべて）", *available_rca_methods()])
    rows = feedback_store.list_feedback(None if method_filter == "（すべて）" else method_filter)
    if not rows:
        st.write("まだフィードバックはありません。")
    for row in rows:
        with st.container(border=True):
            st.write(f"**{row['rca_method_id']}** — {row['rating']} — {row['created_at']}")
            if row["comment"]:
                st.write(row["comment"])
            st.caption(f"セッション `{row['session_id']}` — トレース: `{row['trace_db_path']}`")

with tab_prompts:
    st.header("RCA手法プロンプト")
    for method_id in available_rca_methods():
        with st.expander(method_id):
            prompt_path = PROMPTS_DIR / f"{method_id}.md"
            text = st.text_area(
                "フレーミング（手法の指示文）", prompt_path.read_text(encoding="utf-8"), key=f"prompt_{method_id}", height=200
            )
            if st.button("保存", key=f"save_prompt_{method_id}"):
                prompt_path.write_text(text, encoding="utf-8")
                st.success(f"{method_id}.md を保存しました")

with tab_kb:
    st.header("ナレッジベースファイル")
    KB_DIR.mkdir(parents=True, exist_ok=True)
    uploaded = st.file_uploader(
        "ナレッジベースのテキストファイルを追加", type=["txt", "md"], key="kb_upload"
    )
    if uploaded is not None and st.button("追加"):
        (KB_DIR / uploaded.name).write_bytes(uploaded.getvalue())
        st.success(f"{uploaded.name} を追加しました")
        st.rerun()

    kb_files = sorted(KB_DIR.glob("*"))
    if not kb_files:
        st.write("共有ナレッジベースファイルはまだありません。")
    for kb_path in kb_files:
        col1, col2 = st.columns([4, 1])
        col1.write(kb_path.name)
        if col2.button("削除", key=f"delete_kb_{kb_path.name}"):
            kb_path.unlink()
            st.rerun()

with tab_experiments:
    st.header("実験結果")
    st.caption(
        "過去の調査セッションから導出した一覧です（固定ケースセットによる比較実験の仕組みはまだありません）。"
    )
    st.caption(
        f"各セッションのデータ（アップロードzip・展開ファイル・trace.sqlite3）は `{RUNS_ROOT}` 配下にあります。"
        "Docker実行時はホストの `./app/data/runs/` にバインドマウントされています。"
    )
    sessions = list_sessions_across_runs(RUNS_ROOT)
    if not sessions:
        st.write("まだ調査の実行履歴がありません。")
    else:
        def _progress_records(session: dict) -> int | None:
            """手法の進捗記録（record_why 等）の件数。列そのものが無い古いrunや
            no_method（記録ツールを持たないベースライン）では None。"""
            raw = session.get("method_progress_json")
            if not raw:
                return None
            snapshot = json.loads(raw)
            return snapshot.get("records") if snapshot.get("record_tool") else None

        table = [
            {
                "rca_method_id": s["rca_method_id"],
                "status": s["status"],
                "method_records": _progress_records(s),
                "zip_name": s["zip_name"],
                "entry_file": s["entry_file"],
                "started_at": s["started_at"],
                "finished_at": s["finished_at"],
                "trace_db_path": s["trace_db_path"],
            }
            for s in sessions
        ]
        st.dataframe(table, width="stretch")

        st.subheader("セッション詳細")
        # 新しい順に選ばせる。ラベルが重複しても選択が壊れないよう、
        # 選択肢はインデックスにして format_func で表示名を付ける。
        ordered = sorted(range(len(sessions)), key=lambda i: sessions[i]["started_at"] or "", reverse=True)
        selected_index = st.selectbox(
            "詳細を表示するセッション",
            ordered,
            format_func=lambda i: (
                f"{sessions[i]['started_at']} — {sessions[i]['zip_name']} — "
                f"{sessions[i]['rca_method_id']} — {sessions[i]['status']}"
                f"（{sessions[i]['session_id'][:8]}）"
            ),
        )
        selected = sessions[selected_index]

        final_result = (
            json.loads(selected["final_result_json"]) if selected.get("final_result_json") else None
        )

        # 結果画面は経路（通常のfinish／観測行だけの再依頼／LLM抜きの組み立て）を
        # 区別せずに出す。手法比較では「どの経路で出た結果か」が効いてくるので、
        # 管理画面のこの行にだけ事実として残す。
        source = (final_result or {}).get("diagnosis_source", "通常のfinish")
        st.write(
            f"セッション: `{selected['session_id']}` — ステータス: **{selected['status']}** — "
            f"起点ファイル: `{selected['entry_file']}` — 診断の生成経路: `{source}`"
        )

        kb_source_files = kb_source_files_for(Path(selected["trace_db_path"]).parent / "index.sqlite3")
        render_result(
            selected["status"],
            final_result,
            method_id=selected["rca_method_id"],
            kb_source_files=kb_source_files,
        )

        if selected.get("method_progress_json"):
            snapshot = json.loads(selected["method_progress_json"])
            if snapshot.get("record_tool"):
                with st.expander(
                    f"手法の進捗記録（{snapshot['record_tool']} × {snapshot['records']}件）"
                ):
                    st.caption(
                        "ReActループが手法ごとに保持していた進捗状態です。"
                        "打ち切られたセッションでも、ここまでの記録は最終結果に反映されています。"
                    )
                    st.json(snapshot["detail"])

        steps = TraceStore(Path(selected["trace_db_path"])).get_session_steps(selected["session_id"])
        render_trace_steps(steps, status=selected["status"])
        if not steps:
            st.write("トレースのステップ記録がありません。")

with tab_settings:
    st.header("接続先設定")
    current = LlmConfig.from_env()
    st.write("現在の環境変数由来の設定:")
    st.json(
        {
            "base_url": current.base_url,
            "model": current.model,
            "timeout_seconds": current.timeout_seconds,
            "context_size": current.context_size,
        }
    )
    st.caption(
        "context_size が未設定の場合、調査ごとにサーバーへ問い合わせて自動検出を試み"
        "（対応していないサーバーの場合はデフォルト値にフォールバック）、"
        "会話履歴・観察結果をどこまで送ってよいかの予算計算に使う。"
    )

    saved_overrides = {}
    if SETTINGS_PATH.exists():
        saved_overrides = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))

    base_url_override = st.text_input("base_url の上書き", value=saved_overrides.get("base_url", ""))

    # モデル候補は base_url_override（未入力なら現在の設定）の /models に問い合わせて取得。
    # general.py と同じ方針：一覧が取れなければ自由入力にフォールバックする。
    effective_base_url = (base_url_override or current.base_url).rstrip("/")
    probe_config = LlmConfig(
        base_url=effective_base_url, api_key=current.api_key, timeout_seconds=current.timeout_seconds
    )
    available_models, models_cache_key = fetch_models_cached(probe_config, "admin_available_models")

    saved_model = saved_overrides.get("model", "")
    if available_models:
        model_options, default_index = options_with_saved_first(available_models, saved_model)
        model_override = st.selectbox("model の上書き", model_options, index=default_index)
        if st.button("モデル一覧を再取得"):
            del st.session_state[models_cache_key]
            st.rerun()
    else:
        st.caption(
            f"モデル一覧を取得できませんでした（接続先: `{effective_base_url}`）。手動で入力してください。"
        )
        model_override = st.text_input("model の上書き（手動入力）", value=saved_model)

    context_size_override = st.text_input(
        "context_size の上書き（トークン数。空欄なら自動検出/デフォルトを使用）",
        value=str(saved_overrides.get("context_size", "")) if saved_overrides.get("context_size") else "",
    )

    if st.button("設定を保存"):
        try:
            context_size_value = int(context_size_override.strip()) if context_size_override.strip() else None
        except ValueError:
            context_size_value = None
            st.warning("context_size は数値で入力してください。今回は保存されません。")

        overrides = {
            "base_url": base_url_override,
            "model": model_override,
            "context_size": context_size_value,
        }
        overrides = {k: v for k, v in overrides.items() if v}
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS_PATH.write_text(json.dumps(overrides), encoding="utf-8")
        st.success("設定を保存しました。次回の調査から一般ユーザー画面（general.py）に反映されます。")
