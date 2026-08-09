from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dataclasses import replace  # noqa: E402
import shutil  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
import zipfile  # noqa: E402

import streamlit as st  # noqa: E402

import cli  # noqa: E402
from agent.llm_client import HttpLlmClient, resolve_llm_config  # noqa: E402
from agent.prompt_loader import available_rca_methods  # noqa: E402
from ingest.zip_handler import MAX_ZIP_SIZE_GB  # noqa: E402
from storage.feedback_store import FeedbackStore  # noqa: E402
from storage.index_db import kb_source_files_for  # noqa: E402
from storage.trace_store import TraceStore  # noqa: E402
from ui.model_options import fetch_models_cached, options_with_saved_first  # noqa: E402
from ui.paths import FEEDBACK_DB, KB_DIR, RUNS_ROOT, SETTINGS_PATH  # noqa: E402
from ui.result_view import render_result, render_trace_steps  # noqa: E402

st.set_page_config(page_title="装置ログ調査エージェント")
st.title("装置ログ調査エージェント")

zip_file = st.file_uploader(f"調査対象のログzip（上限{MAX_ZIP_SIZE_GB}GB）をアップロード", type="zip")
kb_uploads = st.file_uploader(
    "装置固有情報・過去事例のテキストファイル（今回の調査限定・任意）をアップロード",
    type="txt",
    accept_multiple_files=True,
)
rca_method = st.selectbox("RCA手法を選択", available_rca_methods())

# 巨大zipでは起点ファイル候補が数千件になり得るので、selectboxに全件並べる
# 前に部分一致検索で絞り込めるようにし、表示件数にも上限を設ける。
MAX_ENTRY_FILE_OPTIONS = 200

entry_file = None
if zip_file is not None:
    zip_file.seek(0)
    with zipfile.ZipFile(zip_file) as zf:
        candidates = [name for name in zf.namelist() if not name.endswith("/")]

    entry_filter = st.text_input(
        "調査起点ファイルの検索（ファイル名の部分一致で絞り込み・任意）",
        placeholder="例: error.log, network/, .json",
    )
    if entry_filter:
        filtered = [name for name in candidates if entry_filter.lower() in name.lower()]
    else:
        filtered = candidates

    if not filtered:
        st.warning(f"「{entry_filter}」に一致するファイルがありません（zip内の全ファイル: {len(candidates)}件）")
    else:
        if len(filtered) > MAX_ENTRY_FILE_OPTIONS:
            st.caption(
                f"一致 {len(filtered)}件のうち先頭 {MAX_ENTRY_FILE_OPTIONS}件のみ表示しています。"
                "検索でさらに絞り込んでください。"
            )
        else:
            st.caption(f"候補: {len(filtered)}件 / 全{len(candidates)}件")
        entry_file = st.selectbox(
            "調査起点ファイル（ここから調査を開始する）", filtered[:MAX_ENTRY_FILE_OPTIONS]
        )

# 使用モデルの選択。候補はLLMサーバーの /models から取得し、デフォルトは
# 管理画面で保存された設定（settings.json の model）。一覧が取れない
# サーバーでもデフォルト設定のまま調査は実行できる。
llm_config = resolve_llm_config(SETTINGS_PATH)
available_models, _ = fetch_models_cached(llm_config, "available_models")

selected_model = llm_config.model
if available_models:
    model_options, default_index = options_with_saved_first(available_models, llm_config.model)
    selected_model = st.selectbox(
        "使用するLLMモデル（デフォルトは管理画面で設定）", model_options, index=default_index
    )
else:
    st.caption(
        f"モデル一覧を取得できませんでした（接続先: `{llm_config.base_url}`）。"
        f"設定済みのモデルを使用します: `{llm_config.model or 'サーバー既定'}`"
    )

start = st.button("調査開始", disabled=zip_file is None or entry_file is None)

if start:
    run_id = uuid.uuid4().hex[:8]
    # ブラウザから渡されたファイル名はパス区切りを含み得るのでbasenameだけを使う
    zip_name = Path(zip_file.name.replace("\\", "/")).name or "upload.zip"
    safe_stem = Path(zip_name).stem.replace(" ", "_") or "upload"
    work_dir = RUNS_ROOT / f"{safe_stem}_{run_id}"
    work_dir.mkdir(parents=True, exist_ok=True)

    zip_path = work_dir / zip_name
    zip_file.seek(0)
    with open(zip_path, "wb") as out:
        shutil.copyfileobj(zip_file, out)

    session_kb_paths = []
    for uploaded in kb_uploads or []:
        kb_path = work_dir / "kb_uploads" / uploaded.name
        kb_path.parent.mkdir(parents=True, exist_ok=True)
        uploaded.seek(0)
        with open(kb_path, "wb") as out:
            shutil.copyfileobj(uploaded, out)
        session_kb_paths.append(kb_path)

    shared_kb_paths = sorted(KB_DIR.glob("*")) if KB_DIR.exists() else []
    kb_files = session_kb_paths + shared_kb_paths

    llm_client = HttpLlmClient(replace(llm_config, model=selected_model or llm_config.model))

    result_holder: dict = {}

    def _run_investigation() -> None:
        try:
            result_holder["result"] = cli.investigate(
                zip_path=zip_path,
                entry_file=entry_file,
                rca_method_id=rca_method,
                work_dir=work_dir,
                llm_client=llm_client,
                kb_files=kb_files,
            )
        except Exception as exc:  # noqa: BLE001 - surface to the UI instead of crashing the page
            result_holder["error"] = str(exc)

    thread = threading.Thread(target=_run_investigation)
    thread.start()

    progress = st.empty()
    trace_store = TraceStore(work_dir / "trace.sqlite3")
    with st.spinner("処理中..."):
        while thread.is_alive():
            time.sleep(0.5)
            try:
                session = trace_store.get_latest_session()
            except Exception:  # noqa: BLE001 - trace.sqlite3 may not have its schema yet
                session = None

            # フェーズは作業ディレクトリの生成物から推定する:
            # manifest.json 前 = zip展開中、セッション作成前 = 調査準備中。
            if session:
                steps = trace_store.get_session_steps(session["session_id"])
                if steps:
                    last = steps[-1]
                    progress.info(f"調査中 — ステップ {last['step_no']}: {last['tool']} — {last['thought']}")
                else:
                    progress.info("調査を開始しています...")
            elif (work_dir / "manifest.json").exists():
                progress.info("調査の準備中（起点ファイルの解析・エラー/警告の事前収集）...")
            else:
                progress.info("zipを展開しています...（サイズによっては数分かかります）")
    thread.join()
    progress.empty()

    if "error" in result_holder:
        st.error(f"調査に失敗しました: {result_holder['error']}")
    else:
        st.session_state["investigation"] = {
            "result": result_holder["result"],
            "work_dir": str(work_dir),
            "rca_method": rca_method,
        }

if "investigation" in st.session_state:
    inv = st.session_state["investigation"]
    result = inv["result"]
    work_dir = Path(inv["work_dir"])

    trace_store = TraceStore(work_dir / "trace.sqlite3")
    steps = trace_store.get_session_steps(result.session_id)
    kb_source_files = kb_source_files_for(work_dir / "index.sqlite3")

    render_result(
        result.status, result.final_result, method_id=inv["rca_method"], kb_source_files=kb_source_files
    )

    render_trace_steps(steps, status=result.status)
    st.caption(
        f"セッション: `{result.session_id}` — ステータス: **{result.status}** — "
        f"保存先: `data/runs/{work_dir.name}/`"
        "（アップロードzip・展開ファイル・manifest.json・trace.sqlite3。"
        f"Docker実行時はホストの `./app/data/runs/{work_dir.name}/`）"
    )

    st.subheader("フィードバック")
    rating = st.radio("この調査は役に立ちましたか？", ["良い", "悪い"], horizontal=True)
    comment = st.text_area("コメント（任意）")
    if st.button("フィードバックを送信"):
        feedback_store = FeedbackStore(FEEDBACK_DB)
        feedback_store.initialize()
        feedback_store.record_feedback(
            session_id=result.session_id,
            rca_method_id=inv["rca_method"],
            trace_db_path=str(work_dir / "trace.sqlite3"),
            rating=rating,
            comment=comment,
        )
        st.success("フィードバックを送信しました。ありがとうございました！")
