from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from generate_sample_zip import build_demo_zip

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from agent.llm_client import HttpLlmClient  # noqa: E402
from agent.react_loop import ReactLoopResult  # noqa: E402
from storage.trace_store import TraceStore  # noqa: E402


GENERAL_PY = str(Path(__file__).resolve().parents[1] / "src" / "ui" / "general.py")
RUNS_ROOT = Path(__file__).resolve().parents[1] / "data" / "runs"


def _run_ids() -> set[str]:
    if not RUNS_ROOT.exists():
        return set()
    return {p.name for p in RUNS_ROOT.iterdir() if p.is_dir()}


def test_renders_without_exception_before_any_upload():
    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.file_uploader) == 2
    assert at.selectbox[0].options == ["5whys", "ecfc", "fault_tree", "fishbone", "no_method"]
    assert at.button[0].disabled is True


def test_zip_upload_populates_entry_file_choices(tmp_path: Path):
    zip_path = build_demo_zip(tmp_path / "demo.zip")

    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.run()
    at.file_uploader[0].upload("demo.zip", zip_path.read_bytes(), "application/zip")
    at.run()

    assert not at.exception
    entry_file_selectbox = at.selectbox[1]
    assert set(entry_file_selectbox.options) == {
        "logs/network.log",
        "logs/sensor/sensor.log",
        "logs/agent_events.json",
        "logs/gateway_notes.txt",
    }
    assert at.button[0].disabled is False


def test_entry_file_search_narrows_the_selectbox(tmp_path: Path):
    zip_path = build_demo_zip(tmp_path / "demo.zip")

    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.run()
    at.file_uploader[0].upload("demo.zip", zip_path.read_bytes(), "application/zip")
    at.run()

    at.text_input[0].input("network").run()
    assert not at.exception
    assert at.selectbox[1].options == ["logs/network.log"]
    assert at.button[0].disabled is False

    # A filter with no matches keeps the start button disabled instead of crashing.
    at.text_input[0].input("no_such_file").run()
    assert not at.exception
    assert any("一致するファイルがありません" in w.value for w in at.warning)
    assert at.button[0].disabled is True


def test_model_selectbox_lists_server_models_with_admin_default_preselected(monkeypatch):

    monkeypatch.setattr(HttpLlmClient, "list_models", lambda self: ["model-a", "model-b"])
    monkeypatch.setenv("LLM_MODEL", "model-b")

    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.run()

    assert not at.exception
    model_select = next(s for s in at.selectbox if "LLMモデル" in s.label)
    assert model_select.options == ["model-a", "model-b"]
    assert model_select.value == "model-b"


def test_model_listing_failure_falls_back_to_configured_default(monkeypatch):

    monkeypatch.setattr(HttpLlmClient, "list_models", lambda self: [])
    monkeypatch.setenv("LLM_MODEL", "my-default-model")

    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.run()

    assert not at.exception
    assert not any("LLMモデル" in s.label for s in at.selectbox)
    assert any("my-default-model" in c.value for c in at.caption)


def test_start_investigation_without_llm_server_shows_graceful_error(tmp_path: Path, monkeypatch):
    # Force a connection failure regardless of whatever else might be listening on
    # localhost:8080 on this shared machine (e.g. someone's own manual llama.cpp test).
    # An LLM connection failure is now caught inside the ReAct loop itself (status
    # "error"), not raised as an exception out of cli.investigate() at all.
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:1/v1")

    zip_path = build_demo_zip(tmp_path / "demo.zip")
    before = _run_ids()

    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.run()
    at.file_uploader[0].upload("demo.zip", zip_path.read_bytes(), "application/zip")
    at.run()
    at.button[0].click()
    at.run()

    try:
        assert not at.exception
        assert "investigation" in at.session_state
        assert at.session_state["investigation"]["result"].status == "error"
        assert any("LLMとの通信でエラーが発生し" in e.value for e in at.error)

        new_runs = _run_ids() - before
        assert len(new_runs) == 1
        run_dir = RUNS_ROOT / next(iter(new_runs))
        assert run_dir.name.startswith("demo_")
        assert (run_dir / "demo.zip").exists()
    finally:
        for run_id in _run_ids() - before:
            shutil.rmtree(RUNS_ROOT / run_id, ignore_errors=True)


def test_completed_investigation_shows_result_then_evidence_then_trace(tmp_path: Path):
    """一般ユーザー画面の並びは 結果 → 根拠 → 分析トレース。

    各ステップはアコーディオンになっており、開くと送信プロンプト全文とLLM応答が
    読める（管理画面と共通の表示）。
    """

    run_dir = tmp_path / "run"
    store = TraceStore(run_dir / "trace.sqlite3")
    store.initialize()
    store.create_session("gen1", "5whys", "demo.zip", "logs/network.log")
    store.record_step(
        session_id="gen1",
        step_no=1,
        thought="タイムアウト行の前後を見る",
        tool="context",
        tool_input={"source_file": "logs/network.log", "line_no": 3},
        observation={"lines": []},
        full_prompt_sent="PROMPT_FULL_TEXT_MARKER",
        llm_response="{}",
    )
    store.finish_session(
        "gen1",
        status="completed",
        final_result={
            "root_cause": "ゲートウェイの設定値の誤り",
            "evidence": [{"source_file": "logs/network.log", "line_no": 3, "note": "timeout line"}],
            "summary": "接続タイムアウトが連続し、通信断に至った",
        },
    )

    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.session_state["investigation"] = {
        "result": ReactLoopResult(
            session_id="gen1",
            status="completed",
            final_result={
                "root_cause": "ゲートウェイの設定値の誤り",
                "evidence": [
                    {"source_file": "logs/network.log", "line_no": 3, "note": "timeout line"}
                ],
                "summary": "接続タイムアウトが連続し、通信断に至った",
            },
            steps_executed=1,
        ),
        "work_dir": str(run_dir),
        "rca_method": "5whys",
    }
    at.run()

    assert not at.exception
    headings = [str(h.value) for h in at.subheader]
    assert headings.index("結果") < headings.index("根拠")
    assert headings.index("根拠") < next(
        i for i, h in enumerate(headings) if h.startswith("分析トレース")
    )

    page_markdown = " ".join(str(m.value) for m in at.markdown)
    assert "ゲートウェイの設定値の誤り" in page_markdown
    assert "logs/network.log:3" in page_markdown
    # 各ステップはアコーディオンになり、見出しに要約が出る。
    assert any("1. `context` — タイムアウト行の前後を見る" in e.label for e in at.expander)
    # 開くと送信プロンプト全文とLLM応答が読める（管理画面と共通の表示）。
    assert any("PROMPT_FULL_TEXT_MARKER" in str(c.value) for c in at.code)


def test_evidence_is_split_into_log_and_knowledge_base_citations(tmp_path: Path):
    """evidence の (source_file, line_no) は、取り込み済みKBのファイル名と
    突き合わせないとログ行かKBチャンクか区別できない
    （kb_search はチャンク位置を line_no としても返すため）。結果画面は
    index.sqlite3 のKBファイル名一覧と突き合わせて、出典を2つのリストに分ける。
    """
    from storage.index_db import IndexDB
    from tools.kb_ingest import ingest_kb_file

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    TraceStore(run_dir / "trace.sqlite3").initialize()
    db = IndexDB(run_dir / "index.sqlite3")
    db.initialize()
    kb_path = tmp_path / "past_cases.txt"
    kb_path.write_text("減速機の摩耗による事例。\n\n他の事例。", encoding="utf-8")
    ingest_kb_file(db, kb_path, source_file="past_cases.txt")

    final_result = {
        "root_cause": "減速機の摩耗",
        "evidence": [
            {"source_file": "logs/network.log", "line_no": 3, "note": "timeout line"},
            {"source_file": "past_cases.txt", "line_no": 1, "note": "同様の摩耗事例"},
        ],
        "summary": "過去事例と一致する摩耗が起きていた",
    }

    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.session_state["investigation"] = {
        "result": ReactLoopResult(
            session_id="gen4", status="completed", final_result=final_result, steps_executed=1
        ),
        "work_dir": str(run_dir),
        "rca_method": "5whys",
    }
    at.run()

    assert not at.exception
    page_markdown = " ".join(str(m.value) for m in at.markdown)
    assert "出典（ログ、ファイル:行番号）" in page_markdown
    assert "出典（ナレッジベース、ファイル:チャンク番号）" in page_markdown
    assert "logs/network.log:3" in page_markdown
    assert "past_cases.txt:1" in page_markdown
    assert "同様の摩耗事例" in page_markdown


def test_evidence_falls_back_to_a_single_undifferentiated_list_without_an_index_db(tmp_path: Path):
    """index.sqlite3 が無い（古い、あるいはKBを使わなかった）セッションでも
    出典自体は表示され続ける——ログかKBかの区別だけが付かなくなる。"""

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    TraceStore(run_dir / "trace.sqlite3").initialize()
    final_result = {
        "root_cause": "ゲートウェイの設定値の誤り",
        "evidence": [{"source_file": "logs/network.log", "line_no": 3, "note": "timeout line"}],
        "summary": "接続タイムアウトが連続し、通信断に至った",
    }

    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.session_state["investigation"] = {
        "result": ReactLoopResult(
            session_id="gen5", status="completed", final_result=final_result, steps_executed=1
        ),
        "work_dir": str(run_dir),
        "rca_method": "5whys",
    }
    at.run()

    assert not at.exception
    page_markdown = " ".join(str(m.value) for m in at.markdown)
    assert "出典（ファイル:行番号）" in page_markdown
    assert "logs/network.log:3" in page_markdown


def test_a_result_with_no_causal_chain_still_shows_a_diagram_from_evidence(tmp_path: Path):
    """record_link にも打ち切り後の推定にも至らず causal_chain を持たない
    セッション（`diagnosis_source: "evidence_only_llm"` 等）でも、根拠として
    挙げた行から図を出す。以前はこの場合、図のセクションが丸ごと省かれていた。
    """

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    TraceStore(run_dir / "trace.sqlite3").initialize()
    final_result = {
        "root_cause": "Joint load exceeding limit errors indicate a potential issue.",
        "evidence": [
            {"source_file": "controller/main.log", "line_no": 5, "note": "Sensor communication blackout"},
            {"source_file": "controller/main.log", "line_no": 8, "note": "Joint load exceeded limit"},
        ],
        "summary": "The joint load exceeding limit errors suggest a potential issue.",
        "solution": "Check the encoder signal and sensor communication status.",
        "diagnosis_source": "evidence_only_llm",
    }
    assert "causal_chain" not in final_result

    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.session_state["investigation"] = {
        "result": ReactLoopResult(
            session_id="gen6", status="inconclusive_duplicate", final_result=final_result, steps_executed=6
        ),
        "work_dir": str(run_dir),
        "rca_method": "5whys",
    }
    at.run()

    assert not at.exception
    page_markdown = " ".join(str(m.value) for m in at.markdown)
    assert "根拠として挙げた行" in page_markdown
    assert "連鎖の記録・推定のどちらにも至らなかった" in " ".join(str(c.value) for c in at.caption)

    mermaid_source = next(c.value for c in at.code if c.value.startswith("flowchart TD"))
    assert "controller/main.log:5" in mermaid_source
    assert "controller/main.log:8" in mermaid_source
    # 因果を主張する矢印は使わない。
    assert "-->" not in mermaid_source


def test_an_ecfc_result_shows_its_own_diagram_not_the_why_by_why_outline(tmp_path: Path):
    """ECFC は時系列＋条件のチャートで読むもので、5whysの「症状→なぜ①→なぜ②…」
    という読み下し（なぜなぜの流れ）は当てはまらない。条件は図の脇の一覧にも
    出す（図が描けない場合の退避経路）。"""

    run_dir = tmp_path / "run"
    store = TraceStore(run_dir / "trace.sqlite3")
    store.initialize()
    store.create_session("gen3", "ecfc", "demo.zip", "controller/main.log")
    final_result = {
        "root_cause": "既知バグ由来のメモリリーク",
        "evidence": [{"source_file": "error.log", "line_no": 142, "note": "起動失敗"}],
        "summary": "リークがプール枯渇を招き、接続タイムアウトを経て起動失敗に至った",
        "solution": "Firmwareを適用する",
        "causal_chain": [
            {
                "cause": {"source_file": "system.log", "line_no": 20, "level": "warn", "message": "leak"},
                "effect": {"source_file": "system.log", "line_no": 55, "level": "error", "message": "pool exhausted"},
                "reason": "リークが蓄積した",
                "verdict": "supported",
            },
            {
                "cause": {"source_file": "system.log", "line_no": 55, "level": "error", "message": "pool exhausted"},
                "effect": {"source_file": "error.log", "line_no": 142, "level": "error", "message": "startup failed"},
                "reason": "枯渇で起動できなくなった",
                "verdict": "supported",
            },
        ],
        "conditions": [
            {
                "text": "既知バグの社内周知がなかった",
                "source": "過去事例KB: case_017.txt",
                "event_file": "system.log",
                "event_line": 20,
            }
        ],
    }
    store.finish_session("gen3", status="completed", final_result=final_result)

    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.session_state["investigation"] = {
        "result": ReactLoopResult(
            session_id="gen3", status="completed", final_result=final_result, steps_executed=2
        ),
        "work_dir": str(run_dir),
        "rca_method": "ecfc",
    }
    at.run()

    assert not at.exception
    page_markdown = " ".join(str(m.value) for m in at.markdown)
    assert "なぜなぜの流れ" not in page_markdown
    assert "ECFC図" in page_markdown
    assert "既知バグの社内周知がなかった" in page_markdown

    mermaid_source = next(c.value for c in at.code if c.value.startswith("flowchart TD"))
    assert "既知バグの社内周知がなかった" in mermaid_source


def test_where_information_gathering_stopped_is_told_in_the_trace_not_as_the_result(tmp_path: Path):
    """「同じ呼び出しが繰り返された」は情報収集の経過であって結果ではない。

    結論の上に置くと、それ自体が結論に見える。原因を出すのはそこから先の分析。
    """

    run_dir = tmp_path / "run"
    store = TraceStore(run_dir / "trace.sqlite3")
    store.initialize()
    store.create_session("gen2", "5whys", "demo.zip", "logs/network.log")
    store.finish_session("gen2", status="inconclusive_duplicate", final_result={})

    at = AppTest.from_file(GENERAL_PY, default_timeout=20)
    at.session_state["investigation"] = {
        "result": ReactLoopResult(
            session_id="gen2",
            status="inconclusive_duplicate",
            final_result={
                "root_cause": "ゲートウェイの設定値の誤り",
                "evidence": [
                    {"source_file": "logs/network.log", "line_no": 3, "note": "timeout line"}
                ],
                "summary": "接続タイムアウトが連続し、通信断に至った",
            },
            steps_executed=4,
        ),
        "work_dir": str(run_dir),
        "rca_method": "5whys",
    }
    at.run()

    assert not at.exception
    note = "情報収集をここで終了しました"
    assert any(note in str(c.value) for c in at.caption)
    # 結果セクションのバナーとしては出さない
    assert not any(note in str(b.value) for b in at.info)
    assert not any(note in str(b.value) for b in at.warning)
