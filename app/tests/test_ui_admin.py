from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import shutil

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from builders import causal_link, log_node  # noqa: E402
from storage.trace_store import TraceStore  # noqa: E402


ADMIN_PY = str(Path(__file__).resolve().parents[1] / "src" / "ui" / "admin.py")
KB_DIR = Path(__file__).resolve().parents[1] / "data" / "kb"
RUNS_ROOT = Path(__file__).resolve().parents[1] / "data" / "runs"


@contextmanager
def admin_run(name: str):
    """管理画面が読む `data/runs/` の下に、使い捨ての run を1つ作って (store, run_dir) を返す。

    管理画面は実行時state（実物の `data/runs/`）をスキャンするので tmp_path が
    使えない。作った run は必ず消す——残すと以降のテストのセッション一覧に混ざる。
    """
    run_dir = RUNS_ROOT / f"__test_admin_{name}__"
    try:
        store = TraceStore(run_dir / "trace.sqlite3")
        store.initialize()
        yield store, run_dir
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def _chain(*, with_categories: bool = False) -> list[dict]:
    """制御周期の超過（supported）と、時刻の向きが合わないネットワーク遅延
    （refuted）の2本。図の描き分けを確かめるのに必要な最小の連鎖。"""
    overrun = log_node("controller/main.log", 4, "error", "Control loop overrun")
    joint = log_node("controller/main.log", 7, "error", "Joint load exceeded limit")
    delay = log_node("network.log", 2, "warn", "packet delay rising")
    supported = causal_link(overrun, joint, reason="0.6秒先行しており同じ軸の話であるため", verdict="supported")
    refuted = causal_link(delay, joint, reason="時刻が後であり因果の向きが合わない", verdict="refuted")
    if with_categories:
        supported["category"] = "制御"
        refuted["category"] = "ネットワーク"
    return [supported, refuted]


def _chain_result(chain: list[dict]) -> dict:
    return {
        "root_cause": "減速機の摩耗",
        "evidence": [{"source_file": "controller/main.log", "line_no": 4, "note": "overrun"}],
        "summary": "制御周期の超過が関節の過負荷を招いた",
        "causal_chain": chain,
    }


def test_renders_all_tabs_without_exception():
    at = AppTest.from_file(ADMIN_PY, default_timeout=20)
    at.run()
    assert not at.exception
    labels = [tab.label for tab in at.tabs]
    assert labels == ["フィードバック", "プロンプト管理", "ナレッジベース", "実験結果", "接続先設定"]


def test_prompts_tab_shows_all_five_methods_read_only():
    at = AppTest.from_file(ADMIN_PY, default_timeout=20)
    at.run()
    prompts_tab = at.tabs[1]
    expander_labels = {child.label for child in prompts_tab.children.values() if hasattr(child, "label")}
    assert expander_labels == {"5whys", "ecfc", "fault_tree", "fishbone", "no_method"}


def test_kb_file_add_and_delete_round_trip_leaves_no_residue():
    test_filename = "__test_admin_roundtrip__.txt"
    test_path = KB_DIR / test_filename
    assert not test_path.exists()

    try:
        at = AppTest.from_file(ADMIN_PY, default_timeout=20)
        at.run()
        at.file_uploader[0].upload(test_filename, b"roundtrip content", "text/plain")
        at.run()

        add_button = next(b for b in at.button if b.label == "追加")
        add_button.click()
        at.run()
        assert test_path.exists()

        delete_button = next(b for b in at.button if b.key == f"delete_kb_{test_filename}")
        delete_button.click()
        at.run()
        assert not test_path.exists()
    finally:
        test_path.unlink(missing_ok=True)


def test_experiment_results_tab_handles_no_runs_yet():
    at = AppTest.from_file(ADMIN_PY, default_timeout=20)
    at.run()
    experiments_tab = at.tabs[3]
    assert not at.exception
    assert experiments_tab is not None


def test_experiment_results_tab_shows_session_detail_with_result_and_trace():
    with admin_run("detail") as (store, run_dir):
        store.create_session("adm1", "no_method", "demo.zip", "logs/network.log")
        store.record_step(
            session_id="adm1",
            step_no=1,
            thought="check the timeout",
            tool="search",
            tool_input={"query": "timeout"},
            observation={"hits": []},
            full_prompt_sent="{}",
            llm_response="{}",
        )
        store.finish_session(
            "adm1",
            status="completed",
            final_result={
                "root_cause": "network timeout",
                "evidence": [{"source_file": "logs/network.log", "line_no": 3, "note": "timeout line"}],
                "summary": "the gateway connection timed out",
            },
        )

        at = AppTest.from_file(ADMIN_PY, default_timeout=20)
        at.run()
        assert not at.exception

        detail_select = next(s for s in at.selectbox if s.label == "詳細を表示するセッション")
        assert detail_select is not None

        # 結果（原因）→ 根拠（説明・出典）→ 分析トレース の順に並ぶ
        headings = [str(h.value) for h in at.subheader]
        assert "結果" in headings
        assert "根拠" in headings
        assert headings.index("結果") < headings.index("根拠")
        assert any(h.startswith("分析トレース") for h in headings)

        page_markdown = " ".join(str(m.value) for m in at.markdown)
        assert "推定した根本原因" in page_markdown
        assert "network timeout" in page_markdown
        assert "the gateway connection timed out" in page_markdown
        assert "logs/network.log:3" in page_markdown
        # 管理画面はステップ全文を出す
        assert any("1. `search` — check the timeout" in e.label for e in at.expander)


def test_evidence_is_split_into_log_and_knowledge_base_citations_in_admin_too():
    """一般ユーザー画面と同じ突き合わせを管理画面でも行う。trace_db_path の
    隣にある index.sqlite3 から取り込み済みKBのファイル名を読む。"""
    from storage.index_db import IndexDB
    from tools.kb_ingest import ingest_kb_file

    with admin_run("kb_citation") as (store, run_dir):
        store.create_session("adm3", "no_method", "demo.zip", "logs/network.log")
        store.finish_session(
            "adm3",
            status="completed",
            final_result={
                "root_cause": "減速機の摩耗",
                "evidence": [
                    {"source_file": "logs/network.log", "line_no": 3, "note": "timeout line"},
                    {"source_file": "past_cases.txt", "line_no": 1, "note": "同様の摩耗事例"},
                ],
                "summary": "過去事例と一致する摩耗が起きていた",
            },
        )
        db = IndexDB(run_dir / "index.sqlite3")
        db.initialize()
        kb_path = run_dir / "past_cases.txt"
        kb_path.write_text("減速機の摩耗による事例。\n\n他の事例。", encoding="utf-8")
        ingest_kb_file(db, kb_path, source_file="past_cases.txt")

        at = AppTest.from_file(ADMIN_PY, default_timeout=20)
        at.run()
        assert not at.exception

        page_markdown = " ".join(str(m.value) for m in at.markdown)
        assert "出典（ログ、ファイル:行番号）" in page_markdown
        assert "出典（ナレッジベース、ファイル:チャンク番号）" in page_markdown
        assert "past_cases.txt:1" in page_markdown


def test_a_method_session_renders_the_causal_chain_as_a_diagram_and_as_text():
    """図はカスタムコンポーネント越しに描かれるため、AppTest からは中身を読めない。
    ここで確かめるのは、描画が例外を出さないことと、図が出なくても連鎖と出典が
    読める退避経路（一覧とMermaidソース）が残っていること。"""
    with admin_run("chain") as (store, run_dir):
        store.create_session("adm2", "5whys", "demo.zip", "controller/main.log")
        store.finish_session(
            "adm2",
            status="completed",
            final_result=_chain_result(_chain()),
        )

        at = AppTest.from_file(ADMIN_PY, default_timeout=20)
        at.run()
        assert not at.exception

        detail_select = next(s for s in at.selectbox if s.label == "詳細を表示するセッション")
        detail_select.set_value(next(o for o in detail_select.options if "5whys" in o)).run()
        assert not at.exception

        page_text = " ".join(str(m.value) for m in at.markdown)
        # 図の見出しは手法名で呼ぶ。5whys は単一連鎖として描く。
        assert "なぜなぜ分析図" in page_text
        assert "controller/main.log:7" in page_text
        assert "controller/main.log:4" in page_text
        assert "0.6秒先行" in page_text
        assert "❌ 否定" in page_text  # 棄却した候補も一覧に残る
        assert any("Mermaidソース" in e.label for e in at.expander)

        mermaid_source = next(c.value for c in at.code if c.value.startswith("flowchart TD"))
        assert "Control loop overrun" in mermaid_source
        assert "-.->" in mermaid_source  # 棄却は破線で本流から外れる


@pytest.mark.parametrize(
    "method_id,diagram_name,flowchart_kind,outline_heading",
    [
        ("fault_tree", "フォールトツリー図", "flowchart TD", "否定して残った筋道"),
        ("fishbone", "特性要因図", "flowchart LR", "カテゴリ別に当たった要因"),
        ("ecfc", "ECFC図", "flowchart TD", "イベントの時系列と条件"),
    ],
)
def test_each_method_renders_its_own_diagram_shape_without_exception(
    method_id: str, diagram_name: str, flowchart_kind: str, outline_heading: str
):
    """5whys 以外の手法も、描画パイプライン（build_causal_chain_mermaid → st_mermaid）
    まで例外なく通ることと、手法ごとに異なる図の骨格（TD/LR、subgraph の有無）に
    なっていることを確かめる。Mermaid.js 自体のパース結果はカスタムコンポーネント
    越しになるため AppTest からは読めないが、Python 側で生成する Mermaid ソースの
    妥当性はここと test_causal_chain_diagram.py でカバーする。"""
    with admin_run(f"chain_{method_id}") as (store, _):
        store.create_session("admX", method_id, "demo.zip", "controller/main.log")
        store.finish_session(
            "admX",
            status="completed",
            final_result=_chain_result(_chain(with_categories=True)),
        )

        at = AppTest.from_file(ADMIN_PY, default_timeout=20)
        at.run()
        assert not at.exception

        detail_select = next(s for s in at.selectbox if s.label == "詳細を表示するセッション")
        detail_select.set_value(next(o for o in detail_select.options if method_id in o)).run()
        assert not at.exception

        page_text = " ".join(str(m.value) for m in at.markdown)
        assert diagram_name in page_text
        # 図だけでなくテキストの読み下しも手法の言葉で出る。5whys の枠
        # （症状 → なぜ①…）が他手法の画面に出ていたのが元の不具合。
        assert outline_heading in page_text
        assert "なぜなぜの流れ" not in page_text
        assert "なぜ①" not in page_text

        mermaid_source = next(c.value for c in at.code if c.value.startswith(flowchart_kind))
        assert "Control loop overrun" in mermaid_source
        if method_id in ("ecfc", "fault_tree", "fishbone"):
            # ECFC・フォールトツリー・フィッシュボーンは ROOT ボックスを別に足さない。
            # ecfc/fault_treeは最後まで生き残ったノード、fishboneは結果事象
            # （収束構造を持たないため、要因ではなく結果事象自体）に緑が付く。
            assert "ROOT" not in mermaid_source
            assert "fill:#9f6" in mermaid_source
        else:
            assert "推定した根本原因<br/>減速機の摩耗" in mermaid_source
