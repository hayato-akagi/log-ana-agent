from __future__ import annotations

import json
from pathlib import Path

import pytest

from builders import CLASSIFICATION_RESPONSE
from generate_sample_zip import build_demo_zip

import cli  # noqa: E402
from agent.prompt_loader import available_rca_methods  # noqa: E402
from storage.trace_store import TraceStore  # noqa: E402
from fakes import ScriptedLlmClient  # noqa: E402


def test_investigate_completes_one_loop_and_persists_trace(tmp_path: Path):
    zip_path = build_demo_zip(tmp_path / "demo.zip")
    work_dir = tmp_path / "run"

    llm_client = ScriptedLlmClient(
        [
            # classification call triggered by the entry-file bootstrap open_file
            CLASSIFICATION_RESPONSE,
            # ReAct step 1: an observation tool call
            {"thought": "check level counts", "tool": "aggregate", "tool_input": {"group_by": "level"}},
            # ReAct step 2: conclude
            {
                "thought": "network timeout looks like the trigger",
                "tool": "finish",
                "tool_input": {
                    "root_cause": "network timeout preceded the sensor read failure",
                    "evidence": [{"source_file": "logs/network.log", "line_no": 3, "note": "connection timeout"}],
                    "summary": "level counts showed a network timeout right before the sensor read failure",
                    "solution": "check the network gateway connection and increase the timeout threshold",
                },
            },
        ]
    )

    result = cli.investigate(
        zip_path=zip_path,
        entry_file="logs/network.log",
        rca_method_id="no_method",
        work_dir=work_dir,
        max_steps=5,
        llm_client=llm_client,
    )

    assert result.status == "completed"
    assert "network timeout" in result.final_result["root_cause"]

    assert (work_dir / "manifest.json").exists()
    assert (work_dir / "index.sqlite3").exists()
    trace_db_path = work_dir / "trace.sqlite3"
    assert trace_db_path.exists()

    reopened = TraceStore(trace_db_path)
    steps = reopened.get_session_steps(result.session_id)
    assert len(steps) == 2
    session = reopened.get_session(result.session_id)
    assert session["status"] == "completed"
    assert session["entry_file"] == "logs/network.log"


def test_kb_search_is_callable_as_a_react_action(tmp_path: Path):
    zip_path = build_demo_zip(tmp_path / "demo.zip")
    kb_path = tmp_path / "device_notes.txt"
    kb_path.write_text(
        "General maintenance notes.\n\n"
        "The gateway unit has a known firmware bug causing watchdog resets under heavy load.\n",
        encoding="utf-8",
    )
    work_dir = tmp_path / "run"

    llm_client = ScriptedLlmClient(
        [
            CLASSIFICATION_RESPONSE,
            {"thought": "check KB for known issues", "tool": "kb_search", "tool_input": {"query": "watchdog"}},
            {
                "thought": "known firmware bug matches",
                "tool": "finish",
                "tool_input": {
                    "root_cause": "known gateway firmware watchdog bug",
                    "evidence": [{"source_file": "device_notes.txt", "line_no": 2}],
                    "summary": "KB search surfaced a known firmware watchdog reset bug matching the symptoms",
                    "solution": "update the gateway firmware to the version that fixes the watchdog reset bug",
                },
            },
        ]
    )

    result = cli.investigate(
        zip_path=zip_path,
        entry_file="logs/network.log",
        rca_method_id="no_method",
        work_dir=work_dir,
        max_steps=5,
        llm_client=llm_client,
        kb_files=[kb_path],
    )

    assert result.status == "completed"

    trace_store = TraceStore(work_dir / "trace.sqlite3")
    steps = trace_store.get_session_steps(result.session_id)
    kb_steps = [step for step in steps if step["tool"] == "kb_search"]
    assert len(kb_steps) == 1

    observation = json.loads(kb_steps[0]["observation_json"])
    assert observation["chunks"]
    assert observation["chunks"][0]["source_file"] == "device_notes.txt"


def test_kb_search_tool_is_not_offered_when_no_kb_content_is_ingested(tmp_path: Path):
    """KBファイルが1件も無い（あるいは渡されても空）のに kb_search が呼べる状態だと、
    モデルは空の索引に対して呼び、なお「見つかりました」と書いて重複ストライクを
    積むだけの1手を使う（実機で観測）。ツール自体を文法・カタログから外して、
    そもそも呼べなくする。"""
    zip_path = build_demo_zip(tmp_path / "demo.zip")
    finish_response = {
        "thought": "no KB, conclude from the observed error directly",
        "tool": "finish",
        "tool_input": {
            "root_cause": "network timeout",
            "evidence": [{"source_file": "logs/network.log", "line_no": 3}],
            "summary": "a timeout was observed on the network log",
            "solution": "increase the network timeout threshold",
        },
    }

    llm_client = ScriptedLlmClient([CLASSIFICATION_RESPONSE, finish_response])
    result = cli.investigate(
        zip_path=zip_path,
        entry_file="logs/network.log",
        rca_method_id="no_method",
        work_dir=tmp_path / "run",
        max_steps=5,
        llm_client=llm_client,
    )

    assert result.status == "completed"
    # grammars[0] は起点ファイルの形式判定（open_file が誘発する分類呼び出し）。
    # ReActの最初の行動文法は [1]。
    assert "kb_search" not in llm_client.grammars[1]

    empty_kb_path = tmp_path / "empty_kb.txt"
    empty_kb_path.write_text("\n\n   \n", encoding="utf-8")  # 段落0件に正規化される

    llm_client_2 = ScriptedLlmClient([CLASSIFICATION_RESPONSE, finish_response])
    cli.investigate(
        zip_path=zip_path,
        entry_file="logs/network.log",
        rca_method_id="no_method",
        work_dir=tmp_path / "run2",
        max_steps=5,
        llm_client=llm_client_2,
        kb_files=[empty_kb_path],
    )
    assert "kb_search" not in llm_client_2.grammars[1]


def test_bootstrap_observation_contains_entry_file_errors_and_warnings(tmp_path: Path):
    zip_path = build_demo_zip(tmp_path / "demo.zip")
    work_dir = tmp_path / "run"

    llm_client = ScriptedLlmClient(
        [
            CLASSIFICATION_RESPONSE,
            {
                "thought": "concluding immediately for this test",
                "tool": "finish",
                "tool_input": {
                    "root_cause": "network timeout",
                    "evidence": [{"source_file": "logs/network.log", "line_no": 3}],
                    "summary": "network timeout observed immediately before the failure",
                    "solution": "increase the network timeout threshold and check the gateway connection",
                },
            },
        ]
    )

    cli.investigate(
        zip_path=zip_path,
        entry_file="logs/network.log",
        rca_method_id="no_method",
        work_dir=work_dir,
        max_steps=5,
        llm_client=llm_client,
    )

    # received_messages[0] is the classification call; [1] is ReAct step 1,
    # whose user message carries the bootstrapped initial observation.
    react_messages = llm_client.received_messages[1]
    initial = json.loads(react_messages[1]["content"])["initial_observation"]

    assert initial["entry_file_opened"]["source_file"] == "logs/network.log"
    assert initial["level_counts"]["counts"]
    trouble_rows = initial["errors_and_warnings"]["rows"]
    assert trouble_rows, "entry file's error/warn lines must be pre-fetched before the first LLM turn"
    assert all(row["level"] in cli.TROUBLE_LEVELS for row in trouble_rows)
    assert any("timeout" in row["raw_message"] for row in trouble_rows)


# 各手法のフェーズ1ゲートをちょうど満たす連鎖。ノードは demo zip に実在する
# ログ行なので、インデックス照合（cli が resolve_line を渡している）も通る。
_NET = ("logs/network.log", 3)
_SENSOR = ("logs/sensor/sensor.log", 1)


def _link(cause: tuple, effect: tuple, **overrides) -> dict:
    return {
        "tool": "record_link",
        "tool_input": {
            "cause_file": cause[0],
            "cause_line": cause[1],
            "effect_file": effect[0],
            "effect_line": effect[1],
            "reason": "時刻が先行しているため",
            **overrides,
        },
    }




# 引用はインデックス照合を通る必要があり、ファイルは open_file で開いて初めて
# インデックスに載る。実機の手順どおり、繋ぐ前に sensor 側を開く。
_OPEN_SENSOR = {
    "tool": "open_file",
    "tool_input": {"relative_path": "logs/sensor/sensor.log"},
}

_METHOD_CHAIN_STEPS: dict[str, list[dict]] = {
    "no_method": [],
    # 5whys は深さ4段。demo zip の行数の都合で、同一ファイル内の行も使って伸ばす。
    "5whys": [
        _OPEN_SENSOR,
        _link(_NET, _SENSOR),
        _link(("logs/network.log", 2), _NET),
        _link(("logs/network.log", 1), ("logs/network.log", 2)),
    ],
    "fault_tree": [
        _OPEN_SENSOR,
        _link(_NET, _SENSOR),
        _link(("logs/network.log", 2), _NET),
        _link(("logs/network.log", 1), _SENSOR, verdict="refuted"),
    ],
    "fishbone": [
        _OPEN_SENSOR,
        _link(_NET, _SENSOR, category="ネットワーク"),
        _link(("logs/network.log", 2), _NET, category="ハードウェア"),
        _link(("logs/network.log", 1), ("logs/network.log", 2), category="環境"),
    ],
    "ecfc": [
        _OPEN_SENSOR,
        _link(_NET, _SENSOR),
        _link(("logs/network.log", 2), _NET),
    ],
}


def _recorded_links(steps: list[dict]) -> int:
    return len([step for step in steps if step["tool"] == "record_link"])


@pytest.mark.parametrize("method_id", available_rca_methods())
def test_all_rca_methods_are_runnable_via_cli(tmp_path: Path, method_id: str):
    zip_path = build_demo_zip(tmp_path / "demo.zip")
    work_dir = tmp_path / f"run_{method_id}"

    chain_steps = _METHOD_CHAIN_STEPS[method_id]
    finish = {
        "thought": "連鎖の起点から推定する",
        "tool": "finish",
        "tool_input": {
            "root_cause": "network timeout",
            "evidence": [{"source_file": "logs/network.log", "line_no": 3}],
            "summary": "network timeout observed immediately before the failure",
            "solution": "increase the network timeout threshold and check the gateway connection",
        },
    }
    # 手法ありは2フェーズ（連鎖構築 → end_chain → 根本原因推定）。
    # no_method は対照群なので単相のまま。
    scripted: list[dict] = [CLASSIFICATION_RESPONSE]  # 起点ファイルのブートストラップぶん
    for step in chain_steps:
        scripted.append({"thought": "繋ぐ", **step})
        if step["tool"] == "open_file":
            # 未分類のファイルを開くと、その場で形式分類のLLM呼び出しが1回入る。
            scripted.append(CLASSIFICATION_RESPONSE)
    if chain_steps:
        scripted.append({"thought": "これ以上遡れない", "tool": "end_chain", "tool_input": {}})
        # 連鎖が固まったら、ノード1行ずつの意味を言葉にする呼び出しが1回入る。
        scripted.append({"thought": "各行の意味", "tool": "explain_nodes", "tool_input": {}})
    scripted.append(finish)
    llm_client = ScriptedLlmClient(scripted)

    result = cli.investigate(
        zip_path=zip_path,
        entry_file="logs/network.log",
        rca_method_id=method_id,
        work_dir=work_dir,
        max_steps=10,
        llm_client=llm_client,
    )

    assert result.status == "completed"
    assert result.method_progress["records"] == _recorded_links(chain_steps)

    session = TraceStore(work_dir / "trace.sqlite3").get_session(result.session_id)
    assert json.loads(session["method_progress_json"])["method_id"] == method_id
