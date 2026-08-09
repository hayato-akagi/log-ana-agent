from __future__ import annotations

import argparse
from pathlib import Path
import sys
import uuid

from agent.format_classifier import LlmFormatClassifier
from agent.llm_client import HttpLlmClient, LlmClient, resolve_context_size
from agent.method_progress import build_method_progress
from agent.prompt_loader import build_system_prompt
from agent.react_loop import ReactLoopConfig, ReactLoopResult, compute_observation_budget, run_investigation
from agent.tools_base import ToolRegistry
from ingest.manifest import generate_manifest_records, write_manifest_json
from ingest.zip_handler import build_extract_dir, extract_zip
from storage.index_db import IndexDB
from storage.trace_store import TraceStore
from tools.kb_ingest import ingest_kb_file
from tools.kb_search import build_kb_search_tool
from tools.log_tools import build_log_tools


# Levels treated as trouble signals in the bootstrap observation. Parsers
# normalize to lowercase fatal/error/warn/info/debug; "critical"/"warning"
# are included defensively for formats that pass other spellings through.
TROUBLE_LEVELS = ["fatal", "critical", "error", "warn", "warning"]
# The bootstrap observation lives in the initial user message, which is never
# windowed out nor truncated by the ReAct loop — keep it small and bounded.
BOOTSTRAP_TROUBLE_LIMIT = 10


def _bootstrap_observation(registry: ToolRegistry, entry_file: str) -> dict:
    """Guardrail: every investigation starts from the entry file's errors and
    warnings, gathered deterministically here instead of hoping the model's
    first moves find them. Consumes zero LLM turns."""
    opened = registry.dispatch("open_file", {"relative_path": entry_file})
    level_counts = registry.dispatch("aggregate", {"group_by": "level"})
    trouble_lines = registry.dispatch(
        "query_window", {"level": TROUBLE_LEVELS, "limit": BOOTSTRAP_TROUBLE_LIMIT}
    )
    return {
        "entry_file_opened": opened,
        "level_counts": level_counts,
        "errors_and_warnings": trouble_lines,
    }


def investigate(
    *,
    zip_path: Path,
    entry_file: str,
    rca_method_id: str,
    work_dir: Path,
    max_steps: int = 12,
    llm_client: LlmClient | None = None,
    kb_files: list[Path] | None = None,
) -> ReactLoopResult:
    """Run one investigation: extract zip, build the manifest (no LLM),
    then start the ReAct loop with on-demand file classification/parsing."""
    zip_path = Path(zip_path)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    llm_client = llm_client or HttpLlmClient()

    extract_root = build_extract_dir(work_dir / "extracted", zip_path)
    extract_zip(zip_path, extract_root)

    manifest_records = generate_manifest_records(extract_root)
    write_manifest_json(manifest_records, work_dir / "manifest.json")

    index_db = IndexDB(work_dir / "index.sqlite3")
    index_db.initialize()

    trace_store = TraceStore(work_dir / "trace.sqlite3")
    trace_store.initialize()

    for kb_path in kb_files or []:
        kb_path = Path(kb_path)
        ingest_kb_file(index_db, kb_path, source_file=kb_path.name)

    session_id = uuid.uuid4().hex
    classifier = LlmFormatClassifier(llm_client, trace_store, session_id=session_id)

    registry = ToolRegistry()
    for tool in build_log_tools(
        index_db=index_db,
        manifest_records=manifest_records,
        extract_root=extract_root,
        classifier=classifier,
        trace_store=trace_store,
    ):
        registry.register(tool)
    # 取り込み済みKBが1件も無ければツール自体を見せない。空の索引を検索できる
    # 状態にしておくと、モデルは「見つかりました」と書いて重複ストライクを
    # 積むだけの呼び出しを繰り返す（実機で観測）。kb_files が渡されても
    # 内容が空（段落0件）なら同じことなので、渡された引数ではなく実際に
    # 索引に入ったファイルの集合で判定する。
    if index_db.kb_source_files():
        registry.register(build_kb_search_tool(index_db))

    entry_observation = _bootstrap_observation(registry, entry_file)

    system_prompt = build_system_prompt(rca_method_id, registry)

    context_size = resolve_context_size(llm_client, getattr(llm_client, "config", None))
    observation_budget = compute_observation_budget(
        context_size,
        len(system_prompt),
        method_progress_chars=build_method_progress(rca_method_id).hint_char_budget,
    )

    return run_investigation(
        session_id=session_id,
        rca_method_id=rca_method_id,
        system_prompt=system_prompt,
        zip_name=zip_path.name,
        entry_file=entry_file,
        entry_observation=entry_observation,
        tool_registry=registry,
        llm_client=llm_client,
        trace_store=trace_store,
        config=ReactLoopConfig(max_steps=max_steps, max_observation_chars=observation_budget),
        # 連鎖のノードが実在のログ行であることを、記録のたびにインデックスで
        # 確かめる。文言もここから取るので、図に載るのは常に原文になる。
        resolve_line=index_db.resolve_line,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cli.py", description="装置ログ調査エージェント CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    investigate_parser = subparsers.add_parser("investigate", help="サンプルzipに対して調査を1回実行する")
    investigate_parser.add_argument("--zip", required=True, help="調査対象のzipファイルのパス")
    investigate_parser.add_argument("--entry-file", required=True, help="調査起点ファイルの相対パス")
    investigate_parser.add_argument("--rca-method", default="no_method", help="RCA手法ID（プロンプトファイル名）")
    investigate_parser.add_argument("--work-dir", default=None, help="manifest/index/traceを保存する作業ディレクトリ")
    investigate_parser.add_argument("--max-steps", type=int, default=12)
    investigate_parser.add_argument(
        "--kb-file",
        action="append",
        default=[],
        help="ナレッジベースのテキストファイルのパス（装置固有情報・過去事例）。複数回指定可",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.command == "investigate":
        zip_path = Path(args.zip)
        work_dir = (
            Path(args.work_dir) if args.work_dir else Path("data/runs") / f"{zip_path.stem}_{uuid.uuid4().hex[:8]}"
        )

        result = investigate(
            zip_path=zip_path,
            entry_file=args.entry_file,
            rca_method_id=args.rca_method,
            work_dir=work_dir,
            max_steps=args.max_steps,
            kb_files=[Path(p) for p in args.kb_file],
        )

        print(f"session_id: {result.session_id}")
        print(f"status: {result.status}")
        print(f"steps_executed: {result.steps_executed}")
        print(f"trace_db: {work_dir / 'trace.sqlite3'}")
        if result.final_result:
            print(f"root_cause: {result.final_result.get('root_cause')}")
            print(f"summary: {result.final_result.get('summary')}")
            print(f"solution: {result.final_result.get('solution')}")

        return 0 if result.status == "completed" else 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
