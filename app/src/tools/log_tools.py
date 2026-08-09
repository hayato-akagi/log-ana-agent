from __future__ import annotations

from pathlib import Path

from agent.tools_base import FunctionTool, Tool, ToolError, given_args, resolve_safe_path
from ingest.log_vocab import UNKNOWN
from ingest.parsers import LogFormatClassifier
from storage.index_db import IndexDB
from storage.trace_store import TraceStore


def build_log_tools(
    *,
    index_db: IndexDB,
    manifest_records: list[dict],
    extract_root: Path,
    classifier: LogFormatClassifier,
    trace_store: TraceStore,
) -> list[Tool]:
    manifest_by_path = {record["relative_path"]: record for record in manifest_records}

    def _unopened_files_hint(component: str | None) -> str | None:
        """Explain an empty/zero result: is it really "no data", or has nobody called open_file yet?"""
        candidates = [
            record["relative_path"]
            for record in manifest_records
            if not record["is_binary"]
            and (component is None or record["component"] == component)
            and not index_db.is_file_indexed(record["relative_path"])
        ]
        if not candidates:
            return None
        return (
            "該当する可能性のあるファイルがまだ open_file で読み込まれていません: "
            + ", ".join(candidates)
            + "。open_file で開いてインデックス登録してから再度実行してください。"
        )

    def _with_hint(result: dict, component: str | None) -> dict:
        """空振りの結果に「まだ open_file していないファイルがある」を添える。
        結果が空になる4つのツールが同じ説明責任を負うので、付け方はここに1つだけ置く。"""
        hint = _unopened_files_hint(component)
        if hint:
            result["hint"] = hint
        return result

    def open_file(tool_input: dict) -> dict:
        relative_path = tool_input.get("relative_path", "")
        record = manifest_by_path.get(relative_path)
        if record is None:
            return {"error": f"not in manifest: {relative_path}", "source_file": relative_path, "line_no": 1}

        if record["is_binary"]:
            return {
                "skipped": True,
                "reason": "binary file",
                "source_file": relative_path,
                "line_no": 1,
            }

        already_indexed = index_db.is_file_indexed(relative_path)
        try:
            file_path = resolve_safe_path(extract_root, relative_path)
        except ToolError as exc:
            return {"error": str(exc), "source_file": relative_path, "line_no": 1}

        newly_inserted = index_db.ensure_file_indexed(
            file_path=file_path,
            source_file=relative_path,
            component_hint=record["component"],
            classifier=classifier,
        )
        classification = trace_store.get_classification(relative_path)
        return {
            "source_file": relative_path,
            "line_no": 1,
            "format": classification["format"] if classification else UNKNOWN,
            "component": record["component"],
            "newly_indexed_rows": newly_inserted,
            "already_indexed": already_indexed,
        }

    def list_all_files(_tool_input: dict) -> dict:
        return {
            "files": [
                {
                    "source_file": record["relative_path"],
                    "line_no": 1,
                    "size_bytes": record["size_bytes"],
                    "extension": record["extension"],
                    "is_binary": record["is_binary"],
                    "component": record["component"],
                    "time_range_start": record["time_range_start"],
                    "time_range_end": record["time_range_end"],
                    "level_counts": record["level_counts"],
                }
                for record in manifest_records
            ]
        }

    def query_window(tool_input: dict) -> dict:
        component = tool_input.get("component")
        rows = index_db.query_window(
            **given_args(tool_input, "start_ts", "end_ts", "component", "level", "limit")
        )
        result = {"rows": rows, "row_count": len(rows)}
        return _with_hint(result, component) if not rows else result

    def aggregate(tool_input: dict) -> dict:
        component = tool_input.get("component")
        counts = index_db.aggregate(
            group_by=tool_input.get("group_by", "level"),
            **given_args(tool_input, "component", "start_ts", "end_ts"),
        )
        result = {"counts": counts}
        return _with_hint(result, component) if not counts else result

    def correlate(tool_input: dict) -> dict:
        start_ts = tool_input.get("start_ts")
        end_ts = tool_input.get("end_ts")
        result = index_db.correlate(
            components=tool_input.get("components", []),
            start_ts=start_ts,
            end_ts=end_ts,
            **given_args(tool_input, "limit_per_component"),
        )
        response = {"components": result, "window": {"start_ts": start_ts, "end_ts": end_ts}}
        # コンポーネントごとに空振りしうるので、こちらは連結して1つの hint にする。
        hints = [
            hint
            for component, rows in result.items()
            if not rows
            for hint in (_unopened_files_hint(component),)
            if hint
        ]
        if hints:
            response["hint"] = " / ".join(hints)
        return response

    def context(tool_input: dict) -> dict:
        source_file = tool_input.get("source_file", "")
        line_no = tool_input.get("line_no", 1)
        if not index_db.is_file_indexed(source_file):
            return {
                "error": "file not yet opened; call open_file first",
                "source_file": source_file,
                "line_no": line_no,
            }
        lines = index_db.context(
            source_file=source_file,
            line_no=line_no,
            **given_args(tool_input, "before", "after"),
        )
        return {"lines": lines}

    def search(tool_input: dict) -> dict:
        component = tool_input.get("component")
        result = index_db.keyword_search(
            query=tool_input.get("query", ""),
            **given_args(tool_input, "is_regex", "component", "limit", "max_hits_before_fallback"),
        )
        return _with_hint(result, component) if result.get("total_matches", 0) == 0 else result

    return [
        FunctionTool(
            name="open_file",
            description="マニフェストのrelative_pathを指定してファイルを開く：形式判定（LLM、結果はキャッシュ）を行い、その場でパース・インデックス登録する。",
            fn=open_file,
        ),
        FunctionTool(
            name="list_all_files",
            description=(
                "逃げ道ツール：マニフェストの推定を無視し、全ファイルを機械的に列挙する。"
                "パラメータは受け付けない（tool_input は必ず空オブジェクト {} にすること。"
                "絞り込みはできず、常に全ファイルを返す）。"
            ),
            fn=list_all_files,
            takes_input=False,
        ),
        FunctionTool(
            name="query_window",
            description=(
                "正規化済みログを時間窓・コンポーネント・レベルで絞り込む。"
                "tool_input の level には単一のレベル文字列（例: \"error\"）または配列（例: [\"error\", \"warn\"]）を指定できる。"
            ),
            fn=query_window,
        ),
        FunctionTool(
            name="aggregate",
            description="正規化済みログをレベル別・コンポーネント別に集計する（時間窓・コンポーネントでの絞り込みも可）。",
            fn=aggregate,
        ),
        FunctionTool(
            name="correlate",
            description="複数コンポーネントについて、指定した時間窓内の行を時刻順に取得する（コンポーネント横断の時刻突き合わせ用）。",
            fn=correlate,
        ),
        FunctionTool(
            name="context",
            description="指定した (source_file, line_no) の前後の行を取得する。対象ファイルは事前にopen_fileで開いておく必要がある。",
            fn=context,
        ),
        FunctionTool(
            name="search",
            description="正規化済みログをキーワードまたは正規表現で検索する。ヒット数が上限を超えた場合は集計結果のみを返す。",
            fn=search,
        ),
    ]
