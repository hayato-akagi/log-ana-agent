from __future__ import annotations

import json
from pathlib import Path
import zipfile

from ingest.manifest import generate_manifest_records, write_manifest_json
from ingest.zip_handler import build_extract_dir, extract_zip
from storage.index_db import IndexDB


def test_zip_to_manifest_and_index(tmp_path: Path):
    """zip → マニフェスト → オンデマンド正規化 の一本道。

    インデックス登録は `cli.investigate` と同じくファイル単位のオンデマンド
    （`ensure_file_indexed`）で行う。前処理で全ファイルを舐めない設計なので、
    ここもその経路を通す。
    """
    zip_path = tmp_path / "sample.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "logs/network.log",
            "\n".join(
                [
                    "2026-01-01 10:00:00 [WARN] [network] packet delay",
                    "2026-01-01 10:00:01 [ERROR] [network] timeout",
                ]
            )
            + "\n",
        )
        zf.writestr(
            "logs/structured.log",
            "\n".join(
                [
                    '{"timestamp":"2026-01-01T00:00:01Z","component":"agent","level":"INFO","message":"start"}',
                    '{"timestamp":"2026-01-01T00:00:02Z","component":"agent","level":"ERROR","message":"stop"}',
                ]
            )
            + "\n",
        )

    extract_root = build_extract_dir(tmp_path / "extracted", zip_path, run_id="test")
    extraction = extract_zip(zip_path, extract_root)
    assert extraction.file_count == 2

    manifest_path = tmp_path / "out" / "manifest.json"
    records = generate_manifest_records(extract_root)
    write_manifest_json(records, manifest_path)
    assert manifest_path.exists()
    assert {r["relative_path"] for r in json.loads(manifest_path.read_text())} == {
        "logs/network.log",
        "logs/structured.log",
    }

    db = IndexDB(tmp_path / "out" / "index.sqlite3")
    db.initialize()
    inserted = sum(
        db.ensure_file_indexed(
            file_path=extract_root / record["relative_path"],
            source_file=record["relative_path"],
            component_hint=record["component"],
        )
        for record in records
        if not record["is_binary"]
    )
    assert inserted >= 4
    assert db.count_rows() >= 4

    hits = db.keyword_search("timeout")["hits"]
    assert hits
    assert hits[0]["source_file"] == "logs/network.log"
