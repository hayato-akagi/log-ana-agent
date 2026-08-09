from __future__ import annotations

from pathlib import Path

from ingest.parsers.dispatcher import parse_file_to_records


def test_json_parser(tmp_path: Path):
    file_path = tmp_path / "structured.log"
    file_path.write_text(
        "\n".join(
            [
                '{"timestamp":"2026-01-01T00:00:01Z","component":"gateway","level":"ERROR","message":"boom"}',
                '{"timestamp":"2026-01-01T00:00:02Z","component":"gateway","level":"INFO","message":"ok"}',
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = parse_file_to_records(file_path, source_file="structured.log", component_hint="unknown")
    assert len(records) == 2
    assert records[0].component == "gateway"
    assert records[0].level == "error"
    assert records[0].line_no == 1
    assert records[1].line_no == 2


def test_regex_parser(tmp_path: Path):
    file_path = tmp_path / "plain.log"
    file_path.write_text(
        "\n".join(
            [
                "2026-01-01 10:00:00 [WARN] [network] packet delay",
                "2026-01-01 10:00:01 [ERROR] [network] timeout",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = parse_file_to_records(file_path, source_file="plain.log", component_hint="unknown")
    assert len(records) == 2
    assert records[0].component == "network"
    assert records[1].level == "error"
    assert records[1].line_no == 2
