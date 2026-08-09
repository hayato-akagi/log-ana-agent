from __future__ import annotations

from pathlib import Path

from ingest.manifest import UNKNOWN, generate_manifest_records


def test_generate_manifest_records(tmp_path: Path):
    log_dir = tmp_path / "logs" / "sensor"
    log_dir.mkdir(parents=True)
    log_file = log_dir / "sensor.log"
    log_file.write_text(
        "\n".join(
            [
                "2026-01-01 00:00:00 INFO sensor boot",
                "2026-01-01 00:01:00 WARN sensor unstable",
                "2026-01-01 00:02:00 ERROR sensor failure",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    records = generate_manifest_records(tmp_path, sample_lines=2)
    assert len(records) == 1
    record = records[0]

    assert record["relative_path"] == "logs/sensor/sensor.log"
    assert record["component"] == "sensor"
    assert record["is_binary"] is False
    assert record["line_count_estimate"] == 3
    assert record["level_counts"]["warn"] == 1
    assert record["level_counts"]["error"] == 1
    assert record["time_range_start"] != UNKNOWN
    assert record["time_range_end"] != UNKNOWN
    assert len(record["sample_head"]) == 2
    assert len(record["sample_tail"]) == 2
