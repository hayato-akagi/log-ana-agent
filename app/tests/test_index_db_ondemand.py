from __future__ import annotations

from builders import index_db as new_index_db

from pathlib import Path



def _make_log(tmp_path: Path) -> Path:
    file_path = tmp_path / "network.log"
    file_path.write_text(
        "\n".join(
            [
                "2026-01-01 10:00:00 [INFO] [network] link up",
                "2026-01-01 10:00:05 [WARN] [network] packet delay",
                "2026-01-01 10:00:07 [ERROR] [network] timeout",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return file_path


def test_ensure_file_indexed_is_idempotent(tmp_path: Path):
    db = new_index_db(tmp_path)
    file_path = _make_log(tmp_path)

    inserted = db.ensure_file_indexed(file_path, source_file="network.log", component_hint="network")
    assert inserted == 3
    assert db.is_file_indexed("network.log")

    inserted_again = db.ensure_file_indexed(file_path, source_file="network.log", component_hint="network")
    assert inserted_again == 0
    assert db.count_rows() == 3


def test_query_window_filters_by_component_and_time(tmp_path: Path):
    db = new_index_db(tmp_path)
    file_path = _make_log(tmp_path)
    db.ensure_file_indexed(file_path, source_file="network.log", component_hint="network")

    rows = db.query_window(start_ts="2026-01-01 10:00:05", end_ts=None, component="network")
    assert len(rows) == 2
    assert all(row["source_file"] == "network.log" for row in rows)


def test_query_window_filters_by_single_level(tmp_path: Path):
    db = new_index_db(tmp_path)
    file_path = _make_log(tmp_path)
    db.ensure_file_indexed(file_path, source_file="network.log", component_hint="network")

    rows = db.query_window(level="error")
    assert len(rows) == 1
    assert rows[0]["level"] == "error"
    assert rows[0]["raw_message"] == "timeout"


def test_query_window_filters_by_level_list(tmp_path: Path):
    db = new_index_db(tmp_path)
    file_path = _make_log(tmp_path)
    db.ensure_file_indexed(file_path, source_file="network.log", component_hint="network")

    rows = db.query_window(level=["error", "warn"])
    assert {row["level"] for row in rows} == {"error", "warn"}
    assert len(rows) == 2


def test_query_window_empty_level_list_means_no_filter(tmp_path: Path):
    db = new_index_db(tmp_path)
    file_path = _make_log(tmp_path)
    db.ensure_file_indexed(file_path, source_file="network.log", component_hint="network")

    rows = db.query_window(level=[])
    assert len(rows) == 3


def test_aggregate_by_level_includes_exemplar(tmp_path: Path):
    db = new_index_db(tmp_path)
    file_path = _make_log(tmp_path)
    db.ensure_file_indexed(file_path, source_file="network.log", component_hint="network")

    counts = db.aggregate("level")
    by_key = {row["key"]: row for row in counts}
    assert by_key["error"]["count"] == 1
    assert by_key["error"]["source_file"] == "network.log"
    assert by_key["error"]["line_no"] == 3


def test_correlate_multiple_components(tmp_path: Path):
    db = new_index_db(tmp_path)

    net_path = tmp_path / "network.log"
    net_path.write_text("2026-01-01 10:00:07 [ERROR] [network] timeout\n", encoding="utf-8")
    sensor_path = tmp_path / "sensor.log"
    sensor_path.write_text("2026-01-01 10:00:09 [ERROR] [sensor] read failure\n", encoding="utf-8")

    db.ensure_file_indexed(net_path, source_file="network.log", component_hint="network")
    db.ensure_file_indexed(sensor_path, source_file="sensor.log", component_hint="sensor")

    result = db.correlate(["network", "sensor"], start_ts="2026-01-01 10:00:00", end_ts="2026-01-01 10:00:59")
    assert len(result["network"]) == 1
    assert len(result["sensor"]) == 1
    assert result["network"][0]["source_file"] == "network.log"


def test_context_returns_surrounding_lines(tmp_path: Path):
    db = new_index_db(tmp_path)
    file_path = _make_log(tmp_path)
    db.ensure_file_indexed(file_path, source_file="network.log", component_hint="network")

    lines = db.context("network.log", line_no=2, before=1, after=1)
    assert [row["line_no"] for row in lines] == [1, 2, 3]


def test_keyword_search_falls_back_to_aggregate_over_cap(tmp_path: Path):
    db = new_index_db(tmp_path)
    file_path = tmp_path / "chatty.log"
    file_path.write_text(
        "\n".join(f"2026-01-01 10:00:{i:02d} [ERROR] [network] repeated failure" for i in range(10)) + "\n",
        encoding="utf-8",
    )
    db.ensure_file_indexed(file_path, source_file="chatty.log", component_hint="network")

    result = db.keyword_search("failure", max_hits_before_fallback=3)
    assert result["mode"] == "aggregate_only"
    assert result["total_matches"] == 10
    assert result["hits"] == []

    result_ok = db.keyword_search("failure", max_hits_before_fallback=100)
    assert result_ok["mode"] == "hits"
    assert len(result_ok["hits"]) == 10


def test_keyword_search_handles_fts5_special_characters_literally(tmp_path: Path):
    db = new_index_db(tmp_path)
    file_path = tmp_path / "app.log"
    file_path.write_text(
        "2026-01-01 10:00:00 [ERROR] [app] path application_123/container_01_000011.log not found\n",
        encoding="utf-8",
    )
    db.ensure_file_indexed(file_path, source_file="app.log", component_hint="app")

    # A raw "/" (or other FTS5 query-syntax characters) used to raise
    # "fts5: syntax error near ..." instead of being treated as literal text.
    result = db.keyword_search("application_123/container_01_000011.log")
    assert result["mode"] == "hits"
    assert result["total_matches"] == 1
    assert result["hits"][0]["source_file"] == "app.log"
