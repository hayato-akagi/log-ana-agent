from __future__ import annotations

from ingest.parsers.freeform_parser import FreeformLineParser


def test_freeform_never_rejects_non_blank_line():
    parser = FreeformLineParser()
    record = parser.parse_line(
        "just some prose about the gateway acting up",
        source_file="notes.txt",
        line_no=3,
        default_component="gateway",
    )
    assert record is not None
    assert record.raw_message == "just some prose about the gateway acting up"
    assert record.component == "gateway"
    assert record.timestamp == "unknown"
    assert record.level == "unknown"
    assert record.line_no == 3


def test_freeform_rejects_blank_line():
    parser = FreeformLineParser()
    assert parser.parse_line("   \n", source_file="notes.txt", line_no=1, default_component="unknown") is None


def test_freeform_extracts_timestamp_and_level_when_present():
    parser = FreeformLineParser()
    record = parser.parse_line(
        "2026-01-01 10:00:00 something went WARNING here",
        source_file="notes.txt",
        line_no=1,
        default_component="unknown",
    )
    assert record.timestamp == "2026-01-01 10:00:00"
    assert record.level == "warn"
