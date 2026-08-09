from __future__ import annotations

from ..log_vocab import detect_level
from ..manifest import extract_timestamp
from .base import NormalizedLogRecord


class FreeformLineParser:
    """Last-resort parser for unstructured/free-text log lines.

    Never rejects a non-blank line: the whole line becomes raw_message,
    with best-effort timestamp/level extraction and no assumed component.
    """

    def parse_line(
        self,
        line: str,
        source_file: str,
        line_no: int,
        default_component: str,
    ) -> NormalizedLogRecord | None:
        stripped = line.rstrip("\n")
        if not stripped.strip():
            return None

        return NormalizedLogRecord(
            timestamp=extract_timestamp(stripped),
            component=default_component,
            level=detect_level(stripped),
            raw_message=stripped,
            source_file=source_file,
            line_no=line_no,
        )
