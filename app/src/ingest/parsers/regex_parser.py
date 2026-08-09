from __future__ import annotations

import re

from .base import NormalizedLogRecord, UNKNOWN


_PATTERNS = (
    re.compile(
        r"^(?P<timestamp>\d{4}[-/]\d{2}[-/]\d{2}[ T]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+"
        r"(?:\[(?P<level>[A-Za-z]+)\]|(?P<level2>[A-Za-z]+))\s+"
        r"(?:\[(?P<component>[A-Za-z0-9_.:-]+)\]\s+)?(?P<message>.*)$"
    ),
    re.compile(
        r"^(?P<timestamp>\d{4}[-/]\d{2}[-/]\d{2}[ T]\d{2}:\d{2}:\d{2})\s+"
        r"(?P<component>[A-Za-z0-9_.:-]+)\s+"
        r"(?P<level>[A-Za-z]+)\s+(?P<message>.*)$"
    ),
)


class RegexLineParser:
    def parse_line(
        self,
        line: str,
        source_file: str,
        line_no: int,
        default_component: str,
    ) -> NormalizedLogRecord | None:
        stripped = line.rstrip("\n")
        if not stripped:
            return None

        for pattern in _PATTERNS:
            match = pattern.match(stripped)
            if not match:
                continue
            groups = match.groupdict()
            level = groups.get("level") or groups.get("level2") or UNKNOWN
            component = groups.get("component") or default_component
            message = groups.get("message") or stripped

            return NormalizedLogRecord(
                timestamp=(groups.get("timestamp") or UNKNOWN),
                component=component,
                level=level.lower(),
                raw_message=message,
                source_file=source_file,
                line_no=line_no,
            )
        return None
