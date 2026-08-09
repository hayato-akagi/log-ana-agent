from __future__ import annotations

import json

from .base import NormalizedLogRecord, UNKNOWN


class JsonLineParser:
    _TS_KEYS = ("timestamp", "time", "ts", "datetime")
    _COMPONENT_KEYS = ("component", "service", "module", "logger")
    _LEVEL_KEYS = ("level", "severity", "lvl")
    _MESSAGE_KEYS = ("message", "msg", "raw_message", "text", "log")

    def parse_line(
        self,
        line: str,
        source_file: str,
        line_no: int,
        default_component: str,
    ) -> NormalizedLogRecord | None:
        line = line.strip()
        if not line:
            return None
        if not line.startswith("{"):
            return None

        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            return None

        if not isinstance(payload, dict):
            return None

        timestamp = _pick(payload, self._TS_KEYS, UNKNOWN)
        component = _pick(payload, self._COMPONENT_KEYS, default_component)
        level = _pick(payload, self._LEVEL_KEYS, UNKNOWN).lower()
        raw_message = _pick(payload, self._MESSAGE_KEYS, line)

        return NormalizedLogRecord(
            timestamp=str(timestamp),
            component=str(component),
            level=str(level),
            raw_message=str(raw_message),
            source_file=source_file,
            line_no=line_no,
        )


def _pick(payload: dict, keys: tuple[str, ...], default: str) -> str:
    for key in keys:
        value = payload.get(key)
        if value not in (None, ""):
            return str(value)
    return default
