from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from ingest.log_vocab import UNKNOWN  # noqa: F401  パーサー側の import 元として再公開


@dataclass
class NormalizedLogRecord:
    timestamp: str
    component: str
    level: str
    raw_message: str
    source_file: str
    line_no: int


class LogFormatClassifier(Protocol):
    """LLM-backed format classifier interface (implementation in Step 2)."""

    def classify(self, sample_lines: list[str], source_file: str) -> str:
        ...
