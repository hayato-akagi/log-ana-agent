from __future__ import annotations

from .grammar import build_classification_grammar
from .llm_client import LlmClient
from .rca_finish import JAPANESE_OUTPUT_INSTRUCTION
from storage.trace_store import TraceStore


_LABEL_MAP = {
    "structured": "json",
    "fixed_format": "regex",
    "freeform": "freeform",
}

_MAX_SAMPLE_LINES = 20


class LlmFormatClassifier:
    """Real LogFormatClassifier implementation backed by an LLM call.

    Results (and rationale) are cached in trace_store keyed by source_file,
    so the same file is never re-judged.
    """

    def __init__(self, llm_client: LlmClient, trace_store: TraceStore, session_id: str | None = None):
        self._llm_client = llm_client
        self._trace_store = trace_store
        self._session_id = session_id

    def classify(self, sample_lines: list[str], source_file: str) -> str:
        cached = self._trace_store.get_classification(source_file)
        if cached is not None:
            return cached["format"]

        grammar = build_classification_grammar()
        messages = _build_classification_messages(sample_lines, source_file)
        parsed, _payload, _raw_response = self._llm_client.complete_json(messages, grammar, max_tokens=256)

        llm_label = parsed.get("format", "freeform")
        fmt = _LABEL_MAP.get(llm_label, "freeform")
        rationale = parsed.get("rationale", "")

        self._trace_store.record_classification(
            source_file=source_file,
            format=fmt,
            llm_format_label=llm_label,
            rationale=rationale,
            session_id=self._session_id,
        )
        return fmt


def _build_classification_messages(sample_lines: list[str], source_file: str) -> list[dict]:
    sample = "\n".join(sample_lines[:_MAX_SAMPLE_LINES])
    system = (
        "あなたは装置ログファイルの形式を判定するアシスタントです。次のスキーマに一致するJSONオブジェクトで回答してください：\n"
        '{"format": 次のいずれか一つ — "structured"（1行1JSON等、機械的にパース可能な構造化形式）、'
        '"fixed_format"（タイムスタンプ・レベル・メッセージ等が一定のレイアウトの定形形式）、'
        '"freeform"（構造を持たない自由記述）、'
        '"rationale": 判定理由を一文で。'
        f"\n{JAPANESE_OUTPUT_INSTRUCTION}"
    )
    user = f"ファイル: {source_file}\nサンプル行:\n{sample}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
