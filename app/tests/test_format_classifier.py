from __future__ import annotations

from builders import trace_store as new_trace_store

from pathlib import Path

from agent.format_classifier import LlmFormatClassifier
from fakes import ScriptedLlmClient


def test_classification_is_cached_and_never_rejudged(tmp_path: Path):
    trace_store = new_trace_store(tmp_path)

    llm_client = ScriptedLlmClient(
        [{"format": "fixed_format", "rationale": "timestamp + level pattern"}]
    )
    classifier = LlmFormatClassifier(llm_client, trace_store, session_id="s1")

    first = classifier.classify(["2026-01-01 10:00:00 INFO boot"], source_file="a.log")
    assert first == "regex"
    assert llm_client.call_count == 1

    second = classifier.classify(["2026-01-01 10:00:00 INFO boot"], source_file="a.log")
    assert second == "regex"
    assert llm_client.call_count == 1  # not re-judged

    cached = trace_store.get_classification("a.log")
    assert cached["rationale"] == "timestamp + level pattern"
    assert cached["llm_format_label"] == "fixed_format"


def test_classification_maps_labels_to_dispatcher_vocabulary(tmp_path: Path):
    trace_store = new_trace_store(tmp_path)

    llm_client = ScriptedLlmClient(
        [
            {"format": "structured", "rationale": "json lines"},
            {"format": "freeform", "rationale": "prose"},
        ]
    )
    classifier = LlmFormatClassifier(llm_client, trace_store, session_id="s1")

    assert classifier.classify(["{}"], source_file="b.log") == "json"
    assert classifier.classify(["prose"], source_file="c.log") == "freeform"
