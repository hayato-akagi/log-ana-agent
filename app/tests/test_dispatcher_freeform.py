from __future__ import annotations

from ingest.parsers.dispatcher import FREEFORM, JSON, detect_log_format


class _StubClassifier:
    def __init__(self, label: str):
        self._label = label

    def classify(self, sample_lines, source_file):
        return self._label


def test_fallback_to_freeform_when_no_heuristic_matches():
    sample_lines = [
        "just some prose about the gateway\n",
        "nothing structured here at all\n",
    ]
    assert detect_log_format(sample_lines, classifier=None, source_file="notes.txt") == FREEFORM


def test_classifier_freeform_label_is_honored_even_if_heuristics_would_pick_json():
    sample_lines = ['{"a": 1}\n', '{"a": 2}\n']
    classifier = _StubClassifier(FREEFORM)
    assert detect_log_format(sample_lines, classifier=classifier, source_file="ambiguous.log") == FREEFORM


def test_wrong_json_verdict_on_bracketed_log_falls_back_instead_of_indexing_nothing():
    # Real production case: a small LLM classifier mislabeled this bracketed
    # "[ts] [component] LEVEL message" format as "json" on every run. JsonLineParser
    # rejects every line (none start with "{"), so trusting the verdict silently
    # parses the file to zero rows every time it's opened.
    sample_lines = [
        "[2024-01-15 10:00:00.000] [CTRL  ] INFO  Sequence start: trial_id=log_0020\n",
        "[2024-01-15 10:00:00.600] [SRV-J1] ERROR ALM-JNT-OVR Joint load exceeded limit\n",
    ]
    classifier = _StubClassifier(JSON)
    assert detect_log_format(sample_lines, classifier=classifier, source_file="main.log") == FREEFORM


def test_correct_json_verdict_is_still_honored():
    sample_lines = ['{"level": "error", "msg": "boom"}\n']
    classifier = _StubClassifier(JSON)
    assert detect_log_format(sample_lines, classifier=classifier, source_file="app.jsonl") == JSON
