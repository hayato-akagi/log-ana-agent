from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from agent.llm_client import (
    DEFAULT_CONTEXT_SIZE,
    HttpLlmClient,
    LlmConfig,
    LlmProtocolError,
    resolve_context_size,
    resolve_llm_config,
)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _serves(payload: object, monkeypatch) -> None:
    """`urllib.request.urlopen` を、常に `payload` のJSONを返す偽物に差し替える。"""

    def fake_urlopen(request, timeout):
        return _FakeResponse(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)


def _fails(monkeypatch, error: Exception | None = None) -> None:
    """接続そのものが落ちる状態にする。"""

    def fake_urlopen(request, timeout):
        raise error or OSError("connection refused")

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)


class _StubClient:
    """`detect_context_size()` の戻り値だけを差し替えるクライアントの偽物。

    `detects=...` を渡さなければメソッド自体を持たない（自動検出に対応していない
    クライアント。`resolve_context_size` は既定値に落ちる）。
    """

    def __init__(self, detects: int | None = ..., **_):
        if detects is not ...:
            self.detect_context_size = lambda: detects


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://llm-service:8080/v1")
    monkeypatch.setenv("LLM_MODEL", "my-model")
    monkeypatch.setenv("LLM_API_KEY", "secret")
    monkeypatch.setenv("LLM_REQUEST_TIMEOUT_SECONDS", "30")

    config = LlmConfig.from_env()
    assert config.base_url == "http://llm-service:8080/v1"
    assert config.model == "my-model"
    assert config.api_key == "secret"
    assert config.timeout_seconds == 30.0
    assert config.context_size is None


def test_config_from_env_picks_up_manual_context_size(monkeypatch):
    monkeypatch.setenv("LLM_CONTEXT_SIZE", "32768")
    config = LlmConfig.from_env()
    assert config.context_size == 32768


def test_complete_json_sends_grammar_and_parses_content(monkeypatch):
    captured_request = {}

    def fake_urlopen(request, timeout):
        captured_request["url"] = request.full_url
        captured_request["body"] = json.loads(request.data.decode("utf-8"))
        captured_request["timeout"] = timeout
        body = json.dumps(
            {"choices": [{"message": {"content": json.dumps({"thought": "hi", "tool": "finish"})}}]}
        ).encode("utf-8")
        return _FakeResponse(body)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = HttpLlmClient(LlmConfig(base_url="http://localhost:8080/v1"))
    parsed, payload, raw_response = client.complete_json(
        messages=[{"role": "user", "content": "hello"}],
        grammar="root ::= \"x\"",
    )

    assert parsed == {"thought": "hi", "tool": "finish"}
    assert raw_response == json.dumps({"thought": "hi", "tool": "finish"})
    assert payload["grammar"] == "root ::= \"x\""
    assert captured_request["url"] == "http://localhost:8080/v1/chat/completions"
    assert captured_request["body"]["grammar"] == "root ::= \"x\""


def test_complete_json_raises_on_non_json_content(monkeypatch):
    def fake_urlopen(request, timeout):
        body = json.dumps({"choices": [{"message": {"content": "not json"}}]}).encode("utf-8")
        return _FakeResponse(body)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = HttpLlmClient(LlmConfig())
    with pytest.raises(LlmProtocolError):
        client.complete_json(messages=[], grammar="root ::= \"x\"")


def test_a_reply_cut_off_at_the_token_limit_says_so(monkeypatch):
    """A repetition loop that overruns the completion budget comes back as
    broken JSON. Saying only "not valid JSON" hides the one thing the caller can
    act on — that answering more briefly would fix it."""
    runaway = '{"thought": "x", "tool": "list_all_files", "tool_input": {"' + "}} ))} " * 200

    def fake_urlopen(request, timeout):
        body = json.dumps(
            {"choices": [{"message": {"content": runaway}, "finish_reason": "length"}]}
        ).encode("utf-8")
        return _FakeResponse(body)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = HttpLlmClient(LlmConfig())
    with pytest.raises(LlmProtocolError) as excinfo:
        client.complete_json(messages=[], grammar='root ::= "x"', max_tokens=512)

    message = str(excinfo.value)
    assert "512-token limit" in message
    # The garbage is identified, not reproduced: it would otherwise be the whole
    # of what the user sees in the UI's error box.
    assert f"（全{len(runaway)}文字）" in message
    assert len(message) < len(runaway)


def test_resolve_llm_config_falls_back_to_env_only_when_no_settings_file(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8080/v1")
    monkeypatch.delenv("LLM_MODEL", raising=False)

    config = resolve_llm_config(tmp_path / "settings.json")
    assert config.base_url == "http://localhost:8080/v1"
    assert config.model is None


def test_resolve_llm_config_applies_file_overrides_on_top_of_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:8080/v1")

    settings_path = tmp_path / "settings.json"
    settings_path.write_text(json.dumps({"base_url": "http://llm-service:8080/v1", "model": "custom"}))

    config = resolve_llm_config(settings_path)
    assert config.base_url == "http://llm-service:8080/v1"
    assert config.model == "custom"


def test_detect_context_size_parses_llama_cpp_models_endpoint(monkeypatch):
    def fake_urlopen(request, timeout):
        assert request.full_url == "http://localhost:8080/v1/models"
        body = json.dumps(
            {"data": [{"id": "/models/gemma-2-2b-it.gguf", "meta": {"n_ctx": 4096, "n_ctx_train": 8192}}]}
        ).encode("utf-8")
        return _FakeResponse(body)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = HttpLlmClient(LlmConfig(base_url="http://localhost:8080/v1"))
    assert client.detect_context_size() == 4096


def test_detect_context_size_parses_llama_swap_models_endpoint(monkeypatch):
    def fake_urlopen(request, timeout):
        assert request.full_url == "http://localhost:8080/v1/models"
        body = json.dumps({"data": [{"id": "gemma-2-2b-it-Q4_K_M", "context_length": 4096}]}).encode("utf-8")
        return _FakeResponse(body)

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client = HttpLlmClient(LlmConfig(base_url="http://localhost:8080/v1"))
    assert client.detect_context_size() == 4096


def test_detect_context_size_returns_none_on_failure(monkeypatch):
    _fails(monkeypatch)
    assert HttpLlmClient(LlmConfig()).detect_context_size() is None


def test_detect_context_size_returns_none_on_unexpected_shape(monkeypatch):
    _serves({"unexpected": "shape"}, monkeypatch)
    assert HttpLlmClient(LlmConfig()).detect_context_size() is None


def test_resolve_context_size_manual_override_wins():
    assert resolve_context_size(_StubClient(detects=99999), LlmConfig(context_size=8192)) == 8192


def test_resolve_context_size_falls_back_to_auto_detect_when_no_override():
    assert resolve_context_size(_StubClient(detects=16384), LlmConfig()) == 16384


def test_resolve_context_size_falls_back_to_default_when_nothing_available():
    # 自動検出に対応していないクライアントと、検出に失敗したクライアントの両方。
    assert resolve_context_size(_StubClient(), None) == DEFAULT_CONTEXT_SIZE
    assert resolve_context_size(_StubClient(detects=None), LlmConfig()) == DEFAULT_CONTEXT_SIZE


def test_list_models_parses_openai_compatible_models_endpoint(monkeypatch):
    def fake_urlopen(request, timeout):
        assert request.full_url.endswith("/models")
        body = {"data": [{"id": "qwen2.5-7b-instruct"}, {"id": "llama-3.1-8b"}]}
        return _FakeResponse(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = HttpLlmClient(LlmConfig())
    assert client.list_models() == ["qwen2.5-7b-instruct", "llama-3.1-8b"]


def test_list_models_returns_empty_on_failure(monkeypatch):
    _fails(monkeypatch)
    assert HttpLlmClient(LlmConfig()).list_models() == []


def test_list_models_returns_empty_on_unexpected_shape(monkeypatch):
    _serves({"unexpected": True}, monkeypatch)
    assert HttpLlmClient(LlmConfig()).list_models() == []
