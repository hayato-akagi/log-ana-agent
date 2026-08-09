from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from typing import Protocol
import urllib.error
import urllib.request


DEFAULT_BASE_URL = "http://localhost:8080/v1"
DEFAULT_TIMEOUT_SECONDS = 60.0
# Fallback when the model's real context size is neither manually configured
# (LLM_CONTEXT_SIZE) nor auto-detectable from the server. Matches the small
# local models this was empirically tuned against, but is otherwise a guess.
DEFAULT_CONTEXT_SIZE = 4096


class LlmProtocolError(RuntimeError):
    """Raised when the LLM server response doesn't match the expected shape."""


# A malformed reply is usually malformed because the model fell into a
# repetition loop, so it is both enormous and worthless to read in full. It
# still has to appear in the message — the first characters are what identify
# the failure — but only the head of it.
_ERROR_EXCERPT_CHARS = 200


def _excerpt(text: str) -> str:
    if len(text) <= _ERROR_EXCERPT_CHARS:
        return repr(text)
    return f"{text[:_ERROR_EXCERPT_CHARS]!r}...（全{len(text)}文字）"


@dataclass
class LlmConfig:
    base_url: str = DEFAULT_BASE_URL
    model: str | None = None
    api_key: str | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    # Manual override for the model's context size (tokens). Same env var the
    # docker-compose llama-server startup command already uses for -c, so
    # setting it once keeps the server and the app's own context-budget math
    # in sync. If unset, resolve_context_size() falls back to auto-detection.
    context_size: int | None = None

    @classmethod
    def from_env(cls) -> "LlmConfig":
        context_size_env = os.environ.get("LLM_CONTEXT_SIZE")
        return cls(
            base_url=os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
            model=os.environ.get("LLM_MODEL"),
            api_key=os.environ.get("LLM_API_KEY") or None,
            timeout_seconds=float(os.environ.get("LLM_REQUEST_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)),
            context_size=int(context_size_env) if context_size_env else None,
        )


def resolve_llm_config(settings_path: Path | None = None) -> LlmConfig:
    """LlmConfig.from_env(), with JSON key overrides from settings_path applied on top.

    Lets an admin-saved override (app/data/settings.json) take effect for the next
    investigation without needing env vars shared across processes.
    """
    config = LlmConfig.from_env()
    if settings_path is None or not Path(settings_path).exists():
        return config

    overrides = json.loads(Path(settings_path).read_text(encoding="utf-8"))
    known_fields = {"base_url", "model", "api_key", "timeout_seconds", "context_size"}
    applicable = {key: value for key, value in overrides.items() if key in known_fields and value}
    return replace(config, **applicable)


class LlmClient(Protocol):
    def complete_json(
        self,
        messages: list[dict],
        grammar: str,
        max_tokens: int = 512,
    ) -> tuple[dict, dict, str]:
        """Send a chat completion request constrained by a GBNF grammar.

        Returns (parsed_json_content, raw_request_payload, raw_response_text).
        The raw request payload is the literal body sent to the server, kept
        so callers can persist it verbatim as the full prompt trace. The raw
        response text is the LLM's literal reply content (before JSON
        parsing), kept so callers can display it verbatim too.
        """
        ...


class HttpLlmClient:
    """Stdlib-only client for a llama.cpp OpenAI-compatible chat completions endpoint."""

    def __init__(self, config: LlmConfig | None = None):
        self.config = config or LlmConfig.from_env()

    def complete_json(
        self,
        messages: list[dict],
        grammar: str,
        max_tokens: int = 512,
    ) -> tuple[dict, dict, str]:
        payload: dict = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "grammar": grammar,
        }
        if self.config.model:
            payload["model"] = self.config.model

        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        request = urllib.request.Request(
            url=f"{self.config.base_url}/chat/completions",
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                response_body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            raise LlmProtocolError(f"LLM request failed: HTTP {exc.code} {exc.reason}: {error_body}") from exc
        except urllib.error.URLError as exc:
            raise LlmProtocolError(f"LLM request failed: {exc}") from exc

        try:
            response_json = json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise LlmProtocolError(f"LLM response was not valid JSON: {_excerpt(response_body)}") from exc

        try:
            choice = response_json["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmProtocolError(
                f"LLM response missing choices[0].message.content: {_excerpt(response_body)}"
            ) from exc

        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            # Distinguish "ran out of completion budget mid-JSON" from "produced
            # nonsense": only the first is fixed by answering more briefly, and
            # it is the one the caller can usefully tell the model about.
            if choice.get("finish_reason") == "length":
                raise LlmProtocolError(
                    f"LLM output hit the {max_tokens}-token limit and was cut off mid-JSON: "
                    f"{_excerpt(content)}"
                ) from exc
            raise LlmProtocolError(f"LLM content was not valid JSON: {_excerpt(content)}") from exc

        return parsed, payload, content

    def list_models(self) -> list[str]:
        """Best-effort listing of model ids from the OpenAI-compatible /models
        endpoint. Returns [] on any failure (server down, different backend,
        unexpected shape) — callers fall back to the configured default model.
        Uses a short timeout so a dead server can't stall an interactive UI."""
        headers = {}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        try:
            request = urllib.request.Request(
                url=f"{self.config.base_url}/models", headers=headers, method="GET"
            )
            with urllib.request.urlopen(request, timeout=min(self.config.timeout_seconds, 5.0)) as response:
                body = json.loads(response.read().decode("utf-8"))
            return [str(item["id"]) for item in body.get("data", []) if item.get("id")]
        except Exception:  # noqa: BLE001 - best-effort only, any failure means "no listing"
            return []

    def detect_context_size(self) -> int | None:
        """Best-effort auto-detection of the server's actual context size via
        the /models endpoint. Checks two response shapes: bare llama-server's
        OpenAI-compatible /v1/models exposes it via the "meta.n_ctx" extension
        field; llama-swap's /v1/models (this project's default — see
        llm/config.yaml) is a synthetic listing that exposes it via
        "context_length" instead, and only when the model's `capabilities.context`
        is configured. Returns None on any failure (older server, different
        backend, network error, unexpected shape, or llama-swap model with no
        configured capabilities.context) -- this is optional, not a critical
        path, so callers fall back rather than surfacing a transient error here.
        """
        try:
            request = urllib.request.Request(url=f"{self.config.base_url}/models", method="GET")
            with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                body = json.loads(response.read().decode("utf-8"))
            record = body["data"][0]
            if record.get("context_length"):
                return int(record["context_length"])
            return int(record["meta"]["n_ctx"])
        except Exception:  # noqa: BLE001 - best-effort only, any failure means "unknown"
            return None


def resolve_context_size(llm_client: LlmClient, config: LlmConfig | None = None) -> int:
    """Manual LLM_CONTEXT_SIZE (config.context_size) wins if set; otherwise
    best-effort auto-detect from the server; otherwise DEFAULT_CONTEXT_SIZE.
    Test doubles without detect_context_size (e.g. ScriptedLlmClient) just
    skip straight to the fallback.
    """
    if config is not None and config.context_size:
        return config.context_size

    detect = getattr(llm_client, "detect_context_size", None)
    if callable(detect):
        detected = detect()
        if detected:
            return detected

    return DEFAULT_CONTEXT_SIZE
