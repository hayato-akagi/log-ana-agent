from __future__ import annotations

import json


class ScriptedLlmClient:
    """Test double for agent.llm_client.LlmClient: returns canned JSON responses in order.

    A scripted entry may also be an Exception instance, which is raised instead
    of returned (used to simulate LlmProtocolError, e.g. context overflow).
    """

    def __init__(self, responses: list[dict]):
        self._responses = list(responses)
        self.call_count = 0
        self.received_messages: list[list[dict]] = []
        # フェーズごとに文法が変わる（連鎖構築では finish が載らない等）ため、
        # 何が送られたかを見られるようにしておく。
        self.grammars: list[str] = []
        # 結論や連鎖をまとめて書かせる呼び出しには、行動1回分より大きい出力予算が
        # 要る（足りないとJSONが途中で切れる）。呼び出しごとに見られるようにしておく。
        self.max_tokens: list[int] = []

    def complete_json(self, messages: list[dict], grammar: str, max_tokens: int = 512) -> tuple[dict, dict, str]:
        if self.call_count >= len(self._responses):
            raise AssertionError("ScriptedLlmClient ran out of scripted responses")
        response = self._responses[self.call_count]
        self.call_count += 1
        # Snapshot: when the history is short enough not to be windowed, the loop
        # hands over its own live message list, which keeps growing afterwards.
        self.received_messages.append(list(messages))
        self.grammars.append(grammar)
        self.max_tokens.append(max_tokens)

        if isinstance(response, Exception):
            raise response

        payload = {
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "grammar": grammar,
        }
        raw_response = json.dumps(response, ensure_ascii=False)
        return response, payload, raw_response
