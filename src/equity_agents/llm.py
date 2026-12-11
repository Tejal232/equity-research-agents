"""LLM client abstraction with honest token accounting.

``OllamaChatClient`` talks to a local Ollama server (free, CPU, $0). Tests and
demos use ``ScriptedLlm`` for deterministic runs without a model. The
:class:`LlmClient` protocol is the seam for any future swap (Bedrock, vLLM)
without touching agents or the orchestrator.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Protocol, Sequence

import httpx

from equity_agents.config import get_settings


class LlmError(RuntimeError):
    """Transport or server failure while completing a prompt."""


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass(frozen=True)
class LlmUsage:
    prompt_tokens: int
    completion_tokens: int

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True)
class LlmResponse:
    text: str
    usage: LlmUsage
    model: str


def estimate_tokens(text: str) -> int:
    """Cheap pre-flight token estimate (~4 chars/token) for budget reservation.

    Real counts from the server always replace this estimate after the call.
    """
    return max(1, len(text) // 4)


class LlmClient(Protocol):
    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LlmResponse:
        """Return one assistant message plus authoritative usage counts."""
        ...


class OllamaChatClient:
    """Ollama ``/api/chat`` (non-streaming). Requires a running local server."""

    def __init__(
        self,
        base_url: str | None = None,
        default_model: str | None = None,
        timeout_s: float = 600.0,
        client: httpx.Client | None = None,
    ) -> None:
        settings = get_settings()
        self._base = (base_url or settings.ollama_base_url).rstrip("/")
        self._model = default_model or settings.chat_model
        self._client = client or httpx.Client(timeout=timeout_s)

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LlmResponse:
        chosen = model or self._model
        payload: dict = {
            "model": chosen,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if json_mode:
            payload["format"] = "json"
        try:
            resp = self._client.post(f"{self._base}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:  # network/timeout/HTTP status
            raise LlmError(f"ollama request failed: {exc}") from exc
        text = data.get("message", {}).get("content", "")
        prompt_tokens = int(data.get("prompt_eval_count") or 0) or sum(
            estimate_tokens(m.content) for m in messages
        )
        completion_tokens = int(data.get("eval_count") or 0) or estimate_tokens(text)
        return LlmResponse(
            text=text,
            usage=LlmUsage(prompt_tokens, completion_tokens),
            model=chosen,
        )


class ScriptedLlm:
    """Deterministic stand-in for tests, demos, and CI (no model required).

    Pops canned texts in order; repeats the last entry when exhausted so a
    partially scripted run still terminates.
    """

    def __init__(self, responses: Sequence[str], model: str = "scripted") -> None:
        if not responses:
            raise ValueError("ScriptedLlm needs at least one response")
        self._responses = deque(responses)
        self._model = model
        self.calls: list[Sequence[ChatMessage]] = []

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LlmResponse:
        self.calls.append(messages)
        text = self._responses.popleft() if len(self._responses) > 1 else self._responses[0]
        prompt_tokens = sum(estimate_tokens(m.content) for m in messages)
        return LlmResponse(
            text=text,
            usage=LlmUsage(prompt_tokens, estimate_tokens(text)),
            model=model or self._model,
        )
