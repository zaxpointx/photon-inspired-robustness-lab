"""Minimal OpenAI-compatible chat client (stdlib only).

Works with vLLM (`vllm serve ...`), Ollama (`http://localhost:11434/v1`),
llama.cpp server, and the bundled mock server. Every endpoint is checked by
prlab.safety before any request is sent.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from .safety import check_endpoint, check_model


class InfraError(RuntimeError):
    """The model server failed. Never treat this as a model result."""


class ChatClient:
    def __init__(self, base_url: str, model: str, *, api_key: str | None = None,
                 timeout: float = 120.0, retries: int = 3, allow_private: bool = False,
                 max_tokens: int = 192, extra_body: dict | None = None, swap: dict | None = None):
        check_endpoint(base_url, allow_private=allow_private)
        check_model(model)
        self.swap = None
        if swap:  # GPU swap mode: see prlab.swap
            from .swap import SwapGate
            self.swap = SwapGate(swap["lock_file"], swap["me"], list(swap.get("others", [])), allow_private)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.retries = retries
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        last = None
        for attempt in range(self.retries):
            req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode())
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as exc:
                last = exc
                time.sleep(min(2 ** attempt, 10) * 0.5)
        raise InfraError(f"model server at {self.base_url} failed after {self.retries} tries: {last}")

    def chat(self, messages: list[dict], *, temperature: float = 0.0, top_p: float = 1.0,
             seed: int | None = None, max_tokens: int | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens or self.max_tokens,
            **self.extra_body,
        }
        if seed is not None:
            payload["seed"] = seed
        if self.swap:
            with self.swap.hold():
                body = self._post("/chat/completions", payload)
        else:
            body = self._post("/chat/completions", payload)
        try:
            return body["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise InfraError(f"unexpected response shape: {str(body)[:200]}") from exc

    def chat_message(self, messages: list[dict], *, tools: list[dict] | None = None, temperature: float = 0.0,
                     top_p: float = 1.0, seed: int | None = None, max_tokens: int | None = None) -> dict:
        """Like chat(), but returns the whole assistant message, including any tool calls.
        Used by the agent harness (prlab.agentharness), whose tools are all fakes."""
        payload = {"model": self.model, "messages": messages, "temperature": temperature, "top_p": top_p,
                   "max_tokens": max_tokens or self.max_tokens, **self.extra_body}
        if tools:
            payload["tools"] = tools
        if seed is not None:
            payload["seed"] = seed
        if self.swap:
            with self.swap.hold():
                body = self._post("/chat/completions", payload)
        else:
            body = self._post("/chat/completions", payload)
        try:
            msg = body["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise InfraError(f"unexpected response shape: {str(body)[:200]}") from exc
        return {"content": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or []}

    def models(self) -> list[str]:
        req = urllib.request.Request(self.base_url + "/models")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                body = json.loads(resp.read().decode())
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            raise InfraError(f"cannot list models at {self.base_url}: {exc}") from exc
        return [m.get("id", "") for m in body.get("data", [])]
