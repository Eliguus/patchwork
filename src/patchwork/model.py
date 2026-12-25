"""Model access: a local llama.cpp server, or recorded responses for tests and the demo."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .config import ModelSettings
from .sandbox import InfraError


class ContextOverflow(Exception):
    """The prompt does not fit. Raised before the call, so nothing is silently cut off."""


class WallClockLimit(Exception):
    """The agent's deadline expired while counting tokens or waiting on a model."""


@dataclass
class Reply:
    """One model response."""

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Model(Protocol):
    """What the agent loop needs from a model."""

    context_length: int
    max_completion_tokens: int

    def count(self, messages: list[dict], tools: list[dict]) -> int: ...
    def complete(self, messages: list[dict], tools: list[dict], seed: int) -> Reply: ...


def check_fits(tokens: int, model: Model) -> None:
    """Fail loudly when prompt plus reply would exceed the context."""
    if tokens + model.max_completion_tokens > model.context_length:
        raise ContextOverflow(
            f"{tokens} prompt tokens + {model.max_completion_tokens} for the reply exceed "
            f"the context of {model.context_length}")


class LlamaServer:
    """Client for llama.cpp's ``llama-server``."""

    def __init__(self, settings: ModelSettings):
        self.s = settings
        self.context_length = settings.context_length
        self.max_completion_tokens = settings.max_completion_tokens
        self.deadline: float | None = None

    def set_deadline(self, deadline: float) -> None:
        """Bound every model HTTP operation by the agent's absolute monotonic deadline."""
        self.deadline = deadline

    def _call(self, path: str, body: dict | None = None, timeout: int = 900) -> Any:
        if self.deadline is not None:
            remaining = self.deadline - time.monotonic()
            if remaining <= 0:
                raise WallClockLimit("agent deadline expired before the model request")
            timeout = min(timeout, remaining)
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.s.url + path, data,
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            raise InfraError(f"model server {path}: {e.code} {e.read()[:300]!r}") from e
        except (OSError, json.JSONDecodeError) as e:
            if self.deadline is not None and time.monotonic() >= self.deadline:
                raise WallClockLimit("agent deadline expired during the model request") from e
            raise InfraError(f"model server {path}: {e}") from e

    def _body(self, messages: list[dict], tools: list[dict]) -> dict[str, Any]:
        return {"messages": messages, "tools": tools,
                "chat_template_kwargs": {"enable_thinking": self.s.thinking}}

    def verify(self) -> dict[str, Any]:
        """Check that the server really has the context length the config claims."""
        props = self._call("/props", timeout=20)
        actual = props.get("default_generation_settings", {}).get("n_ctx")
        if actual != self.s.context_length:
            raise InfraError(f"server context is {actual}, config says {self.s.context_length}")
        loaded = re.split(r"[\\/]", props.get("model_path", ""))[-1].removesuffix(".gguf")
        if self.s.name and loaded != self.s.name:
            raise InfraError(f"server runs {loaded!r}, config says {self.s.name!r}")
        build = props.get("build_info", "")
        if self.s.server_version and build != self.s.server_version:
            raise InfraError(f"server is {build!r}, config says {self.s.server_version!r}")
        return props

    def count(self, messages: list[dict], tools: list[dict]) -> int:
        """Exact prompt length: the server's own template and tokenizer."""
        prompt = self._call("/apply-template", self._body(messages, tools))["prompt"]
        body = {"content": prompt, "add_special": True, "parse_special": True}
        return len(self._call("/tokenize", body)["tokens"])

    def complete(self, messages: list[dict], tools: list[dict], seed: int) -> Reply:
        """Get one reply, checking length before the call and truncation after it."""
        expected = self.count(messages, tools)
        check_fits(expected, self)
        r = self._call("/v1/chat/completions", {
            **self._body(messages, tools), "max_tokens": self.max_completion_tokens,
            "temperature": self.s.temperature, "top_p": self.s.top_p,
            "top_k": self.s.top_k, "min_p": self.s.min_p, "seed": seed,
            "cache_prompt": True})
        used = r["usage"]
        if used["prompt_tokens"] < expected - 8:
            raise InfraError(f"server saw {used['prompt_tokens']} of {expected} prompt tokens")
        message = r["choices"][0]["message"]
        return Reply(message.get("content") or "", message.get("tool_calls") or [],
                     used["prompt_tokens"], used["completion_tokens"])


class ReplayModel:
    """Plays back recorded replies. Token counts are a rough stand-in, not a measurement."""

    def __init__(self, replies: list[dict[str, Any]], context_length: int = 16_384,
                 max_completion_tokens: int = 2048):
        self.replies = list(replies)
        self.context_length = context_length
        self.max_completion_tokens = max_completion_tokens
        self.position = 0

    def count(self, messages: list[dict], tools: list[dict]) -> int:
        """About four characters per token."""
        return len(json.dumps([messages, tools])) // 4

    def complete(self, messages: list[dict], tools: list[dict], seed: int) -> Reply:
        """Return the next recorded reply."""
        tokens = self.count(messages, tools)
        check_fits(tokens, self)
        if self.position >= len(self.replies):
            raise InfraError("the recording has no more replies")
        r = self.replies[self.position]
        self.position += 1
        calls = [{"id": f"call_{self.position}_{i}", "type": "function",
                  "function": {"name": c["name"], "arguments": json.dumps(c.get("args", {}))}}
                 for i, c in enumerate(r.get("calls", []))]
        return Reply(r.get("content", ""), calls, tokens, len(json.dumps(r)) // 4)


def make_model(settings: ModelSettings, task_id: str, agent: str) -> Model:
    """Create the model a configuration asks for."""
    if settings.kind == "llama-server":
        server = LlamaServer(settings)
        server.verify()
        return server
    if settings.kind == "replay":
        import yaml

        recorded = yaml.safe_load(Path(settings.replay_file).read_text(encoding="utf-8"))
        return ReplayModel(recorded[task_id][agent], settings.context_length,
                           settings.max_completion_tokens)
    raise ValueError(f"unknown model kind {settings.kind!r}")
