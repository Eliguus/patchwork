"""The agent loop: ask the model, run its tool calls, repeat until it submits or hits a limit."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import AgentConfig, prompt_text
from .context import fit
from .model import ContextOverflow, Model
from .sandbox import Sandbox
from .tools import Toolbox

NO_CALL = "Your reply had no tool call. Call a tool, or call submit if you are done."


@dataclass
class Outcome:
    """How a run ended. Only ``submitted`` runs can count as resolved."""

    status: str  # submitted, limit_steps, limit_tokens, limit_wall, limit_context, agent_error
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    bad_calls: int = 0

    @property
    def tokens(self) -> int:
        """All tokens processed and generated."""
        return self.prompt_tokens + self.completion_tokens


def first_messages(issue: str, interface: str = "") -> list[dict[str, Any]]:
    """The opening prompt. ``interface`` names what hidden tests import, when the task gives it."""
    text = f"Fix this issue:\n\n<issue>\n{issue.strip()}\n</issue>"
    if interface.strip():
        text += f"\n\nThe fix must provide this interface:\n\n{interface.strip()}"
    return [{"role": "system", "content": prompt_text("system")},
            {"role": "user", "content": text}]


def run_agent(config: AgentConfig, model: Model, sandbox: Sandbox, issue: str,
              interface: str = "", seed: int = 0,
              record: Callable[[dict[str, Any]], None] = lambda _: None,
              clock: Callable[[], float] = time.monotonic) -> Outcome:
    """Run one trajectory. ``record`` receives each step as soon as it is finished."""
    tools, limits, out = Toolbox(config, sandbox), config.limits, Outcome("limit_steps")
    messages, started = first_messages(issue, interface), clock()
    record({"type": "start", "messages": messages, "tools": tools.schemas})
    usable = model.context_length - model.max_completion_tokens

    while out.steps < limits.max_steps:
        if clock() - started > limits.max_wall_seconds:
            out.status = "limit_wall"
            break
        if out.tokens >= limits.max_tokens:
            out.status = "limit_tokens"
            break
        if config.has("d"):
            fit(messages, lambda: model.count(messages, tools.schemas), usable)
        try:
            reply = model.complete(messages, tools.schemas, seed + out.steps)
        except ContextOverflow:
            out.status = "limit_context"
            break
        out.steps += 1
        out.prompt_tokens += reply.prompt_tokens
        out.completion_tokens += reply.completion_tokens
        assistant: dict[str, Any] = {"role": "assistant", "content": reply.content}
        if reply.tool_calls:
            assistant["tool_calls"] = reply.tool_calls
        messages.append(assistant)

        results = []
        for call in reply.tool_calls:
            name = call["function"]["name"]
            output, ok = tools.call(name, call["function"]["arguments"])
            out.bad_calls += not ok
            results.append({"name": name, "arguments": call["function"]["arguments"],
                            "output": output, "ok": ok})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
            if tools.submitted:
                break
        if not reply.tool_calls:
            out.bad_calls += 1
            messages.append({"role": "user", "content": NO_CALL})
        record({"type": "step", "n": out.steps, "content": reply.content, "calls": results,
                "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens,
                "elapsed": round(clock() - started, 2)})
        if tools.submitted:
            out.status = "submitted"
            break

    out.seconds = clock() - started
    record({"type": "end", "status": out.status, "seconds": round(out.seconds, 2)})
    return out
