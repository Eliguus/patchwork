"""The agent loop: ask the model, run its tool calls, repeat until it submits or hits a limit."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .config import AgentConfig, prompt_text
from .context import fit
from .model import ContextOverflow, Model, WallClockLimit
from .sandbox import Sandbox
from .tools import Toolbox

NO_CALL = "Your reply had no tool call. Call a tool, or call submit if you are done."
REPEATED = ("\n[You already made this exact call and got the same result. "
            "Do something different.]")
LAST_STEPS = 10  # from here on, the step counter also asks the model to finish
FINAL_STEPS = 3  # in these, only editing and submitting still work
FINISHING = ("edit_file", "submit")
TOO_LATE = "Not run. In the last steps only edit_file and submit work. Call submit now."


def budget_note(step: int, max_steps: int) -> str:
    """Tells the model how many steps are left. The same in every configuration."""
    left = max_steps - step
    note = f"\n[step {step} of {max_steps}]"
    if step == max_steps // 2:
        note += (" Half of your steps are gone. If you have not changed any code yet, "
                 "edit the most likely place now.")
    if left <= LAST_STEPS:
        note += (f" Only {left} left. If your change is in place, call submit now. "
                 "If not, make it now. Work that is not submitted counts for nothing.")
    return note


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


def readable(call: dict[str, Any]) -> dict[str, Any]:
    """A tool call that the server can read back.

    A call cut off by the token limit is not valid JSON, and the server refuses a conversation
    that contains one. That is the agent's mistake, so it must not look like a server failure.
    """
    arguments = call["function"]["arguments"]
    try:
        valid = isinstance(arguments, dict) or isinstance(json.loads(arguments or "{}"), dict)
    except json.JSONDecodeError:
        valid = False
    return call if valid else {**call, "function": {**call["function"], "arguments": "{}"}}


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
    if set_deadline := getattr(model, "set_deadline", None):
        set_deadline(started + limits.max_wall_seconds)
    record({"type": "start", "messages": messages, "tools": tools.schemas})
    usable = model.context_length - model.max_completion_tokens
    seen: dict[tuple[str, str], str] = {}

    while out.steps < limits.max_steps:
        if clock() - started > limits.max_wall_seconds:
            out.status = "limit_wall"
            break
        if out.tokens >= limits.max_tokens:
            out.status = "limit_tokens"
            break
        try:
            if config.has("d"):
                fit(messages, lambda: model.count(messages, tools.schemas), usable)
            reply = model.complete(messages, tools.schemas, seed + out.steps)
        except WallClockLimit:
            out.status = "limit_wall"
            break
        except ContextOverflow:
            out.status = "limit_context"
            break
        out.steps += 1
        out.prompt_tokens += reply.prompt_tokens
        out.completion_tokens += reply.completion_tokens
        if clock() - started >= limits.max_wall_seconds:
            out.status = "limit_wall"
            break
        assistant: dict[str, Any] = {"role": "assistant", "content": reply.content}
        if reply.tool_calls:
            assistant["tool_calls"] = [readable(c) for c in reply.tool_calls]
        messages.append(assistant)

        results = []
        for call in reply.tool_calls:
            if clock() - started >= limits.max_wall_seconds:
                out.status = "limit_wall"
                break
            name = call["function"]["name"]
            if out.steps > limits.max_steps - FINAL_STEPS and name not in FINISHING:
                output, ok = TOO_LATE, True
            else:
                output, ok = tools.call(name, call["function"]["arguments"])
            out.bad_calls += not ok
            key = (name, str(call["function"]["arguments"]))
            if seen.get(key) == output:
                output += REPEATED
            else:
                seen[key] = output
            results.append({"name": name, "arguments": call["function"]["arguments"],
                            "output": output, "ok": ok})
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
            if tools.submitted:
                break
        if not reply.tool_calls:
            out.bad_calls += 1
            messages.append({"role": "user", "content": NO_CALL})
        messages[-1]["content"] += budget_note(out.steps, limits.max_steps)
        record({"type": "step", "n": out.steps, "content": reply.content, "calls": results,
                "prompt_tokens": reply.prompt_tokens,
                "completion_tokens": reply.completion_tokens,
                "elapsed": round(clock() - started, 2)})
        if out.status == "limit_wall" or clock() - started >= limits.max_wall_seconds:
            out.status = "limit_wall"
            break
        if tools.submitted:
            out.status = "submitted"
            break

    out.seconds = clock() - started
    record({"type": "end", "status": out.status, "seconds": round(out.seconds, 2)})
    return out
