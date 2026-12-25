"""The loop, its limits, context handling and overflow, all with recorded replies."""

import json

import pytest

from patchwork.agent import REPEATED, TOO_LATE, budget_note, run_agent
from patchwork.config import AgentConfig, Limits, ModelSettings
from patchwork.context import KEEP_RECENT, MARK, fit
from patchwork.model import ContextOverflow, LlamaServer, ReplayModel, WallClockLimit
from patchwork.sandbox import InfraError

LS = {"calls": [{"name": "bash", "args": {"command": "ls"}}]}
SUBMIT = {"calls": [{"name": "submit"}]}


def go(memory, replies, factors="", context=16_384, clock=None, answers=None, **limits):
    events = []
    config = AgentConfig("x", factors, limits=Limits(**limits))
    kw = {"clock": clock} if clock else {}
    out = run_agent(config, ReplayModel(replies, context), memory({}, answers), "issue",
                    record=events.append, **kw)
    return out, events


def test_submit_ends_the_run_and_later_calls_are_ignored(memory):
    both = {"calls": [{"name": "submit"}, {"name": "bash", "args": {"command": "rm x"}}]}
    out, events = go(memory, [LS, both, LS])
    assert (out.status, out.steps) == ("submitted", 2)
    assert len(events[-2]["calls"]) == 1 and events[-1]["status"] == "submitted"
    assert out.tokens > 0


def test_step_token_and_wall_limits(memory):
    assert go(memory, [LS] * 9, max_steps=3)[0].status == "limit_steps"
    assert go(memory, [LS] * 9, max_tokens=1)[0].steps == 1
    assert go(memory, [LS] * 9, max_tokens=1)[0].status == "limit_tokens"
    ticks = iter(range(0, 10_000, 100))
    out, _ = go(memory, [LS] * 9, clock=lambda: next(ticks), max_wall_seconds=250)
    assert out.status == "limit_wall"


def test_a_reply_after_the_deadline_cannot_submit(memory):
    ticks = iter([0, 0, 2, 2])
    out, events = go(memory, [SUBMIT], clock=lambda: next(ticks), max_wall_seconds=1)
    assert out.status == "limit_wall" and out.tokens > 0
    assert all(event["type"] != "step" for event in events)


def test_expired_model_deadline_never_makes_a_request(monkeypatch):
    model = LlamaServer(ModelSettings())
    model.set_deadline(2)
    monkeypatch.setattr("patchwork.model.time.monotonic", lambda: 3)
    with pytest.raises(WallClockLimit):
        model._call("/props")


def test_model_request_timeout_uses_the_remaining_agent_budget(monkeypatch):
    model = LlamaServer(ModelSettings())
    model.set_deadline(2)
    ticks = iter([1, 3])
    monkeypatch.setattr("patchwork.model.time.monotonic", lambda: next(ticks))

    def stalled(request, timeout):
        assert timeout == 1
        raise TimeoutError("deadline")

    monkeypatch.setattr("patchwork.model.urllib.request.urlopen", stalled)
    with pytest.raises(WallClockLimit):
        model._call("/props")


def test_reply_without_tool_call_is_counted_and_answered(memory):
    out, _ = go(memory, [{"content": "hm"}, SUBMIT])
    assert out.status == "submitted" and out.bad_calls == 1


def test_overflow_is_loud_without_d_and_avoided_with_d(memory):
    replies, answers = [LS] * 12 + [SUBMIT], {"ls": "word " * 600}
    kw = dict(context=9000, answers=answers)
    assert go(memory, replies, **kw)[0].status == "limit_context"
    assert go(memory, replies, factors="ad", **kw)[0].status == "submitted"


def test_fit_keeps_recent_output_and_the_issue():
    messages = [{"role": "user", "content": "issue " * 100}]
    messages += [{"role": "tool", "content": "x" * 4000} for _ in range(10)]
    fit(messages, lambda: sum(len(m["content"]) for m in messages) // 4, 8000)
    assert messages[0]["content"] == "issue " * 100
    assert all(len(m["content"]) == 4000 for m in messages[-KEEP_RECENT:])
    assert messages[1]["content"].endswith(MARK)


class FakeServer(LlamaServer):
    """A llama-server whose tokenizer returns one token per word."""

    def __init__(self, words, seen=None, n_ctx=4096):
        super().__init__(ModelSettings(context_length=4096, max_completion_tokens=1000))
        self.words, self.seen, self.n_ctx, self.paths = words, seen or words, n_ctx, []

    def _call(self, path, body=None, timeout=0):
        self.paths.append(path)
        return {"/props": {"default_generation_settings": {"n_ctx": self.n_ctx},
                           "model_path": "C:\\m\\real.gguf"},
                "/apply-template": {"prompt": "w " * self.words},
                "/tokenize": {"tokens": [0] * self.words},
                "/v1/chat/completions": {
                    "usage": {"prompt_tokens": self.seen, "completion_tokens": 5},
                    "choices": [{"message": {"content": "hi"}}]}}[path]


def test_server_overflow_fails_before_the_call():
    server = FakeServer(3097)
    with pytest.raises(ContextOverflow):
        server.complete([], [], 0)
    assert "/v1/chat/completions" not in server.paths
    assert FakeServer(3096).complete([], [], 0).content == "hi"


def test_silent_truncation_and_wrong_context_are_detected():
    with pytest.raises(InfraError, match="saw 2000 of 3000"):
        FakeServer(3000, seen=2000).complete([], [], 0)
    with pytest.raises(InfraError, match="context is 2048"):
        FakeServer(1, n_ctx=2048).verify()


def test_wrong_model_is_detected():
    server = FakeServer(1)
    server.s = ModelSettings(context_length=4096, name="real")
    server.verify()
    server.s = ModelSettings(context_length=4096, name="other")
    with pytest.raises(InfraError, match="server runs 'real'"):
        server.verify()


def test_every_step_shows_the_budget_and_the_last_ones_ask_to_finish():
    assert budget_note(5, 40) == "\n[step 5 of 40]"
    assert "call submit now" not in budget_note(29, 40)
    assert "Only 10 left" in budget_note(30, 40)
    assert "Half of your steps" in budget_note(20, 40)


def test_a_repeated_call_with_the_same_result_is_pointed_out(memory):
    _, events = go(memory, [LS, LS, LS, SUBMIT], answers={"ls": "a.py"})
    outputs = [e["calls"][0]["output"] for e in events if e["type"] == "step"]
    assert [REPEATED in o for o in outputs] == [False, True, True, False]


def test_a_cut_off_call_is_the_agents_error_and_leaves_a_readable_history(memory):
    class Strict(ReplayModel):
        """Like the real server: refuses a history with broken tool calls."""

        def complete(self, messages, tools, seed):
            for m in messages:
                for call in m.get("tool_calls", []):
                    json.loads(call["function"]["arguments"])
            return super().complete(messages, tools, seed)

    model = Strict([LS, SUBMIT], 16_384)
    first = model.complete([], [], 0)
    first.tool_calls[0]["function"]["arguments"] = '{"command": "cat > x'
    replies = iter([first])
    original = model.complete
    model.complete = lambda *a: next(replies, None) or original(*a)
    out = run_agent(AgentConfig("x"), model, memory({}), "issue")
    assert out.status == "submitted" and out.bad_calls == 1


def test_the_last_steps_only_allow_editing_and_submitting(memory):
    out, events = go(memory, [LS] * 4 + [SUBMIT], max_steps=5, answers={"ls": "a.py"})
    outputs = [e["calls"][0]["output"] for e in events if e["type"] == "step"]
    assert [TOO_LATE in o for o in outputs] == [False, False, True, True, False]
    assert out.status == "submitted"
