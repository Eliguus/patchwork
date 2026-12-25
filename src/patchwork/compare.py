"""``patchwork compare``: did the change help, or was it luck?"""

from __future__ import annotations

import json
import math
from dataclasses import replace

from .analysis import MDE_NOTE, Plan, agent_table, evidence_scope, pair
from .budget import execution_budget
from .config import Experiment
from .stats import power, repeats_needed
from .store import Store

FAMILIAR = {"resolved": ("resolve rate", 100, " points"), "tokens": ("tokens per run", 1, ""),
            "seconds": ("minutes per run", 1 / 60, ""), "steps": ("steps per run", 1, "")}


def only(exp: Experiment, a: str, b: str) -> Experiment:
    """The experiment reduced to two agents."""
    if a == b:
        raise ValueError("choose two different agents")
    return replace(exp, agents=(exp.agent(a), exp.agent(b)))


def advice(tasks: int, repeats: int, gain: float, baseline: float, spread: float,
           minutes: float | None, hours_per_day: float, alpha: float = 0.05,
           disk_gb: float | None = None) -> str:
    """Explain how likely the planned comparison is to see an effect, and what it costs."""
    budget = execution_budget(tasks, 2, repeats, minutes, hours_per_day, disk_gb)
    kw = dict(tasks=tasks, baseline=baseline, spread=spread, design="pair", alpha=alpha)
    chance = power(gain, repeats=repeats, **kw)
    need = repeats_needed(gain, **kw)
    lines = [
        budget,
        f"Chance of detecting a {gain * 100:+.0f} point change: {chance:.0%} "
        f"(assumes a {baseline:.0%} baseline and difficulty spread {spread:g}).",
        f"For an 80% chance: {need} repeat(s), {2 * tasks * need} runs." if need else
        "Even 32 repeats do not give an 80% chance. More tasks are needed."]
    return "\n".join(lines)


def verdict_text(store: Store, name: str, a: str, b: str, plan: Plan) -> str:
    """The answer, with its interval and the smallest effect the data could show."""
    row = store.db.execute("SELECT provenance FROM experiments WHERE name=?", (name,)).fetchone()
    if row is not None and evidence_scope(name, json.loads(row[0])) == "development":
        lines = ["Development data only: feasibility or tuning runs, not a main/holdout result."]
        for agent in agent_table(store, name):
            lines.append(f"  {agent['agent']}: {agent['resolved']} of {agent['runs']} resolved "
                         "(descriptive only).")
        return "\n".join(lines)
    effects = pair(store, name, a, b, plan)
    e = effects[plan.primary]
    lines = [f"{b} compared with {a}: {e.verdict(plan.alpha).upper()}"]
    for outcome, x in effects.items():
        label, scale, unit = FAMILIAR[outcome]
        digits = 0 if outcome == "tokens" else 1
        lines.append(
            f"  {label}: {x.estimate * scale:+,.{digits}f}{unit} "
            f"({1 - plan.alpha:.0%} interval {x.low * scale:+,.{digits}f} to "
            f"{x.high * scale:+,.{digits}f}), p = {x.p:.3f}")
    lines.append("  smallest detectable change in resolve rate: " + (
        "unknown, the tasks showed no variation" if math.isnan(e.mde)
        else f"about {e.mde * 100:.0f} points (approximate, 80% power)"))
    lines.append("  " + MDE_NOTE)
    if e.verdict(plan.alpha) == "cannot tell":
        lines.append("  This does not show that the agents are equal.")
    return "\n".join(lines)
