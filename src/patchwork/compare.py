"""``patchwork compare``: did the change help, or was it luck?"""

from __future__ import annotations

import math
from dataclasses import replace

from .analysis import Plan, pair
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
           minutes: float | None, hours_per_day: float, alpha: float = 0.05) -> str:
    """Explain how likely the planned comparison is to see an effect, and what it costs."""
    kw = dict(tasks=tasks, baseline=baseline, spread=spread, design="pair", alpha=alpha)
    chance = power(gain, repeats=repeats, **kw)
    need = repeats_needed(gain, **kw)
    runs = 2 * tasks * repeats
    lines = [
        f"Plan: {tasks} tasks x 2 agents x {repeats} repeat(s) = {runs} runs.",
        f"Chance of detecting a {gain * 100:+.0f} point change: {chance:.0%} "
        f"(assumes a {baseline:.0%} baseline and difficulty spread {spread:g}).",
        f"For an 80% chance: {need} repeat(s), {2 * tasks * need} runs." if need else
        "Even 32 repeats do not give an 80% chance. More tasks are needed."]
    if minutes is None:
        lines.append("Time: unknown until minutes per run are measured (--minutes).")
    else:
        hours = runs * minutes / 60
        lines.append(f"Time: {hours:.1f} hours at {minutes:g} minutes per run, or "
                     f"{math.ceil(hours / hours_per_day)} day(s) at {hours_per_day:g} h/day.")
    return "\n".join(lines)


def verdict_text(store: Store, name: str, a: str, b: str, plan: Plan) -> str:
    """The answer, with its interval and the smallest effect the data could show."""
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
        else f"about {e.mde * 100:.0f} points (80% power)"))
    if e.verdict(plan.alpha) == "cannot tell":
        lines.append("  This does not show that the agents are equal.")
    return "\n".join(lines)
