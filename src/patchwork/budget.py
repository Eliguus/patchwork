"""Execution planning with explicit unknowns; these are budgets, never results."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, timedelta


def execution_budget(tasks: int, agents: int, repeats: int, minutes: float | None,
                     hours_per_day: float, disk_gb: float | None = None,
                     today: date | None = None) -> str:
    """Format a conditional budget from measured inputs and a daily capacity.

    The finish date allows the calculated number of daily work sessions from today.
    Image downloads and setup are outside the trajectory time unless measured there.
    """
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1
           for v in (tasks, agents, repeats)):
        raise ValueError("tasks, agents and repeats must be positive integers")
    if not math.isfinite(hours_per_day) or not 0 < hours_per_day <= 24:
        raise ValueError("hours per day must be finite and between 0 and 24")
    for name, value in (("minutes per run", minutes), ("disk GB", disk_gb)):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive and finite when supplied")
    runs = tasks * agents * repeats
    lines = [f"Plan: {tasks} tasks x {agents} agents x {repeats} repeat(s) = {runs} runs."]
    if minutes is None:
        lines += ["Measured minutes per run: TBD (--minutes).",
                  "Total trajectory hours: TBD. Planning finish date (UTC): TBD."]
    else:
        hours = runs * minutes / 60
        days = math.ceil(hours / hours_per_day)
        finish = (today or datetime.now(UTC).date()) + timedelta(days=days)
        lines += [f"Time: {hours:.1f} hours at {minutes:g} measured minutes per run, or "
                  f"{days} day(s) at {hours_per_day:g} h/day.",
                  f"Planning finish date (UTC): {finish.isoformat()} "
                  "(daily capacity assumption; excludes unmeasured setup)."]
    lines.append("Measured peak disk needed: " + (
        "TBD (--disk-gb)." if disk_gb is None else f"{disk_gb:g} GiB."))
    return "\n".join(lines)
