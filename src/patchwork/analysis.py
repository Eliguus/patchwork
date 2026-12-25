"""Turns stored runs into tables of effects. The only source of reported numbers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .config import FACTORIAL_CELLS, FACTORS, digest
from .stats import Effect, compare_pair, factorial_effects
from .store import Store

OUTCOMES = {"resolved": True, "tokens": False, "seconds": False, "steps": False}
MDE_NOTE = ("Detectable effects are paired-t approximations at 80% power, not calibrated to "
            "the permutation test or Holm correction; they can be optimistic with few tasks.")


@dataclass(frozen=True)
class Plan:
    """The analysis plan, fixed before the first run of the main experiment."""

    alpha: float
    bootstrap_draws: int
    seed: int
    primary: str
    secondary: tuple[str, ...]
    notes: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> Plan:
        """Read ``analysis_plan.yaml``."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        unknown = {raw["primary"], *raw["secondary"]} - set(OUTCOMES)
        if unknown:
            raise ValueError(f"unknown outcomes in the plan: {unknown}")
        return cls(raw["alpha"], raw["bootstrap_draws"], raw["seed"], raw["primary"],
                   tuple(raw["secondary"]), raw.get("notes", {}))


def outcome_array(store: Store, name: str, outcome: str,
                  agents: list[str]) -> tuple[np.ndarray, list[str]]:
    """Values with shape (tasks, agents, repeats). Missing runs are NaN."""
    rows = store.runs(name, only_done=False)
    if not rows:
        raise ValueError(f"no experiment called {name!r}")
    tasks = sorted({r["task"] for r in rows})
    y = np.full((len(tasks), len(agents), 1 + max(r["repeat"] for r in rows)), np.nan)
    for r in rows:
        if r["state"] == "done" and r["agent"] in agents:
            value = r[outcome]
            y[tasks.index(r["task"]), agents.index(r["agent"]), r["repeat"]] = (
                np.nan if value is None else value)
    return y, tasks


def agent_table(store: Store, name: str) -> list[dict[str, Any]]:
    """One descriptive row per agent."""
    table = []
    rows = store.runs(name)
    for agent in dict.fromkeys(r["agent"] for r in sorted(rows, key=lambda r: r["agent"])):
        mine = [r for r in rows if r["agent"] == agent]
        solved = sum(r["resolved"] for r in mine)
        coverage = {key: sum(r[key] is not None for r in mine)
                    for key in ("tokens", "seconds", "bad_calls")}
        totals = {key: sum(r[key] for r in mine) if count == len(mine) else None
                  for key, count in coverage.items()}
        tokens, seconds = totals["tokens"], totals["seconds"]
        reasons: dict[str, int] = {}
        for r in mine:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        table.append({
            "agent": agent, "runs": len(mine), "resolved": solved,
            "rate": solved / len(mine),
            "tokens_per_run": tokens / len(mine) if tokens is not None else None,
            "tokens_per_resolved": tokens / solved if solved and tokens is not None else None,
            "minutes_per_run": seconds / len(mine) / 60 if seconds is not None else None,
            "bad_calls": totals["bad_calls"], "measurement_coverage": coverage,
            "reasons": reasons})
    return table


def factorial(store: Store, name: str, plan: Plan) -> dict[str, list[Effect]]:
    """Main effects for each planned outcome. Agents must be the eight factorial cells."""
    configs = {r["agent"]: json.loads(r["body"]) for r in store.db.execute(
        "SELECT DISTINCT runs.agent, configs.body FROM runs JOIN configs ON config_hash=hash "
        "WHERE experiment=?", (name,))}
    by_cell = {"".join(sorted(c["factors"])): a for a, c in configs.items()}
    if set(by_cell) != set(FACTORIAL_CELLS) or len(configs) != len(FACTORIAL_CELLS):
        raise ValueError(f"{name!r} is not the eight-cell factorial; it has {sorted(configs)}")
    agents = [by_cell[c] for c in FACTORIAL_CELLS]
    return {o: factorial_effects(outcome_array(store, name, o, agents)[0], FACTORIAL_CELLS,
                                 alpha=plan.alpha, draws=plan.bootstrap_draws, seed=plan.seed)
            for o in (plan.primary, *plan.secondary)}


def pair(store: Store, name: str, a: str, b: str, plan: Plan) -> dict[str, Effect]:
    """Effect of switching from agent ``a`` to agent ``b`` for each planned outcome."""
    result = {}
    for outcome in (plan.primary, *plan.secondary):
        y, _ = outcome_array(store, name, outcome, [a, b])
        if np.isnan(y).any():
            if outcome == plan.primary:
                raise ValueError("some runs are missing; finish the experiment first")
            continue
        result[outcome] = compare_pair(y[:, 0], y[:, 1], f"{b} - {a}", alpha=plan.alpha,
                                       draws=plan.bootstrap_draws, seed=plan.seed)
    return result


def evidence_scope(name: str, provenance: dict[str, Any]) -> str:
    """Identify legacy dev runs without changing their immutable queue fingerprints."""
    declared = provenance.get("evidence_scope")
    if declared:
        return str(declared)
    path = str(provenance.get("tasks_file", "")).replace("\\", "/")
    if (name.startswith(("m0-", "dev-")) or Path(path).name.startswith("dev")
            or path.startswith("data/sweep/")):
        return "development"
    models = provenance.get("models", {})
    if models and all(m.get("kind") == "replay" for m in models.values()):
        return "demo"
    return "comparison"


def export(store: Store, name: str, plan: Plan) -> dict[str, Any]:
    """Everything the report and the results table show, as plain data."""
    exp = store.db.execute("SELECT * FROM experiments WHERE name=?", (name,)).fetchone()
    if exp is None:
        raise ValueError(f"no experiment called {name!r}")
    queued, done = store.runs(name, only_done=False), store.runs(name)
    result: dict[str, Any] = {
        "name": name, "created": exp["created"], "provenance": json.loads(exp["provenance"]),
        "complete": len(done) == len(queued), "done": len(done), "queued": len(queued),
        "infra_failures": store.infra_count(name), "agents": agent_table(store, name),
        "hours": (sum(r["seconds"] for r in done) / 3600
                  if all(r["seconds"] is not None for r in done) else None),
        "time_measured_runs": sum(r["seconds"] is not None for r in done), "alpha": plan.alpha,
        "mde_method": "paired_t_approximation", "mde_note": MDE_NOTE,
        "data_sha256": digest([[r["task"], r["agent"], r["repeat"], r["resolved"], r["tokens"]]
                               for r in done]), "effects": {}, "kind": "descriptive"}
    result["evidence_scope"] = evidence_scope(name, result["provenance"])
    if not result["complete"] or result["evidence_scope"] == "development":
        return result
    names = list(dict.fromkeys(r["agent"] for r in queued))
    try:
        effects = factorial(store, name, plan)
        result["kind"] = "factorial"
    except ValueError:
        if len(names) != 2:
            return result
        order = list(result["provenance"]["models"])
        effects = {k: [v] for k, v in pair(store, name, order[0], order[1], plan).items()}
        result["kind"] = "pair"
    for outcome, items in effects.items():
        result["effects"][outcome] = [
            {**asdict(e), "verdict": e.verdict(plan.alpha, OUTCOMES[outcome])} for e in items]
    return result


FACTOR_NAMES = dict(zip(FACTORS.upper(), (
    "Navigation", "Edit guard", "Test runner", "Context management"), strict=True))
