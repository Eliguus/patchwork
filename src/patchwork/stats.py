"""Statistics: paired effects, intervals, tests, smallest detectable effect and power.

The unit is the task. Repeats of one task are averaged first, because they are not
independent evidence. Every effect is a contrast *within* a task, so differences in task
difficulty cancel out.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import optimize, special
from scipy import stats as sps

from .config import FACTORS


@dataclass(frozen=True)
class Effect:
    """One estimated difference."""

    name: str
    estimate: float
    low: float
    high: float
    p: float
    mde: float  # true effect that this data would detect with 80% probability
    tasks: int
    p_adjusted: float | None = None

    def verdict(self, alpha: float = 0.05, higher_is_better: bool = True) -> str:
        """``better``, ``worse`` or ``cannot tell``. Needs both the test and the interval."""
        p = self.p if self.p_adjusted is None else self.p_adjusted
        if not p < alpha or self.low <= 0 <= self.high:
            return "cannot tell"
        return "better" if (self.estimate > 0) == higher_is_better else "worse"


def bootstrap_interval(d: np.ndarray, level: float = 0.95, draws: int = 10_000,
                       seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap over tasks. All runs of a task stay together in ``d``."""
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (draws, len(d)))].mean(axis=1)
    tail = (1 - level) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def permutation_p(d: np.ndarray, draws: int = 20_000, seed: int = 0) -> float:
    """Two-sided p-value from swapping the two groups within tasks.

    If the change does nothing, "on" and "off" are only labels, and swapping them inside a
    task flips the sign of that task's difference. Exact for few tasks, otherwise sampled.
    """
    d = d[np.abs(d) > 1e-12]
    n = len(d)
    if n == 0:
        return 1.0
    observed = abs(d.sum()) - 1e-9
    if n <= 14:
        bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
        return float(np.mean(np.abs((1 - 2 * bits) @ d) >= observed))
    rng = np.random.default_rng(seed)
    signs = rng.integers(0, 2, (draws, n), dtype=np.int8) * 2 - 1
    return float((1 + np.sum(np.abs(signs @ d) >= observed)) / (draws + 1))


def smallest_detectable(d: np.ndarray, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true effect a paired t-test would detect with the given power.

    Approximate, and slightly optimistic when there are few tasks and one or two repeats.
    """
    n = len(d)
    if n < 2:
        return float("nan")
    se = d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return float("nan")
    return float((sps.t.ppf(1 - alpha / 2, n - 1) + sps.t.ppf(power, n - 1)) * se)


def effect(name: str, d: np.ndarray, *, alpha: float = 0.05, draws: int = 10_000,
           seed: int = 0) -> Effect:
    """Summarise one difference per task."""
    d = np.asarray(d, float)
    if len(d) == 0 or np.isnan(d).any():
        raise ValueError(f"{name}: need one complete difference per task")
    low, high = bootstrap_interval(d, 1 - alpha, draws, seed)
    return Effect(name, float(d.mean()), low, high, permutation_p(d, 2 * draws, seed),
                  smallest_detectable(d, alpha), len(d))


def holm(p: Sequence[float]) -> list[float]:
    """Holm-adjusted p-values, in the original order."""
    order = np.argsort(p)
    adjusted, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = float(running)
    return adjusted


def factor_differences(y: np.ndarray, cells: Sequence[str], factor: str) -> np.ndarray:
    """Per task: mean over cells with the factor on, minus mean over cells with it off.

    ``y`` has shape (tasks, cells, repeats).
    """
    on = np.array([factor in c for c in cells])
    means = y.mean(axis=2)
    return means[:, on].mean(axis=1) - means[:, ~on].mean(axis=1)


def factorial_effects(y: np.ndarray, cells: Sequence[str], *, alpha: float = 0.05,
                      draws: int = 10_000, seed: int = 0) -> list[Effect]:
    """Main effects of all factors, Holm-corrected. Needs every run to be present."""
    if np.isnan(y).any():
        raise ValueError("some runs are missing; finish the experiment before analysing it")
    raw = [effect(f.upper(), factor_differences(y, cells, f), alpha=alpha, draws=draws,
                  seed=seed) for f in FACTORS]
    adjusted = holm([e.p for e in raw])
    return [Effect(**{**e.__dict__, "p_adjusted": p}) for e, p in zip(raw, adjusted, strict=True)]


def compare_pair(a: np.ndarray, b: np.ndarray, name: str = "B - A", **kw) -> Effect:
    """Compare two agents; ``a`` and ``b`` have shape (tasks, repeats)."""
    return effect(name, b.mean(axis=1) - a.mean(axis=1), **kw)


def aa_check(y: np.ndarray, *, splits: int = 1000, alpha: float = 0.05, seed: int = 0) -> float:
    """Share of fake comparisons that report a difference. Should be about ``alpha`` or less.

    ``y`` holds repeats of ONE agent, shape (tasks, repeats). Each split deals every task's
    repeats at random into two equal halves and runs the full comparison on them.
    """
    half = y.shape[1] // 2
    if half < 1:
        raise ValueError("an A/A check needs at least two repeats")
    rng, alarms = np.random.default_rng(seed), 0
    for i in range(splits):
        z = rng.permuted(y, axis=1)
        e = compare_pair(z[:, :half], z[:, half:2 * half], alpha=alpha, draws=1000, seed=i)
        alarms += e.verdict(alpha) != "cannot tell"
    return alarms / splits


def kappa(first: Sequence[str], second: Sequence[str]) -> float:
    """Cohen's kappa: agreement between two labellers beyond chance."""
    if len(first) != len(second) or not first:
        raise ValueError("need two equally long, non-empty lists of labels")
    a, b = np.array(first), np.array(second)
    seen = float(np.mean(a == b))
    chance = sum(float(np.mean(a == x) * np.mean(b == x)) for x in set(first) | set(second))
    return 1.0 if chance == 1 else (seen - chance) / (1 - chance)


# --- power simulation ------------------------------------------------------------------------

_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(61)


def _average_rate(logit: float, spread: float) -> float:
    """Mean success rate when task difficulty varies normally on the log-odds scale."""
    return float(special.expit(logit + spread * _NODES) @ _WEIGHTS / np.sqrt(2 * np.pi))


def _logit_for(rate: float, spread: float) -> float:
    return optimize.brentq(lambda x: _average_rate(x, spread) - rate, -60, 60)


def estimate_spread(y: np.ndarray) -> tuple[float, float]:
    """(baseline rate, difficulty spread on the log-odds scale) from repeats of one agent.

    Two repeats of a task agree more often when tasks differ more. The spread is chosen so
    that the model's chance of two successes on one task matches the data.
    """
    n, r = y.shape
    if r < 2:
        raise ValueError("needs at least two repeats per task")
    rate, wins = float(y.mean()), y.sum(axis=1)
    if not 0 < rate < 1:
        raise ValueError("every run had the same result, so the spread cannot be estimated")
    both = float((wins * (wins - 1)).sum() / (n * r * (r - 1)))

    def gap(spread: float) -> float:
        p = special.expit(_logit_for(rate, spread) + spread * _NODES)
        return float(p**2 @ _WEIGHTS / np.sqrt(2 * np.pi)) - both

    if gap(0.0) >= 0:
        return rate, 0.0
    if gap(10.0) <= 0:
        return rate, 10.0
    return rate, float(optimize.brentq(gap, 0.0, 10.0))


def power(gain: float, *, tasks: int, repeats: int, baseline: float, spread: float,
          design: str = "factorial", cells: Sequence[str] = (), alpha: float = 0.05,
          simulations: int = 2000, seed: int = 0) -> float:
    """Chance of detecting a true gain in resolve rate.

    ``design`` is ``pair`` (two agents) or ``factorial`` (one active factor in ``cells``).
    Runs the same permutation test as the analysis. A t-test would be simpler, but it promises
    too much: with yes/no outcomes it found 68% of effects where the real test found 59%.
    Assumes that the factors do not interact.
    """
    if not 0 < baseline + gain < 1:
        raise ValueError("baseline + gain must be between 0 and 1")
    on = (np.array([False, True]) if design == "pair"
          else np.array(["a" in c for c in cells]))
    rng = np.random.default_rng(seed)
    low, high = _logit_for(baseline, spread), _logit_for(baseline + gain, spread)
    ability = rng.normal(0, spread, (simulations, tasks, 1)) if spread else 0.0
    p = special.expit(np.where(on, high, low)[None, None, :] + ability)
    p = np.broadcast_to(p, (simulations, tasks, len(on)))
    y = rng.binomial(repeats, p) / repeats
    d = y[:, :, on].mean(axis=2) - y[:, :, ~on].mean(axis=2)
    return float(np.mean(_sign_flip_p(d, rng) < alpha))


def _sign_flip_p(d: np.ndarray, rng: np.random.Generator, draws: int = 2000) -> np.ndarray:
    """The test of :func:`permutation_p` for many data sets at once, shape (sets, tasks)."""
    signs = rng.integers(0, 2, (draws, d.shape[1])).astype(np.float32) * 2 - 1
    result = np.empty(len(d))
    for start in range(0, len(d), 500):
        part = d[start:start + 500].astype(np.float32)
        observed = np.abs(part.sum(axis=1)) - 1e-4
        hits = (np.abs(signs @ part.T) >= observed).sum(axis=0)
        result[start:start + 500] = (1 + hits) / (draws + 1)
    return result


def repeats_needed(gain: float, *, target: float = 0.8, limit: int = 32, **kw) -> int | None:
    """Fewest repeats that reach the target power, or None if ``limit`` is not enough."""
    r = 1
    while r <= limit:
        if power(gain, repeats=r, **kw) >= target:
            while r > 1 and power(gain, repeats=r - 1, **kw) >= target:
                r -= 1
            return r
        r = r + 1 if r < 4 else r * 2
    return None
