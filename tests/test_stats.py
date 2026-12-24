"""Statistics on synthetic data with a known answer."""

import numpy as np
import pytest

from patchwork.config import FACTORIAL_CELLS as CELLS
from patchwork.stats import (
    aa_check,
    compare_pair,
    effect,
    estimate_spread,
    factor_differences,
    factorial_effects,
    holm,
    kappa,
    permutation_p,
    power,
    repeats_needed,
)


def simulate(rng, tasks, cells, repeats, base=0.0, spread=2.0, gains=None):
    """Runs from the logistic model, with gains per factor in log-odds."""
    ability = rng.normal(0, spread, (tasks, 1, 1))
    shift = np.array([sum((gains or {}).get(f, 0) for f in c) for c in cells])[None, :, None]
    return rng.binomial(1, 1 / (1 + np.exp(-(base + ability + shift))),
                        (tasks, len(cells), repeats)).astype(float)


def test_design_is_balanced_and_d_equals_abc():
    signs = np.array([[1 if f in c else -1 for f in "abcd"] for c in CELLS])
    assert len(set(CELLS)) == 8 and (signs.sum(axis=0) == 0).all()
    assert (signs.T @ signs == 8 * np.eye(4)).all()
    assert (signs[:, 0] * signs[:, 1] * signs[:, 2] == signs[:, 3]).all()


def test_factor_effect_is_exact_without_noise():
    y = np.zeros((3, 8, 2))
    for i, c in enumerate(CELLS):
        y[:, i] = 0.1 + 0.3 * ("a" in c) - 0.1 * ("c" in c)
    for f, truth in zip("abcd", (0.3, 0, -0.1, 0), strict=True):
        assert np.allclose(factor_differences(y, CELLS, f), truth)


def test_exact_permutation_p():
    assert permutation_p(np.ones(5)) == pytest.approx(2 / 32)
    assert permutation_p(np.zeros(5)) == 1.0
    big = permutation_p(np.r_[np.ones(15), -np.ones(5)], draws=100_000)
    assert big == pytest.approx(0.0414, abs=0.004)  # two-sided binomial test, 15 of 20


def test_holm_matches_a_worked_example():
    assert holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_verdicts():
    assert effect("x", np.r_[np.ones(12), np.zeros(8)]).verdict() == "better"
    assert effect("x", -np.r_[np.ones(12), np.zeros(8)]).verdict() == "worse"
    assert effect("x", np.r_[1, -1, 0, 0, 1, -1]).verdict() == "cannot tell"
    assert effect("x", np.r_[np.ones(12), np.zeros(8)]).verdict(
        higher_is_better=False) == "worse"


def test_missing_runs_are_refused():
    y = np.zeros((4, 8, 1))
    y[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="missing"):
        factorial_effects(y, CELLS)


def test_false_positive_rate_and_interval_coverage():
    rng, alarms, covered, n = np.random.default_rng(1), 0, 0, 300
    for i in range(n):
        y = simulate(rng, 40, ("", "a"), 2, base=-1.2)
        e = compare_pair(y[:, 0], y[:, 1], draws=800, seed=i)
        alarms += e.verdict() != "cannot tell"
        covered += e.low <= 0 <= e.high
    assert alarms / n <= 0.085  # 0.05 plus about 2.7 standard errors
    assert covered / n >= 0.90


def test_factorial_finds_the_active_factor_and_only_that():
    y = simulate(np.random.default_rng(5), 150, CELLS, 2, base=-1.0, gains={"b": 1.6})
    effects = {e.name: e for e in factorial_effects(y, CELLS, draws=2000)}
    assert effects["B"].verdict() == "better"
    assert [effects[f].verdict() for f in "ACD"] == ["cannot tell"] * 3


def test_aa_check_is_quiet():
    y = simulate(np.random.default_rng(2), 40, ("",), 4, base=-1.0)[:, 0]
    assert aa_check(y, splits=200) <= 0.09


def test_power_agrees_with_running_the_real_test():
    kw = dict(tasks=40, repeats=2, baseline=0.3, spread=2.0, design="pair")
    predicted = power(0.15, **kw)
    from patchwork.stats import _logit_for
    rng, low, high = np.random.default_rng(4), _logit_for(0.3, 2.0), _logit_for(0.45, 2.0)
    hits = 0
    for i in range(250):
        y = simulate(rng, 40, ("", "a"), 2, base=low, spread=2.0, gains={"a": high - low})
        hits += compare_pair(y[:, 0], y[:, 1], draws=800, seed=i).p < 0.05
    assert hits / 250 == pytest.approx(predicted, abs=0.09)


def test_power_with_no_effect_is_at_most_alpha_and_grows_with_repeats():
    kw = dict(tasks=40, baseline=0.3, spread=2.5, design="factorial", cells=CELLS)
    # The permutation test is cautious on yes/no outcomes: at most alpha, and not far below.
    assert 0.01 <= power(0.0, repeats=1, **kw) <= 0.06
    assert power(0.1, repeats=1, **kw) < power(0.1, repeats=2, **kw)
    assert repeats_needed(0.1, **kw) in (1, 2)


def test_spread_is_recovered():
    y = simulate(np.random.default_rng(3), 3000, ("",), 4, base=-1.0, spread=2.0)[:, 0]
    rate, spread = estimate_spread(y)
    assert rate == pytest.approx(y.mean()) and spread == pytest.approx(2.0, abs=0.2)


def test_kappa():
    assert kappa(list("aabb"), list("aabb")) == 1
    assert kappa(list("aabb"), list("abab")) == 0
