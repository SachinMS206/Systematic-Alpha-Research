import numpy as np
import pandas as pd
import pytest

from alpha_research.portfolio import (Allocation, ModelScoreDist, balance_path, compound_balance, kelly_fraction,
                                      monte_carlo_allocations, required_return_to_overtake, round_payout)


def test_round_payout_and_balance_path():
    stakes = [{"a": 13.0, "b": 3.0, "c": 1.0}, {"a": 13.65, "b": 3.15}]
    scores = [{"a": 0.0503, "b": 0.0511, "c": -0.0199}, {"a": -0.0287, "b": -0.0114, "c": 0.0611}]
    assert round_payout(stakes[0], scores[0]) == pytest.approx(13 * 0.0503 + 3 * 0.0511 - 0.0199)
    led = balance_path(20.0, stakes, scores)
    assert led.loc[1, "balance"] == pytest.approx(20 + led.loc[1, "pnl"])
    assert led.loc[2, "balance"] == pytest.approx(led.loc[1, "balance"] + led.loc[2, "pnl"])
    assert led.loc[1, "unallocated"] == pytest.approx(3.0)
    with pytest.raises(ValueError):
        balance_path(10.0, [{"a": 11.0}], [{"a": 0.1}])


def test_compound_balance_math():
    assert compound_balance(20.0, [0.05] * 4, 1.0) == pytest.approx(20 * 1.05**4)
    assert compound_balance(20.0, [0.05] * 4, 0.5) == pytest.approx(20 * 1.025**4)
    assert compound_balance(20.0, [0.1, -0.1], 1.0) == pytest.approx(20 * 0.99)
    assert compound_balance(20.0, [0.5, 0.5], 0.0) == 20.0
    with pytest.raises(ValueError):
        compound_balance(20.0, [0.1], 1.5)


def test_overtake_calculator_matches_handover_arithmetic():
    # 20.36 -> 24.95 with 2 rounds left, leaders flat: +0.107/round at 100% stake
    x = required_return_to_overtake(20.36, 24.95, 2, 1.0, 0.0)
    assert x == pytest.approx(0.107, abs=1e-3)
    # leaders also earning +0.05 / round: +0.162
    assert required_return_to_overtake(20.36, 24.95, 2, 1.0, 0.05) == pytest.approx(0.162, abs=1e-3)
    assert required_return_to_overtake(20.36, 24.95, 2, 1.0, 0.10) == pytest.approx(0.218, abs=1e-3)
    # consistency: applying the required return exactly ties the leader
    r = required_return_to_overtake(20.0, 25.0, 3, 0.8, 0.02)
    assert compound_balance(20.0, [r] * 3, 0.8) == pytest.approx(25.0 * 1.02**3)
    with pytest.raises(ValueError):
        required_return_to_overtake(20.0, 25.0, 0)
    with pytest.raises(ValueError):
        required_return_to_overtake(20.0, 25.0, 2, 0.0)


def test_monte_carlo_sanity():
    dists = {"a": ModelScoreDist(0.02, 0.05), "b": ModelScoreDist(0.0, 0.0)}
    allocs = [Allocation("all_a", {"a": 1.0}), Allocation("none", {}), Allocation("half_b", {"b": 0.5})]
    mc = monte_carlo_allocations(20.0, dists, allocs, rounds=4, n_paths=4000, target_balance=21.0, seed=1)
    assert mc.loc["none", "sd"] == 0.0 and mc.loc["none", "mean"] == 20.0
    assert mc.loc["half_b", "sd"] == 0.0  # zero-variance zero-mean model leaves the balance unchanged
    assert mc.loc["all_a", "mean"] == pytest.approx(20 * 1.02**4, rel=0.02)
    assert 0 < mc.loc["all_a", "p_loss"] < 1 and 0 <= mc.loc["all_a", "p_above_target"] <= 1
    with pytest.raises(ValueError):
        Allocation("bad", {"a": 0.8, "b": 0.5})


def test_monte_carlo_bootstrap_dist():
    dists = {"a": ModelScoreDist(0.0, 0.0, samples=np.array([0.05, -0.03, 0.0, 0.08]))}
    mc = monte_carlo_allocations(10.0, dists, [Allocation("a", {"a": 1.0})], rounds=2, n_paths=2000, seed=0)
    assert 9.0 < mc.loc["a", "mean"] < 11.0


def test_kelly_fraction():
    assert kelly_fraction(0.025, 0.045) == pytest.approx(min(1.0, 0.025 / 0.045**2))
    assert kelly_fraction(-0.01, 0.05) == 0.0
    assert kelly_fraction(0.01, 0.0) == 1.0
