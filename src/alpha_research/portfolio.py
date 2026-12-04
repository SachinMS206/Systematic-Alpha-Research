"""Stake allocation arithmetic for a multi-round, score-paid event.

Rules modelled (as described in the research notes)
---------------------------------------------------
* A round pays ``stake * round_score`` per model; the round score is bounded in ``(-1, 1)``.
* Unstaked balance earns nothing. Balances compound: what is paid in round ``r`` is available
  to stake in round ``r + 1``.
* The event winner is the final balance, so the question "how much per round do I need to
  overtake a leader" has a closed form (:func:`required_return_to_overtake`).
* Round scores for one model family are noisy (per-round sd ~ 0.045 vs mean differences ~ 0.01
  in the research), so :func:`monte_carlo_allocations` draws round scores from per-model
  normal (or bootstrap) distributions and reports the distribution of final balances.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


def round_payout(stakes: Mapping[str, float], scores: Mapping[str, float]) -> float:
    """Sum of ``stake_m * score_m`` over staked models (unstaked models contribute 0)."""
    return float(sum(s * scores.get(m, 0.0) for m, s in stakes.items()))


def compound_balance(principal: float, round_returns: Sequence[float], fraction_staked: float = 1.0) -> float:
    """Balance after staking ``fraction_staked`` of the running balance at each round return.

    ``round_returns[r]`` is the portfolio-weighted round score in round ``r``.
    """
    if not 0.0 <= fraction_staked <= 1.0:
        raise ValueError("fraction_staked must be in [0, 1]")
    b = float(principal)
    for r in round_returns:
        b *= 1.0 + fraction_staked * float(r)
    return b


def balance_path(principal: float, stakes_by_round: Sequence[Mapping[str, float]],
                 scores_by_round: Sequence[Mapping[str, float]]) -> pd.DataFrame:
    """Round-by-round ledger for explicit absolute stakes (as placed in the event)."""
    rows = []
    b = float(principal)
    for r, (st, sc) in enumerate(zip(stakes_by_round, scores_by_round), start=1):
        staked = float(sum(st.values()))
        if staked > b + 1e-9:
            raise ValueError(f"round {r}: staked {staked} exceeds balance {b}")
        pnl = round_payout(st, sc)
        b += pnl
        rows.append({"round": r, "staked": staked, "unallocated": b - pnl - staked, "pnl": pnl, "balance": b})
    return pd.DataFrame(rows).set_index("round")


def required_return_to_overtake(my_balance: float, leader_balance: float, rounds_left: int,
                                fraction_staked: float = 1.0, leader_return: float = 0.0) -> float:
    """Per-round portfolio round score needed to end above the leader.

    Solves ``my * (1 + f*x)^n = leader * (1 + leader_return)^n`` for ``x`` (``f`` the fraction
    staked). Raises if ``rounds_left <= 0`` or ``fraction_staked == 0``.
    """
    if rounds_left <= 0:
        raise ValueError("rounds_left must be positive")
    if fraction_staked <= 0:
        raise ValueError("cannot overtake with nothing staked")
    target_growth = (leader_balance / my_balance) * (1.0 + leader_return) ** rounds_left
    return (target_growth ** (1.0 / rounds_left) - 1.0) / fraction_staked


@dataclass
class ModelScoreDist:
    """Per-round round-score distribution for one model: normal(mean, sd) or a bootstrap sample."""

    mean: float
    sd: float
    samples: Optional[np.ndarray] = None

    def draw(self, rng: np.random.Generator, size: int) -> np.ndarray:
        if self.samples is not None and len(self.samples):
            return rng.choice(np.asarray(self.samples, dtype=float), size=size, replace=True)
        return rng.normal(self.mean, self.sd, size=size)


@dataclass
class Allocation:
    """Weights per model (fractions of balance; may sum to < 1, the rest stays unstaked)."""

    name: str
    weights: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        tot = sum(self.weights.values())
        if tot > 1.0 + 1e-9 or any(w < 0 for w in self.weights.values()):
            raise ValueError("weights must be non-negative and sum to <= 1")


def monte_carlo_allocations(principal: float, dists: Mapping[str, ModelScoreDist],
                            allocations: Sequence[Allocation], rounds: int, *,
                            n_paths: int = 20_000, corr: float = 0.9, target_balance: Optional[float] = None,
                            seed: int = 0) -> pd.DataFrame:
    """Simulate final balances for several allocations under correlated model round scores.

    Model scores within a round share a common factor with correlation ``corr`` (models of one
    family move together with the benchmark's round). Returns one row per allocation with the
    mean / sd / quantiles of the final balance, the probability of a loss, and (optionally) the
    probability of finishing above ``target_balance``.
    """
    rng = np.random.default_rng(seed)
    names = list(dists)
    k = len(names)
    # correlated standard normals: common factor + idiosyncratic
    rho = float(np.clip(corr, 0.0, 1.0))
    common = rng.standard_normal((n_paths, rounds, 1))
    idio = rng.standard_normal((n_paths, rounds, k))
    z = np.sqrt(rho) * common + np.sqrt(1 - rho) * idio
    scores = np.empty_like(z)
    for j, m in enumerate(names):
        d = dists[m]
        if d.samples is not None and len(d.samples):
            # bootstrap: map the correlated normal through the empirical quantile function
            s = np.sort(np.asarray(d.samples, dtype=float))
            from scipy.stats import norm
            u = norm.cdf(z[:, :, j])
            scores[:, :, j] = np.quantile(s, u)
        else:
            scores[:, :, j] = d.mean + d.sd * z[:, :, j]
    scores = np.clip(scores, -0.999, 0.999)
    rows = []
    for a in allocations:
        w = np.array([a.weights.get(m, 0.0) for m in names])
        port = scores @ w  # (n_paths, rounds) portfolio return on the running balance
        final = principal * np.prod(1.0 + port, axis=1)
        row = {"allocation": a.name, "staked_frac": float(w.sum()), "mean": final.mean(), "sd": final.std(),
               "p05": np.quantile(final, 0.05), "p50": np.quantile(final, 0.5), "p95": np.quantile(final, 0.95),
               "p_loss": float((final < principal).mean())}
        if target_balance is not None:
            row["p_above_target"] = float((final > target_balance).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("allocation")


def kelly_fraction(mean: float, sd: float, cap: float = 1.0) -> float:
    """Gaussian-approximation Kelly fraction ``mean / sd^2`` clipped to ``[0, cap]``."""
    if sd <= 0:
        return cap if mean > 0 else 0.0
    return float(np.clip(mean / sd**2, 0.0, cap))
