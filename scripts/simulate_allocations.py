#!/usr/bin/env python3
"""Stake-allocation Monte Carlo and overtake arithmetic (illustrative numbers only).

Usage: python scripts/simulate_allocations.py [--principal 20] [--rounds 4] [--target 25]

The per-model score distributions below are *illustrative* (means ~0.02, sd ~0.05: the order of
magnitude reported in the research notes for one model family), not measured values.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pandas as pd  # noqa: E402

from alpha_research.portfolio import (Allocation, ModelScoreDist, compound_balance, kelly_fraction,  # noqa: E402
                                      monte_carlo_allocations, required_return_to_overtake)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--principal", type=float, default=20.0)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--target", "--leader", dest="target", type=float, default=25.0, help="hypothetical target balance")
    ap.add_argument("--paths", type=int, default=20000)
    a = ap.parse_args()

    dists = {
        "steady": ModelScoreDist(mean=0.025, sd=0.045),
        "neutralised": ModelScoreDist(mean=0.020, sd=0.055),
        "volatile": ModelScoreDist(mean=0.030, sd=0.070),
        "hypothesis": ModelScoreDist(mean=0.000, sd=0.060),
    }
    allocs = [
        Allocation("all_steady_100pct", {"steady": 1.0}),
        Allocation("equal_weight_100pct", {m: 0.25 for m in dists}),
        Allocation("equal_weight_80pct", {m: 0.20 for m in dists}),
        Allocation("concentrated_volatile", {"volatile": 1.0}),
        Allocation("kelly_steady", {"steady": kelly_fraction(0.025, 0.045)}),
        Allocation("sit_out", {}),
    ]
    print("=== per-round score distributions (ILLUSTRATIVE) ===")
    print(pd.DataFrame({m: {"mean": d.mean, "sd": d.sd} for m, d in dists.items()}).T.to_string())
    print(f"\n=== Monte Carlo: principal {a.principal}, {a.rounds} rounds, {a.paths} paths, corr 0.9 ===")
    mc = monte_carlo_allocations(a.principal, dists, allocs, a.rounds, n_paths=a.paths, corr=0.9,
                                 target_balance=a.target, seed=0)
    print(mc.round(4).to_string())

    print("\n=== required per-round portfolio score to reach a hypothetical target ===")
    rows = []
    for rounds_left in range(1, a.rounds + 1):
        for lr in [0.0, 0.05, 0.10]:
            rows.append({"rounds_left": rounds_left, "target_growth": lr,
                         "needed_per_round_100pct": required_return_to_overtake(a.principal, a.target, rounds_left, 1.0, lr)})
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    print("\n=== deterministic compounding examples ===")
    for f in [1.0, 0.8, 0.5]:
        print(f"stake {f:.0%} of balance at +0.05/round x {a.rounds}: {compound_balance(a.principal, [0.05] * a.rounds, f):.4f}")


if __name__ == "__main__":
    main()
