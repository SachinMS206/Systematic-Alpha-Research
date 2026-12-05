#!/usr/bin/env python3
"""Reproduce the reported balance and two hindsight scenarios from aggregate CSVs."""
from pathlib import Path
import pandas as pd
import numpy as np


def reconcile(root: Path) -> dict[str, float]:
    scores = pd.read_csv(root / 'live_round_scores.csv')
    stakes = pd.read_csv(root / 'stakes_and_pnl.csv')
    complete = scores.loc[scores.live_rounds == 4, ['r1_score', 'r2_score', 'r3_score', 'r4_score']]
    equal = 20.0 * np.prod(1 + complete.mean(axis=0))
    realised = 20.0 + stakes.groupby('round')['round_pnl_total_usdc'].first().sum()
    weighted = stakes.assign(weighted_score=stakes.stake_usdc * stakes.round_score).groupby('round')[['weighted_score', 'stake_usdc']].sum()
    scaled = 20.0 * np.prod(1 + weighted.weighted_score / weighted.stake_usdc)
    return {'recorded_balance': float(realised), 'equal_weight_hindsight': float(equal),
            'full_allocation_hindsight': float(scaled)}


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1] / 'results'
    for label, value in reconcile(root).items():
        print(f'{label}: {value:.4f} USDC')
    print('Hindsight scenarios use rounded archived scores; not forecasts.')
