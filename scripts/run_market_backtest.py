#!/usr/bin/env python3
"""Run the separate illustrative market baseline on a local adjusted-close CSV."""
import argparse
from pathlib import Path
import pandas as pd
from alpha_research.market_backtest import momentum_backtest, risk_summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prices', required=True, help='CSV: date, asset1, asset2, ...; aligned adjusted closes')
    p.add_argument('--lookback', type=int, default=20)
    p.add_argument('--cost-bps', type=float, default=5.0)
    p.add_argument('--out', default='data/market_baseline.csv')
    a = p.parse_args()
    prices = pd.read_csv(a.prices, parse_dates=['date']).set_index('date')
    ledger = momentum_backtest(prices, a.lookback, a.cost_bps)
    dest = Path(a.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(dest)
    print(pd.Series(risk_summary(ledger)).to_string())
    print(f'Illustrative market baseline; ledger: {dest}')


if __name__ == '__main__':
    main()
