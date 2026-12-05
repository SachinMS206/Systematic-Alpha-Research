"""Illustrative public-price research extension, separate from competition scores.

The input is a user-supplied panel of aligned, positive adjusted closes. This
is a simplified equal-dollar, cross-sectional momentum research baseline, not
an attempt to reproduce the competition model or a production execution engine.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def momentum_backtest(prices: pd.DataFrame, lookback: int = 20, cost_bps: float = 5.0) -> pd.DataFrame:
    """Return a daily ledger for a lagged long/short momentum baseline.

    Signal uses closes through t; positions are implemented at close t+1 and
    earn the return ending t+2. Gross target exposure is 1 (0.5 long/0.5 short).
    Costs are charged on the full L1 weight change, with pre-trade weights
    adjusted for price drift. Cash earns zero; financing, borrow availability,
    market impact, taxes and intraday execution are not modelled. The price
    panel must be complete; missing quotes are never forward-filled.
    """
    if lookback < 1 or not np.isfinite(cost_bps) or cost_bps < 0:
        raise ValueError("lookback must be positive and costs non-negative")
    if len(prices) < lookback + 3 or prices.shape[1] < 2:
        raise ValueError("need at least two assets and lookback + 3 observations")
    if not prices.index.is_unique or not prices.index.is_monotonic_increasing or not prices.columns.is_unique:
        raise ValueError("dates must be unique and increasing; asset names unique")
    px = prices.astype(float)
    if not np.isfinite(px.to_numpy()).all() or (px <= 0).any().any():
        raise ValueError("prices must be positive, finite and complete")
    signal = px.pct_change(lookback, fill_method=None)
    target = pd.DataFrame(0.0, index=px.index, columns=px.columns)
    k = max(1, px.shape[1] // 3)
    for i in range(lookback, len(px)):
        row = signal.iloc[i]
        if row.nunique() < 2:
            continue
        # stable deterministic ties; equal long and short capital
        order = np.argsort(row.to_numpy(), kind="stable")
        target.iloc[i, order[:k]] = -0.5 / k
        target.iloc[i, order[-k:]] = 0.5 / k
    daily_returns = px.pct_change(fill_method=None).fillna(0.0).to_numpy()
    close_weights = target.shift(1).fillna(0.0).to_numpy()
    prev = np.zeros(px.shape[1])
    rows = []
    nav = 1.0
    for t, (r, desired) in enumerate(zip(daily_returns, close_weights)):
        gross = float(prev @ r)
        if 1.0 + gross <= 0:
            raise ValueError("portfolio exhausted before rebalancing")
        drifted = prev * (1.0 + r) / (1.0 + gross)
        turnover = float(np.abs(desired - drifted).sum())
        cost = turnover * cost_bps / 10_000.0
        # First earn the close-to-close return, then pay the rebalance cost.
        net = (1.0 + gross) * (1.0 - cost) - 1.0
        if 1.0 + net <= 0:
            raise ValueError("portfolio exhausted by costs")
        nav *= 1.0 + net
        rows.append((gross, turnover, cost, net, nav, float(np.abs(desired).sum())))
        prev = desired.copy()
    return pd.DataFrame(rows, index=px.index, columns=["gross_return", "turnover", "cost_fraction", "net_return", "nav", "gross_exposure"])


def risk_summary(ledger: pd.DataFrame, periods_per_year: int = 252) -> dict[str, float]:
    """Daily-return statistics; annualisation is illustrative, not a forecast."""
    if periods_per_year <= 0 or ledger.empty:
        raise ValueError("need a nonempty ledger and positive annualisation factor")
    r, nav = ledger["net_return"], ledger["nav"]
    sd = float(r.std(ddof=1))
    peak = nav.cummax().clip(lower=1.0)
    return {"total_return": float(nav.iloc[-1] - 1),
            "annualised_volatility": float(sd * np.sqrt(periods_per_year)),
            "annualised_sharpe_zero_rf": float(r.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else float("nan"),
            "max_drawdown": float((nav / peak - 1).min()),
            "mean_daily_turnover": float(ledger["turnover"].mean())}
