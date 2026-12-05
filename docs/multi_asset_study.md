# Independent multi-asset research extension — fixed specification v1

This is a separate, AI-assisted research extension, not a replication of the hackathon. No actual market performance has been established by the authoring environment. Synthetic data are exclusively a software check.

## Protocol fixed before retrieving prices

- USD-listed ETFs: SPY, QQQ, IWM, HYG, LQD, JNK, TLT, IEF, SHY, GLD, SLV, USO, EEM, EMB. A retrospective fixed universe of surviving ETFs introduces selection bias; USO is a futures-based fund, not spot oil. Adjusted closes are total-return proxies, subject to vendor revisions.
- 2010–2017 model training; 2018–2021 validation; 2022–2025 held-out historical test. No parameter selection based on either evaluation period; a historical holdout is not genuine forward/live testing. Labels use t+1 to t+2 returns and exclude the final two training dates. ML models are frozen after training.
- Five strategies: 60-day cross-sectional momentum; 5-day reversal; fixed Ridge and shallow LightGBM using 5/20/60/120-day price momentum, volatility and ETF relative-return proxies; equal rank ensemble with inverse-volatility within the long and short legs. Top/bottom thirds, 50% per leg. Benchmarks: daily rebalanced equal weight and SPY. Compare market exposure differences; no market-neutral claim beyond dollar neutrality at rebalance.
- Signals at close t, target implemented at close t+1, returns accrue to t+2. Frictions: 5 bps transaction cost plus 2 bps slippage per traded dollar, 100 bps annual short borrow, 300 bps negative cash financing, no cash interest. Daily rebalancing; drift-adjusted turnover and self-financing cost accounting. Not a fill simulator; no borrow availability, spread variation, market impact or taxes. Sensitivities: 0/5/10/25 bps costs × 50/100/300 bps borrow, holding other assumptions fixed.
- Report CAGR, annualised volatility, zero-rate Sharpe/Sortino, max drawdown, turnover, worst day, positive-day frequency, cumulative NAV, drawdowns and rolling Sharpe. Equity trend regimes based on lagged 60-day SPY returns; descriptive only. ETF relative-price features are **not** observed credit spreads or Treasury yields. No statistical claim of alpha.

## Run

Install project dependencies and optionally yfinance in a Python environment. Use data only as permitted by its provider; no raw price files are written by the download route.

```bash
python -m pip install -e '.[dev]' yfinance
python scripts/run_multi_asset_study.py --download --out reports/multi_asset
```

Alternatively supply a licensed adjusted-close CSV with date and all 14 ticker columns; complete panel required, no forward filling. Synthetic smoke test:

```bash
python scripts/run_multi_asset_study.py --synthetic --out /tmp/alpha-synthetic-study
python -m pytest tests/test_multi_asset_study.py -q
```

Review all results, including losing strategies. Verify input dates, missing sessions, source rights and provenance before publishing derived outputs. The download adapter uses the documented yfinance API (https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html). Do not publish raw data or credentials. Keep holdout settings unchanged after viewing results; changes become exploratory and require a new untouched evaluation. Actual spreads/rates data, walk-forward retraining, market impact and forward paper-trading are future work.

## Additional diagnostic reports

The runner exports a Markdown holdout summary, 2,000 joint circular moving-block bootstrap resamples (20 trading days; marginal 95% intervals for arithmetic annualised mean and Sharpe), and contemporaneous ETF-proxy factor exposures with five-lag Newey–West HAC standard errors. The bootstrap assumes a reasonably representative dependent return history and is not a forward prediction or multiple-testing correction. ETF relative returns proxy credit and duration exposures but are not observed spreads or yields. Regression coefficients are descriptive, not causal or predictive; an intercept is not evidence of sustainable alpha. Price coverage checks require at least 240 sessions per calendar year and no gap over seven calendar days, but cannot independently verify a complete exchange calendar.
