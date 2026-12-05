# Multi-asset study results

**Source:** Yahoo Finance via yfinance; adjusted close; user responsible for terms

Historical holdout: 2022–2025. All five strategies and both benchmarks are reported. These results are research, not live trading performance.

| Strategy | Days | CAGR | Volatility | Sharpe (zero RF) | Max drawdown | Mean daily turnover |
|---|---:|---:|---:|---:|---:|---:|
| momentum | 1003 | -12.23% | 8.79% | -1.44 | -47.13% | 24.04% |
| mean_reversion | 1003 | -6.06% | 8.54% | -0.69 | -24.52% | 62.52% |
| ridge | 1003 | -1.72% | 8.34% | -0.17 | -19.61% | 32.11% |
| lightgbm | 1003 | 0.00% | 0.00% | nan | 0.00% | 0.00% |
| ensemble | 1003 | -9.11% | 7.07% | -1.32 | -36.16% | 63.45% |
| equal_weight | 1003 | 7.50% | 10.16% | 0.76 | -17.69% | 0.73% |
| spy | 1003 | 10.88% | 18.00% | 0.66 | -24.52% | 0.10% |

Baseline frictions: 5 bps transaction cost, 2 bps slippage, 100 bps annual borrow, 300 bps negative cash financing. Cash earns zero. Fixed retrospective ETF universe introduces selection bias.

See bootstrap_intervals.csv for marginal 95% moving-block intervals (not multiple-testing-adjusted) and factor_attribution.csv for descriptive ETF-return exposures with HAC errors. No claim of persistent alpha. Raw price data are not published.
