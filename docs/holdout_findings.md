# Historical holdout findings — fixed specification v1

The locally generated study records 4,024 adjusted-close observations across 14 ETFs from 2010-01-04 through 2025-12-31, including 1,003 sessions in the historical test. These are backtests, not live returns. The input hash is `e32b7815e58e91e2e6e87045274380bf329c529c29dedd987d9a107cf9079d99`. Raw quotes are not included. Results have not been independently replicated.

| Strategy | CAGR | Sharpe (zero RF) | Max drawdown | Daily turnover |
|---|---:|---:|---:|---:|
| Momentum | -12.23% | -1.44 | -47.13% | 24.04% |
| Mean reversion | -6.06% | -0.69 | -24.52% | 62.52% |
| Ridge | -1.72% | -0.17 | -19.61% | 32.11% |
| LightGBM | 0.00% | undefined | 0.00% | 0.00% |
| Ensemble | -9.11% | -1.32 | -36.16% | 63.45% |
| Equal weight | 7.50% | 0.76 | -17.69% | 0.73% |
| SPY | 10.88% | 0.66 | -24.52% | 0.10% |

Ridge and reversal had positive CAGR (2.34% and 1.64%, respectively) when the transaction charge alone was removed; slippage and borrow remained in force. Momentum and the ensemble still lost money under that scenario. Bootstrap intervals for momentum and ensemble Sharpe exclude zero on the negative side; Ridge's interval includes zero. These are marginal, not multiplicity-adjusted intervals. Dollar neutrality does not establish market neutrality: Ridge had a descriptive SPY beta of 0.235 and gold beta of 0.179. No evidence of persistent positive alpha is established. LightGBM's inactive holdout requires diagnosis; zero return is not successful prediction.

## Post-holdout audit

Run the audit using the unchanged training specification:

```bash
python scripts/diagnose_multi_asset.py --download --out reports/multi_asset_diagnostics
```

Compare the diagnostic input hash to the original provenance. If a vendor revision or software difference prevents a match, disclose it. The audit reports prediction dispersion and active target days, feature importance, coverage outside training feature ranges, and frictionless versus cost-inclusive results. It does not change any trading rules or model hyperparameters. Any subsequent change based on the 2022–2025 findings is exploratory and requires a fresh forward evaluation. A time-aligned zero-exposure/cash benchmark and a prespecified lower-turnover research variant are possible follow-up work, not established improvements.
