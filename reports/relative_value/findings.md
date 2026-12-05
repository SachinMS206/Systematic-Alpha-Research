# Exploratory relative-value research results

Author: Sachin | Separate from the NEFS Quant × Everesteer hackathon.

## Study and interpretation

The supplied follow-up output records 4,024 observations per ETF, 2010-01-04 through 2025-12-31, from Yahoo Finance adjusted closing prices via yfinance. The code defines a fixed 14-ETF universe. Models fit on pre-2018 observations, with labels ending before 2018. The 2018–2021 and 2022–2025 periods were already available for earlier research; this follow-up is exploratory in both periods. There is no fresh independent holdout.

The original absolute-return LightGBM produced constant predictions across the cross-section on all 1,003 original holdout days. The follow-up uses within-date demeaned asset momentum/volatility features and a five-session relative-return target. Both new models and reversal have nonconstant daily predictions on every reported evaluation day (1,008 and 1,003 respectively). Nonconstant predictions alone do not establish predictive skill.

## All baseline results

| Period | Strategy | Rebalance | Net CAGR | Sharpe | Max drawdown | Mean daily turnover |
|---|---|---|---:|---:|---:|---:|
| 2018–2021 | reversal | daily | -7.39% | -0.62 | -36.51% | 63.17% |
| 2018–2021 | reversal | weekly | -5.69% | -0.48 | -23.12% | 28.57% |
| 2018–2021 | relative_ridge | daily | -12.92% | -1.38 | -44.15% | 43.61% |
| 2018–2021 | relative_ridge | weekly | -6.35% | -0.61 | -29.37% | 18.61% |
| 2018–2021 | relative_lightgbm | daily | -10.15% | -1.15 | -36.42% | 38.71% |
| 2018–2021 | relative_lightgbm | weekly | -7.18% | -0.83 | -28.31% | 13.44% |
| 2018–2021 | cash | none | 0.00% | N/A | 0.00% | 0.00% |
| 2022–2025 | reversal | daily | -6.06% | -0.69 | -24.52% | 62.52% |
| 2022–2025 | reversal | weekly | -4.60% | -0.51 | -19.95% | 26.92% |
| 2022–2025 | relative_ridge | daily | -6.86% | -0.80 | -35.99% | 45.69% |
| 2022–2025 | relative_ridge | weekly | -1.24% | -0.11 | -22.93% | 19.32% |
| 2022–2025 | relative_lightgbm | daily | -4.64% | -0.66 | -20.89% | 39.76% |
| 2022–2025 | relative_lightgbm | weekly | 4.27% | 0.63 | -7.69% | 14.13% |
| 2022–2025 | cash | none | 0.00% | N/A | 0.00% | 0.00% |

## Execution economics

In 2022–2025, weekly relative LightGBM had frictionless CAGR 7.43%, net CAGR 4.27%, cumulative net return 18.09%, annualised volatility 6.96%, and Sortino 1.03. Weekly updates reduced turnover from 39.76% to 14.13% per day (64.47% relative reduction) versus daily relative LightGBM. Its 2018–2021 net CAGR was −7.18% and cumulative net return −25.76%. The earlier loss, even with no frictions (−4.47% CAGR), is evidence against treating the later positive result as robust.

Baseline assumes 5 bp commission, 2 bp slippage, 100 bp annual short borrow, 300 bp negative-cash financing, zero interest on cash, next-session-close execution and no forced terminal liquidation. Real borrow availability, spreads, market impact and taxes are not established. Cash is a simplified zero-return reference. Dollar neutrality at rebalance is not factor neutrality. The original long-only benchmarks bear different exposures and are not direct risk-matched comparisons.

## Reproduction and limitations

See [metrics](followup_metrics.csv), [signal activity](followup_signal_activity.csv) and [provenance](followup_provenance.json). The supplied aggregate outputs were inspected and reconciled to the displayed figures, not independently recalculated from underlying prices. The follow-up input SHA-256 is `2842b1b2ef96eb9eacc0682ce0ccfbe96dd942225d1109ac2628f4ba5a1b4528`, different from the original and diagnostic inputs. The reason remains unverified. Retain a local vendor snapshot if permitted; no vendor price rows are included. The historical comparison is subject to retrospective universe selection, multiple experimentation and regime dependence. No bootstrap confidence interval for this new model is available. No persistent alpha or live investment performance is claimed.

The next step is a dated prospective evaluation, not further optimisation on 2022–2025.
