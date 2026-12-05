# Post-holdout diagnostic conclusions

Individual entry: Sachin. This analysis is separate from the NEFS Quant × Everesteer hackathon. Results are historical backtests, not live returns.

## Diagnosis (2010–2025 panel; 1,003 holdout sessions)

| Model | Active training signal days | Active validation signal days | Active holdout signal days |
|---|---:|---:|---:|
| Ridge | 1,893 / 1,893 | 1,008 / 1,008 | 1,003 / 1,003 |
| LightGBM | 5 / 1,893 | 5 / 1,008 | 0 / 1,003 |

LightGBM's three date-common features explain 99.706% of total split gain (credit proxy 35.986%, duration proxy 34.498%, equity proxy 29.221%). Only five splits used asset-specific features, out of 600 splits. The cross-sectional ranker cannot convert a day-common prediction into a relative trade. This is a feature/target alignment failure, not proof of a regime shift. Common features could still be useful through interactions or asset-specific exposures, but the existing model largely did not learn those. Holdout feature ranges mostly lie within training extrema; range coverage does not rule out distribution shift.

| Strategy | Frictionless CAGR | Slippage + borrow CAGR | Full baseline CAGR | Daily turnover |
|---|---:|---:|---:|---:|
| Momentum | -7.97% | -9.53% | -12.23% | 24.04% |
| Mean reversion | 5.42% | 1.64% | -6.06% | 62.52% |
| Ridge | 4.53% | 2.34% | -1.72% | 32.11% |
| LightGBM | 0.00% | 0.00% | 0.00% | 0.00% |
| Ensemble | 2.17% | -1.54% | -9.11% | 63.45% |

Frictionless is a counterfactual, not a tradable return. Baseline has 5 bp transaction charge, 2 bp slippage, 100 bp annual borrow and 300 bp negative-cash financing. The positive frictionless CAGRs do not establish significant or persistent alpha. The inactive LightGBM has undefined Sharpe, not zero risk in an economically useful strategy.

## Provenance limitation

Original run input SHA-256: `e32b7815e58e91e2e6e87045274380bf329c529c29dedd987d9a107cf9079d99`.

Diagnostic rerun input SHA-256: `cadceea1e979c9f13578657c8f2c11c00475798743039bf08816538b95726d49`.

Both report 4,024 dates, 2010-01-04 through 2025-12-31, and the same numpy/pandas versions. Baseline results agree to displayed precision, but the serialised input differs. The cause was not established; exact input-level replication is not verified. No raw vendor prices are included.

## Fixed follow-up design

This specification is chosen after reviewing the 2022–2025 results. Any result in that period is exploratory, not independent confirmation.

- Keep original five strategies and reports unchanged.
- Train two new models on the original pre-2018 period: Ridge(alpha=100) and LightGBM (100 trees, depth 3, 7 leaves, 100 minimum samples per child, learning rate .03, seed 17).
- Use within-date demeaned asset-specific momentum and volatility features only; predict the five-session forward return relative to the same-day cross-sectional mean. Labels must end before 2018.
- Compare daily vs weekly target updates for both new models and the original five-day reversal signal. Weekly decision is the first observed session of the ISO week; execution at the following session close. Hold actual shares (drifting weights) between rebalances; charge carry daily and costs only on executions. No cost-free forced liquidation assumed at end.
- Include cash as a zero-interest, zero-exposure reference. Use baseline frictions and no position leverage. Report gross and net results and signal activity.
- Treat all 2018–2025 results as descriptive; do not select the best historical variant and call it validated. Freeze any future selected specification before observing future returns, with prospective evaluation beginning no earlier than January 2027. No future test result is claimed. Keep vendor input snapshot locally if permitted, and record its hash.
- No factor neutrality, volatility targeting or financing realism beyond stated assumptions is claimed by this follow-up. Factor-neutral optimisation is a separate research hypothesis.
