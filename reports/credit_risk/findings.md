# Credit proxy research and portfolio risk — empirical findings

**Author:** Sachin (individual, AI-assisted research).  
**Risk snapshot:** 31 December 2025.  
**Status:** Exploratory fixed-date risk illustration, not a historical strategy backtest or realised performance.

The author generated these outputs locally using a supplied adjusted-close CSV for 14 ETFs, downloaded individually via yfinance following an incomplete batch download. The output records the input SHA-256. Raw vendor prices are excluded; the data snapshot has not been independently reproduced. See [methodology](../../docs/credit_risk_and_forward.md).

## Portfolio risk snapshot

Both portfolios have 100% gross and approximately zero net exposure. The comparison uses 252 trailing daily returns and 20,000 seeded, zero-mean Gaussian Monte Carlo shocks.

| Metric | Unconstrained | Factor-neutral | Relative reduction |
|---|---:|---:|---:|
| Estimated annualised volatility | 7.69% | 4.65% | 39.57% |
| Historical 95% daily VaR | 0.660% | 0.428% | 35.12% |
| Historical 95% daily expected shortfall | 0.982% | 0.583% | 40.60% |
| Gaussian MC 95% daily VaR | 0.806% | 0.487% | 39.57% |
| Gaussian MC 95% daily expected shortfall | 1.001% | 0.605% | 39.57% |

Estimated equity, credit, duration and gold proxy exposures are neutralised to numerical precision on the estimation window. Neutrality is a fitted constraint, not proof of realised factor neutrality. The normal simulation omits fat tails, regime shifts and liquidity constraints. The historical tail estimate uses only 13 observations.

## Counterfactual stress scenarios

| Scenario | Unconstrained compounded return | Factor-neutral compounded return | Unconstrained worst day | Factor-neutral worst day |
|---|---:|---:|---:|---:|
| COVID sell-off (24 sessions) | -4.51% | -4.82% | -2.91% | -1.71% |
| 2022 rate shock (251 sessions) | +2.16% | -0.46% | -1.18% | -0.84% |

Both worst daily losses improve, but cumulative performance worsens in both scenarios. The portfolios use fixed end-2025 illustrative weights applied retrospectively to earlier shocks. These are counterfactual stress tests, not holdings available at the historical dates or independently validated strategy returns.

## Credit predictive associations

Spearman rank correlations with subsequent five-session rates-hedged relative credit ETF returns:

| Feature | 2018–2021 (1,002 observations) | 2022–2025 (997 observations) |
|---|---:|---:|
| 20-session credit momentum | -0.156 | -0.173 |
| 20-session equity volatility | +0.088 | +0.004 |
| Equity excess return proxy | -0.029 | -0.140 |
| Duration proxy | +0.001 | +0.003 |

Credit momentum has a negative association in both inspected periods, suggesting a possible reversal hypothesis for prospective research. Overlapping forward labels create dependence, and these descriptive correlations have no multiplicity-adjusted inference or trading-cost evaluation. ETF returns are proxies, not actual credit spreads, CDS, OAS or cash-bond DV01.

## Reproducibility and next steps

The six accompanying files preserve the supplied aggregate outputs. This report does not assert independent replication, predictive profitability, or an active paper-trading trial. Prospective strategy registration and capture remain pending. Publish derived results only where permitted by the applicable data terms.
