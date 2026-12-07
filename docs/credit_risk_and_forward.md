# Credit, portfolio risk and prospective research

**Author:** Sachin, individual AI-assisted research. This extension is independent of the original competition and preserves the earlier historical studies without modification. No prospective observations, real trades or new historical market results are included with this release.

## Credit research and risk illustration

```bash
python -m pip install -e '.[dev,research]'
python scripts/run_credit_risk.py --download --out data/credit_risk
```

Alternatively use `--prices PATH` for a licensed adjusted-close CSV with `date` and the 14 ETF columns in the existing universe. `--synthetic` uses generated data and prints an explicit synthetic source label. Outputs are local under ignored `data/`; do not distribute vendor data or derived reports without permission.

The module estimates each of HYG and LQD's empirical rate beta against IEF minus SHY with a 60-session rolling covariance/variance, lagged one observation. It removes this exposure and compares the hedged return series. The four descriptive Spearman rank correlations compare credit momentum, equity volatility, equity returns and duration proxies to subsequent five-session hedged relative return (decision at close t, first return t+2). The final six observations of each evaluation split are removed so labels do not cross the boundary. These are descriptive overlapping-label associations, **not** multiple-testing-adjusted significance tests, tradable forecasts, OAS, CDS spreads or cash-bond DV01. No FRED yields or credit spread series are used; obtaining licensed point-in-time spreads and rates would be a separate study.

A fixed 2025 year-end illustrative portfolio compares an equal-dollar ranked momentum target with a constrained optimisation. Trailing 252 daily returns estimate covariance and factor loadings (SPY–SHY, HYG–LQD, TLT–SHY, GLD). SLSQP maximises standardised score minus a variance penalty subject to net zero, estimated factor betas zero, gross ≤100%, individual target ≤15%, and subsequently scales down to an 8% annual volatility cap using a ridge-adjusted covariance. It may hold less gross exposure, including cash. Factor neutrality is an estimate, not realised neutrality; drift between trades can break target limits. No backtested P&L is claimed for this optimiser.

Historical 95% VaR uses the empirical loss quantile; ES averages the largest ceil(5% × n) losses. Gaussian Monte Carlo uses 20,000 zero-mean one-day portfolio shocks at the estimated portfolio variance with seed 17. This is not a calibrated tail forecast; it ignores fat tails, nonlinear instruments, regime changes, and liquidity. Historical stress scenarios apply fixed illustrative year-end 2025 weights to the COVID sell-off and 2022 rate shock; these are counterfactual stress scenarios, not past strategy holdings. Negative loss statistics can arise if all sampled returns are positive. All output returns are fractions, not percentages.

## Freeze the 2027 paper trial

**Status (December 2026):** the freeze has been run locally by the author. The frozen LightGBM model was trained on 26,418 pre-2018 observations; the frozen directory is archived privately and is not distributed. No prospective results exist until 2027 observations are recorded.

After reviewing and committing the upgrade, **before January 2027**, run on a clean checkout:

```bash
python scripts/run_forward_paper.py freeze
```

The default directory `data/paper_2027` is ignored. The freeze stores a pre-2018 adjusted-price training CSV, native LightGBM model, full specification, code commit and environment versions, plus hashes. It refuses overwrites or registration after the start date. Archive the directory privately; publish only the manifest hash (e.g. in a GitHub release note) before the first signal if permitted. This is a local audit trail, not a trusted third-party timestamp or tamper-proof ledger. The historical training snapshot may differ from the earlier exploratory download. The candidate specification is unchanged, but exact historical model equality has not been established. Keep a dedicated frozen checkout and environment for this experiment; later commits or dependency upgrades invalidate the frozen configuration. The 2027 trial is prospective only if registration and data capture occur on time.

`python scripts/run_forward_paper.py daily` processes only today's eligible NYSE session, at least 30 minutes after official close in New York. It checks the expected consecutive session and latest 121 sessions against the exchange calendar, rejects missing prices, and starts in cash on the first trading session of 2027. Signals on the first trading session of each ISO week are queued for execution at the next session's adjusted close. Returns are credited only after positions are held. Costs: 5 bps commission, 2 bps slippage, 100 bps annual borrow and 300 bps negative-cash financing; cash earns zero. The price source is a daily total-return approximation; no actual orders, borrow locates, broker fills or executable price claims. Daily input snapshots and hashes capture the vendor vintage used; later adjustments do not rewrite prior ledger returns. The runner does not independently confirm quote freshness beyond date/completeness. If the provider returns stale, missing or delayed values, or the machine is off during the entire eligible window, report the failure: no silent backfill or resetting. A new experiment needs a separately registered protocol. Archive the journal and snapshots securely and review error logs.

The current risk optimiser is separate from this frozen strategy, not silently applied to it. Benchmark is zero-interest cash; the earlier SPY and equal-weight comparisons are long-only and are not risk-matched. No claim of independent alpha or investment advice is made.

### Automatic daily local reporting (macOS)

After freezing the model, with the research environment active:

```bash
python scripts/install_paper_schedule.py --out "$HOME/Library/LaunchAgents/com.alpha-research.paper2027.plist"
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/com.alpha-research.paper2027.plist"
```

The LaunchAgent invokes the Python executable in the current environment every 15 minutes; the runner exits without data retrieval on ineligible dates/times or already recorded sessions. Keep the Mac logged in, awake and connected during the eligible post-close window. It does not run in the cloud, and launchd behaviour during sleep/restarts is not guaranteed. Logs are in `data/paper_logs/`. To stop it:

```bash
launchctl bootout "gui/$(id -u)" "$HOME/Library/LaunchAgents/com.alpha-research.paper2027.plist"
```

The daily process writes a hypothetical ledger, latest summary JSON, and position history under `data/paper_reports/`. The journal is the source of truth and report files can be regenerated with `python scripts/run_forward_paper.py report`. An exclusive local directory lock and atomic replace protect against duplicate/concurrent writes; stale locks require investigation rather than automatic removal. Local files can be edited by the owner and do not constitute an immutable third-party registry. No scheduled service has been installed by this release.

### Dashboard

```bash
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

Four interactive views: original historical backtest, exploratory follow-up, credit/risk analysis and forward paper observations. The latter stays empty until data are recorded. Local-only dashboard; avoid exposing it on a public interface. It does not execute trades or download data. Requires the optional research dependencies.

## Verification and limitations

Tests cover empirical loss-tail calculations, seeded MC, factor/gross/asset/volatility constraints, feature prefix invariance, paper execution lag, duplicate/changed-specification rejection, exchange session timing, missing-session rejection, frozen model integrity and report generation with synthetic data and a simulated clock. Existing historical studies are not recalibrated or overwritten. Synthetic validation checks code behaviour, not profitability. The author subsequently generated the actual historical-price risk illustration locally; see [empirical findings](../reports/credit_risk/findings.md). Streamlit started locally, but all views and the macOS scheduler have not been independently tested. The forward test requires observations in 2027; no future performance is available today.
