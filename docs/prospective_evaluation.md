# Prospective evaluation proposal (not yet executed)

Candidate selected for further research after historical inspection: weekly relative LightGBM as implemented in `src/alpha_research/relative_value_followup.py`. Selection is based on the exploratory study and is not independent evidence. This document is a proposal; freeze the specification, exact input snapshot, code commit and evaluation runner before the first future signal.

- Freeze the existing 14-ETF universe, pre-2018 training cutoff, six within-date demeaned momentum/volatility features, five-session relative target, model hyperparameters and rank-weight mapping. No retraining or parameter selection during evaluation.
- Weekly decisions on the first observed trading session of each ISO week, execution at the following close. Hold shares between rebalances, with the baseline frictions in the existing implementation. Initialise in cash. Report turnover and exposures.
- Propose January–December 2027 as the first prospective window, with a zero-interest cash reference and a predeclared risk-matched benchmark if one is implemented before the start. Record executable price timestamps, assumptions and missing-data handling. Archive every signal and report all outcomes, including negative ones.
- Do not tune to future observations. Any changed specification becomes a separate experiment. Report full-period net CAGR, Sharpe, volatility, drawdown and uncertainty; a one-year test is still limited evidence.
- The current historical CLI stops at 2025. A future runner and immutable data capture must be implemented and tested before prospective evaluation can begin. No future performance or prospective registration is claimed here.

## Implementation update (December 2026)

A forward runner, freeze procedure and optional local macOS scheduler are now implemented in `scripts/run_forward_paper.py`, `src/alpha_research/paper_forward.py` and `scripts/install_paper_schedule.py`. See [credit, risk and forward protocol](credit_risk_and_forward.md). The trial is not registered or running until the author freezes a specific clean Git commit and installs/runs the scheduler. The benchmark remains zero-interest cash; no risk-matched benchmark is implemented for this trial. Local hashes provide auditability, not independent immutable registration. No prospective results are reported.
