# Systematic Alpha Research & Financial Machine Learning

**NEFS Quant × Everesteer — Nottingham Hedge Fund Hackathon 2026**

Financial machine learning · Purged walk-forward validation · Portfolio risk

**Author and event username:** Sachin | Individual entry | University of Nottingham | 4 December 2026

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![License MIT](https://img.shields.io/badge/License-MIT-lightgrey) [![CI](https://github.com/SachinMS206/Systematic-Alpha-Research/actions/workflows/ci.yml/badge.svg)](https://github.com/SachinMS206/Systematic-Alpha-Research/actions/workflows/ci.yml)

My end-to-end quantitative research framework for cross-sectional futures prediction, developed during the NEFS Quant × Everesteer Nottingham Hedge Fund Hackathon. The project investigates whether benchmark-relative signals generalise to unseen market data, with an emphasis on chronological validation, model diversification, reproducibility and operational reliability.

> **Scope:** This is a research prototype using obfuscated competition data and non-redeemable simulation capital. It is not a live trading system or evidence of achievable investment returns. The public reproduction uses synthetic data, not the original competition dataset.

## Research at a glance

| Research dimension | Scope |
|---|---:|
| Model configurations investigated | ~150 |
| Experimental research lines | 21 |
| Input features / auxiliary and primary targets | 178 / 36 |
| Chronological validation folds | 3 × 350 eras |
| Final live models | 7 |
| Accepted live submissions | 25 / 25 |
| Competition rounds | 4 |
| Opening-round simulated portfolio return | +3.94% |
| Simulated balance change | +1.79% (20.00 → 20.3586 USDC) |

These figures are taken from the event research records. I directed the research and development using AI coding agents; the historical results are not independently reproducible without the restricted original dataset.

## Research question

Can a model improve on a reference predictor while maintaining predictive fit and capturing independent signal? Three model families were investigated: regularised benchmark imitation, direct target prediction, and benchmark-relative residual or contrarian learning.

- **Benchmark distillation:** Ridge and LightGBM models learned a smoothed representation of the reference predictions. This produced the most reliable historical fit, but the models shared significant benchmark exposure.
- **Independent alpha:** Direct target learners, feature selection, multi-target projections and nonlinear models were tested. Most failed to generalise across chronological windows.
- **Contrarian residual blend:** Subtracting a regularised direct-target prediction from a benchmark imitator improved the historical proxy score in all three folds. The model failed on its only live round, illustrating the gap between historical robustness and genuine out-of-sample transfer.

## Research and execution architecture

```mermaid
flowchart LR
    A[Features and targets] --> B[Purged chronological validation]
    B --> C[Candidate models]
    C --> D[Benchmark-relative scoring]
    D --> E[Model selection and checks]
    E --> F[Prediction artifacts]
    F --> G[Submission validation]
    G --> H[Portfolio allocation]
    H --> I[Sealed round results]
    I --> J[Post-event analysis]
```

The pipeline separates training, validation, prediction generation, operational checks and allocation. No future labels are used for live prediction. The public implementation includes an offline execution abstraction and synthetic-data generator; it does not require a live platform account to exercise the research pipeline.

## Validation and scoring

The historical evaluation uses expanding chronological training windows, three 350-era validation folds, a 50-era embargo, and per-era metrics. Candidate evaluation includes paired per-era comparisons, block robustness and null controls. The competition score is:

`S = FIT + 3 × UNQ + INOV − (benchmark FIT + benchmark INOV)`

`round_score = (2/π) × arctan(3S / (2/π))`

FIT is mean per-era covariance of Gaussian-ranked predictions with the target; UNQ measures covariance after removing the benchmark direction; INOV measures covariance after removing the core-feature-average direction. A cross-fitted benchmark imitator was used as a historical UNQ proxy. A proxy improvement is not proof of incremental signal against the actual live benchmark.

For exact metric implementation and evaluation assumptions, see [methodology](docs/methodology.md) and [scoring.py](src/alpha_research/scoring.py).

## Results and diagnostics

![Research portfolio balance](reports/figures/portfolio_balance.png)

| Model performance | Validation diagnostics |
|---|---|
| ![Round scores by model](reports/figures/round_scores_by_model.png) | ![FIT UNQ INOV against the benchmark](reports/figures/fit_unq_inov_vs_benchmark.png) |
| ![Walk-forward score by model family](reports/figures/walk_forward_S_by_family.png) | ![Practice versus live performance](reports/figures/practice_vs_live.png) |

The simulation ended at 20.3586 USDC on an initial allocation of 20 USDC. The strongest live model score was +0.1092 in an individual round. The contrarian model's historical improvements (+0.008, +0.016, +0.051 in proxy S) did not transfer to its live round (−0.0184 round score). These are competition-specific metrics rather than annualised trading returns.

The full [model score table](results/live_round_scores.csv), [allocation ledger](results/stakes_and_pnl.csv) and [research report](reports/final_report.md) retain negative as well as positive results.

## Portfolio construction and risk

![Monte Carlo allocation sensitivity](reports/figures/allocation_monte_carlo.png)

The framework supports fixed and dynamic allocations, compounding, correlated model-score simulation and scenario-based target balances. Simulation inputs are uncertain assumptions or estimates from a very small sample; the outputs are not calibrated probabilities of future financial returns. The realised allocation was sensitive to recent performance, and a retrospective equal-weight calculation exceeded the realised balance. This is not evidence that the same allocation would outperform prospectively. The calculation is reproduced by `scripts/reconcile_results.py`.

## Quickstart

Python 3.11 or later; use a fresh virtual environment. LightGBM may require OpenMP on macOS (`brew install libomp` if needed).

```bash
git clone https://github.com/SachinMS206/Systematic-Alpha-Research.git
cd Systematic-Alpha-Research
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pytest
python scripts/make_synthetic_data.py --out data/synthetic
python scripts/run_walk_forward.py --data data/synthetic/train.parquet
python scripts/build_artifact.py --data data/synthetic/train.parquet --out data/artifacts
python scripts/simulate_allocations.py
python scripts/reconcile_results.py
python scripts/plots/make_figures.py
```

The synthetic pipeline demonstrates software functionality, not replication of the event's predictive results. The archived aggregate CSVs support regeneration of the research charts. Use only locally generated or otherwise trusted pickle artifacts.

## Repository structure

| Path | Purpose |
|---|---|
| `src/alpha_research/scoring.py` | Competition-specific scoring implementation |
| `src/alpha_research/features.py` | Feature encoding and transforms |
| `src/alpha_research/validation.py` | Purged chronological evaluation |
| `src/alpha_research/models.py` | Ridge, LightGBM, residual and ensemble models |
| `src/alpha_research/artifact.py` | Prediction artifact builder |
| `src/alpha_research/execution.py` | Execution abstraction and validation guards |
| `src/alpha_research/portfolio.py` | Allocation and Monte Carlo analysis |
| `src/alpha_research/synthetic.py` | Synthetic schema-compatible data |
| `src/alpha_research/market_backtest.py` | Separate illustrative market-price baseline |
| `scripts/`, `examples/` | Runnable research demonstrations |
| `tests/` | Unit and integration tests |
| `docs/`, `reports/`, `results/` | Methodology, research record, aggregate results |

## Technical documentation

- [Methodology](docs/methodology.md) · [Model architectures](docs/models.md) · [Experiment register](docs/experiments.md)
- [Contrarian signal investigation](docs/contrarian_alpha.md) · [Portfolio analysis](docs/portfolio_and_staking.md)
- [Execution architecture](docs/execution_architecture.md) · [Limitations and future work](docs/limitations_and_future_work.md)
- [Reproducibility and verification](reports/reproducibility.md)

## Optional market-data extension

The separate [market-price baseline](docs/market_data_extension.md) accepts a local adjusted-close CSV and demonstrates lagged cross-sectional momentum, transaction costs, turnover, drawdown and risk statistics. It is tested on toy prices, not evaluated on real market data; it does not reproduce the competition model.

## Limitations and next steps

A single event, three chronological folds, repeated practice-set queries, correlated model outputs and only four live rounds provide limited evidence. Benchmark-relative uniqueness was not reliably established. A separate historical ETF study and exploratory relative-value follow-up are reported below. The results are not prospective validation.

## Authorship, data and licence

I entered the hackathon individually, directed the AI-assisted research workflow, set research priorities and approved the live submissions and allocation decisions. Claude Code agents generated and executed much of the research code and drafted the original documentation. This repository includes subsequent AI-assisted editing. The code and results should not be represented as independently hand-written or independently replicated.

Original competition data, fitted models, row-level predictions, credentials and restricted platform artifacts are not distributed. The repository includes aggregate research results and synthetic examples. The MIT licence applies only to the code and documentation the author has the right to distribute; third-party materials retain their applicable terms. See [LICENSE](LICENSE).

## Independent multi-asset research extension

A separate fixed-specification study compares five cross-asset strategies and two benchmarks across 14 ETFs, with frozen 2010–2017 training, 2018–2021 validation and a 2022–2025 historical holdout. The code models transaction costs, slippage and borrow, and generates risk, sensitivity, regime, bootstrap uncertainty and factor exposure reports. The initial historical study and subsequent diagnostic and exploratory runs were executed on the author’s Mac using adjusted ETF closing prices. The supplied aggregate outputs are archived; the underlying vendor data are not redistributed. See [the study protocol](docs/multi_asset_study.md).

### Historical findings and relative-value follow-up

| Research result | 2018–2021 | 2022–2025 |
|---|---:|---:|
| Weekly relative-value LightGBM: net CAGR | −7.18% | +4.27% |
| Annualised Sharpe (zero risk-free rate) | −0.83 | +0.63 |
| Maximum drawdown | −28.31% | −7.69% |
| Mean daily turnover | 13.44% | 14.13% |

The follow-up was designed after the original historical holdout was inspected; both periods are exploratory for this specification. Relative targets and within-date demeaned asset features resolved constant cross-sectional predictions (1,003/1,003 nonconstant prediction days in 2022–2025). Weekly rather than daily rebalancing reduced mean daily turnover by 64.47% in that period. The negative earlier period precludes a claim of persistent alpha. The modelled costs are assumptions, not realised execution costs.

- [Original five-strategy historical report](reports/multi_asset/study_summary.md)
- [Diagnostic conclusions](docs/holdout_diagnostic_conclusions.md)
- [Follow-up findings, all variants and limitations](reports/relative_value/findings.md)
- [Prospective evaluation proposal](docs/prospective_evaluation.md)

The research extension requires optional `yfinance` for price retrieval. A user-supplied adjusted-close panel can be used instead. Historical downloads can change; input hashes differ across the three runs and exact data-level reproduction has not been established. The published CSVs are aggregate outputs supplied by the author, not independently rerun by the reviewer.

## Credit, risk and forward-paper infrastructure

The next research layer adds ETF-based credit/rates attribution, constrained factor-neutral allocation with gross and single-name limits, volatility scaling, historical VaR and expected shortfall, 20,000-path Gaussian risk simulation, and fixed-weight stress scenarios. It also includes a local four-view interactive research dashboard and a forward-only paper ledger with a frozen pre-2018 model, calendar-aware execution, input-vintage hashes and daily reporting for a 2027 trial. **Freeze status:** the author has run the freeze locally, registering a LightGBM model trained on 26,418 pre-2018 observations; the frozen artefacts are archived privately and prospective observations begin on the first trading session of 2027. These are new software capabilities, not new realised or validated market performance. No broker connectivity or real trades are implemented. The credit module uses ETF proxies rather than actual spreads or yields, and the optimiser has not been backtested on real prices. See the [credit, risk and forward protocol](docs/credit_risk_and_forward.md) for setup, scheduling and limitations.

### Credit and portfolio risk findings

The subsequent local fixed-date illustration (31 December 2025) reduced estimated annualised volatility from 7.69% to 4.65% (39.57% reduction), historical daily 95% VaR by 35.12%, and historical expected shortfall by 40.60%, using a 252-session estimation window and 20,000 Gaussian Monte Carlo shocks. Estimated equity, credit, duration and gold proxy exposures were constrained to zero. Historical stress scenarios had mixed results: smaller worst daily losses, but worse cumulative returns in both scenarios. These are estimated, fixed-weight counterfactual risk comparisons, not strategy P&L or independent validation. [Read the empirical findings](reports/credit_risk/findings.md).
