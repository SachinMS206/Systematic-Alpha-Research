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

A single event, three chronological folds, repeated practice-set queries, correlated model outputs and only four live rounds provide limited evidence. Benchmark-relative uniqueness was not reliably established. A separately identified public-data study with pre-registered hypotheses and untouched test windows is the proposed next research stage. The illustrative market-price module is available, but a real-data study has not been performed.

## Authorship, data and licence

I entered the hackathon individually, directed the AI-assisted research workflow, set research priorities and approved the live submissions and allocation decisions. Claude Code agents generated and executed much of the research code and drafted the original documentation. This repository includes subsequent AI-assisted editing. The code and results should not be represented as independently hand-written or independently replicated.

Original competition data, fitted models, row-level predictions, credentials and restricted platform artifacts are not distributed. The repository includes aggregate research results and synthetic examples. The MIT licence applies only to the code and documentation the author has the right to distribute; third-party materials retain their applicable terms. See [LICENSE](LICENSE).
