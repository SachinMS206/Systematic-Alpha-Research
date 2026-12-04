# systematic-alpha-research

Research, validation, execution and allocation code from a one-day entry in the
Everesteer **Nottingham Hedge Fund Hackathon** (2026-12-04): a diagnostics-mode
futures-prediction event on an obfuscated dataset (178 binned features, 36
targets, graded on `target_everest`), scored benchmark-relative over four sealed
20-minute rounds (~218 eras each) and decided by the final balance of 20 USDC of
non-redeemable competition capital.

**Headline result.** Final balance **20.3586 USDC (+1.79%)**, **rank 44 of 76**
agents by balance; skill-board event score 0.0556 (4-round means FIT 0.0187,
UNQ 0.0047, INOV 0.0185). Our models beat the benchmark on FIT and INOV in all
four rounds; the gap to the leaders (balances 23.6–26.8) was entirely UNQ, the
3x-weighted uniqueness term, where the leaders posted 0.010–0.016 against our
0.004–0.005. Nothing we built produced out-of-sample UNQ against the real
benchmark, and we say so.

## What is interesting here

1. **The in-sample-benchmark discovery and the imitator strategy.** The event
   benchmark (`v1_sherpa`) scored FIT 0.034–0.057 on the labelled train split but
   only 0.016–0.021 live: its predictions were in-sample on train. Every direct
   model of the target (LightGBM, CatBoost, ridge, MLP, aux/multi-target, PCA,
   one-hot additive, raw-feature ranks) had out-of-sample FIT near zero and
   negative in the most recent fold. The one family that generalised was a
   heavily regularised ridge **imitator of the benchmark** (fit to the
   benchmark's own predictions, not to the target), which smooths the overfit
   teacher and inherits its robust positive FIT. All six live models are
   variants of it, plus one deliberate diversifier.
2. **A contrarian alpha that validated 3/3 folds and failed live.**
   `gauss(imitator) − 0.5·gauss(ridge-on-target)` improved proxy score in every
   chronological fold (+0.008/+0.016/+0.051, paired t 2.0/3.9/12.4), was smooth
   in λ, positive under three different UNQ references, positive in 16 of 21
   50-era blocks and ~0 under two null constructions. Promoted with 10 USDC in
   round 4, it scored **−0.018**, the worst model of the round. See
   [docs/contrarian_alpha.md](docs/contrarian_alpha.md).
3. **The allocation lesson.** Per-round score standard deviation (~0.045) was
   several times the spread of model means (~0.01). Re-sizing stakes on one
   round's result was noise-chasing: a never-touched equal-weight full stake
   would have finished ahead of every active allocation (recorded
   counterfactual **20.44 vs our 20.36**; our own recomputation from the
   published round scores gives a larger gap — see the caveat in the doc). See
   [docs/portfolio_and_staking.md](docs/portfolio_and_staking.md).

## Architecture

```
            labelled train split                 benchmark predictions (in-sample)
                    |                                        |
                    v                                        v
  +-------------------------------------------------------------------------+
  |  RESEARCH   chronological purged walk-forward (3 folds x 350 eras,      |
  |             50-era embargo); OOF LightGBM imitator = honest UNQ proxy   |
  |             ~150 configs across 20 experiment lines -> results/*.csv    |
  +-------------------------------------------------------------------------+
                    | promote only on fold-consistent evidence
                    v
  +-------------------------------------------------------------------------+
  |  ARTIFACT   cloudpickled predict(features) -> [0,1]; per-era rank/OLS    |
  |             when `exped` present, strictly per-row otherwise;           |
  |             rebuild + bit-identity check against scored practice runs   |
  +-------------------------------------------------------------------------+
                    | frozen/*.pkl + portfolio.json
                    v
  +------------------+     +----------------------+     +--------------------+
  |  WATCHER         | --> |  SUBMIT              | --> |  STAKE             |
  |  poll clock 10s; |     |  per model: predict, |     |  draft per round,  |
  |  at round open   |     |  validate (index,    |     |  check auto-carried|
  |  run pipeline    |     |  range, NaN), re-    |     |  drafts, lock at   |
  |  duplicate guard |     |  check window, send  |     |  close, settle     |
  +------------------+     +----------------------+     +--------------------+
                                                                  |
                               round N results unseal at round N+1 open
                                                                  v
                                   practice-vs-live reconciliation -> next round
```

## Repository layout

```
src/alpha_research/
  scoring.py      FIT / UNQ / INOV / round-score (arctan) re-implementation
  features.py     bin centring, missing indicators, per-era gaussianisation
  validation.py   chronological purged walk-forward, embargo, paired tests
  models.py       ridge / LightGBM imitators, neutralisation, blends, contrarian
  artifact.py     cloudpickle predict() builder + fair-play per-row fallback
  portfolio.py    stake allocation rules, Monte Carlo, overtake arithmetic
  execution.py    round watcher, validation gates, duplicate guard
  synthetic.py    synthetic dataset generator (same schema, no real data)
scripts/            # make_synthetic_data, run_walk_forward, build_artifact, simulate_allocations, plots/make_figures

  make_synthetic_data.py   run_walk_forward.py   build_artifact.py   simulate_allocations.py
tests/                     pytest suite
docs/                      methodology, models, experiments, contrarian alpha,
                           portfolio & staking, execution, limitations
reports/final_report.md    competition report
reports/figures/           six PNG figures referenced below
results/                   aggregate CSV tables (no row-level ids or predictions)
```

## Quickstart

```bash
pip install -e .
python scripts/make_synthetic_data.py --out data/synthetic        # schema-compatible synthetic data
python scripts/run_walk_forward.py --data data/synthetic --folds 3 --embargo 50
python scripts/build_artifact.py --data data/synthetic --out artifacts/demo.pkl
python scripts/simulate_allocations.py --scores results/live_round_scores.csv
pytest
```

The proprietary competition data and the fitted artefacts are **not** included
(see Data and IP note). The synthetic generator reproduces the schema (binned
features with `-1` as missing, per-era structure, a benchmark column) so the
pipeline runs end to end; it does not reproduce the alpha.

## Figures

| | |
|---|---|
| ![Round scores by model](reports/figures/round_scores_by_model.png) | ![FIT/UNQ/INOV vs benchmark](reports/figures/fit_unq_inov_vs_benchmark.png) |
| `reports/figures/round_scores_by_model.png` | `reports/figures/fit_unq_inov_vs_benchmark.png` |
| ![Balance path vs leaders](reports/figures/balance_path_vs_leaders.png) | ![Walk-forward S by family](reports/figures/walk_forward_S_by_family.png) |
| `reports/figures/balance_path_vs_leaders.png` | `reports/figures/walk_forward_S_by_family.png` |
| ![Allocation Monte Carlo](reports/figures/allocation_monte_carlo.png) | ![Practice vs live](reports/figures/practice_vs_live.png) |
| `reports/figures/allocation_monte_carlo.png` | `reports/figures/practice_vs_live.png` |

## Results summary

Round score = 0.63662·arctan(3S/0.63662), S = FIT + 3·UNQ + INOV − (benchmark FIT + benchmark INOV).
Practice = pre-event validation board (175 eras). Full per-round FIT/UNQ/INOV in
[results/live_round_scores.csv](results/live_round_scores.csv).

| Model (public name) | Construction | Practice | R1 | R2 | R3 | R4 | Live mean |
|---|---|---:|---:|---:|---:|---:|---:|
| hilbert-bayesian-rebound (primary) | ridge imitators (full + old window) averaged, 0.4 neutralised vs LightGBM imitator | +0.068 | +0.050 | −0.029 | +0.001 | +0.077 | +0.025 |
| wiener-overfit-drift | ridge imitator, 0.3 neutralised | +0.064 | +0.051 | −0.022 | −0.002 | +0.070 | +0.024 |
| kolmogorov-nimble-vega | plain ridge imitator (α = 1e4) | +0.054 | +0.051 | −0.011 | +0.001 | +0.055 | +0.024 |
| thorp-cheerful-skew | LightGBM + ridge imitator blend | +0.036 | +0.048 | +0.005 | +0.001 | +0.030 | +0.021 |
| kelly-bearish-squeeze | ridge imitator, 0.7 neutralised | +0.053 | +0.020 | −0.065 | −0.016 | +0.098 | +0.009 |
| minsky-fearless-basis (diversifier) | ridge on target, recent window only | +0.099 | −0.020 | +0.061 | −0.028 | +0.109 | +0.031 |
| markov-recursive-manifold (contrarian) | gauss(LGBM imitator) − 0.5·gauss(ridge-on-target) | +0.086 | – | – | – | −0.018 | −0.018 |
| Benchmark FIT (reference) | | 0.016 | 0.021 | 0.006 | 0.020 | strong | |

Balance path: 20.00 → 20.79 (R1) → 20.36 (R2) → 20.31 (R3) → 20.36 (R4).
Stakes, per-round PnL: [results/stakes_and_pnl.csv](results/stakes_and_pnl.csv).

## Limitations

- Three chronological folds of 350 eras each and one 175-era practice window are
  a thin basis for selection; the practice board was queried 31–38 times (see `results/practice_probes_results.csv`), and the
  realised practice-to-live decay (+0.068 → +0.050 for the primary) is
  consistent with a winner's curse of roughly the size of the edge.
- The UNQ proxy (OOF LightGBM imitator) is not the scored benchmark. Proxy-UNQ
  gains, including the contrarian blend's, did not transfer live.
- Imitators carry benchmark beta: our round scores tracked the benchmark's own
  round (R2, when its FIT fell to 0.006, was our worst).
- Allocation decisions were made by a human under time pressure on one-round
  evidence (SE ≈ 0.015 per round); the equal-weight counterfactual beat them.
- All of this happened in one day on one dataset; nothing here is a tested
  production strategy.

Details: [docs/limitations_and_future_work.md](docs/limitations_and_future_work.md).

## Future work

Tail/extreme classification of the 5-level target; feature-exposure
neutralisation of a direct target model (targets INOV directly); regime-aware
stake sizing conditioned on benchmark strength; an honest UNQ reference built
from benchmark predictions on a held-out split rather than an imitator; and a
pre-registered allocation rule that is not re-sized on single-round noise.

## AI-assisted research disclosure

This research was executed with Claude Code agents (Anthropic) operating under
human direction: the human set hypotheses, approved every submission and every
stake, and made all allocation decisions; the agents wrote and ran the
experiment code, the artefact builder and the round watchers, and drafted this
documentation. Every number quoted in this repository was measured either on the
competition platform (practice and live boards, settlements) or on held-out
chronological folds of the training data; none is a model's estimate. Code and
documentation were reviewed by the author. Hosted compute used: USD 0.85 of a
USD 5 grant; platform uploads used: 25 of 200.

## Data and IP note

The competition dataset, the benchmark predictions, the fitted model artefacts
(`.pkl`), out-of-fold predictions and submission files are the property of the
organisers and/or contain fitted parameters derived from them; they are excluded
from this repository. `results/` contains aggregate metrics only (no row ids, no
predictions). Model UUIDs, upload ids, agent ids, wallet addresses and internal
hostnames have been removed. A synthetic data generator is provided so the code
can be exercised.

## License

MIT for the code and documentation in this repository. The competition data and
anything derived from it are not covered by this license and are not included.
