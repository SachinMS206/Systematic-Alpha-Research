# Final report — Everesteer Nottingham Hedge Fund Hackathon, 2026-12-04

Research author and individual participant (event username): Sachin. Event: diagnostics-mode futures prediction, money event with
20 USDC of non-redeemable competition capital per agent; one-hour build window
(18:42–19:42 UTC), four sealed 20-minute rounds (~218 eras each, 19:42–21:07
UTC), winner by final stake balance.

## 1. Outcome

| | |
|---|---|
| Final balance | **20.3586 USDC** (principal 20.00) |
| Cumulative simulated portfolio return | **+1.79%** |
| Opening-round simulated portfolio return | +3.94% |
| Four-round mean metrics | FIT 0.0187, UNQ 0.0047, INOV 0.0185 |
| Balance path | 20.00 → 20.79 → 20.36 → 20.31 → 20.36 |

Figures: `reports/figures/portfolio_balance.png`,
`reports/figures/round_scores_by_model.png`.

## 2. Round scores, all models

Round score = 0.63662·arctan(3S/0.63662), S = FIT + 3·UNQ + INOV − (benchmark FIT + INOV).

| Model | Practice | R1 | R2 | R3 | R4 | Live mean |
|---|---:|---:|---:|---:|---:|---:|
| hilbert-bayesian-rebound (primary imitator ensemble, 0.4 neutralised) | +0.068 | +0.050 | −0.029 | +0.001 | +0.077 | +0.025 |
| wiener-overfit-drift (imitator, 0.3 neutralised) | +0.064 | +0.051 | −0.022 | −0.002 | +0.070 | +0.024 |
| kolmogorov-nimble-vega (plain ridge imitator) | +0.054 | +0.051 | −0.011 | +0.001 | +0.055 | +0.024 |
| thorp-cheerful-skew (LightGBM + ridge imitator) | +0.036 | +0.048 | +0.005 | +0.001 | +0.030 | +0.021 |
| kelly-bearish-squeeze (imitator, 0.7 neutralised) | +0.053 | +0.020 | −0.065 | −0.016 | +0.098 | +0.009 |
| minsky-fearless-basis (ridge on target, recent window) | +0.099 | −0.020 | +0.061 | −0.028 | +0.109 | +0.031 |
| markov-recursive-manifold (contrarian blend) | +0.086 | – | – | – | −0.018 | −0.018 |
| Benchmark FIT | 0.016 | 0.021 | 0.006 | 0.020 | strong | |

### FIT / UNQ / INOV per model and round

| Model | R1 | R2 | R3 | R4 |
|---|---|---|---|---|
| hilbert | .0218 / .0049 / .0210 | .0031 / −.0014 / .0046 | .0169 / .0018 / .0166 | .0225 / .0066 / .0219 |
| wiener | .0222 / .0046 / .0215 | .0037 / −.0011 / .0053 | .0172 / .0013 / .0169 | .0225 / .0058 / .0219 |
| kolmogorov | .0229 / .0042 / .0223 | .0046 / −.0005 / .0062 | .0181 / .0010 / .0178 | .0220 / .0044 / .0214 |
| thorp | .0231 / .0037 / .0225 | .0059 / .0005 / .0074 | .0186 / .0007 / .0183 | .0207 / .0025 / .0201 |
| kelly | .0171 / .0046 / .0164 | −.0001 / −.0032 / .0012 | .0132 / .0024 / .0129 | .0213 / .0097 / .0209 |
| minsky | .0164 / .0005 / .0161 | .0092 / .0046 / .0105 | .0142 / .0004 / .0140 | .0240 / .0094 / .0229 |
| contra | – | – | – | .0151 / .0009 / .0144 |
| benchmark (FIT / – / INOV) | .0206 / – / .0201 | ≈.0058 / – / ≈.0073 | ≈.0195 / – / ≈.0192 | strong |

Imitation models showed useful FIT and INOV, but performance varied by round and neutralisation level. UNQ remained a limitation despite its 3x weight in the scoring function. Figure: `reports/figures/fit_unq_inov_vs_benchmark.png`.

## 3. Stakes and PnL

| Round | Stakes (USDC) | PnL | Balance |
|---|---|---:|---:|
| 1 | hilbert 13 / kolmogorov 3 / minsky 1 | +0.787 | 20.787 |
| 2 | hilbert 13.65 / kolmogorov 3.15 (auto-carried) | −0.428 | 20.360 |
| 3 | thorp 6 / kolmogorov 5 / hilbert 3 / minsky 2 | −0.046 | 20.313 |
| 4 | contra 10 / thorp 4 / kolmogorov 2 | +0.045 | 20.359 |

Recomputed hindsight counterfactuals from the archived scores: equal weight
across the six four-round models, fully allocated, **21.7940 USDC**; actual
relative weights scaled to full allocation, **20.3923 USDC**; recorded actual
balance **20.3586 USDC**. The original equal-weight figure of 20.44 could not
be reconciled. See `scripts/reconcile_results.py` and the portfolio note.
These are retrospective comparisons using rounded scores, not forecasts.

## 4. The contrarian outcome

`gauss(LightGBM imitator) − 0.5·gauss(ridge-on-target)` improved proxy S in
all three chronological folds (+0.008/+0.016/+0.051; paired t 2.0/3.9/12.4),
was smooth in λ, positive under three UNQ references and in 16 of 21 50-era
blocks, ≈0 under two null constructions, and scored +0.086 on the practice
board. Promoted in round 4 with 10 USDC, it scored −0.018 (UNQ 0.0009) while
the models it displaced scored +0.077 to +0.109. The main robustness tests used proxy references; the additional check against the shipped benchmark was in-sample and therefore not an unbiased live comparison. Full note:
`docs/contrarian_alpha.md`.

## 5. Research volume and cost

- ~150 configurations screened on chronological purged folds (52 linear/kernel
  screen, 12 hosted learners, ~85 across 20 experiment lines); every line is
  tabulated in `docs/experiments.md` and `results/`.
- 31 practice-board probes by the running count; 38 server-scored practice runs reconstructed in `results/practice_probes_results.csv`.
- 25 live uploads of 200 (6 models × 4 rounds + the contrarian).
- Hosted compute: USD 0.85 of a USD 5 grant.
- LLM expenditure: not recorded as an exact research-only total; post-event documentation also used the provider allowance.
- Box: 2 cores, 9.7 GB; two experiments OOM-killed.

## 6. What worked

1. **Diagnosing the in-sample benchmark** within the first hour and pivoting to
   imitators. Every direct-target learner (9 hosted + ~15 local configurations)
   was negative out of sample; the imitators were positive in every fold and in
   three of four live rounds.
2. **Honest validation.** OOF proxy for UNQ, 50-era embargo verified against
   target autocorrelation, paired per-era tests, every fold reported. The audit
   found no methodological bug, and the practice-to-live decay was predicted in
   writing before round 1.
3. **Execution.** 25/25 submissions accepted, none late or duplicated;
   bit-identity checks on every artefact; validation gates; duplicate guard;
   auto-carried drafts caught every round.
4. **Round 1.** +0.787 USDC, consistent with the initial hypothesis.

## 7. What did not work

1. **UNQ.** No approach established reliable incremental uniqueness against the real benchmark. Eleven
   lines of research aimed at it (non-benchmark features, feature weighting,
   UNQ-targeted selection, multi-target loadings, raw-feature ranks,
   contrarian) and none transferred.
2. **Benchmark beta.** Imitators fell below the benchmark in the round its FIT
   collapsed (R2, −0.43 USDC on a concentrated position).
3. **Allocation.** Re-sizing on one- and two-round evidence, against the
   written rule; a 13/17 concentration in R1–R2; and the largest R4 position on
   a model with zero live rounds. The equal-weight hindsight comparison exceeded the realised balance.
4. **Practice-board over-use.** 31–38 looks on one window; selection across many probes likely inflated the best practice scores; the exact bias is unknown.

## 8. Lessons

- A fold-robust result measured against a proxy is a result about the proxy.
  Before promoting anything whose claimed gain is in a term defined relative to
  a reference, test it against the actual reference or do not size it.
- When the per-round sd (~0.045) is several times the spread of model means
  (~0.01), there is no information in one round's ranking. Pre-commit the
  allocation and the conditions for changing it.
- An imitator of a strong benchmark is a leveraged bet on the benchmark's
  regime. That is fine as long as it is sized as such.
- A one-hour build window rewards the first correct diagnosis more than the
  twentieth experiment. The diagnosis was right; the 19 that followed changed
  nothing that mattered except the one that hurt.
- Operations were not the binding constraint. Judgement under a 20-minute clock
  was.

## 9. AI assistance

I directed the AI-assisted research as an individual participant, set research priorities, approved every submission and stake, and made the allocation decisions. Claude Code agents generated and executed much of the research code. The report distinguishes recorded platform measurements and held-out fold results from illustrative assumptions and retrospective calculations.
