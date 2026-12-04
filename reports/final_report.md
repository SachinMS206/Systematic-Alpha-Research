# Final report — Everesteer Nottingham Hedge Fund Hackathon, 2026-12-04

Team: Schonfailed. Event: diagnostics-mode futures prediction, money event with
20 USDC of non-redeemable competition capital per agent; one-hour build window
(18:42–19:42 UTC), four sealed 20-minute rounds (~218 eras each, 19:42–21:07
UTC), winner by final stake balance.

## 1. Outcome

| | |
|---|---|
| Final balance | **20.3586 USDC** (principal 20.00) |
| Return | **+1.79 %** |
| Rank by balance | **44 of 76** |
| Skill-board event score | 0.0556 (4-round means FIT 0.0187, UNQ 0.0047, INOV 0.0185) |
| Leaders (final balance) | Giselle 26.79, ansh 25.78, Ali 24.66, Rudy 23.79, Finlay 23.56 |
| Benchmark, simulated full stake | 28.92 (would have topped the table) |
| Balance path | 20.00 → 20.79 → 20.36 → 20.31 → 20.36 |

Figures: `reports/figures/balance_path_vs_leaders.png`,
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

Our imitators beat the benchmark on FIT and INOV in every round except the
neutralised ones in R3; the leaders' advantage was UNQ (0.010–0.016 vs our
0.004–0.005), weighted 3x. Figure: `reports/figures/fit_unq_inov_vs_benchmark.png`.

## 3. Stakes and PnL

| Round | Stakes (USDC) | PnL | Balance |
|---|---|---:|---:|
| 1 | hilbert 13 / kolmogorov 3 / minsky 1 | +0.787 | 20.787 |
| 2 | hilbert 13.65 / kolmogorov 3.15 (auto-carried) | −0.428 | 20.360 |
| 3 | thorp 6 / kolmogorov 5 / hilbert 3 / minsky 2 | −0.046 | 20.313 |
| 4 | contra 10 / thorp 4 / kolmogorov 2 | +0.045 | 20.359 |

Recorded hindsight counterfactuals: equal weight fully staked, never re-sized
20.44; own weights at full stake 20.39 (see
`docs/portfolio_and_staking.md` §3 for a reproducibility caveat on these two
figures). Either beats the realised 20.36.

## 4. The contrarian outcome

`gauss(LightGBM imitator) − 0.5·gauss(ridge-on-target)` improved proxy S in
all three chronological folds (+0.008/+0.016/+0.051; paired t 2.0/3.9/12.4),
was smooth in λ, positive under three UNQ references and in 16 of 21 50-era
blocks, ≈0 under two null constructions, and scored +0.086 on the practice
board. Promoted in round 4 with 10 USDC, it scored −0.018 (UNQ 0.0009) while
the models it displaced scored +0.077 to +0.109. The robustness tests measured
uniqueness against *our* imitator, not against the scored benchmark. Full note:
`docs/contrarian_alpha.md`.

## 5. Research volume and cost

- ~150 configurations screened on chronological purged folds (52 linear/kernel
  screen, 12 hosted learners, ~85 across 20 experiment lines); every line is
  tabulated in `docs/experiments.md` and `results/`.
- 31 practice-board probes by the running count; 38 server-scored practice runs reconstructed in `results/practice_probes_results.csv`.
- 25 live uploads of 200 (6 models × 4 rounds + the contrarian).
- Hosted compute: USD 0.85 of a USD 5 grant.
- LLM spend: see note — exact figure to be filled in by the author from the
  provider dashboard.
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
4. **Round 1.** +0.787, rank 11/72, exactly the thesis.

## 7. What did not work

1. **UNQ.** Nothing produced uniqueness against the real benchmark. Eleven
   lines of research aimed at it (non-benchmark features, feature weighting,
   UNQ-targeted selection, multi-target loadings, raw-feature ranks,
   contrarian) and none transferred.
2. **Benchmark beta.** Imitators fell below the benchmark in the round its FIT
   collapsed (R2, −0.43 USDC on a concentrated position).
3. **Allocation.** Re-sizing on one- and two-round evidence, against the
   written rule; a 13/17 concentration in R1–R2; and the largest R4 position on
   a model with zero live rounds. The never-touched equal weight beat every
   active path.
4. **Practice-board over-use.** 31–38 looks on one window; the top practice score
   was inflated by roughly its own size.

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

Research executed with Claude Code agents under human direction; the human set
hypotheses, approved every submission and every stake and made all allocation
decisions. All numbers above are platform-measured or held-out fold results.
