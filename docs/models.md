# Models

Seven models were submitted live; four further candidates were built, rehearsed
on the practice board and rejected. All numbers are platform-scored (practice /
live) or held-out fold results. Public names were assigned by the platform.

## Common ingredients

- **Features.** The 178 bin codes centred as `(bin − 4.5) / 2.87`, with `-1`
  (missing) set to 0 plus a missing indicator per feature (356 columns).
  Within-era bin distributions are uniform by construction, so no per-era
  feature scaling is needed.
- **Teacher.** The benchmark's own predictions, demeaned per era. Imitators are
  regressions of this teacher on the features, not of the target.
- **LightGBM imitator ("bproxy").** Gradient-boosted imitator of the benchmark;
  out-of-fold version used as the UNQ reference in research and as the
  neutraliser inside several artefacts. Fold FIT 0.025 / 0.039 / 0.032.
- **Neutralisation "_nX".** Per-era OLS of the prediction on the LightGBM
  imitator; the output is `pred − X · β · proxy`. Reduces correlation to the
  benchmark proxy; any improvement in UNQ must be measured, not assumed.
- **Output.** Per-era rank to [0, 1].

## Live models

### hilbert-bayesian-rebound — `ens_n4` (primary)
Average of two ridge imitators (α = 1e4; one fit on all eras, one on eras
< 5000), then 0.4-neutralised against the LightGBM imitator.
Rationale: ridge beats LightGBM as an imitator on the practice board (paired
t = 2.9) though not on the folds; moderate neutralisation improved practice UNQ
(0.0045 → 0.0062) at a small FIT cost. Practice +0.068 (FIT .0183, UNQ .0062,
INOV .0158, corr-to-benchmark 0.72).
Live: +0.050 / −0.029 / +0.001 / +0.077, mean +0.025. Staked 13 USDC in R1–R2,
3 in R3, 0 in R4 (its best round).

### wiener-overfit-drift — `rbp_n3`
Single ridge imitator, 0.3-neutralised. Practice +0.064.
Live: +0.051 / −0.022 / −0.002 / +0.070, mean +0.024. Never staked.

### kolmogorov-nimble-vega — `rbp`
Plain ridge imitator, no neutralisation. Practice +0.054 (corr-to-benchmark
0.84). The reference point for the family.
Live: +0.051 / −0.011 / +0.001 / +0.055, mean +0.024. Staked every round
(3 / 3.15 / 5 / 2 USDC).

### thorp-cheerful-skew — `bpRbp`
Equal blend of the LightGBM imitator and the ridge imitator. Practice +0.036,
the most benchmark-like model (corr 0.88).
Live: +0.048 / +0.005 / +0.001 / +0.030, mean +0.021 with the lowest
dispersion; the only benchmark-imitator model positive in R2. Staked 6 USDC in R3, 4 in R4.

### kelly-bearish-squeeze — `rbp_n7`
Ridge imitator, 0.7-neutralised: the high-UNQ / low-FIT end of the sweep
(practice FIT .0151, UNQ .0065, corr-to-benchmark 0.48). Retained for model comparison, never allocated capital.
Live: +0.020 / −0.065 / −0.016 / +0.098, mean +0.009 — the most volatile
imitator, as expected from its lower FIT.

### minsky-fearless-basis — `rtr` (diversifier)
Ridge on `target_everest` directly, fit only on eras ≥ 5500. Practice +0.099,
the best probe of the day — but the recency effect is a known artefact: on the
chronological folds every window (500–all) has negative `S_proxy`
(−0.02 to −0.13) and the ≥5500 window happens to adjoin the validation split.
Kept as a small diversifier (Spearman 0.73–0.80 to the imitators).
Live: −0.020 / +0.061 / −0.028 / +0.109, mean +0.031, sd 0.06. Staked 1 / 0 /
2 / 0 USDC. Its 4-round mean is the highest of all models and nobody would have
predicted that from the folds; its R1 loss is exactly what the folds predicted.

### markov-recursive-manifold — `contra` (contrarian blend, R4 only)
`gauss(LightGBM imitator) − 0.5 · gauss(ridge-on-target)`. Full account in
[contrarian_alpha.md](contrarian_alpha.md). Practice +0.086 (FIT .0186,
UNQ .0076, INOV .0174). Live R4: **−0.018** (FIT .0151, UNQ .0009). Staked
10 USDC.

## Rejected candidates (built, scored on practice, not promoted)

| Candidate | Construction | Fold evidence | Practice | Why rejected |
|---|---|---|---:|---|
| `oh` / `oh_n4` | One-hot additive ridge imitator (11 levels per feature, α = 1e3), plain and 0.4-neutralised | FIT .0329/.0257 vs ridge .0292/.0220 on folds 3/1 — the only approach with a consistent positive historical delta; fold 2 job OOM-killed | +0.039 / +0.045 | Below the ridge equivalents (+0.054 / +0.068); historical delta did not transfer |
| `bB` | Imitator fit on the 148 non-benchmark features only | Keeps ~70 % of imitator FIT at corr 0.58 to the proxy; `UNQ_proxy` +0.002 fold 3, −0.0002 fold 1 | −0.003 | Negative on practice; UNQ fell rather than rose |
| `ens_bB` | 50/50 blend of primary and `bB` | Blends never beat the proxy on folds | +0.036 | Below primary |
| `multi04`, `target`, `rta` | Direct models of the target (multi-target mean, ridge on target, ridge on all eras) | FIT ≈ 0 mean, negative fold 3, `UNQ_proxy` negative every fold | −0.148 / −0.141 / −0.164 | Fail on every criterion |

Also rehearsed and rejected on practice during the ridge sweep: α = 1e5
(+0.046), 1e6 (+0.009), squared-feature ridge (+0.039), recency-weighted ridge
(+0.032), 1.0-neutralised (+0.004), neutralise-twice (+0.013). Full table:
`results/practice_probes_results.csv`.

## What the live results say about the family

- FIT and INOV were above the benchmark's in all four rounds for the imitators
  (e.g. R1 FIT .022–.023 vs benchmark .021; R3 .017–.019 vs .020 is the
  exception for the neutralised ones).
- UNQ live was ~75 % of practice in R1 and near zero or negative in R2–R3;
  neutralisation had essentially no live effect on UNQ.
- Round score tracked the benchmark's own round: when benchmark FIT fell to
  0.006 in R2 the imitators fell below it; when it was strong in R4 they posted
  their best scores. Imitators carry benchmark beta — see
  `reports/figures/fit_unq_inov_vs_benchmark.png`.
