# Methodology

## 1. The problem

Diagnostics-mode futures prediction on an obfuscated dataset: 178 features,
cross-sectionally binned per era into 10 levels (0–9) with `-1` meaning missing;
36 target columns; one graded target, `target_everest`, a 5-level ordinal
(approx. 5/20/50/20/5 % mass). Eras ("expeds") hold ~90 instruments each. The
labelled train split covers roughly 6,800 eras; the practice board is a 175-era
blank-target validation split; each of the four sealed rounds is a ~218-era
blank-target split served only while the round is open (20 minutes).

## 2. Scoring (as implemented in `src/alpha_research/scoring.py`)

Per era, predictions are rank-gaussianised and the target is demeaned; the
platform reports

- **FIT20** — mean per-era covariance between the gaussianised prediction and the
  target (the project’s re-implementation was verified to reproduce the platform's practice
  numbers for every probe).
- **UNQ** — same covariance after orthogonalising the prediction against the
  event benchmark (`v1_sherpa`) within each era.
- **INOV** — same after orthogonalising against the average of an unpublished set
  of 10 "core" features.

The round score is benchmark-relative and bounded:

```
S  = FIT + 3·UNQ + INOV − (benchmark FIT + benchmark INOV)
round_score = 0.63662 · arctan(3·S / 0.63662)        # in (−1, 1), ≈ 3S near 0
payout      = stake × round_score
```

Two consequences shaped the day: (i) a model must clear roughly 0.030 of
FIT + INOV just to be non-negative, so beating the benchmark on FIT alone is not
enough; (ii) UNQ carries weight 3, so one unit of uniqueness is worth three of
fit. The benchmark's own UNQ is zero by construction.

## 3. Validation design

### 3.1 Chronological purged walk-forward

Three folds, test windows of 350 eras starting at era 5735, 6085 and 6435 (the
last ends at the train split's end). Training uses all eras before
`test_start − 50`: a 50-era embargo, which was checked against the target's
per-era autocorrelation (0.19/0.16/0.11/0.07 at lags 1/5/10/20, i.e. an overlap
horizon of ~20 eras). A 150-era embargo gave identical imitator FIT (0.02898 vs
0.02894), which is a useful sensitivity check, but does not rule out all forms of leakage.

Fold 3 (eras 6435–6785) was the hardest regime for every direct-target model and
the one adjoining the practice window; I report every fold rather than the mean.

Statistics are per-era paired differences against a reference model (the
LightGBM imitator), with a paired t over eras and the share of positive eras.

### 3.2 The benchmark is in-sample on train — and the cross-fitted proxy

The benchmark predictions shipped with the train split have FIT 0.034 over the
whole labelled train (0.057 in sub-windows) against 0.016 on the practice board
and 0.006–0.021 live. They were fitted on those rows. Consequences:

- UNQ measured against the shipped benchmark on train is distorted (every model
  shows large negative "UNQ" because the teacher already explains the target
  too well in-sample).
- Any imitator fitted to the benchmark is learning an overfit teacher; its
  historical FIT is optimistic.

The research therefore used a **cross-fitted proxy**: an out-of-fold LightGBM fit to the
benchmark predictions (cross-fitted, so its own values are never in-sample).
`UNQ_proxy` orthogonalises against this proxy and `S_proxy` substitutes it for
the benchmark in `S`. The proxy has FIT 0.025/0.039/0.032 on the three folds,
in line with live benchmark FIT, which supported its use instead of the
shipped column. Its limitation is stated throughout: it is a stand-in, not the
scored reference, and gains in `UNQ_proxy` need not be gains in live UNQ. They
were not, for the contrarian blend.

### 3.3 Practice-board selection bias

Before the live rounds, the practice board (175 eras, blank targets, server-scored) provided the available out-of-sample
read of UNQ against the real benchmark, and I used it to choose among
candidates: 31 probes by the count kept during the event; `results/practice_probes_results.csv` reconstructs 38 server-scored practice runs including rehearsals of late candidates, and the larger number is the one that matters for selection bias. They cover
the neutralisation sweep (0.3–1.0), ridge α (1e3–1e6), recency windows,
blends and the rejected one-hot and non-benchmark-feature imitators.

With a per-round standard error of roughly 0.015 and ~30 looks, the expected
winner's-curse inflation of the top practice score is of the order of the edge
itself. The research notes recorded this before round 1 (see `audit.md` in the source
material) and it was confirmed: the primary's practice +0.068 became a 4-round
live mean of +0.025 (R1 alone +0.050). Practice numbers in this repository
should be treated as potentially optimistic estimates, not formal upper bounds.

Rules I adopted to limit the damage: promote only candidates that were also
positive on the chronological folds; never choose a hyper-parameter (λ, k,
neutralisation weight) on the fold it is evaluated on; treat one live round as a
single noisy draw and change allocation only on deviations larger than ~0.03.

### 3.4 Distribution-shift checks on live data

Before relying on practice evidence the research compared each live round to the
validation split and late train: rows per era (~90, constant), missingness
(live 2.9–3.2 % vs validation 3.4 %), per-feature mean bin (max shift 0.11, no
feature > 0.5), within-era bin spread, the internal correlation of the 30
benchmark-related features (0.21 in every split) and the pairwise Spearman
agreement of the project’s models (0.87–0.90, unchanged). The diagnostics did not detect a large marginal shift in the rounds examined; they cannot rule out changes in the conditional target distribution. The benchmark's FIT varied across rounds.

## 4. Fair play and reproducibility

- Artefacts use per-era rank/OLS transforms only when an `exped` column is
  present; otherwise they are strictly per-row with fixed constants. No
  cross-era information is used in prediction.
- Every frozen artefact was rebuilt from its recipe and checked for bit-identity
  with the predictions the platform had already scored.
- Every live submission was validated (index equality with the live file,
  values in [0, 1], no NaN) and the round window re-checked immediately before
  sending.
