# Limitations and future work

## Limitations

### Evidence base
- **Thin out-of-sample history.** Three chronological folds of 350 eras and a
  175-era practice window. Model differences of 0.005–0.01 in S cannot be
  resolved at that sample size; several decisions (ridge vs LightGBM imitator,
  neutralisation weight, one-hot) were made on evidence that the folds and the
  practice board contradicted each other on.
- **Practice-board selection bias.** 31–38 server-scored probes against one
  window; the realised decay (+0.068 practice → +0.025 four-round mean for the
  primary) is consistent with a winner's curse of the size of the edge.
  Practice numbers are upper bounds.
- **Single day, single dataset, single team.** No replication across events or
  universes. Nothing here is a tested strategy.

### UNQ measurement
- The shipped benchmark is in-sample on train, so the only honest historical
  UNQ reference is a proxy we built. Proxy-UNQ gains did not transfer live in
  the one case we tested (contrarian blend). We never had an honest UNQ measure
  against the real benchmark except the live rounds themselves.
- INOV is measured against an unpublished set of 10 core features; we could not
  model it directly.

### Model family
- All six imitators are 0.87–0.98 rank-correlated; the portfolio was
  diversified in name, not in exposure. Imitators carry benchmark beta: round
  scores tracked the benchmark's own FIT (R2 −0.03 at benchmark FIT 0.006; R4
  +0.07 when it was strong).
- Neutralisation raised practice UNQ and had no measurable live effect.
- The diversifier's recency window was a regime artefact by our own analysis;
  its live mean (+0.031) was the best of all models and its sd (0.06) the
  largest. We draw no conclusion from four observations.

### Allocation and process
- Allocation was re-sized on one- and two-round evidence despite a written rule
  not to; the equal-weight counterfactual beat every active path. The two
  recorded counterfactual balances (20.44 / 20.39) could not be reproduced
  exactly from the published per-round scores (our recomputation gives higher
  values); the direction is unambiguous, the magnitude is not.
- The contrarian promotion in round 4 placed 10 of 16 USDC on a model with no
  live history, against the stated rule of requiring two agreeing rounds.
- Compute: 2 cores / 9.7 GB; two experiments were lost to OOM kills and one fold
  of the one-hot imitator was never evaluated.

### Reproducibility of this repository
- The competition data, benchmark predictions, fitted artefacts and OOF
  predictions are excluded. The synthetic generator reproduces schema and
  pipeline behaviour, not the alpha; walk-forward numbers on synthetic data are
  not comparable to anything in `results/`.

## Future work

1. **Honest UNQ reference.** Obtain or construct benchmark predictions on rows
   the benchmark was not fit on (e.g. the practice split's benchmark column if
   it can be scored, or a published out-of-sample benchmark) and re-run every
   UNQ claim against it before any promotion.
2. **Target INOV directly.** Neutralise a direct target model against its top-k
   exposure features (we only ever neutralised imitators against an imitator).
   The audit flagged this as the most plausible untested route to the leaders'
   profile (FIT ≈ UNQ ≈ INOV ≈ 0.02, feature exposure 0.65–1.0).
3. **Tail classification.** The graded target is 5-level with 5/20/50/20/5 mass;
   `P(top) − P(bottom)` from a classifier has a different rank shape than any
   regression we tried. Not tested.
4. **Regime-conditional sizing.** Our round score was a function of the
   benchmark's round. If benchmark strength is partially predictable from the
   live feature file (missingness, cross-sectional dispersion), stake size
   could be conditioned on it. Round-level n = 4 is far too small to test this
   from our own data.
5. **Pre-registered allocation.** Fix the allocation rule before round 1,
   including the conditions under which it may change, and simulate the rule on
   the practice distribution; do not allow a model with zero live rounds to
   take the largest position.
6. **Imitator with explicit anti-beta.** The imitator's beta to the benchmark is
   what makes it track the benchmark's regime; a version that hedges a fraction
   of that beta with the equal-weight core-feature average (the INOV reference)
   might trade FIT for stability. Untested.
7. **More history per decision.** The single most valuable change would have
   been more folds of smaller size with block bootstrap confidence intervals on
   every ΔS, reported alongside the point estimate, so that "positive in 3/3
   folds" is accompanied by an interval that includes zero when it does.
