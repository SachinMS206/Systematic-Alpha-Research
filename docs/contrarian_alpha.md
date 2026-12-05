# The contrarian blend: a fold-robust alpha that failed live

This is the most instructive single result of the day, so it gets its own note.
Numbers: `results/screen_lambda_sweep_results.csv`,
`results/contra_rob_results.csv`, `results/contra_rob_blocks_results.csv`,
`results/tourn_results.csv`.

## 1. Discovery

During the linear/kernel screening tournament (52 configurations, two teachers,
folds 1 and 3) every benchmark-teacher variant collapsed onto the ridge imitator
and every target-teacher variant had negative proxy-UNQ. One entry did not fit
the pattern: `L_neg_t`, the *negated* ridge-on-target, had fold-3 UNQ +0.027
with FIT +0.016 (and fold-1 FIT −0.006). Blending it with the imitator gave

```
contra(λ) = gauss(LightGBM imitator) − λ · gauss(ridge on target_everest)
```

with `gauss` the per-era rank-gaussianisation. This is the mirror image of an
experiment rejected earlier in the day: a cross-fitted *residual* learner
(target − imitator) whose OOF predictions were anti-correlated with the
realised residual in all three folds (Spearman −0.019 / −0.031 / −0.098).
Rather than adding the residual model, the blend subtracts the target model.
Mechanism, as suggested by the experiments: the ridge-on-target's deviation from the
imitator is dominated by the part of the feature→target loading that mean-
reverts; subtracting it tilts the imitator against that component.

## 2. λ sweep (three folds, OOF LightGBM imitator as reference)

| λ | S fold 1 | S fold 2 | S fold 3 | FIT fold 3 | UNQ fold 3 | corr to proxy, fold 3 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | .0290* | 0 | .91* |
| 0.10 | +.002 | +.003 | +.006 | .0312 | .0022 | .908 |
| 0.25 | +.005 | +.009 | +.023 | .0349 | .0066 | .886 |
| **0.50** | **+.008** | **+.016** | **+.049** | **.0394** | **.0139** | **.795** |
| 0.75 | +.009 | +.018 | +.069 | .0409 | .0198 | .642 |
| 1.00 | +.009 | +.014 | +.080 | .0400 | .0240 | .466 |
| 1.50 | n/a | +.001 | +.087 | .0355 | .0278 | .181 |

\*λ = 0 row shows the ridge imitator, the sweep's base.
Smooth and monotone to ~0.75 in every fold, not a knife-edge. λ = 0.5 was
chosen as the conservative point where FIT is still at or above the base. Paired
t over eras at λ = 0.5: +2.0 / +3.9 / +12.4. The effect is strongly
fold-dependent: fold 3 (the most recent 350 eras) carries most of it.

## 3. Robustness battery (designed before these additional tests)

1. **Three UNQ references** at λ = 0.5. Versus the OOF LightGBM proxy:
   S +.008/+.016/+.051. Versus the ridge imitator: +.027/+.043/+.071 (base
   already +.017/+.023/+.019 under that reference). Versus the *shipped
   in-sample benchmark*: −.073/−.051/−.039, but the base is −.093/−.076/−.096,
   so the blend improves S by +.020/+.025/+.057 even against the biased
   reference. Improvement survives all three.
2. **21 blocks of 50 eras.** ΔS > 0 in 16 of 21 (76 %): fold 3 7/7, fold 2 5/7,
   fold 1 4/7. Worst block −0.023.
3. **Target-model window.** Ridge-on-target fit on all eras vs last 2000: fold-3
   S +.051 vs +.044, corr 0.73 between the two. Not window-dependent.
4. **Nulls.** `imitator + 0.5·noise`: S −.002/−.003/−.003. `imitator −
   0.5·shuffled ridge-on-target`: −.004/−.006/−.005. The gain is not "shrink
   toward the imitator" and not a gaussianisation artefact.
5. **Independent confirmation.** The hosted CatBoost benchmark-residual model,
   negated, shows the same phenomenon: S +.053 fold 3, +.018 fold 2, −.007
   fold 1 — present, weaker further back in time.

Verdict written at the time: *robust on the tested criteria, effect size
fold-dependent (f3 ≫ f1), UNQ gain is mechanical against the project proxy, no live
evidence.*

## 4. Practice board

`contra.pkl` (λ = 0.5) scored **+0.0861** on the practice board (FIT .0186,
UNQ .0076, INOV .0174, corr-to-benchmark 0.65, Spearman 0.55 to the primary).
That was better than the primary (+0.068) and the second-best probe of the day.

## 5. Live outcome

Submitted in round 4 only, with 10 of 16 staked USDC (my allocation decision after the
robustness battery). Round-4 score **−0.0184** — FIT .0151, UNQ .0009,
INOV .0144 — the worst of my seven models in a round where every imitator
scored +0.030 to +0.098 and the un-neutralised diversifier +0.109. Settlement
−0.184 USDC. One round is one draw (SE ≈ 0.015 on the score, more on a
low-correlation model), so this is not a refutation at conventional
significance; it is, however, the only live evidence and it is negative.

## 6. Interpretation

- **Proxy-UNQ is not UNQ.** All robustness tests orthogonalised against models
  developed for this project; the only test against the real benchmark was the in-sample one. A
  blend that is mechanically less correlated with the project’s imitator (corr 0.91 →
  0.79) need not be less correlated with the benchmark in the way that matters
  live; its live UNQ was 0.0009.
- **Fold 3 adjoins the practice window.** The effect was largest in the 350
  eras immediately before validation, and validation confirmed it. Both are the
  same regime. A regime in which the direct target model mean-reverts is a
  regime in which subtracting it helps; round 4 appears not to have been that
  regime (the diversifier, which *is* the ridge-on-target, had its best round).
- **Sign risk.** `contra` subtracts a ridge-on-target component while `minsky` uses a recent-window ridge-on-target model. These are related but not exact opposites. R4 favoured the latter. There was no validated basis for timing this exposure.
- **What would have been needed.** A UNQ reference that is honest *and* the
  real benchmark — e.g. benchmark predictions on a split the benchmark was not
  fit on — and more than one live round before sizing.

The experiment is kept in the repository as a worked example of how a result
can pass the reported robustness tests and still not transfer when the
reference quantity in the test differs from the one that is scored.
