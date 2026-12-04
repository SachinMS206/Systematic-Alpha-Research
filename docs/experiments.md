# Experiments

Every research line run during the event, in rough chronological order. "Folds"
are the chronological purged windows starting at eras 5735 / 6085 / 6435 (350
eras each, 50-era embargo); "f3" is the most recent. `S_proxy` is the round
score numerator with the OOF LightGBM imitator substituted for the benchmark
(see [methodology.md](methodology.md) §3.2). Aggregate tables are in `results/`.

| # | Line (results file) | Hypothesis | Method | Folds | Key numbers | Verdict |
|---|---|---|---|---|---|---|
| 1 | Baseline walk-forward (`wf_results.csv`) | Which imitator variant generalises? | LightGBM vs ridge imitators, neutralisation 0.3–1.0, old-window ridge, averages | 3 | LGBM FIT .025/.039/.032; ridge .022/.035/.029; every neutralisation step costs FIT (0.7-neutralised: .013/.022 on folds 1/2); `UNQ_proxy` ≤ 0 for all | LightGBM imitator best on history; ridge best on practice. Neutralisation is a practice-only gain |
| 2 | Direct target models (`ens_results.csv`, `tgt_*`) | Features predict `target_everest` OOS | LightGBM, CatBoost, ridge, aux-target, multi-target mean, 36-target consensus, high-exposure group, zero-corr group | 3 | FIT .006–.017 folds 1–2, −.015 to −.018 fold 3; `UNQ_proxy` negative every fold; practice −0.14 to −0.16 | Rejected. The feature→target signal does not generalise in the recent regime |
| 3 | Cross-fitted benchmark residual (`resid_results.csv`) | Learn what the benchmark gets wrong | Fit residual (target − imitator) OOF, add λ·residual, λ ∈ {.25,.5,1} | 3 | Residual preds anti-correlated with OOS residual: Spearman −.019/−.031/−.098; every λ lowers S | Rejected as stated; the anti-correlation later motivated the contrarian blend (#18) |
| 4 | Additive one-hot (`addit_results.csv`) | Per-bin effects (non-linear) beat linear bins | One-hot (11 levels) ridge α 1e3–1e5 as target model and as imitator; rank / raw-bin ridge | f1, f3 | Target: FIT −.014 f3; imitator α=1e3: FIT .0329/.0257 vs ridge .0292/.0220, `S_proxy` +.0077/+.0058 | Only consistent positive historical delta; failed on practice (+0.039 vs +0.054) and was not promoted |
| 5 | Recency windows (`wf_recent_results.csv`) | Recent eras are more relevant for the target model | Ridge on target with W = 500/800/1300/2000/all | 3 | `S_proxy` −.02 to −.13 every window; fold 3 FIT negative for all | Rejected on history. The practice +0.099 at eno ≥ 5500 is a regime artefact; kept only as a small diversifier |
| 6 | Feature groups (`fgroups_results.csv`) | Separate the 30 benchmark-related features (A) from the other 148 (B) | Target models on A / on B; B→benchmark imitator | f3 | A_target FIT −.053, B_target −.069; B→bench imitator FIT .095 (in-sample teacher), corr .58, `UNQ_proxy` +.013 | Target models rejected; B-imitator led to #10 |
| 7 | OOF ensembles (`ens_summary_results.csv`) | A convex blend of OOF predictions beats any single model | NNLS on folds 1–2, evaluated on fold 3; equal-weight blends | 3 | NNLS → 100 % LightGBM imitator, 0 on everything else; any target-model admixture negative | No ensemble gain available on history |
| 8 | Robust distillation (`robust_results.csv`) | Bagging / winsorising the imitator helps | 4-block chronological bagged ridge; winsorised teacher ±1/2 sd | f3 | Bagged FIT .0277 vs .0290 plain; winsorising a wash | Rejected |
| 9 | Practice ridge sweep (`practice_probes_results.csv`) | Tune α / neutralisation on the honest board | ~20 probes: α 1e3–1e6, neutralise .3–1.0, squared / recency / old-window variants | practice | α=1e4 +0.054; n0.3 +0.064; n0.4 avg +0.068; n0.7 +0.053; n1.0 +0.004; α=1e6 +0.009 | Selected the live portfolio; see §3.3 of methodology for the selection-bias accounting |
| 10 | Non-benchmark-feature imitator (`bimit_results.csv`) | Imitate the benchmark using features it does not load on, for UNQ | Ridge imitator on the 148 "B" features; 70/30 and 50/50 blends | f1, f3 | B alone FIT .016/.022, `UNQ_proxy` −.0002/+.0020; blends never beat full imitator on `S_proxy` | Practice −0.003 (B) / +0.036 (blend); rejected |
| 11 | Feature-weighted imitator (`fw_results.csv`) | Up-weighting non-benchmark features raises UNQ | Weight scale s ∈ {0, .1, .25, .5, 1, 2, 4} on B features | f1, f3 | `UNQ_proxy` never above baseline; FIT falls as s → 0 | Rejected |
| 12 | Raw-feature rank averages (`rawfeat_results.csv`) | Leaders' feature_exposure ≈ 1.0 means raw features score | Top-k target-correlated features (k 1–20, chronological selection), rank-averaged; 50/50 blend with proxy | 3 | `S_proxy` −.05 to −.07 every fold; `UNQ_proxy` ≈ −.01; blend still negative | Rejected on history. Could not reproduce what the R2 leaders appeared to do |
| 13 | UNQ-targeted selection (`alphaB_results.csv`) | Select features for uniqueness, not fit | Hypotheses H1 (anti-proxy), H2 (top-FIT), H3 (blends λ .5–2), stable-sign filter | 3 | H1 FIT negative and anti-correlated with proxy; stable-sign small +FIT but `UNQ_proxy` negative 11/12; best blend mean S −0.013 | Rejected |
| 14 | Multi-target loading matrix (`multiC_results.csv`) | The 36 targets' loadings reveal a better direction | Feature×target matrix, rank-1/2/3 projections, other-horizon projection, sign-stability | 3 | FIT .008/.017/−.002 (¼ of proxy); UNQ negative every fold | Rejected |
| 15 | Methodology audit (`auditA_*`) | We made a systematic mistake | Target encodings (raw, gauss, tails, top-vs-rest); scoring-code check; bin uniformity; embargo 50 vs 150; extreme-row weights; three windows | f3 + 2 earlier windows | All encodings ≈ −.016 f3 vs imitator +.029; embargo identical; direct ridge +.006–.009 in earlier windows but always ~3× below imitator | No bug found. Direct-target weakness is in the signal, not the method |
| 16 | Adversarial non-linearity (`advE_results.csv`) | Within-era bin→target lookups are non-linear | Per-bin lookup vs linear rank average, top-1/5/10/20; missingness count | 3 | Profiles linear (R² .94, 60/60 ≥ .8); lookup − linear FIT +.002/+.001/−.000; nmiss FIT ≈ 0 | Rejected. No exploitable non-linearity |
| 17 | Linear/kernel screening tournament (`screen_results_both_results.csv`) | Some linear or kernel method with either teacher beats ridge | 52 configs: ridge, exp-weighted, windowed, PCR, PLS, RFF kernel, interactions, clusters, regime, blends — each with benchmark (b) and target (t) teacher | f1, f3 | Every b-variant ≈ ridge imitator (S −.002 to −.015); every t-variant UNQ < 0; only `L_contra_l0.5` positive (S +.049 f3, +.003 f1) | Produced the contrarian blend; everything else rejected |
| 18 | Contrarian λ sweep (`screen_lambda_sweep_results.csv`) | Subtracting the target model from the imitator adds UNQ | λ ∈ {0, .1, .25, .5, .75, 1, 1.5}, plus proxy − λ·t | 3 | S at λ=.5: +.008/+.016/+.051; FIT unchanged; monotone to .75 | Promoted to robustness test (#19) |
| 19 | Contrarian robustness (`contra_rob_*`) | The gain is an artefact of the proxy, λ, or gaussianisation | 3 UNQ references, 21 50-era blocks, rt-window check, two nulls | 3 | Positive under all references; 16/21 blocks; nulls −.002 to −.006 | Passed; submitted R4 (10 USDC); live **−0.018**. See [contrarian_alpha.md](contrarian_alpha.md) |
| 20 | Hosted learner tournament (`tourn_results.csv`) | A different learner class finds target signal | 9 hosted jobs (RF, ExtraTrees, LightGBM huber/dart/extreme, XGB pseudo-huber, MLP, ElasticNet, CatBoost on residual), fold 3 | f3 (+f1/f2 for residual) | All direct learners FIT −.011 to −.017, S ≈ −.125; negated CatBoost residual S +.053 f3 / +.018 f2 / −.007 f1 | Confirms #2; the negated residual is the same contrarian phenomenon, weaker back in time |
| 21 | Distribution shift (`shift/`, `shift2/` in source; summarised in methodology §3.4) | Live rounds differ from validation | Era size, missingness, marginals, feature-block correlation, model agreement | live R1, R2 | Max mean-bin shift 0.11; missingness 2.9–3.2 % vs 3.4 %; model agreement unchanged | No shift. Benchmark-regime variation, not feature drift, drove round scores |

Totals: ~150 configurations screened on chronological folds (52 in the
screening tournament, 12 hosted, ~85 across the other lines), 31–38 practice-board
probes, 25 live uploads (6 models × 4 rounds + 1). Hosted compute USD 0.85.

## Reading the table

- Nothing that models the target directly survived fold 3. The audit (#15)
  found no methodological cause; the signal is a slowly varying factor loading
  that was unfavourable in the most recent 350 eras.
- Every attempt to manufacture UNQ on history (#10–#14, #17) failed except the
  contrarian blend, and that failed live. We have no evidence from our own data
  that FIT ≈ 0.02 and UNQ ≈ 0.015 can be held simultaneously and persistently,
  which is what the leaders posted.
- The practice board and the folds disagreed about ridge vs LightGBM and about
  one-hot; in both cases the live result sided with neither clearly (all
  imitators within 0.005 of each other on the 4-round mean).
