# Portfolio and staking

The event was decided by the final stake balance: each round, up to 20 USDC of
non-redeemable competition capital could be drafted across one's own models;
payout = stake × round score; drafts locked at round close and the platform
auto-carried round-N locks into round N+1 drafts. Standings (points) used the
best model per round and were a separate view. Code: `src/alpha_research/portfolio.py`,
`scripts/simulate_allocations.py`. Data: `results/stakes_and_pnl.csv`.

## 1. Allocation rule as written before round 1

- Stake only the family with sign-consistent evidence (imitators); size by
  practice score; keep a few USDC unallocated as insurance.
- Treat each round as one noisy observation (SE ≈ 0.015 on the score). Change
  allocation only on deviations > ~0.03; change the *ranking* of models only if
  two rounds agree.
- Expected return ≈ +0.05 × stake per round if the practice edge held; a
  benchmark regime shift could make it negative.

## 2. What was actually done

| Round | Stakes (USDC) | Unallocated | Round PnL | Balance after | Note |
|---|---|---:|---:|---:|---|
| 1 | hilbert 13, kolmogorov 3, minsky 1 | 3.00 | +0.787 | 20.787 | As planned; rank 11/72 |
| 2 | hilbert 13.65, kolmogorov 3.15 (auto-carried, kept) | 3.98 | −0.428 | 20.360 | Benchmark FIT fell to 0.006; imitators below it. Rank 46/74 |
| 3 | thorp 6, kolmogorov 5, hilbert 3, minsky 2 | 4.36 | −0.046 | 20.313 | Re-sized toward the two-round mean. Rank 50/75 |
| 4 | contra 10, thorp 4, kolmogorov 2 | 4.31 | +0.045 | **20.359** | Contrarian promoted on fold evidence; scored −0.018 while the three zeroed models (minsky, kelly, hilbert) were the round's best. Rank 44/76 |

Rules 1 and 2 were followed in rounds 1–2. Round 3 re-sized on a two-round mean
whose model differences (0.011–0.027) were inside one standard error. Round 4
replaced the largest position with a model that had no live history.

## 3. Hindsight counterfactuals

`final_results.json` records two counterfactuals computed at the time:
never-re-sized **equal weight, fully staked: 20.44**; our **own weights scaled
to full stake: 20.39**; realised **20.36**. Both beat the active path.

Transparency note: recomputing a naive counterfactual from the per-round scores
in `results/live_round_scores.csv` (six live models, 20 USDC split equally, compounded, never
touched) gives ≈ 21.8, and the realised weights scaled to a full stake give
≈ 21.1 — larger than the recorded figures. The exact construction behind the
recorded 20.44 / 20.39 was not documented in the source material, so we report
both and do not claim precision beyond the qualitative conclusion, which holds
under every construction we tried: **a pre-committed equal weight across the
family, never re-sized, would have finished ahead of every active allocation**.

## 4. Why re-sizing lost

Per-round score dispersion within the family was ~0.045 (R2 −0.065 to +0.061;
R4 +0.030 to +0.109) against differences in 4-round means of ~0.01 (imitators
+0.021 to +0.025). With n = 1 or 2 rounds the signal-to-noise of any ranking is
well below one. Concentrating on one model (13/17 in R1–R2) also added
idiosyncratic variance for no expected gain, since the imitators are 0.87–0.98
rank-correlated and their expected scores are indistinguishable.

The one allocation choice the folds *did* support — zero weight on the
recent-window diversifier (`minsky`), whose walk-forward S was negative in every
window — cost us its +0.109 in round 4 and +0.061 in round 2 but saved −0.020
and −0.028 in rounds 1 and 3. Net ≈ 0 at equal size: the folds were right that
it had no reliable edge, and wrong only in the sense that noise is symmetric.

## 5. Overtake arithmetic (computed before round 3)

From 20.36 with the leader at 24.95 and two rounds left, on a 100 % stake we
needed a per-round score of +0.107 if the leaders scored 0, +0.162 if they
scored +0.05 and +0.218 if +0.10. Our best 4-round model mean was +0.031 and
the best single round +0.109. The arctan bound caps a round at ±1 but
realistically at ±0.15 for this family.

## 6. Monte Carlo

`scripts/simulate_allocations.py` resamples per-model round scores from the
measured live distributions (mean, sd per model, with the observed
cross-model correlation) for the remaining rounds and reports the probability of
overtaking a target balance under a given allocation. Run before round 3 it gave
**P(final > 24.95) ≤ 1.5 %** even at 100 % stake on the most volatile model;
the median outcome of every allocation was within ±0.3 USDC of the start. The
rational play from round 3 onward was to protect rank among the mid-table, not
to chase the leaders; with hindsight the contrarian stake in round 4 was a
small-probability bet made for the wrong reason (fold evidence that did not
measure the scored quantity). Figure: `reports/figures/allocation_monte_carlo.png`.

## 7. Operational gotchas (see also execution_architecture.md)

- Auto-carried drafts: round-N locks reappear as round-N+1 drafts with
  `carried_from_window` set. They must be reviewed every round or they are
  re-staked by default.
- `set_stake_allocation` is an absolute target checked against the running
  total: reduce the large carried drafts *before* adding new ones or the add is
  refused for exceeding the spendable balance.
- Amounts are decimal strings; minimum 1 USDC; a withdraw removes a draft, a
  lock is immutable.
- Rank by balance and rank by skill score diverge: the skill board took our best
  model each round (event score 0.0556, well inside the top half) while the
  balance did not.
