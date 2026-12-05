# Portfolio and staking

The event was decided by the final stake balance: each round, up to the available balance (initially 20 USDC) of
non-redeemable competition capital could be drafted across one's own models;
payout = stake × round score; drafts locked at round close and the platform
auto-carried round-N locks into round N+1 drafts. Code: `src/alpha_research/portfolio.py`,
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
| 1 | hilbert 13, kolmogorov 3, minsky 1 | 3.00 | +0.787 | 20.787 | As planned |
| 2 | hilbert 13.65, kolmogorov 3.15 (auto-carried, kept) | 3.98 | −0.428 | 20.360 | Benchmark FIT fell to 0.006; imitators below it |
| 3 | thorp 6, kolmogorov 5, hilbert 3, minsky 2 | 4.36 | −0.046 | 20.313 | Re-sized toward the two-round mean |
| 4 | contra 10, thorp 4, kolmogorov 2 | 4.31 | +0.045 | **20.359** | Contrarian promoted on fold evidence; scored −0.018 while the three zeroed models (minsky, kelly, hilbert) were the round's best |

Rules 1 and 2 were followed in rounds 1–2. Round 3 re-sized on a two-round mean
whose model differences (0.011–0.027) were inside one standard error. Round 4
replaced the largest position with a model that had no live history.

## 3. Hindsight counterfactuals

Using the archived model scores, the six models present in all four rounds
would have finished at approximately **21.7940 USDC** if equally weighted,
fully allocated and compounded each round. Scaling the actual round-specific
weights to full allocation would have finished at approximately **20.3923 USDC**.
The realised balance was **20.3586 USDC**.

These are retrospective calculations from rounded aggregate scores, not
predictions or achievable trading returns. The original record also cited an
equal-weight figure of 20.44, but its construction was not recorded and cannot
be reproduced from the archived table. I therefore report the explicit
calculation in `scripts/reconcile_results.py`. Equal allocation is a hindsight
comparison, not evidence that equal allocation would outperform on future data.

## 4. Why re-sizing lost

Per-round score dispersion within the family was ~0.045 (R2 −0.065 to +0.061;
R4 +0.030 to +0.109) against differences in 4-round means of ~0.01 (imitators
+0.021 to +0.025). With n = 1 or 2 rounds the signal-to-noise of any ranking is
well below one. Concentrating on one model (13/17 in R1–R2) also added
idiosyncratic variance for no expected gain, since the imitators are 0.87–0.98
rank-correlated and their expected scores are indistinguishable.

The one allocation choice the folds *did* support — zero weight on the
recent-window diversifier (`minsky`), whose walk-forward S was negative in every
window — forwent its +0.109 in round 4 and +0.061 in round 2 but saved −0.020
and −0.028 in rounds 1 and 3. Net ≈ 0 at equal size: the folds were right that
it had no reliable edge, and wrong only in the sense that noise is symmetric.

## 5. Target-balance arithmetic

For an illustrative target balance of 24.20 from 20.00 over two rounds at full allocation, the required constant round return is 10%. The calculator accepts hypothetical targets and growth rates. It is a scenario tool, not a forecast.

## 6. Monte Carlo

`scripts/simulate_allocations.py` simulates illustrative per-model score distributions with an assumed correlation, not a calibrated live-return distribution, and reports the probability of
exceeding a specified target balance under a given allocation. The distributions were wide relative to differences in expected outcomes. In hindsight, the contrarian allocation in round 4 relied on fold evidence that did not measure the scored quantity. Figure: `reports/figures/allocation_monte_carlo.png`.

## 7. Operational gotchas (see also execution_architecture.md)

- Auto-carried drafts: round-N locks reappear as round-N+1 drafts with
  `carried_from_window` set. They must be reviewed every round or they are
  re-staked by default.
- `set_stake_allocation` is an absolute target checked against the running
  total: reduce the large carried drafts *before* adding new ones or the add is
  refused for exceeding the spendable balance.
- Amounts are decimal strings; minimum 1 USDC; a withdraw removes a draft, a
  lock is immutable.
