# Execution architecture

Four sealed rounds of 20 minutes each, with results for round N unsealed only
when round N+1 opens and stakes locking at round close, leave no room for
manual submission. The execution layer (`src/alpha_research/execution.py`,
`artifact.py`) was built during the one-hour build window and ran all 25 live
uploads without a failed or late submission. Platform interaction went through
the organiser's MCP tool surface; this document describes the design, not the
credentials (none are stored in this repository).

## 1. Artefact contract

The platform requires, for every submission, a predictions file (`id`,
`prediction`) *and* a cloudpickled `predict(features) -> DataFrame` whose
values lie in [0, 1]. Our builder (`artifact.py`) wraps a fitted recipe
(ridge weights, LightGBM booster, neutralisation coefficients, blend weights)
into a closure with:

- column selection **by name** (order-independent; missing columns raise);
- the platform's `-1 → missing` convention, centring constants fixed at build
  time;
- **fair-play per-row fallback**: if an `exped` (era) column is present the
  closure applies per-era rank gaussianisation and per-era OLS neutralisation;
  if it is absent it uses fixed constants and is strictly per-row. No path ever
  uses information across eras;
- output rank-normalised to [0, 1] per era; a final assertion on range and NaN.

Every frozen artefact was regenerated from its recipe (`rebuild` step) and the
regenerated practice predictions were checked for bit-identity against the file
the platform had already scored. Python version is declared with the upload
(3.11) because cloudpickle bytecode is not portable across minors.

## 2. Round loop

```
watcher (shell, 10 s poll of get_status)
  └─ when cadence.open_window == round_N and intake_fenced == false:
       live pipeline
         1. download live split for round_N -> live_round_N/
         2. for each entry in portfolio.json: load pkl, predict, write sub_<label>.parquet
         3. validation gates (hard asserts):
              index == live index (set and order), values in [0,1], no NaN,
              row count == live rows, per-era prediction std within tolerance
         4. duplicate guard: get_submission_status(round_N) — skip any model
            that already has an accepted upload this round
         5. re-check open_window + intake_fenced immediately before EACH submit
         6. submit_event_predictions(model, predictions, pkl, python=3.11)
            -> print SUBMITTED / SKIPPED / FAILED per model, log upload ids
```

Rationale for each gate:

- **Download at open, not before.** Each round's live file has its own id
  namespace; a file prepared from the previous round or from the practice split
  would be accepted by the uploader and scored as nothing.
- **Validation lane is disjoint.** `submit_validation_diagnostics` scores the
  fixed practice split; sending round data there consumes nothing but also
  scores nothing. The pipeline hard-codes the event lane during rounds.
- **Duplicate guard.** Uploads were capped at 200 per agent; a watcher restart
  must not double-submit.
- **Re-check before each submit.** Round windows close on a clock; a submission
  accepted a second after close is recorded but not scored.
- **No research during the window.** The box had 2 cores and 9.7 GB; two
  background experiment jobs were OOM-killed earlier in the day, so the watcher
  ran alone during open windows.

A dry-run mode (`--no-submit`) ran the whole pipeline except step 6 at round
open as a rehearsal; the first round used it alongside the live submit.

## 3. Results reconciliation

At each round open, before any allocation change:

1. read the previous round's per-model scores (`get_diagnostics_result` per
   upload, `get_diagnostics_leaderboard(scoring_window=round_N, view='all')`
   for the benchmark row);
2. read settled PnL and the new balance (`get_event_staking(fields='full')`);
3. compare live FIT/UNQ/INOV to practice (the practice-vs-live figure is built
   from this log);
4. run the distribution-shift check on the new live file (era size, missingness,
   marginals, model agreement) — `shift/`, `shift2/` in the source tree.

Only then was a stake decision proposed to the human.

## 4. Staking gotchas encountered

- **Auto-carried drafts.** Round-N locks were re-created as round-N+1 drafts
  (`carried_from_window`). They are live exposure unless withdrawn before close;
  we check for them first thing every round.
- **Absolute amounts against a running total.** `set_stake_allocation` sets a
  target per model and is validated against the total of all drafts; with large
  carried drafts in place, adding a new model is refused until the carried ones
  are reduced. Order of operations matters under a 20-minute clock.
- **Decimal strings, 1 USDC minimum, immutable locks.** A lock cannot be
  withdrawn; only drafts can.
- **Approval.** Every stake was proposed by the pipeline and placed only after
  explicit human approval, which added 1–3 minutes of latency per round. Worth
  it; the one time the human overrode the written rule (round 4) was also the
  one time it would have helped to be slower.

## 5. Watcher hygiene

- Never `pgrep -f <pattern>` inside a loop whose own command line contains the
  pattern (self-match caused one hang).
- Log every platform response verbatim with timestamps; upload ids were the
  only way to read round-N scores later.
- One watcher per round, started during the previous round, killed after its
  submit completes.

## 6. What this bought us

Zero failed, late or duplicate submissions across 4 rounds × 6–7 models; a
six-minute budget per round left for reading results, re-sizing stakes and the
occasional short experiment. The architecture is simple; its value was that
nobody had to think about it while the clock ran.
