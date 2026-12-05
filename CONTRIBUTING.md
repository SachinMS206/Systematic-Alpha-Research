# Contributing

This repository documents a finished one-day research effort; it is a research prototype, not a production trading strategy. Contributions that improve reproducibility, fix
errors in the documentation, or extend the synthetic-data pipeline are welcome.

## Ground rules

- **No competition data.** Do not add the proprietary dataset, benchmark
  predictions, fitted artefacts, out-of-fold predictions or submission files.
  `results/` holds aggregate metrics only; anything with row ids or per-row
  predictions will be rejected.
- **No identifiers.** No API keys, wallet addresses, model UUIDs, upload ids,
  agent ids or internal hostnames, in code, docs or commit messages.
- **Honest numbers.** Any number quoted in `docs/` or `reports/` must be
  traceable to a file in `results/` or to a platform-scored run. Do not round
  in a direction that flatters.
- **Tests.** `pytest` must pass. New model or scoring code needs a test against
  a hand-computed example; new validation code needs a leakage test.
- **Style.** `ruff` defaults; type hints on public functions; no notebooks in
  `src/`.

## Workflow

1. Open an issue describing the change and, for research additions, the
   hypothesis and the evaluation protocol *before* running it.
2. Branch from `main`, keep commits small, reference the issue.
3. For documentation changes to `docs/experiments.md`, add a row with
   hypothesis, method, folds, key numbers and verdict — negative results are
   recorded in the same table as positive ones.
