# Reproducibility and verification

The public revision is based on the exported event repository. It retains aggregate competition observations and excludes raw event data, trained weights and row-level predictions. Historical predictive results have not been independently reproduced.

## Local verification of this revision

- Environment: Python 3.13.5; NumPy 2.3.5; pandas 2.2.3; SciPy 1.17.0; scikit-learn 1.8.0; LightGBM 4.6.0; Matplotlib 3.10.8.
- Unit/integration tests: 47 passed, 1 skipped. The skipped test requires PyArrow, which was unavailable in the verification environment. It remains part of the suite and should run when project dependencies are installed.
- Synthetic quickstart, in-memory walk-forward, in-memory artifact construction and verification, portfolio simulation, aggregate balance reconciliation and all six figure-generation routines executed successfully.
- The Parquet-backed end-to-end demo could not be verified locally because PyArrow was unavailable. CI is configured to install dependencies and run it on GitHub; CI has not run for this revision yet.
- The optional market-price extension was tested using deterministic toy prices only, not real market data.
- Competition identifiers and standings were removed from current text files and the figures were regenerated. This does not remove the original remote Git history or guarantee that no historical copies exist.

The original event results are not equivalent to real-money trading performance. No claim of independently established alpha is made.
