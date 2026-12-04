"""alpha_research: research tooling for cross-sectional, era-structured prediction tournaments.

Modules
-------
scoring     : gauss-rank, per-era covariance, orthogonalisation, round-score formula.
features    : binned-feature preprocessing (centred bins + missing indicators).
validation  : chronological purged walk-forward splitter, paired per-era t-tests, block robustness.
models      : thin sklearn / lightgbm wrappers operating on DataFrames.
artifact    : cloudpickle-able ``predict`` callable with per-era rank blend and per-row fallback.
portfolio   : round-score -> payout, compounding, Monte Carlo allocation, overtake calculator.
execution   : round-watcher logic as pure functions behind a client interface.
synthetic   : synthetic dataset generator with the same shape as the research data.

No real data, credentials, or platform identifiers live in this package.
"""

__version__ = "0.1.0"
