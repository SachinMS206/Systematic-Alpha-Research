"""SYNTHETIC data generator.

Everything produced here is random and carries **no information about any real market or
tournament dataset**. It only reproduces the *shape* the rest of the package expects:

* ``n_eras`` eras (``exped`` string key ``exped_000123`` plus integer ``eno``) of ~90 rows;
* ``n_features`` features binned ``0..9`` uniformly within each era, with ``-1`` = missing;
* a 5-level bell-shaped target (``0, .25, .5, .75, 1`` with probabilities ~ 5/20/50/20/5 %)
  driven by a sparse linear signal plus noise;
* a ``bench`` column: a benchmark model with controllable *in-sample* skill (``bench_skill``)
  that is partly a re-use of the true signal and partly its own idiosyncratic direction, which
  is what makes the UNQ term non-trivial.

Use :func:`make_synthetic` for a frame and :func:`default_feature_names` for the names.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

TARGET_LEVELS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
TARGET_PROBS = np.array([0.05, 0.20, 0.50, 0.20, 0.05])


def default_feature_names(n_features: int = 178) -> List[str]:
    return [f"feature_{i:03d}" for i in range(n_features)]


def make_synthetic(n_eras: int = 300, rows_per_era: int = 90, n_features: int = 178, *,
                   n_signal: int = 12, signal_strength: float = 0.25, missing_rate: float = 0.03,
                   bench_skill: float = 0.6, bench_noise: float = 0.8, target_nan_rate: float = 0.0,
                   seed: int = 0, era_offset: int = 5000) -> pd.DataFrame:
    """Generate a synthetic era-structured frame.

    Parameters
    ----------
    n_eras, rows_per_era, n_features : shape of the frame.
    n_signal        : number of features carrying signal (first ``n_signal`` columns).
    signal_strength : scale of the latent signal relative to unit noise.
    missing_rate    : probability a cell is missing (``-1``).
    bench_skill     : correlation-ish weight of the benchmark on the true latent signal.
    bench_noise     : scale of the benchmark's idiosyncratic component.
    target_nan_rate : fraction of rows whose target is NaN (uncomputable rows).
    seed            : RNG seed; the output is fully deterministic given all arguments.

    Returns
    -------
    DataFrame indexed by opaque string ids (``syn_<hex>``) with columns ``exped, eno,
    feature_*, target, bench``.
    """
    rng = np.random.default_rng(seed)
    n = n_eras * rows_per_era
    feats = default_feature_names(n_features)

    # latent continuous factors, binned uniformly within era
    raw = rng.standard_normal((n, n_features)).astype(np.float32)
    # a slow era-level drift so features are not iid across eras (realistic regime structure)
    drift = np.repeat(rng.standard_normal((n_eras, n_features)) * 0.3, rows_per_era, axis=0)
    raw = raw + drift.astype(np.float32)

    eno = np.repeat(np.arange(n_eras) + era_offset, rows_per_era)
    exped = np.array([f"exped_{e:06d}" for e in eno])

    bins = np.empty((n, n_features), dtype=np.int8)
    for e in range(n_eras):
        sl = slice(e * rows_per_era, (e + 1) * rows_per_era)
        r = raw[sl].argsort(axis=0).argsort(axis=0)
        bins[sl] = (r * 10 // rows_per_era).astype(np.int8)

    # signal built from the *raw* latent of the signal features (centred within era)
    w = rng.standard_normal(n_signal) / np.sqrt(n_signal)
    sig = raw[:, :n_signal] @ w
    sig = sig - pd.Series(sig).groupby(eno).transform("mean").to_numpy()
    latent = signal_strength * sig + rng.standard_normal(n)

    # 5-level bell target from latent quantiles within era
    target = np.empty(n)
    cuts = np.cumsum(TARGET_PROBS)[:-1]
    for e in range(n_eras):
        sl = slice(e * rows_per_era, (e + 1) * rows_per_era)
        pct = pd.Series(latent[sl]).rank(method="first").to_numpy() / (rows_per_era + 1)
        target[sl] = TARGET_LEVELS[np.searchsorted(cuts, pct)]

    # benchmark with controllable in-sample skill: re-uses the true signal + own direction
    own_w = rng.standard_normal(n_features) / np.sqrt(n_features)
    own = raw @ own_w
    bench = bench_skill * sig + bench_noise * own + 0.3 * rng.standard_normal(n)
    bench = bench - pd.Series(bench).groupby(eno).transform("mean").to_numpy()

    # missingness applied after binning so the bins stay uniform among present values
    miss = rng.random((n, n_features)) < missing_rate
    X = bins.astype(np.float32)
    X[miss] = -1.0

    if target_nan_rate > 0:
        target[rng.random(n) < target_nan_rate] = np.nan

    ids = [f"syn_{h:012x}" for h in rng.integers(0, 2**48, size=n)]
    df = pd.DataFrame(X, columns=feats, index=pd.Index(ids, name="id"))
    df.insert(0, "eno", eno.astype(np.int64))
    df.insert(0, "exped", exped)
    df["target"] = target
    df["bench"] = bench.astype(np.float32)
    return df


def core_feature_average(df: pd.DataFrame, core: Optional[List[str]] = None, k: int = 10) -> pd.Series:
    """Average of the first ``k`` features (or ``core``) with missing treated as the centre.

    Stand-in for the undisclosed core-feature average used by the INOV term.
    """
    cols = core if core is not None else default_feature_names(len([c for c in df.columns if c.startswith("feature_")]))[:k]
    Z = df[cols].astype("float32")
    Z = Z.where(Z != -1, np.nan).fillna(4.5)
    return Z.mean(axis=1)
