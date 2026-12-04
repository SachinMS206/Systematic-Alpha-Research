"""Thin model wrappers with a common ``fit(df, y) / predict(df)`` DataFrame interface.

Every wrapper takes a raw feature frame (bins ``0..9``, ``-1`` missing) and handles its own
preprocessing, so the artifact layer can treat all of them as ``model.predict(X_raw_ndarray)``
callables where ``X_raw_ndarray`` has NaN for missing.

Model families (names follow the research notes)
-----------------------------------------------
RidgeImitator      ridge on centred bins + missing indicators, target = per-era-centred
                   benchmark prediction ("imitate the benchmark").
RidgeTarget        same design matrix, target = per-era-centred true target.
LightGBMImitator   LightGBM regression on raw bins (NaN missing) on either target.
OneHotAdditive     additive per-bin model (11 levels per feature) fitted by closed-form ridge.
ContrarianBlend    ``gauss(imitator) - lam * gauss(ridge_target)`` per era.
PartialNeutralizer ``p - neut * beta_era * ref`` per era (partial orthogonalisation).
GramRidge          closed-form ridge via an accumulated Gram matrix (for screening many
                   alphas / targets on one pass over the data).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import Ridge

from .features import (MISSING_SENTINEL, N_BINS, feature_columns, onehot_indices, prep_array,
                       sentinel_to_nan)
from .scoring import gauss_rank


def _raw_matrix(df: pd.DataFrame, feats: Sequence[str]) -> np.ndarray:
    X = df.reindex(columns=list(feats)).to_numpy(dtype=np.float32)
    return sentinel_to_nan(X)


def center_by_era(y: pd.Series, by: pd.Series) -> pd.Series:
    """Per-era mean removal (the fit target for every linear model here)."""
    return y - y.groupby(by).transform("mean")


class _RidgeBase:
    """Ridge on ``prep_array`` features. ``predict`` accepts a raw ndarray with NaN missing."""

    def __init__(self, alpha: float = 1e4, feats: Optional[Sequence[str]] = None):
        self.alpha = float(alpha)
        self.feats = list(feats) if feats is not None else None
        self.model: Optional[Ridge] = None

    def _target(self, df: pd.DataFrame, y: pd.Series, by: pd.Series) -> pd.Series:  # pragma: no cover
        raise NotImplementedError

    def fit(self, df: pd.DataFrame, y: pd.Series, by: Optional[pd.Series] = None,
            sample_weight: Optional[np.ndarray] = None) -> "_RidgeBase":
        if self.feats is None:
            self.feats = feature_columns(df)
        by = df["exped"] if by is None else by
        yt = self._target(df, y, by)
        ok = yt.notna().to_numpy()
        Z = prep_array(_raw_matrix(df.loc[ok], self.feats)).astype(np.float64)
        w = None if sample_weight is None else np.asarray(sample_weight)[ok]
        self.model = Ridge(alpha=self.alpha).fit(Z, yt[ok].to_numpy(dtype=np.float64), sample_weight=w)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Raw ndarray (NaN or -1 for missing), columns in ``self.feats`` order."""
        assert self.model is not None, "fit first"
        # float64 so a 1-row and an N-row call give bit-identical per-row outputs
        return self.model.predict(prep_array(np.asarray(X, dtype=np.float32)).astype(np.float64))

    def predict_df(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(self.predict(_raw_matrix(df, self.feats)), index=df.index)


class RidgeImitator(_RidgeBase):
    """Ridge imitator of a benchmark column (default ``bench``), per-era centred."""

    def __init__(self, alpha: float = 1e4, feats: Optional[Sequence[str]] = None, bench_col: str = "bench"):
        super().__init__(alpha, feats)
        self.bench_col = bench_col

    def _target(self, df: pd.DataFrame, y: pd.Series, by: pd.Series) -> pd.Series:
        return center_by_era(df[self.bench_col].astype(float), by)


class RidgeTarget(_RidgeBase):
    """Ridge directly on the per-era-centred target."""

    def _target(self, df: pd.DataFrame, y: pd.Series, by: pd.Series) -> pd.Series:
        return center_by_era(y.astype(float), by)


class LightGBMImitator:
    """LightGBM regressor on raw bins (NaN missing). Set ``target_col=None`` to fit ``y``."""

    DEFAULT_PARAMS: Dict = dict(objective="regression", learning_rate=0.05, num_leaves=31,
                                min_data_in_leaf=500, feature_fraction=0.5, bagging_fraction=0.7,
                                bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=1, seed=0)

    def __init__(self, num_rounds: int = 300, params: Optional[Dict] = None,
                 feats: Optional[Sequence[str]] = None, target_col: Optional[str] = "bench"):
        self.params = {**self.DEFAULT_PARAMS, **(params or {})}
        self.num_rounds = int(num_rounds)
        self.feats = list(feats) if feats is not None else None
        self.target_col = target_col
        self.booster = None

    def fit(self, df: pd.DataFrame, y: pd.Series, by: Optional[pd.Series] = None) -> "LightGBMImitator":
        import lightgbm as lgb
        if self.feats is None:
            self.feats = feature_columns(df)
        yt = df[self.target_col].astype(float) if self.target_col else y.astype(float)
        ok = yt.notna().to_numpy()
        X = _raw_matrix(df.loc[ok], self.feats)
        self.booster = lgb.train(self.params, lgb.Dataset(X, yt[ok].to_numpy()), self.num_rounds)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.booster is not None, "fit first"
        return self.booster.predict(sentinel_to_nan(np.asarray(X, dtype=np.float32)))

    def predict_df(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(self.predict(_raw_matrix(df, self.feats)), index=df.index)


class OneHotAdditive:
    """Additive per-bin model: one weight per (feature, level) with 11 levels (missing + 0..9).

    Fitted by closed-form ridge on the one-hot design via a Gram matrix (``p*11`` square).
    """

    def __init__(self, alpha: float = 1e3, feats: Optional[Sequence[str]] = None):
        self.alpha = float(alpha)
        self.feats = list(feats) if feats is not None else None
        self.w: Optional[np.ndarray] = None

    def _design(self, X: np.ndarray) -> np.ndarray:
        Xi = onehot_indices(X)
        n, p = Xi.shape
        D = np.zeros((n, p * (N_BINS + 1)), dtype=np.float32)
        D[np.arange(n)[:, None], np.arange(p)[None, :] * (N_BINS + 1) + Xi] = 1.0
        return D

    def fit(self, df: pd.DataFrame, y: pd.Series, by: Optional[pd.Series] = None) -> "OneHotAdditive":
        if self.feats is None:
            self.feats = feature_columns(df)
        by = df["exped"] if by is None else by
        yt = center_by_era(y.astype(float), by)
        ok = yt.notna().to_numpy()
        D = self._design(_raw_matrix(df.loc[ok], self.feats)).astype(np.float64)
        G = D.T @ D + self.alpha * np.eye(D.shape[1])
        self.w = solve(G, D.T @ yt[ok].to_numpy(), assume_a="pos")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.w is not None, "fit first"
        Xi = onehot_indices(np.asarray(X, dtype=np.float32))
        p = Xi.shape[1]
        W = self.w.reshape(p, N_BINS + 1)
        return W[np.arange(p)[None, :], Xi].sum(axis=1)

    def predict_df(self, df: pd.DataFrame) -> pd.Series:
        return pd.Series(self.predict(_raw_matrix(df, self.feats)), index=df.index)


class GramRidge:
    """Closed-form ridge from an accumulated Gram matrix: fit many alphas / targets at once.

    ``accumulate(Z, ys)`` streams chunks; ``solve(alpha, k)`` returns the coefficient vector for
    target ``k``. Used by the screening scripts to evaluate dozens of configs for the price of
    one pass over the design matrix.
    """

    def __init__(self, p: int, n_targets: int = 1):
        self.G = np.zeros((p, p))
        self.Xy = np.zeros((n_targets, p))
        self.n = 0.0

    def accumulate(self, Z: np.ndarray, ys: Sequence[np.ndarray], w: Optional[np.ndarray] = None) -> "GramRidge":
        Z = np.asarray(Z, dtype=np.float64)
        if w is not None:
            sw = np.sqrt(np.asarray(w, dtype=np.float64))
            Z = Z * sw[:, None]
            ys = [np.asarray(y, dtype=np.float64) * sw for y in ys]
            self.n += float(np.asarray(w).sum())
        else:
            self.n += Z.shape[0]
        self.G += Z.T @ Z
        for k, y in enumerate(ys):
            self.Xy[k] += Z.T @ np.asarray(y, dtype=np.float64)
        return self

    def solve(self, alpha: float, k: int = 0) -> np.ndarray:
        return solve(self.G + alpha * np.eye(len(self.G)), self.Xy[k], assume_a="pos")


class PartialNeutralizer:
    """Per-era partial orthogonalisation ``p_c - neut * beta_era * ref_c`` (``neut`` in [0, 1])."""

    def __init__(self, neut: float = 0.3):
        if not 0.0 <= neut <= 1.0:
            raise ValueError("neut must be in [0, 1]")
        self.neut = float(neut)

    def transform(self, p: pd.Series, ref: pd.Series, by: pd.Series) -> pd.Series:
        pc = p - p.groupby(by).transform("mean")
        rc = ref - ref.groupby(by).transform("mean")
        beta = (pc * rc).groupby(by).transform("sum") / (rc * rc).groupby(by).transform("sum").clip(lower=1e-12)
        return pc - self.neut * beta * rc


class ContrarianBlend:
    """``gauss(imitator) - lam * gauss(direct_target_model)`` per era.

    The research observed that direct-target learners were *anti*-informative out of sample
    relative to the imitator in the proxy metric, hence the negative sign. It did **not**
    transfer live; it is kept as a documented, testable hypothesis.
    """

    def __init__(self, lam: float = 0.5):
        self.lam = float(lam)

    def transform(self, imitator: pd.Series, direct: pd.Series, by: pd.Series) -> pd.Series:
        return gauss_rank(imitator, by) - self.lam * gauss_rank(direct, by)
