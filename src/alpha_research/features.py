"""Feature preprocessing for cross-sectionally binned features.

The source data encodes every feature as an integer bin ``0..9`` (uniform within each era)
with ``-1`` meaning *missing*. The preprocessing used by every linear model in this project is

* centre and scale bins: ``(x - 4.5) / 2.87`` (2.87 is the standard deviation of a uniform
  integer in ``0..9``), so present values live in roughly ``[-1.57, 1.57]``;
* map missing to ``0.0`` (the centred mean) **and** append one 0/1 missing indicator per
  feature, so the model can learn a separate offset for missingness instead of treating ``-1``
  as "below the lowest bin".
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

#: Sentinel value for a missing feature in the raw data.
MISSING_SENTINEL: float = -1.0
#: Centre of the 0..9 bin range.
BIN_CENTRE: float = 4.5
#: Standard deviation of a uniform integer on 0..9.
BIN_SCALE: float = 2.87
#: Number of bins in the raw encoding (0..9).
N_BINS: int = 10


def feature_columns(df: pd.DataFrame, prefix: str = "feature_") -> List[str]:
    """All columns whose name starts with ``prefix`` (sorted for determinism)."""
    return sorted(c for c in df.columns if c.startswith(prefix))


def sentinel_to_nan(X: np.ndarray, sentinel: float = MISSING_SENTINEL) -> np.ndarray:
    """Replace the missing sentinel with NaN in a float array (copy)."""
    X = np.asarray(X, dtype=np.float32).copy()
    X[X == sentinel] = np.nan
    return X


def prep_array(X: np.ndarray, *, with_indicators: bool = True) -> np.ndarray:
    """Centred bins + missing indicators from a float array with NaN (or ``-1``) for missing.

    Returns ``float32`` of shape ``(n, p)`` or ``(n, 2p)`` when ``with_indicators``.
    Missing values map to exactly ``0.0`` in the centred block, which is strictly inside the
    range spanned by present bins, never below it.
    """
    X = np.asarray(X, dtype=np.float32)
    M = np.isnan(X) | (X == MISSING_SENTINEL)
    Z = np.where(M, np.float32(0.0), (X - BIN_CENTRE) / BIN_SCALE).astype(np.float32)
    if not with_indicators:
        return Z
    return np.hstack([Z, M.astype(np.float32)])


def prep(df: pd.DataFrame, feats: Optional[Sequence[str]] = None, *,
         with_indicators: bool = True) -> np.ndarray:
    """DataFrame version of :func:`prep_array`.

    ``feats`` fixes the column order (missing columns raise, so a model never silently sees a
    permuted design matrix). Defaults to :func:`feature_columns`.
    """
    cols = list(feats) if feats is not None else feature_columns(df)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"missing feature columns: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    return prep_array(df[cols].to_numpy(dtype=np.float32), with_indicators=with_indicators)


def prep_quadratic(X: np.ndarray) -> np.ndarray:
    """Centred bins, centred squares and missing indicators (``(n, 3p)``).

    The square term is centred by subtracting its expectation under a uniform bin (``0.33``)
    for present values so it is uncorrelated with the intercept.
    """
    X = np.asarray(X, dtype=np.float32)
    M = np.isnan(X) | (X == MISSING_SENTINEL)
    Z = np.where(M, np.float32(0.0), (X - BIN_CENTRE) / BIN_SCALE).astype(np.float32)
    Q = (Z * Z - np.float32(0.33) * (~M)).astype(np.float32)
    return np.hstack([Z, Q, M.astype(np.float32)])


def onehot_indices(X: np.ndarray) -> np.ndarray:
    """Integer level per cell: ``0`` for missing, ``1..10`` for bins ``0..9``."""
    X = np.asarray(X, dtype=np.float32)
    Xi = np.where(np.isnan(X), MISSING_SENTINEL, X).astype(np.int64) + 1
    return np.clip(Xi, 0, N_BINS)
