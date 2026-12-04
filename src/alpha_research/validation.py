"""Chronological purged walk-forward validation and paired per-era statistics.

The research used three chronological folds on an integer era counter (``eno``):
train on ``eno < start - embargo``, test on ``start <= eno < next_start``, with a 50-era
embargo (the label horizon is ~20 eras, so 50 is conservative). Nothing after the test
window is ever used for training, which is what makes the fold table an honest forecast of
live behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold expressed in era numbers (half-open test window)."""

    index: int
    test_start: int
    test_end: int
    train_end: int  # exclusive: train eras satisfy eno < train_end

    def masks(self, eno: pd.Series) -> Tuple[pd.Series, pd.Series]:
        train = eno < self.train_end
        test = (eno >= self.test_start) & (eno < self.test_end)
        return train, test


class PurgedWalkForward:
    """Chronological walk-forward splitter with a purge/embargo gap.

    Parameters
    ----------
    starts  : first test era of each fold (ascending). Fold ``i`` tests ``[starts[i],
              starts[i+1])``; the last fold ends at ``end``.
    end     : exclusive end era of the last fold.
    embargo : minimum gap (in eras) between the last training era and the first test era.
    """

    def __init__(self, starts: Sequence[int], end: int, embargo: int = 50):
        starts = [int(s) for s in starts]
        if any(b <= a for a, b in zip(starts, starts[1:])) or end <= starts[-1]:
            raise ValueError("starts must be strictly increasing and < end")
        if embargo < 0:
            raise ValueError("embargo must be non-negative")
        self.starts, self.end, self.embargo = starts, int(end), int(embargo)

    def folds(self) -> List[Fold]:
        out = []
        for i, s in enumerate(self.starts):
            e = self.starts[i + 1] if i + 1 < len(self.starts) else self.end
            out.append(Fold(index=i, test_start=s, test_end=e, train_end=s - self.embargo))
        return out

    def split(self, eno: pd.Series) -> Iterator[Tuple[Fold, np.ndarray, np.ndarray]]:
        """Yield ``(fold, train_positions, test_positions)`` as integer positions into ``eno``."""
        eno = pd.Series(eno).reset_index(drop=True)
        for f in self.folds():
            tr, te = f.masks(eno)
            yield f, np.flatnonzero(tr.to_numpy()), np.flatnonzero(te.to_numpy())

    @staticmethod
    def from_fractions(eno: pd.Series, n_folds: int = 3, test_frac: float = 0.45,
                       embargo: int = 50) -> "PurgedWalkForward":
        """Build equal-width folds covering the last ``test_frac`` of the era range."""
        lo, hi = int(eno.min()), int(eno.max()) + 1
        first = lo + int(round((hi - lo) * (1 - test_frac)))
        width = (hi - first) // n_folds
        starts = [first + k * width for k in range(n_folds)]
        return PurgedWalkForward(starts, hi, embargo)


def paired_t(a: pd.Series, b: pd.Series) -> Tuple[float, float, int]:
    """Paired per-era t-statistic of ``a - b``.

    Returns ``(mean difference, t-stat, n)``. Both series are indexed by era and aligned on the
    intersection; this is the primary test used to compare two models on the same eras.
    """
    d = (a - b).dropna()
    n = len(d)
    if n < 2:
        return float(d.mean()) if n else float("nan"), float("nan"), n
    sd = d.std(ddof=1)
    m = float(d.mean())
    if sd > 0:
        t = m / (sd / np.sqrt(n))
    else:  # identical series: zero difference everywhere
        t = 0.0 if m == 0 else float(np.sign(m)) * float("inf")
    return m, float(t), n


def paired_table(per_era: pd.DataFrame, ref: str) -> pd.DataFrame:
    """Mean, paired t vs ``ref`` and fraction of eras beating ``ref``, for each column."""
    rows = []
    for c in per_era.columns:
        m, t, n = paired_t(per_era[c], per_era[ref])
        rows.append({"model": c, "mean": per_era[c].mean(), "diff_vs_ref": m, "t_vs_ref": t,
                     "frac_eras_better": float((per_era[c] > per_era[ref]).mean()), "n_eras": n})
    return pd.DataFrame(rows).set_index("model")


def block_robustness(delta: pd.Series, n_blocks: int = 7) -> pd.DataFrame:
    """Split a per-era difference series into contiguous chronological blocks.

    Reports each block's mean so a gain that lives in one sub-period is visible. The input is
    sorted by its (era) index first.
    """
    d = delta.dropna().sort_index()
    k = max(1, len(d) // n_blocks)
    rows = []
    for b in range(n_blocks):
        chunk = d.iloc[b * k:(b + 1) * k] if b < n_blocks - 1 else d.iloc[(n_blocks - 1) * k:]
        if len(chunk):
            rows.append({"block": b, "n_eras": len(chunk), "first_era": chunk.index[0],
                         "last_era": chunk.index[-1], "mean_delta": float(chunk.mean())})
    out = pd.DataFrame(rows)
    out.attrs["frac_positive"] = float((out["mean_delta"] > 0).mean()) if len(out) else float("nan")
    return out


def shuffle_within_era_null(values: pd.Series, by: pd.Series,
                            rng: Optional[np.random.Generator] = None) -> pd.Series:
    """Permute ``values`` within each era: a null that keeps the per-era distribution."""
    rng = rng or np.random.default_rng(0)
    return values.groupby(by, group_keys=False).transform(
        lambda s: pd.Series(rng.permutation(s.to_numpy()), index=s.index))
