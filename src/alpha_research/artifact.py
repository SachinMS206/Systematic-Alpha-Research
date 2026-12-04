"""Build a self-contained, cloudpickle-able ``predict(live_features)`` callable.

Semantics (kept identical to the production wrapper used in the research)
------------------------------------------------------------------------
Inputs: a DataFrame of raw features (``feature_*`` columns, ``-1`` = missing) that *may* carry
an ``exped`` era column. Output: a one-column DataFrame on the same index with values in
``[0, 1]``.

**Era path** (``exped`` present): each component model's raw score is converted to a per-era
percentile rank (``rank(pct=True) - 0.5``), the ranks are blended with fixed weights, optionally
partially neutralised against a *proxy* model's per-era rank, then re-ranked to ``[0, 1]`` per
era. Row and column order of the input are irrelevant; the output is aligned on the index.

**Per-row fallback** (no ``exped``): the scorer may hand the callable a frame of unknown
composition. Pooling rows across eras to rank them would silently leak cross-era information
into what should be a within-era statistic, and ranking one era against another is not
meaningful. Fair play therefore demands that *every operation is per-row*: each component is
standardised with constants frozen at build time (mean / sd on a training sample), blended,
neutralised with a frozen beta, and squashed through a normal CDF with a frozen scale. The
prediction for a row does not depend on which other rows are in the frame, which the test
suite checks by comparing a 1-row call to an N-row call.

Why the per-era path is still preferred: the final per-era rank is exactly what the scorer
computes, so the artifact's output equals the research-time validation predictions bit for
bit (the build step verifies this).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cloudpickle
import numpy as np
import pandas as pd

from .features import sentinel_to_nan

PredictFn = Callable[..., pd.DataFrame]


@dataclass
class RowwiseStats:
    """Frozen constants for the per-row fallback.

    comp : per-component ``(mean, sd)`` of the raw model score on a training sample.
    proxy: ``(mean, sd)`` of the proxy model score, or ``None``.
    beta : regression slope of the blended z on the proxy z (per-row neutralisation).
    zsd  : sd of the final per-row z (after neutralisation) so the CDF output is well spread.
    """

    comp: List[Tuple[float, float]]
    proxy: Optional[Tuple[float, float]]
    beta: float
    zsd: float

    def to_dict(self) -> Dict[str, Any]:
        return {"comp": self.comp, "proxy": self.proxy, "beta": self.beta, "zsd": self.zsd}


def rowwise_stats(models: Sequence[Any], weights: Sequence[float], X_sample: np.ndarray,
                  proxy: Optional[Any] = None, neut: float = 0.0) -> RowwiseStats:
    """Compute :class:`RowwiseStats` on a representative raw feature sample (NaN missing)."""
    comp: List[Tuple[float, float]] = []
    z = np.zeros(len(X_sample))
    for m, w in zip(models, weights):
        v = np.asarray(m.predict(X_sample), dtype=float)
        sd = float(v.std()) or 1.0
        comp.append((float(v.mean()), sd))
        z += w * (v - v.mean()) / sd
    pstat: Optional[Tuple[float, float]] = None
    beta = 0.0
    if proxy is not None and neut > 0:
        b = np.asarray(proxy.predict(X_sample), dtype=float)
        pstat = (float(b.mean()), float(b.std()) or 1.0)
        bz = (b - pstat[0]) / pstat[1]
        beta = float((z * bz).mean() / max((bz * bz).mean(), 1e-12))
        z = z - neut * beta * bz
    return RowwiseStats(comp=comp, proxy=pstat, beta=beta, zsd=float(z.std()) or 1.0)


def make_predict(models: Sequence[Any], weights: Sequence[float], feat_names: Sequence[str], *,
                 proxy: Optional[Any] = None, neut: float = 0.0,
                 rowwise: Optional[RowwiseStats] = None, era_col: str = "exped") -> PredictFn:
    """Create the ``predict`` callable.

    Parameters
    ----------
    models     : objects with ``predict(X: ndarray) -> ndarray`` where ``X`` has NaN for missing
                 and columns in ``feat_names`` order.
    weights    : blend weights for the per-era ranks (need not sum to 1).
    feat_names : the exact feature columns the models were fitted on (order fixed here).
    proxy      : optional model whose per-era rank direction is partially removed.
    neut       : neutralisation fraction in ``[0, 1]``; ``0`` disables.
    rowwise    : frozen stats for the per-row fallback; required if the input may lack the
                 era column (``rowwise_stats`` computes them).
    """
    models = list(models)
    weights = [float(w) for w in weights]
    feat_names = list(feat_names)
    if len(models) != len(weights):
        raise ValueError("models and weights length mismatch")
    if not 0.0 <= neut <= 1.0:
        raise ValueError("neut must be in [0, 1]")
    rw = rowwise.to_dict() if rowwise is not None else None

    def predict(live_features: pd.DataFrame, live_benchmark_models: Any = None) -> pd.DataFrame:
        import numpy as np  # noqa: F811  (re-imported so the pickle is self-contained)
        import pandas as pd  # noqa: F811
        df = live_features
        missing_cols = [c for c in feat_names if c not in df.columns]
        if missing_cols:
            raise KeyError(f"missing feature columns: {missing_cols[:5]}")
        X = df[feat_names].to_numpy(dtype=np.float32)
        X = np.where(X == -1, np.nan, X)

        if era_col not in df.columns:
            # Fair play: no era key -> never pool rows. Every step is per-row with frozen constants.
            if rw is None:
                raise ValueError("input lacks the era column and no rowwise stats were frozen")
            from scipy.stats import norm
            z = np.zeros(len(df))
            for m, w, (mu, sd) in zip(models, weights, rw["comp"]):
                z += w * (np.asarray(m.predict(X), dtype=float) - mu) / sd
            if proxy is not None and neut > 0 and rw["proxy"] is not None:
                bz = (np.asarray(proxy.predict(X), dtype=float) - rw["proxy"][0]) / rw["proxy"][1]
                z = z - neut * rw["beta"] * bz
            out = pd.Series(norm.cdf(z / rw["zsd"]), index=df.index).clip(0.001, 0.999)
            return out.to_frame("prediction")

        grp = df[era_col]

        def prank(v: np.ndarray) -> pd.Series:
            return pd.Series(np.asarray(v, dtype=float), index=df.index).groupby(grp).rank(pct=True) - 0.5

        p = sum(w * prank(m.predict(X)) for m, w in zip(models, weights))
        if proxy is not None and neut > 0:
            b = prank(proxy.predict(X))
            pc = p - p.groupby(grp).transform("mean")
            bc = b - b.groupby(grp).transform("mean")
            beta = (pc * bc).groupby(grp).transform("sum") / (bc * bc).groupby(grp).transform("sum").clip(lower=1e-12)
            p = pc - neut * beta * bc
        out = pd.Series(p, index=df.index).groupby(grp).rank(pct=True).clip(0, 1)
        return out.to_frame("prediction")

    return predict


def save_predict(fn: PredictFn, path: str) -> str:
    """cloudpickle the callable to ``path``; returns the path."""
    with open(path, "wb") as f:
        cloudpickle.dump(fn, f)
    return path


def load_predict(path: str) -> PredictFn:
    with open(path, "rb") as f:
        return cloudpickle.load(f)


def verify_artifact(fn: PredictFn, df: pd.DataFrame, reference: Optional[pd.Series] = None,
                    feat_names: Optional[Sequence[str]] = None, atol: float = 1e-9) -> Dict[str, Any]:
    """Run the standard bit-identity / fair-play checks on a built artifact.

    Checks: output on index, in ``[0, 1]``, no NaN, equality to ``reference`` (the research-time
    validation predictions) if given, per-row fallback bounded and 1-row-consistent, and the
    Spearman agreement between the fallback and the era path on the first era.
    """
    out = fn(df).iloc[:, 0]
    res: Dict[str, Any] = {
        "index_aligned": bool(out.index.equals(df.index)),
        "in_unit_interval": bool(out.between(0, 1).all()),
        "no_nan": bool(out.notna().all()),
    }
    if reference is not None:
        res["matches_reference"] = bool((out - reference.reindex(out.index)).abs().max() < atol)
    if feat_names is not None:
        feats = list(feat_names)
        first_era = df.index[df["exped"] == df["exped"].iloc[0]]
        r = fn(df.loc[first_era, feats]).iloc[:, 0]
        r1 = fn(df.loc[first_era[:1], feats]).iloc[:, 0]
        res["fallback_in_unit_interval"] = bool(r.between(0, 1).all())
        res["fallback_single_row_consistent"] = bool(abs(r.iloc[0] - r1.iloc[0]) < 1e-9)
        res["fallback_spearman_vs_era_path"] = float(r.corr(out.loc[first_era], method="spearman"))
    return res
