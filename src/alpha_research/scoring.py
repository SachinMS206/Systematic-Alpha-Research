"""Scoring utilities mirroring the tournament's official round-score definition.

Conventions
-----------
* An *era* (called ``exped`` in the source data) is a cross-section of ~90 rows that is
  ranked and scored independently.
* ``gauss_rank`` maps a prediction to a standard-normal score within each era.
* FIT is the mean per-era covariance between the gauss-ranked prediction and the target.
* UNQ is the same quantity after the benchmark direction has been removed per era.
* INOV is the same quantity after the *core-feature average* direction has been removed.
* The raw blend ``S = FIT + 3*UNQ + INOV - (bench FIT + bench INOV)`` is squashed through
  ``round_score(S) = B * arctan(3 * S / B)`` with ``B = 2/pi``, which bounds it in ``(-1, 1)``.

Only the prediction's *rank* within an era matters: any monotone transform of a submission
yields the same score, so submissions are exchanged as per-era percentile ranks in ``[0, 1]``.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Union

import numpy as np
import pandas as pd
from scipy.stats import norm

#: Bound of the round score. ``2/pi`` to five decimals, as used in the official formula.
SCORE_BOUND: float = 0.63662
#: Slope multiplier inside the arctan.
SCORE_SLOPE: float = 3.0
#: Weight of UNQ in the raw blend.
UNQ_WEIGHT: float = 3.0
#: Weight of FIT in the raw blend.
FIT_WEIGHT: float = 1.0
#: Weight of INOV in the raw blend.
INOV_WEIGHT: float = 1.0

ArrayLike = Union[pd.Series, np.ndarray]


def _as_series(x: ArrayLike, index: pd.Index) -> pd.Series:
    if isinstance(x, pd.Series):
        return x.reindex(index)
    return pd.Series(np.asarray(x, dtype=float), index=index)


def gauss_rank(values: pd.Series, by: pd.Series) -> pd.Series:
    """Per-era rank -> standard normal score.

    Each era's values are ranked (average ties), mapped to ``(rank - 0.5) / n`` and passed
    through the inverse normal CDF. Within every era the result has mean exactly zero by
    symmetry (up to tie effects) and unit-ish variance.

    Parameters
    ----------
    values : Series of raw predictions / targets, indexed like ``by``.
    by     : Series of era keys.
    """
    r = values.groupby(by).rank(method="average")
    n = values.groupby(by).transform("count")
    return pd.Series(norm.ppf((r - 0.5) / n), index=values.index)


def per_exped_cov(x: pd.Series, y: pd.Series, by: pd.Series) -> pd.Series:
    """Per-era covariance ``mean((x - mean_era(x)) * (y - mean_era(y)))``.

    Returns one value per era (indexed by era key). Rows with a NaN target are expected to
    have been dropped by the caller.
    """
    xc = x - x.groupby(by).transform("mean")
    yc = y - y.groupby(by).transform("mean")
    return (xc * yc).groupby(by).mean()


def orthogonalize(p: pd.Series, ref: pd.Series, by: pd.Series) -> pd.Series:
    """Remove the ``ref`` direction from ``p`` per era (per-era OLS residual).

    Both series are centred within each era; the per-era regression slope of ``p`` on ``ref``
    is subtracted. An era where ``ref`` is constant keeps ``p`` centred but unchanged.
    """
    pc = p - p.groupby(by).transform("mean")
    rc = ref - ref.groupby(by).transform("mean")
    num = (pc * rc).groupby(by).transform("sum")
    den = (rc * rc).groupby(by).transform("sum")
    beta = (num / den).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return pc - beta * rc


def raw_blend(fit: float, unq: float, inov: float = 0.0,
              bench_fit: float = 0.0, bench_inov: float = 0.0) -> float:
    """``S = FIT + 3*UNQ + INOV - bench_FIT - bench_INOV`` with the official weights."""
    return (FIT_WEIGHT * fit + UNQ_WEIGHT * unq + INOV_WEIGHT * inov
            - FIT_WEIGHT * bench_fit - INOV_WEIGHT * bench_inov)


def round_score(S: Union[float, np.ndarray], bound: float = SCORE_BOUND,
                slope: float = SCORE_SLOPE) -> Union[float, np.ndarray]:
    """Official squash ``bound * arctan(slope * S / bound)``.

    Monotone increasing in ``S``, odd, and bounded in ``(-bound*pi/2, bound*pi/2)``; with the
    default ``bound = 2/pi`` the score lies in ``(-1, 1)`` and ``round_score(S) ~= 3*S`` for
    small ``S``.
    """
    return bound * np.arctan(slope * np.asarray(S, dtype=float) / bound)


def round_score_inverse(score: float, bound: float = SCORE_BOUND,
                        slope: float = SCORE_SLOPE) -> float:
    """Inverse of :func:`round_score`: the raw blend needed for a given round score."""
    if not -bound * math.pi / 2 < score < bound * math.pi / 2:
        raise ValueError("score outside the attainable range")
    return bound * math.tan(score / bound) / slope


def score_predictions(df: pd.DataFrame, pred: Union[str, ArrayLike], *, target: str = "target",
                      era: str = "exped", bench: Optional[str] = "bench",
                      core: Optional[str] = None) -> Dict[str, float]:
    """Compute FIT / UNQ / INOV proxies, the raw blend S and the round score.

    Parameters
    ----------
    df     : frame with the era column, the target, optionally a benchmark column and a
             core-feature-average column.
    pred   : column name in ``df`` or an array / Series aligned to ``df.index``.
    target : target column; NaN targets are dropped before scoring.
    bench  : benchmark column used for UNQ (per-era orthogonalisation) and the benchmark
             FIT subtraction. ``None`` disables UNQ and uses ``0`` for the bench terms.
    core   : optional column with the core-feature average, used for the INOV proxy.

    Returns
    -------
    dict with keys ``FIT, UNQ, INOV, BFIT, BINOV, corrB, sharpe, pos, S, score``. INOV terms
    are ``nan`` when ``core`` is ``None`` and contribute 0 to ``S``.
    """
    d = df.dropna(subset=[target])
    by = d[era]
    p = d[pred] if isinstance(pred, str) else _as_series(pred, df.index).loc[d.index]
    g = gauss_rank(p, by)
    y = d[target]
    fit = per_exped_cov(g, y, by)
    out: Dict[str, float] = {"FIT": float(fit.mean())}
    if bench is not None:
        bg = gauss_rank(d[bench], by)
        unq = per_exped_cov(orthogonalize(g, bg, by), y, by)
        out["UNQ"] = float(unq.mean())
        out["BFIT"] = float(per_exped_cov(bg, y, by).mean())
        out["corrB"] = float(np.corrcoef(g, bg)[0, 1])
    else:
        out["UNQ"] = 0.0
        out["BFIT"] = 0.0
        out["corrB"] = float("nan")
    out["sharpe"] = float(fit.mean() / fit.std()) if fit.std() > 0 else float("nan")
    out["pos"] = float((fit > 0).mean())
    if core is not None:
        cg = gauss_rank(d[core], by)
        out["INOV"] = float(per_exped_cov(orthogonalize(g, cg, by), y, by).mean())
        if bench is not None:
            out["BINOV"] = float(per_exped_cov(orthogonalize(bg, cg, by), y, by).mean())
        else:
            out["BINOV"] = 0.0
        inov, binov = out["INOV"], out["BINOV"]
    else:
        out["INOV"] = float("nan")
        out["BINOV"] = float("nan")
        inov = binov = 0.0
    S = raw_blend(out["FIT"], out["UNQ"], inov, out["BFIT"], binov)
    out["S"] = float(S)
    out["score"] = float(round_score(S))
    return out


def per_era_scores(df: pd.DataFrame, pred: Union[str, ArrayLike], *, target: str = "target",
                   era: str = "exped", bench: Optional[str] = "bench") -> pd.DataFrame:
    """Per-era FIT / UNQ / bench FIT / S series (one row per era) for paired tests."""
    d = df.dropna(subset=[target])
    by = d[era]
    p = d[pred] if isinstance(pred, str) else _as_series(pred, df.index).loc[d.index]
    g = gauss_rank(p, by)
    y = d[target]
    fit = per_exped_cov(g, y, by)
    if bench is None:
        unq = pd.Series(0.0, index=fit.index)
        bfit = pd.Series(0.0, index=fit.index)
    else:
        bg = gauss_rank(d[bench], by)
        unq = per_exped_cov(orthogonalize(g, bg, by), y, by)
        bfit = per_exped_cov(bg, y, by)
    S = FIT_WEIGHT * fit + UNQ_WEIGHT * unq - FIT_WEIGHT * bfit
    return pd.DataFrame({"FIT": fit, "UNQ": unq, "BFIT": bfit, "S": S})


def format_scores(o: Dict[str, float]) -> str:
    """One-line ``k=+v`` rendering of a score dict."""
    return " ".join(f"{k}={v:+.4f}" for k, v in o.items())
