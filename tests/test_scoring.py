import math

import numpy as np
import pandas as pd
import pytest

from alpha_research.scoring import (SCORE_BOUND, gauss_rank, orthogonalize, per_exped_cov, raw_blend,
                                    round_score, round_score_inverse, score_predictions)


def _series(seed=0, n_eras=20, n=90):
    rng = np.random.default_rng(seed)
    by = pd.Series(np.repeat(np.arange(n_eras), n))
    x = pd.Series(rng.standard_normal(n_eras * n))
    y = pd.Series(rng.standard_normal(n_eras * n)) + 0.3 * x
    return x, y, by


def test_gauss_rank_zero_mean_unit_scale_per_era():
    x, _, by = _series()
    g = gauss_rank(x, by)
    assert np.allclose(g.groupby(by).mean(), 0.0, atol=1e-12)
    assert np.allclose(g.groupby(by).std(), 1.0, atol=0.05)
    # monotone within era
    e0 = by == 0
    assert (np.argsort(g[e0].to_numpy()) == np.argsort(x[e0].to_numpy())).all()


def test_gauss_rank_invariant_to_monotone_transform():
    x, _, by = _series()
    assert np.allclose(gauss_rank(x, by), gauss_rank(np.exp(x), by))


def test_per_exped_cov_is_centred():
    x, y, by = _series()
    c = per_exped_cov(x, y, by)
    # adding an era-specific constant to either argument changes nothing
    shift = by.map(lambda e: 100.0 * e)
    assert np.allclose(c, per_exped_cov(x + shift, y - shift, by))
    assert len(c) == by.nunique()


def test_orthogonalize_removes_correlation():
    x, y, by = _series()
    r = orthogonalize(y, x, by)
    cov = per_exped_cov(r, x, by)
    assert np.allclose(cov, 0.0, atol=1e-12)
    assert np.allclose(r.groupby(by).mean(), 0.0, atol=1e-12)


def test_orthogonalize_constant_ref_is_noop_centring():
    x, y, by = _series()
    r = orthogonalize(y, pd.Series(1.0, index=y.index), by)
    assert np.allclose(r, y - y.groupby(by).transform("mean"))


def test_round_score_bounds_and_monotone():
    S = np.linspace(-50, 50, 2001)
    sc = round_score(S)
    lim = SCORE_BOUND * math.pi / 2
    assert (np.abs(sc) < lim).all()
    assert (np.diff(sc) > 0).all()
    assert round_score(0.0) == 0.0
    assert np.isclose(round_score(0.01), 0.03, atol=1e-4)  # ~3*S for small S
    assert np.isclose(round_score(-0.1), -round_score(0.1))


def test_round_score_inverse_roundtrip():
    for s in [-0.3, -0.01, 0.0, 0.02, 0.5]:
        assert np.isclose(round_score_inverse(round_score(s)), s)
    with pytest.raises(ValueError):
        round_score_inverse(1.5)


def test_raw_blend_weights():
    assert raw_blend(0.02, 0.01, 0.015, 0.02, 0.01) == pytest.approx(0.02 + 0.03 + 0.015 - 0.02 - 0.01)


def test_score_predictions_bench_scores_itself_with_zero_unq(small_df):
    out = score_predictions(small_df, "bench")
    assert out["UNQ"] == pytest.approx(0.0, abs=1e-12)
    assert out["FIT"] == pytest.approx(out["BFIT"])
    assert out["S"] == pytest.approx(0.0, abs=1e-12)
    assert out["corrB"] == pytest.approx(1.0)


def test_score_predictions_handles_nan_target_and_array_input(small_df):
    rng = np.random.default_rng(0)
    p = pd.Series(rng.standard_normal(len(small_df)), index=small_df.index)
    out = score_predictions(small_df, p, core="feature_000")
    assert all(np.isfinite(out[k]) for k in ["FIT", "UNQ", "INOV", "S", "score"])
    assert abs(out["FIT"]) < 0.02  # noise has ~no skill
