import numpy as np
import pandas as pd
import pytest

from alpha_research.artifact import load_predict, make_predict, rowwise_stats, save_predict, verify_artifact
from alpha_research.features import feature_columns, sentinel_to_nan
from alpha_research.models import RidgeImitator, RidgeTarget


@pytest.fixture(scope="module")
def built(small_df):
    df = small_df
    F = feature_columns(df)
    fit = df[df["eno"] < df["eno"].quantile(0.7)]
    hold = df[df["eno"] >= df["eno"].quantile(0.7)]
    m1 = RidgeImitator(alpha=1e3, feats=F).fit(fit, fit["target"])
    m2 = RidgeTarget(alpha=1e3, feats=F).fit(fit, fit["target"])
    proxy = RidgeTarget(alpha=1e4, feats=F).fit(fit, fit["target"])
    Xs = sentinel_to_nan(fit[F].to_numpy(np.float32))
    rw = rowwise_stats([m1, m2], [0.7, 0.3], Xs, proxy=proxy, neut=0.4)
    fn = make_predict([m1, m2], [0.7, 0.3], F, proxy=proxy, neut=0.4, rowwise=rw)
    return fn, hold, F


def test_output_in_unit_interval_and_aligned(built):
    fn, hold, F = built
    out = fn(hold)
    assert isinstance(out, pd.DataFrame) and out.shape == (len(hold), 1)
    assert out.index.equals(hold.index)
    assert out.iloc[:, 0].between(0, 1).all() and out.iloc[:, 0].notna().all()
    # per-era ranks: every era's max is exactly 1
    assert np.allclose(out.iloc[:, 0].groupby(hold["exped"]).max(), 1.0)


def test_invariance_to_row_and_column_order(built):
    fn, hold, F = built
    ref = fn(hold).iloc[:, 0]
    perm = hold.sample(frac=1.0, random_state=3)
    perm = perm[list(np.random.default_rng(3).permutation(perm.columns))]
    out = fn(perm).iloc[:, 0].reindex(hold.index)
    assert np.allclose(out, ref, atol=1e-12)


def test_extra_columns_ignored_missing_columns_raise(built):
    fn, hold, F = built
    ref = fn(hold).iloc[:, 0]
    assert np.allclose(fn(hold.assign(junk=1.0)).iloc[:, 0], ref)
    with pytest.raises(KeyError):
        fn(hold.drop(columns=[F[0]]))


def test_per_row_fallback_is_rowwise_consistent(built):
    fn, hold, F = built
    sub = hold[hold["exped"] == hold["exped"].iloc[0]][F]
    whole = fn(sub).iloc[:, 0]
    assert whole.between(0, 1).all()
    # each row's prediction is independent of the other rows in the frame
    for i in [0, 5, len(sub) - 1]:
        single = fn(sub.iloc[[i]]).iloc[0, 0]
        assert abs(single - whole.iloc[i]) < 1e-9
    half = fn(sub.iloc[: len(sub) // 2]).iloc[:, 0]
    assert np.allclose(half, whole.iloc[: len(sub) // 2], atol=1e-9)


def test_no_exped_path_never_pools_rows(built):
    """Mixing rows of two eras must not change any row's prediction (no cross-row ranking)."""
    fn, hold, F = built
    eras = hold["exped"].unique()[:2]
    a = hold[hold["exped"] == eras[0]][F]
    b = hold[hold["exped"] == eras[1]][F]
    pa, pb = fn(a).iloc[:, 0], fn(b).iloc[:, 0]
    pooled = fn(pd.concat([a, b])).iloc[:, 0]
    assert np.allclose(pooled.loc[a.index], pa, atol=1e-9)
    assert np.allclose(pooled.loc[b.index], pb, atol=1e-9)
    # whereas the era path *does* rank within era: concatenating two eras under one key changes ranks
    merged = pd.concat([a, b]).assign(exped="one")
    era_path = fn(merged).iloc[:, 0]
    assert era_path.max() == 1.0 and not np.allclose(era_path.loc[a.index], fn(a.assign(exped="x")).iloc[:, 0])


def test_fallback_agrees_in_rank_with_era_path(built):
    fn, hold, F = built
    sub = hold[hold["exped"] == hold["exped"].iloc[0]]
    r = fn(sub[F]).iloc[:, 0]
    e = fn(sub).iloc[:, 0]
    assert r.corr(e, method="spearman") > 0.95


def test_fallback_requires_frozen_stats(built):
    fn, hold, F = built
    m = RidgeTarget(alpha=1e3, feats=F)
    m.fit(hold, hold["target"])
    g = make_predict([m], [1.0], F)
    with pytest.raises(ValueError):
        g(hold[F])
    assert g(hold).iloc[:, 0].between(0, 1).all()


def test_cloudpickle_roundtrip_bit_identical(built, tmp_path):
    fn, hold, F = built
    path = save_predict(fn, str(tmp_path / "a.pkl"))
    g = load_predict(path)
    ref = fn(hold).iloc[:, 0]
    res = verify_artifact(g, hold, reference=ref, feat_names=F)
    assert all(v for v in res.values() if isinstance(v, bool)), res


def test_make_predict_validates_args(built):
    _, _, F = built
    with pytest.raises(ValueError):
        make_predict([object()], [1.0, 2.0], F)
    with pytest.raises(ValueError):
        make_predict([object()], [1.0], F, neut=1.5)
