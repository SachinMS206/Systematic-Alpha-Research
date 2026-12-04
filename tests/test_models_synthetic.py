import numpy as np
import pytest

from alpha_research.features import feature_columns
from alpha_research.models import (ContrarianBlend, GramRidge, OneHotAdditive, PartialNeutralizer, RidgeImitator,
                                   RidgeTarget)
from alpha_research.scoring import per_exped_cov, score_predictions
from alpha_research.features import prep


def test_synthetic_shape(small_df):
    df = small_df
    F = feature_columns(df)
    assert len(F) == 40 and df["exped"].nunique() == 60
    X = df[F]
    present = X[X != -1]
    assert present.min().min() == 0 and present.max().max() == 9
    assert set(df["target"].dropna().unique()) <= {0.0, 0.25, 0.5, 0.75, 1.0}
    assert df["target"].isna().mean() == pytest.approx(0.02, abs=0.01)
    assert df.index.is_unique and df.index.name == "id"
    # benchmark has in-sample skill by construction
    assert score_predictions(df, "bench")["FIT"] > 0.01


def test_ridge_models_fit_and_predict(small_df):
    df = small_df
    F = feature_columns(df)
    cut = df["eno"].quantile(0.7)
    tr, te = df[df["eno"] < cut], df[df["eno"] >= cut]
    imit = RidgeImitator(alpha=1e3, feats=F).fit(tr, tr["target"])
    rt = RidgeTarget(alpha=1e3, feats=F).fit(tr, tr["target"])
    pi, pt = imit.predict_df(te), rt.predict_df(te)
    assert pi.index.equals(te.index) and np.isfinite(pi).all()
    # the imitator tracks the benchmark out of sample
    assert np.corrcoef(pi, te["bench"])[0, 1] > 0.5
    assert score_predictions(te.assign(p=pt), "p")["FIT"] > 0
    c = ContrarianBlend(0.5).transform(pi, pt, te["exped"])
    assert np.isfinite(c).all()
    n = PartialNeutralizer(1.0).transform(pi, pt, te["exped"])
    assert np.allclose(per_exped_cov(n, pt, te["exped"]), 0.0, atol=1e-9)
    with pytest.raises(ValueError):
        PartialNeutralizer(1.5)


def test_onehot_additive_and_gram_ridge_agree_with_sklearn(small_df):
    df = small_df
    F = feature_columns(df)[:8]
    oh = OneHotAdditive(alpha=10.0, feats=F).fit(df, df["target"])
    p = oh.predict_df(df)
    assert np.isfinite(p).all() and p.std() > 0
    Z = prep(df, F).astype(np.float64)
    y = (df["target"] - df["target"].groupby(df["exped"]).transform("mean")).fillna(0).to_numpy()
    gr = GramRidge(Z.shape[1], 1).accumulate(Z[:3000], [y[:3000]]).accumulate(Z[3000:], [y[3000:]])
    beta = gr.solve(50.0)
    from sklearn.linear_model import Ridge
    sk = Ridge(alpha=50.0, fit_intercept=False).fit(Z, y).coef_
    assert np.allclose(beta, sk, atol=1e-6)
