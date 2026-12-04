#!/usr/bin/env python3
"""Ten-line tour: synthetic data -> walk-forward imitator -> score -> artifact."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from alpha_research.artifact import make_predict
from alpha_research.features import feature_columns
from alpha_research.models import RidgeImitator
from alpha_research.scoring import format_scores, score_predictions
from alpha_research.synthetic import make_synthetic
from alpha_research.validation import PurgedWalkForward

df = make_synthetic(n_eras=120, n_features=60, seed=0)  # SYNTHETIC
F = feature_columns(df)
wf = PurgedWalkForward.from_fractions(df["eno"], n_folds=2, embargo=20)
for fold, tri, tei in wf.split(df["eno"]):
    tr, te = df.iloc[tri], df.iloc[tei]
    m = RidgeImitator(alpha=1e3, feats=F).fit(tr, tr["target"])
    print(f"fold {fold.index}", format_scores(score_predictions(te.assign(p=m.predict_df(te)), "p")))
predict = make_predict([m], [1.0], F)
print(predict(te).head())
