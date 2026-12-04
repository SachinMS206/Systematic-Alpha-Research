#!/usr/bin/env python3
"""Chronological purged walk-forward on SYNTHETIC data: imitator vs direct-target vs contrarian.

Usage: python scripts/run_walk_forward.py [--data data/synthetic/train.parquet] [--lgb]

Prints the per-fold table of FIT / UNQ / S / round score proxies plus a paired per-era t-test
of each model against the ridge imitator, and a 7-block robustness check of the contrarian
blend. ``--lgb`` adds a (slower) LightGBM imitator.
"""
import argparse
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from alpha_research.features import feature_columns  # noqa: E402
from alpha_research.models import ContrarianBlend, LightGBMImitator, RidgeImitator, RidgeTarget  # noqa: E402
from alpha_research.scoring import format_scores, per_era_scores, score_predictions  # noqa: E402
from alpha_research.synthetic import make_synthetic  # noqa: E402
from alpha_research.validation import PurgedWalkForward, block_robustness, paired_table  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic/train.parquet")
    ap.add_argument("--lgb", action="store_true", help="also fit a LightGBM imitator (slower)")
    ap.add_argument("--alpha", type=float, default=1e4)
    ap.add_argument("--lam", type=float, default=0.5)
    a = ap.parse_args()
    if os.path.exists(a.data):
        tr = pd.read_parquet(a.data)
    else:
        print("no data file found; generating SYNTHETIC data in memory")
        tr = make_synthetic(n_eras=300, seed=0)
    F = feature_columns(tr)
    wf = PurgedWalkForward.from_fractions(tr["eno"], n_folds=3, test_frac=0.45, embargo=50)
    print("folds:", [(f.index, f.train_end, f.test_start, f.test_end) for f in wf.folds()])

    oof = pd.DataFrame(index=tr.index)
    for name in ["ridge_imitator", "ridge_target", "contrarian"] + (["lgb_imitator"] if a.lgb else []):
        oof[name] = np.nan
    rows = []
    for f, tri, tei in wf.split(tr["eno"]):
        t0 = time.time()
        trn, te = tr.iloc[tri], tr.iloc[tei]
        imit = RidgeImitator(alpha=a.alpha, feats=F).fit(trn, trn["target"])
        rt = RidgeTarget(alpha=a.alpha, feats=F).fit(trn, trn["target"])
        pi, pt = imit.predict_df(te), rt.predict_df(te)
        oof.loc[te.index, "ridge_imitator"] = pi
        oof.loc[te.index, "ridge_target"] = pt
        oof.loc[te.index, "contrarian"] = ContrarianBlend(a.lam).transform(pi, pt, te["exped"])
        if a.lgb:
            lg = LightGBMImitator(num_rounds=100, feats=F).fit(trn, trn["target"])
            oof.loc[te.index, "lgb_imitator"] = lg.predict_df(te)
        for name in oof.columns:
            sc = score_predictions(te.assign(p=oof.loc[te.index, name]), "p")
            rows.append({"fold": f.index, "model": name, **{k: sc[k] for k in ["FIT", "UNQ", "BFIT", "corrB", "S", "score", "pos"]}})
        print(f"fold {f.index} done in {time.time() - t0:.1f}s", flush=True)

    tab = pd.DataFrame(rows).set_index(["fold", "model"])
    print("\n=== per-fold table (SYNTHETIC data; S = FIT + 3 UNQ - bench FIT; score = official squash) ===")
    print(tab.round(4).to_string())
    print("\n=== fold means ===")
    print(tab.groupby("model").mean().round(4).to_string())

    held = oof.dropna()
    per_era = pd.DataFrame({m: per_era_scores(tr.loc[held.index].assign(p=held[m]), "p")["S"] for m in held.columns})
    print("\n=== paired per-era t-test of S vs ridge_imitator ===")
    print(paired_table(per_era, "ridge_imitator").round(4).to_string())
    blocks = block_robustness(per_era["contrarian"] - per_era["ridge_imitator"], n_blocks=7)
    print("\n=== contrarian - imitator, 7 chronological blocks ===")
    print(blocks.round(4).to_string(index=False))
    print("frac blocks positive:", blocks.attrs["frac_positive"])


if __name__ == "__main__":
    main()
