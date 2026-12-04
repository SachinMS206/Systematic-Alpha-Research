#!/usr/bin/env python3
"""Fit on SYNTHETIC data, build the cloudpickled predict() artifact, verify fair-play invariants.

Usage: python scripts/build_artifact.py [--data data/synthetic/train.parquet] [--out data/artifacts] [--neut 0.3]

Mirrors the production rebuild step: build -> save -> reload in a clean load -> compare to the
in-process predictions bit for bit -> exercise the no-era per-row fallback.
"""
import argparse
import hashlib
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from alpha_research.artifact import load_predict, make_predict, rowwise_stats, save_predict, verify_artifact  # noqa: E402
from alpha_research.features import feature_columns, sentinel_to_nan  # noqa: E402
from alpha_research.models import RidgeImitator, RidgeTarget  # noqa: E402
from alpha_research.synthetic import make_synthetic  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic/train.parquet")
    ap.add_argument("--out", default="data/artifacts")
    ap.add_argument("--neut", type=float, default=0.3)
    a = ap.parse_args()
    tr = pd.read_parquet(a.data) if os.path.exists(a.data) else make_synthetic(n_eras=300, seed=0)
    F = feature_columns(tr)
    os.makedirs(a.out, exist_ok=True)

    cut = int(tr["eno"].quantile(0.8))
    fit_part, hold = tr[tr["eno"] < cut], tr[tr["eno"] >= cut]
    imit_full = RidgeImitator(alpha=1e4, feats=F).fit(fit_part, fit_part["target"])
    imit_old = RidgeImitator(alpha=1e4, feats=F).fit(fit_part[fit_part["eno"] < fit_part["eno"].median()], None)
    proxy = RidgeTarget(alpha=1e4, feats=F).fit(fit_part, fit_part["target"])  # stands in for a benchmark proxy

    Xs = sentinel_to_nan(fit_part.sample(min(5000, len(fit_part)), random_state=0)[F].to_numpy(np.float32))
    rw = rowwise_stats([imit_full, imit_old], [0.5, 0.5], Xs, proxy=proxy, neut=a.neut)
    fn = make_predict([imit_full, imit_old], [0.5, 0.5], F, proxy=proxy, neut=a.neut, rowwise=rw)
    ref = fn(hold).iloc[:, 0]

    path = save_predict(fn, os.path.join(a.out, "ensemble_synthetic.pkl"))
    g = load_predict(path)
    res = verify_artifact(g, hold, reference=ref, feat_names=F)
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    print(f"artifact {path} ({os.path.getsize(path)} bytes, sha256 {sha}...)")
    for k, v in res.items():
        print(f"  {k:34s} {v}")
    # invariance to row / column permutation
    perm = hold.sample(frac=1.0, random_state=1)
    perm = perm[list(np.random.default_rng(1).permutation(perm.columns))]
    same = bool((g(perm).iloc[:, 0].reindex(hold.index) - ref).abs().max() < 1e-12)
    print(f"  {'invariant_to_row_col_order':34s} {same}")
    assert all(v for k, v in res.items() if isinstance(v, bool)) and same, "artifact verification FAILED"
    print("artifact verification passed")


if __name__ == "__main__":
    main()
