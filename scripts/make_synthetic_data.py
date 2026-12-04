#!/usr/bin/env python3
"""Generate a SYNTHETIC train / live frame pair with the research data's shape.

Usage: python scripts/make_synthetic_data.py [--out data/synthetic] [--eras 300] [--seed 0]

Writes ``train.parquet`` (labelled) and ``live.parquet`` (targets blanked, later eras).
Everything is random; see ``alpha_research.synthetic``.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from alpha_research.synthetic import make_synthetic  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--eras", type=int, default=300)
    ap.add_argument("--live-eras", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = make_synthetic(n_eras=a.eras + a.live_eras, seed=a.seed, target_nan_rate=0.01)
    cut = df["eno"].min() + a.eras
    train = df[df["eno"] < cut]
    live = df[df["eno"] >= cut].drop(columns=["target", "bench"])
    train.to_parquet(os.path.join(a.out, "train.parquet"))
    live.to_parquet(os.path.join(a.out, "live.parquet"))
    print(f"SYNTHETIC train {train.shape} eras {train['exped'].nunique()} | live {live.shape} eras {live['exped'].nunique()} -> {a.out}")
    print("target levels:", train["target"].value_counts(normalize=True).sort_index().round(3).to_dict())
    print("missing rate:", round(float((train.filter(like='feature_') == -1).mean().mean()), 4))


if __name__ == "__main__":
    main()
