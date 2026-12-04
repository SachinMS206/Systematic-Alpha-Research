#!/usr/bin/env python3
"""Regenerate every figure in reports/figures/ from results/ CSVs.

Run from the repo root:  python scripts/plots/make_figures.py

Data resolution order for every figure
  1. results/*.csv in this repo (public, committed)
  2. the original working tree (set SF_DIR; proprietary, not distributed)
  3. hard-coded values embedded below (copied from HANDOVER.md / final_results.json)
so the public repo regenerates every PNG without the proprietary files.

Figures (file names fixed):
  1 round_scores_by_model.png      practice vs R1-R4 round score per model
  2 fit_unq_inov_vs_benchmark.png  our best model vs benchmark vs round leader
  3 balance_path_vs_leaders.png    USDC balance R0-R4, us vs leaders
  4 walk_forward_S_by_family.png   S_proxy by chronological fold per model family
  5 allocation_monte_carlo.png     pre-R4 allocation options, simulated final PnL
  6 practice_vs_live.png           practice-board score vs mean live round score

Style follows the `dataviz` skill: fixed categorical hue order (blue, orange,
aqua, yellow, magenta, green, violet, red), one axis per chart, direct labels,
recessive grid, text in ink tokens (never series colour), titles state the takeaway.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
OUT = REPO / "reports" / "figures"
SF = Path(os.environ.get("SF_DIR", "/nonexistent"))  # optional: original proprietary working tree, not distributed

# ----------------------------------------------------------------------------
# palette / style (dataviz reference palette, light surface)
# ----------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MAGENTA, GREEN, VIOLET, RED = "#e87ba4", "#008300", "#4a3aa7", "#e34948"
CAT = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
SEQ_BLUE = ["#9ec5f4", "#5598e7", "#2a78d6", "#184f95"]  # ordinal ramp, steps 200/350/450/600
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8984"
GRID = "#e6e5e1"
DPI = 150

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.labelsize": 9.5,
    "axes.labelcolor": INK2,
    "axes.edgecolor": INK3,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "text.color": INK,
})


def _title(ax, title: str, subtitle: str | None = None) -> None:
    pad = 10 if not subtitle else 22 + 11 * subtitle.count("\n")
    ax.set_title(title, pad=pad, color=INK)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")


def _save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path.relative_to(REPO)}")


def _read_csv(*candidates: Path) -> pd.DataFrame | None:
    for p in candidates:
        if p.is_file():
            try:
                return pd.read_csv(p)
            except Exception as exc:  # pragma: no cover
                print(f"warning: could not read {p}: {exc}", file=sys.stderr)
    return None


# ----------------------------------------------------------------------------
# data: live round scores (results/live_round_scores.csv -> sf/final_results.json -> hard-coded)
# ----------------------------------------------------------------------------
MODELS = [  # public name, short label, family description
    ("hilbert-bayesian-rebound", "hilbert", "ridge imit.\n0.4 neutral."),
    ("wiener-overfit-drift", "wiener", "ridge imit.\n0.3 neutral."),
    ("kolmogorov-nimble-vega", "kolmogorov", "plain ridge\nimitator"),
    ("thorp-cheerful-skew", "thorp", "LGBM + ridge\nimitator blend"),
    ("kelly-bearish-squeeze", "kelly", "ridge imit.\n0.7 neutral."),
    ("minsky-fearless-basis", "minsky", "ridge on target\nrecent window"),
    ("markov-recursive-manifold", "contra", "contrarian\nblend"),
]
# hard-coded fallback: practice, r1..r4 round scores (None = not submitted)
HARD_SCORES = {
    "hilbert": [0.0681, 0.0503, -0.0287, 0.0007, 0.0774],
    "wiener": [0.0643, 0.0505, -0.0223, -0.0021, 0.0701],
    "kolmogorov": [0.0543, 0.0511, -0.0114, 0.0006, 0.0547],
    "thorp": [0.0361, 0.0481, 0.0051, 0.0007, 0.0300],
    "kelly": [0.0527, 0.0197, -0.0645, -0.0162, 0.0981],
    "minsky": [0.0991, -0.0199, 0.0611, -0.0278, 0.1092],
    "contra": [0.0861, None, None, None, -0.0184],
}
# hard-coded fallback: (fit, unq, inov) per round per model
HARD_METRICS = {
    "hilbert": {1: (0.0218, 0.0049, 0.0210), 2: (0.0031, -0.0014, 0.0046), 3: (0.0169, 0.0018, 0.0166), 4: (0.0225, 0.0066, 0.0219)},
    "wiener": {1: (0.0222, 0.0046, 0.0215), 2: (0.0037, -0.0011, 0.0053), 3: (0.0172, 0.0013, 0.0169), 4: (0.0225, 0.0058, 0.0219)},
    "kolmogorov": {1: (0.0229, 0.0042, 0.0223), 2: (0.0046, -0.0005, 0.0062), 3: (0.0181, 0.0010, 0.0178), 4: (0.0220, 0.0044, 0.0214)},
    "thorp": {1: (0.0231, 0.0037, 0.0225), 2: (0.0059, 0.0005, 0.0074), 3: (0.0186, 0.0007, 0.0183), 4: (0.0207, 0.0025, 0.0201)},
    "kelly": {1: (0.0171, 0.0046, 0.0164), 2: (-0.0001, -0.0032, 0.0012), 3: (0.0132, 0.0024, 0.0129), 4: (0.0213, 0.0097, 0.0209)},
    "minsky": {1: (0.0164, 0.0005, 0.0161), 2: (0.0092, 0.0046, 0.0105), 3: (0.0142, 0.0004, 0.0140), 4: (0.0240, 0.0094, 0.0229)},
    "contra": {4: (0.0151, 0.0009, 0.0144)},
}


def load_live() -> tuple[dict, dict]:
    """Return ({label: [practice, r1..r4]}, {label: {round: (fit, unq, inov)}})."""
    df = _read_csv(RESULTS / "live_round_scores.csv")
    if df is not None:
        scores, metrics = {}, {}
        for _, r in df.iterrows():
            lab = str(r["label"]).split(":")[0].strip()
            lab = "contra" if lab.startswith("contra") else lab
            lab = {"ens_n4": "hilbert", "rbp_n3": "wiener", "rbp": "kolmogorov", "bpRbp": "thorp",
                   "rbp_n7": "kelly", "rtr": "minsky"}.get(lab, lab)
            row = [r["practice_score"]] + [r[f"r{k}_score"] for k in range(1, 5)]
            scores[lab] = [None if pd.isna(v) else float(v) for v in row]
            metrics[lab] = {k: (float(r[f"r{k}_fit"]), float(r[f"r{k}_unq"]), float(r[f"r{k}_inov"]))
                            for k in range(1, 5) if not pd.isna(r[f"r{k}_score"])}
        return scores, metrics
    fr = SF / "final_results.json"
    if fr.is_file():
        d = json.load(open(fr))
        scores, metrics = {}, {}
        for key, v in d["round_scores"].items():
            lab = key.split(" ")[0].split("-")[0]
            lab = "contra" if "markov" in key else lab
            scores[lab] = [v.get("practice"), v.get("r1"), v.get("r2"), v.get("r3"), v.get("r4")]
        for lab, v in d["round_metrics_fit_unq_inov"].items():
            metrics[lab] = {int(k[1]): tuple(x) for k, x in v.items()}
        return scores, metrics
    return HARD_SCORES, HARD_METRICS


# benchmark per round (fit, inov); R4 not published (strong round, simulated +0.114)
BENCH = {1: (0.0206, 0.0201), 2: (0.0058, 0.0073), 3: (0.0195, 0.0192), 4: (None, None)}
# round leaders (fit, unq, inov); R4 = ansh's 4-round means (R4 board not itemised)
LEADER = {1: (0.0252, 0.0130, 0.0253, "Finlay (R1 leader)"),
          2: (0.0193, 0.0166, 0.0201, "R2 leader"),
          3: (0.0247, 0.0154, 0.0244, "R3 leader"),
          4: (0.0204, 0.0123, 0.0202, "ansh, 4-round mean*")}


# ============================================================================
# Figure 1: round scores by model
# ============================================================================
def fig_round_scores(scores: dict) -> None:
    labels = [m[1] for m in MODELS]
    n = len(labels)
    cols = ["practice", "R1", "R2", "R3", "R4"]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    w = 0.15
    x = np.arange(n)
    for j, c in enumerate(cols):
        vals = [scores[l][j] for l in labels]
        xs = x + (j - 2) * w
        if j == 0:
            ax.bar(xs, [v if v is not None else 0 for v in vals], w * 0.92, facecolor="white",
                   edgecolor=INK2, hatch="////", linewidth=0.8, label="practice board (in-event, ~30 looks)")
        else:
            ax.bar(xs, [v if v is not None else 0 for v in vals], w * 0.92, color=SEQ_BLUE[j - 1],
                   edgecolor="white", linewidth=0.6, label=f"live {c}")
        for xi, v in zip(xs, vals):
            if v is None:
                ax.text(xi, 0.002, "–", ha="center", va="bottom", fontsize=8, color=INK3)
    ax.axhline(0, color=INK3, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l}\n{m[2]}" for l, m in zip(labels, MODELS)], fontsize=8, color=INK2)
    ax.set_ylabel("round score (payout per USDC staked)")
    ax.set_ylim(-0.08, 0.125)
    ax.grid(axis="x", visible=False)
    # R2 annotation
    r2x = x + 0 * w  # R2 is j=2 -> offset 0
    r2_vals = [scores[l][2] for l in labels if scores[l][2] is not None]
    ax.annotate("R2: benchmark-weak round\n(bench FIT .006 vs .02 elsewhere);\nimitators fell with it",
                xy=(r2x[4], scores["kelly"][2]), xytext=(2.0, -0.062), fontsize=8.5, color=INK2,
                arrowprops=dict(arrowstyle="-", color=INK3, lw=0.8), ha="center", va="center")
    ax.annotate("submitted in R4 only", xy=(x[6] + 2 * w, -0.0184), xytext=(x[6] + 0.1, -0.04),
                fontsize=8, color=INK2, ha="center", arrowprops=dict(arrowstyle="-", color=INK3, lw=0.8))
    _title(ax, "Live round scores tracked the benchmark's regime, not the practice ranking",
           "7 submitted models; practice-board score (hatched) vs sealed live rounds R1-R4. Round score = 0.637·arctan(3·S/0.637), S = FIT + 3·UNQ + INOV − bench(FIT + INOV)")
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, 1.0), handlelength=1.2, columnspacing=1.2)
    _save(fig, "round_scores_by_model.png")


# ============================================================================
# Figure 2: FIT / UNQ / INOV vs benchmark vs leader
# ============================================================================
def fig_fit_unq_inov(scores: dict, metrics: dict) -> None:
    rounds = [1, 2, 3, 4]
    best = {}
    for r in rounds:
        cands = [(scores[l][r], l) for l in metrics if r in metrics[l] and scores[l][r] is not None]
        best[r] = max(cands)[1]
    ours = np.array([metrics[best[r]][r] for r in rounds])            # (4,3)
    lead = np.array([LEADER[r][:3] for r in rounds], dtype=float)      # (4,3)
    bench_fit = np.array([BENCH[r][0] if BENCH[r][0] is not None else np.nan for r in rounds])
    bench_inov = np.array([BENCH[r][1] if BENCH[r][1] is not None else np.nan for r in rounds])

    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4), sharey=True)
    names = ["FIT20", "UNQ  (weight 3x)", "INOV"]
    for k, ax in enumerate(axes):
        ax.plot(rounds, lead[:, k], "-o", color=ORANGE, lw=2, ms=6, label="round leader", zorder=3)
        ax.plot(rounds, ours[:, k], "-o", color=BLUE, lw=2, ms=6, label="our best model that round", zorder=4)
        if k == 0:
            ax.plot(rounds, bench_fit, "--s", color=INK3, lw=1.5, ms=5, label="event benchmark (v1_sherpa)")
        elif k == 2:
            ax.plot(rounds, bench_inov, "--s", color=INK3, lw=1.5, ms=5, label="event benchmark (v1_sherpa)")
        else:
            ax.axhline(0, color=INK3, lw=1.2, ls="--")
            ax.text(0.85, 0.0008, "benchmark = 0 by construction", fontsize=7.5, color=INK2, va="bottom")
            # shade the gap
            ax.fill_between(rounds, ours[:, k], lead[:, k], color=ORANGE, alpha=0.12, lw=0)
            ax.text(2.5, 0.0205, "the UNQ gap: leaders .012-.017\nvs our .001-.009", ha="center",
                    fontsize=8.5, color=INK2)
        # direct labels at R4
        hi, lo = (ours, lead) if ours[-1, k] >= lead[-1, k] else (lead, ours)
        gap = hi[-1, k] - lo[-1, k]
        for arr, dy in ((hi, max(0, 0.0016 - gap / 2)), (lo, -max(0, 0.0016 - gap / 2))):
            ax.text(4.1, arr[-1, k] + dy, f"{arr[-1, k]:.4f}".replace("0.", "."), fontsize=8, color=INK2, va="center")
        ax.set_title(names[k], fontsize=10.5, color=INK, loc="center", pad=6)
        ax.set_xticks(rounds)
        ax.set_xticklabels(["R1", "R2", "R3", "R4"])
        ax.set_xlim(0.7, 4.75)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("per-round metric (20-day horizon)")
    axes[0].set_ylim(-0.004, 0.0275)
    handles = [Line2D([], [], color=BLUE, marker="o", lw=2, label="our best model that round"),
               Line2D([], [], color=ORANGE, marker="o", lw=2, label="round leader (R4: ansh's 4-round mean*)"),
               Line2D([], [], color=INK3, marker="s", lw=1.5, ls="--", label="event benchmark (R4 FIT/INOV not published)")]
    fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("FIT and INOV were competitive with the leaders; UNQ (weighted 3x) was the whole gap",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK, y=1.0)
    fig.text(0.01, 0.945, "Our best model by round: " + ", ".join(f"R{r} {best[r]}" for r in rounds)
             + ".  Leader rows R1-R3 from the round boards; *R4 board not itemised, ansh's 4-round means used.",
             fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    _save(fig, "fit_unq_inov_vs_benchmark.png")


# ============================================================================
# Figure 3: balance path
# ============================================================================
BALANCES = {
    "Schonfailed (us)": [20.0, 20.7873, 20.3595, 20.3132, 20.3586],
    "Giselle": [20.0, 22.338, 24.953, 27.390, 26.788],
    "Ali": [20.0, 22.526, 24.666, 26.069, 24.663],
    "ansh": [20.0, 21.052, 22.971, 24.774, 25.783],
    "benchmark, simulated full stake": [20.0, 22.412, 23.291, 25.966, 28.917],
}


def fig_balance_path() -> None:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    rounds = np.arange(5)
    style = {
        "Schonfailed (us)": dict(color=BLUE, lw=2.8, zorder=5),
        "Giselle": dict(color=ORANGE, lw=1.8),
        "Ali": dict(color=AQUA, lw=1.8),
        "ansh": dict(color=VIOLET, lw=1.8),
        "benchmark, simulated full stake": dict(color=INK3, lw=1.6, ls="--"),
    }
    ax.axhline(20, color=INK3, lw=1, ls=":", zorder=1)
    ax.text(2.5, 19.92, "principal 20 USDC", fontsize=8, color=INK2, va="top", ha="center")
    for name, ys in BALANCES.items():
        ax.plot(rounds, ys, marker="o", ms=5, **style[name], label=name)
        ax.text(4.08, ys[-1], f"{name}  {ys[-1]:.2f}", fontsize=8.5, color=INK2, va="center")
    ax.set_xticks(rounds)
    ax.set_xticklabels(["R0 (start)", "R1", "R2", "R3", "R4 (final)"])
    ax.set_xlim(-0.2, 6.2)
    ax.set_ylim(19.3, 29.6)
    ax.set_ylabel("event balance (USDC)")
    ax.grid(axis="x", visible=False)
    ax.annotate("R1 +0.79 on 17 USDC staked;\nthen −0.43, −0.05, +0.05", xy=(1, 20.7873), xytext=(2.2, 21.25),
                fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle="-", color=INK3, lw=0.8))
    _title(ax, "We finished +1.8%; the leaders compounded +23-34% with the same principal",
           "Final rank 44 of 76 by balance. Payout per round = stake × round score; leaders' balances read from the standings after each round.")
    ax.legend(loc="upper left", ncol=1)
    _save(fig, "balance_path_vs_leaders.png")


# ============================================================================
# Figure 4: walk-forward S_proxy by family
# ============================================================================
def load_walk_forward() -> list[tuple[str, list, str]]:
    """Return [(family label, [S fold1, S fold2, S fold3], source note)]. None = fold not run."""
    out = []
    # LightGBM imitator & ridge imitator from wf results (folds 5735/6085/6435 -> 1/2/3)
    wf = _read_csv(RESULTS / "wf_results.csv", SF / "wf" / "results.csv")
    fold_map = {5735: 0, 6085: 1, 6435: 2}
    if wf is not None:
        def pick(cand):
            vals = [None] * 3
            for _, r in wf[wf["cand"] == cand].iterrows():
                vals[fold_map[int(r["fold"])]] = float(r["S_proxy"])
            return vals
        lgb, ridge = pick("a_lgb_imit"), pick("b_ridge_full")
        src_wf = "wf/results.csv"
    else:
        lgb, ridge = [0.0, 0.0, 0.0], [-0.0063, -0.0090, -0.0030]
        src_wf = "hard-coded (HANDOVER)"
    out.append(("LightGBM imitator\n(the proxy; 0 by construction)", lgb, src_wf))
    out.append(("ridge imitator\n(kolmogorov family)", ridge, src_wf))

    # ridge on target: screen A_ridge_t_a10000, folds f1/f2/f3
    rt = [None] * 3
    both = _read_csv(RESULTS / "screen_results_both_results.csv")
    for k in (1, 2, 3):
        df = _read_csv(SF / "screen" / f"results_f{k}.csv")
        if df is not None and (df["name"] == "A_ridge_t_a10000").any():
            rt[k - 1] = float(df.loc[df["name"] == "A_ridge_t_a10000", "S"].iloc[0])
    if all(v is None for v in rt):
        rt = [-0.0347, -0.0540, -0.1282]  # hard-coded from screen/results_f{1,2,3}.csv
        src_rt = "hard-coded (screen f1/f2/f3)"
    else:
        src_rt = "screen/results_f*.csv"
    out.append(("ridge on target\n(minsky family, α=1e4)", rt, src_rt))

    # raw-feature top-10 rank average: rawfeat topk k=10, folds 0/1/2
    raw = _read_csv(RESULTS / "rawfeat_results.csv", SF / "rawfeat" / "results.csv")
    if raw is not None:
        vals = [None] * 3
        for _, r in raw[(raw["name"] == "topk") & (raw["k"] == 10)].iterrows():
            vals[int(r["fold"])] = float(r["S_proxy"])
        src_raw = "rawfeat/results.csv"
    else:
        vals, src_raw = [-0.0394, -0.0391, -0.0820], "hard-coded"
    out.append(("raw-feature top-10 average\n(leaders' exposure≈1 hypothesis)", vals, src_raw))

    # residual learner: resid ridge_a1e+04 at lambda 0.5 (same lambda as the contrarian blend)
    res = _read_csv(RESULTS / "resid_results.csv", SF / "resid" / "results.csv")
    if res is not None:
        vals = [None] * 3
        sel = res[(res["model"] == "ridge_a1e+04") & (np.isclose(res["lam"], 0.5))]
        for _, r in sel.iterrows():
            vals[fold_map[int(r["fold"])]] = float(r["S_proxy"])
        src_res = "resid/results.csv"
    else:
        vals, src_res = [-0.0099, -0.0202, -0.0551], "hard-coded"
    out.append(("imitator + 0.5·residual learner\n(cross-fitted bench residual)", vals, src_res))

    # contrarian blend lambda=0.5: lambda_sweep row 'proxy-0.5t' = gauss(LGBM proxy) - 0.5 gauss(ridge on target)
    lam = _read_csv(RESULTS / "screen_lambda_sweep_results.csv", SF / "screen" / "lambda_sweep.csv")
    if lam is not None:
        vals = [None] * 3
        for _, r in lam[lam["lam"].astype(str) == "proxy-0.5t"].iterrows():
            vals[int(r["fold"]) - 1] = float(r["S"])
        src_lam = "screen/lambda_sweep.csv"
    else:
        vals, src_lam = [0.008, 0.016, 0.051], "hard-coded (HANDOVER)"
    out.append(("contrarian blend λ=0.5\n(contra; promoted to R4)", vals, src_lam))

    # one-hot additive imitator: fold 2 never finished (OOM); values from HANDOVER only
    out.append(("one-hot additive imitator\n(fold 2 OOM-killed)", [0.0058, None, 0.0077], "hard-coded (HANDOVER)"))
    return out


def fig_walk_forward() -> None:
    fams = load_walk_forward()
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    y = np.arange(len(fams))[::-1]
    fold_cols = ["#86b6ef", "#2a78d6", "#0d366b"]  # ordinal ramp: steps 250/450/700
    fold_mk = ["o", "s", "D"]
    for yi, (name, vals, src) in zip(y, fams):
        present = [(k, v) for k, v in enumerate(vals) if v is not None]
        if len(present) > 1:
            ax.plot([v for _, v in present], [yi] * len(present), color=GRID, lw=3, zorder=1)
        for k, v in present:
            ax.scatter(v, yi, s=64, color=fold_cols[k], marker=fold_mk[k], edgecolor="white", lw=0.8, zorder=3)
        for k, v in enumerate(vals):
            if v is None:
                ax.text(0.0665, yi - 0.0 + (0.18 if k == 1 else 0), f"fold {k+1}: not run", fontsize=7.5, color=INK3, va="center")
        if "contra" in name:
            ax.text(vals[2] + 0.004, yi, "+.008 / +.016 / +.051  →  live R4: −0.018", fontsize=8.5, color=INK2, va="center")
    ax.axvline(0, color=INK3, lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([f[0] for f in fams], fontsize=8.5)
    ax.set_xlabel("S_proxy = ΔFIT + 3·UNQ_proxy + ΔINOV vs the LightGBM imitator (chronological out-of-sample folds)")
    ax.set_xlim(-0.14, 0.11)
    ax.grid(axis="y", visible=False)
    ax.axvspan(0, 0.11, color=AQUA, alpha=0.05, lw=0)
    ax.set_ylim(-0.6, len(fams) - 0.25)
    ax.text(0.055, y[0] + 0.5, "better than the imitator →", fontsize=8.5, color=INK2, ha="center", va="center")
    handles = [Line2D([], [], color=fold_cols[k], marker=fold_mk[k], ls="", ms=7, label=f"fold {k+1} ({lab})")
               for k, lab in enumerate(["expeds 5735-6085", "6085-6435", "6435-6785, most recent"])]
    ax.legend(handles=handles, loc="lower left", ncol=1, title="chronological fold", title_fontsize=8.5)
    _title(ax, "Only the contrarian blend beat the imitator in all three folds; that edge did not survive live",
           "Walk-forward on labelled train; every direct-target learner is negative, fold 3 (most recent) worst. UNQ_proxy is measured against our own imitator, not the real benchmark.")
    _save(fig, "walk_forward_S_by_family.png")
    for name, vals, src in fams:
        print(f"   wf family {name.splitlines()[0]!r}: {vals}  [{src}]")


# ============================================================================
# Figure 5: allocation Monte Carlo (pre-R4 decision)
# ============================================================================
# Round-score assumptions used before R4 (HANDOVER): per-round score ~ Normal, correlation 0.55
# across the three model classes. The contrarian model is a two-state mixture: with probability
# 0.30 its historical edge "fails" (mean falls to 0, UNQ gain absent); otherwise mean +0.03.
ASSUMP = {"imitator": (0.012, 0.035), "thorp": (0.018, 0.027), "contra": (0.030, 0.050)}
CONTRA_FAIL_P, CONTRA_FAIL_MEAN, CORR = 0.30, 0.0, 0.55
# stakes in USDC: (contra, thorp, imitator-class = kolmogorov/hilbert/minsky)
OPTIONS = [
    ("0% (stake nothing)", (0.0, 0.0, 0.0)),
    ("carried R3 drafts\n6 thorp / 10 imitator-class", (0.0, 6.004, 9.949)),
    ("balanced\n6 contra / 5 thorp / 5 imitator", (6.0, 5.0, 5.0)),
    ("aggressive (chosen)\n10 contra / 4 thorp / 2 imitator", (10.0, 4.0, 2.0)),
    ("full stake\n8 contra / 4 thorp / 8.31 imitator", (8.0, 4.0, 8.31)),
    ("all-contra 16", (16.0, 0.0, 0.0)),
    ("all-thorp 16", (0.0, 16.0, 0.0)),
]
REALISED_R4 = 0.0454


def simulate(n: int = 20000, seed: int = 20261204) -> dict:
    rng = np.random.default_rng(seed)
    cov = np.full((3, 3), CORR)
    np.fill_diagonal(cov, 1.0)
    z = rng.multivariate_normal(np.zeros(3), cov, size=n)  # order: contra, thorp, imitator
    fail = rng.random(n) < CONTRA_FAIL_P
    mu_c = np.where(fail, CONTRA_FAIL_MEAN, ASSUMP["contra"][0])
    s_contra = mu_c + ASSUMP["contra"][1] * z[:, 0]
    s_thorp = ASSUMP["thorp"][0] + ASSUMP["thorp"][1] * z[:, 1]
    s_imit = ASSUMP["imitator"][0] + ASSUMP["imitator"][1] * z[:, 2]
    out = {}
    for name, (c, t, i) in OPTIONS:
        out[name] = c * s_contra + t * s_thorp + i * s_imit
    return out


def fig_allocation_mc() -> None:
    sims = simulate()
    fig, ax = plt.subplots(figsize=(10, 5.6))
    names = list(sims)
    y = np.arange(len(names))[::-1]
    for yi, name in zip(y, names):
        p = sims[name]
        q05, q25, q50, q75, q95 = np.percentile(p, [5, 25, 50, 75, 95])
        chosen = "chosen" in name
        col = BLUE if chosen else "#86b6ef"
        ax.plot([q05, q95], [yi, yi], color=col, lw=2.2, solid_capstyle="round", zorder=2)
        ax.plot([q25, q75], [yi, yi], color=col, lw=8, solid_capstyle="butt", zorder=3)
        ax.scatter(q50, yi, s=60, color="white", edgecolor=INK, lw=1.2, zorder=4)
        ploss = (p < 0).mean()
        ax.text(1.95, yi, f"mean {p.mean():+.2f}   P(loss) {ploss:4.0%}", fontsize=8.5, color=INK2, va="center",
                family="DejaVu Sans Mono")
    ax.axvline(0, color=INK3, lw=1)
    ax.axvline(REALISED_R4, color=ORANGE, lw=1.8, ls="--", zorder=5)
    ax.text(REALISED_R4 + 0.03, y[0] + 0.62, f"realised R4 (chosen option): {REALISED_R4:+.3f} USDC",
            fontsize=8.5, color=INK2, va="center")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("simulated R4 PnL in USDC (stake × round score); bar = 25-75%, line = 5-95%, dot = median")
    ax.set_xlim(-1.75, 3.0)
    ax.set_ylim(-0.7, len(names) - 0.3)
    ax.grid(axis="y", visible=False)
    _title(ax, "Every pre-R4 allocation had a wide, overlapping PnL band: the choice was dominated by noise",
           "20,000 draws, seed fixed. Assumptions as in HANDOVER: imitator +.012 (sd .035), thorp +.018 (sd .027), contra +.030 (sd .050) with 30% chance its edge fails (mean 0); corr .55.")
    _save(fig, "allocation_monte_carlo.png")


# ============================================================================
# Figure 6: practice vs live
# ============================================================================
def fig_practice_vs_live(scores: dict) -> None:
    from scipy.stats import spearmanr  # local import keeps the top light

    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    lim = (-0.03, 0.115)
    ax.plot(lim, lim, color=INK3, lw=1, ls="--", zorder=1)
    ax.text(0.094, 0.1, "45° line:\npractice = live", fontsize=8, color=INK2, ha="right", va="top")
    ax.axhline(0, color=GRID, lw=1)
    ax.axvline(0, color=GRID, lw=1)
    offsets = {"hilbert": (8, 9), "wiener": (8, -13), "kolmogorov": (-94, 14), "thorp": (6, -13),
               "kelly": (6, -6), "minsky": (8, 6), "contra": (8, -4)}
    for pub, lab, fam in MODELS:
        s = scores[lab]
        live = [v for v in s[1:] if v is not None]
        mean_live = float(np.mean(live))
        se = float(np.std(live, ddof=1) / np.sqrt(len(live))) if len(live) > 1 else 0.0
        if lab == "contra":
            ax.scatter(s[0], mean_live, s=80, facecolor="white", edgecolor=ORANGE, lw=1.8, zorder=4)
            txt = f"{lab}  (1 live round)"
        else:
            ax.errorbar(s[0], mean_live, yerr=se, fmt="none", ecolor="#9ec5f4", elinewidth=1.4, capsize=0, zorder=2)
            ax.scatter(s[0], mean_live, s=80, color=BLUE, edgecolor="white", lw=0.8, zorder=4)
            txt = f"{lab}  ({mean_live:+.3f})"
        ax.annotate(txt, (s[0], mean_live), textcoords="offset points", xytext=offsets[lab], fontsize=8.5, color=INK2)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xlabel("practice-board round score (blank-target validation split, selected over ~30 probes)")
    ax.set_ylabel("mean live round score (R1-R4; whisker = ±1 s.e. over rounds)")

    # rank transfer: practice vs each live round, and vs the 4-round mean (6 models with 4 rounds)
    four = [l for _, l, _ in MODELS if l != "contra"]
    prac = np.array([scores[l][0] for l in four])
    livem = np.array([np.mean(scores[l][1:]) for l in four])
    rho_rounds = [spearmanr(prac, [scores[l][k] for l in four]).correlation for k in range(1, 5)]
    rho_mean = spearmanr(prac, livem).correlation
    shrink = 1 - livem.mean() / prac.mean()
    ax.text(-0.026, 0.066,
            f"6 four-round models: practice mean {prac.mean():+.3f} → live mean {livem.mean():+.3f} (−{shrink:.0%})\n"
            f"Spearman(practice, round k): " + ", ".join(f"R{k+1} {r:+.2f}" for k, r in enumerate(rho_rounds)) + "\n"
            f"Spearman(practice, 4-round mean): {rho_mean:+.2f}   (n = 6)",
            fontsize=8, color=INK2, va="bottom")
    handles = [Line2D([], [], marker="o", color=BLUE, ls="", ms=8, label="4 live rounds"),
               Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=ORANGE, color=ORANGE, ls="", ms=8, label="1 live round (R4)")]
    ax.legend(handles=handles, loc="upper left")
    _title(ax, f"Practice overstated live by ~{shrink:.0%}; practice rank predicted no single round",
           "Every point sits below the 45° line. Practice rank only re-emerges in the 4-round mean, after the per-round noise\n"
           "(sd ≈ .045) that the stake decisions were actually made on had averaged out; contra went from 2nd on practice to last live.")
    _save(fig, "practice_vs_live.png")
    print("   practice-vs-live Spearman by round:", [round(r, 2) for r in rho_rounds], "mean:", round(rho_mean, 2))


def main() -> None:
    scores, metrics = load_live()
    fig_round_scores(scores)
    fig_fit_unq_inov(scores, metrics)
    fig_balance_path()
    fig_walk_forward()
    fig_allocation_mc()
    fig_practice_vs_live(scores)


if __name__ == "__main__":
    main()
