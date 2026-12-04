"""Report figures. Colour + line style + marker all differ per optimizer, so figures survive
grayscale printing and colour-vision deficiency. Palette validated for CVD separation.

Usage: python analysis/figures.py --logs outputs/logs --results results --out figures
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

OPTS = ["sgd", "adamw", "sfadamw"]
LABEL = {"sgd": "SGD", "adamw": "AdamW", "sfadamw": "Schedule-Free AdamW"}
COLOR = {"sgd": "#257de0", "adamw": "#f47230", "sfadamw": "#00b894"}
LS = {"sgd": "-", "adamw": "--", "sfadamw": ":"}
MK = {"sgd": "o", "adamw": "s", "sfadamw": "^"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
                     "axes.edgecolor": "#888", "savefig.dpi": 200, "savefig.bbox": "tight"})


def caption(fig, text):
    fig.text(0.01, -0.02, text, ha="left", va="top", fontsize=8.5, color="#444", wrap=True)


def strip_ci(ax, df, col, ylabel):
    for i, o in enumerate(OPTS):
        v = df[df.optimizer == o][col].dropna().values
        if len(v) == 0:
            continue
        jitter = np.linspace(-0.08, 0.08, len(v))
        ax.scatter(i + 0.18 + jitter, v, s=40, marker=MK[o], facecolor="white", edgecolor=COLOR[o],
                   linewidth=1.5, zorder=3, label=None)
        m = v.mean()
        if len(v) > 1:
            h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            ax.errorbar(i - 0.12, m, yerr=h, fmt=MK[o], color=COLOR[o], ms=8, capsize=5, lw=2, zorder=4)
        ax.annotate(f"{m:.3g}", (i - 0.12, m), xytext=(-10, 0), textcoords="offset points",
                    ha="right", va="center", fontsize=8.5, color="#222")
    ax.set_xticks(range(len(OPTS)), [LABEL[o] for o in OPTS])
    ax.set_xlim(-0.6, len(OPTS) - 0.4)
    ax.set_ylabel(ylabel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default="outputs/phaseB/logs", help="Phase B log folder")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = pd.DataFrame([json.load(open(p)) for p in glob.glob(os.path.join(args.logs, "*_summary.json"))])
    B = runs[runs.phase == "B"]

    # 1. Learning curves: mean +/- 1 SD of validation accuracy
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for o in OPTS:
        logs = [pd.read_csv(os.path.join(args.logs, f"{r}.csv")) for r in B[B.optimizer == o].run_name]
        if not logs:
            continue
        M = pd.concat([l.set_index("epoch").val_acc for l in logs], axis=1)
        m, s = M.mean(axis=1), M.std(axis=1).fillna(0)
        ax.plot(M.index, m, LS[o], color=COLOR[o], lw=2, label=LABEL[o])
        ax.fill_between(M.index, m - s, m + s, color=COLOR[o], alpha=0.15, lw=0)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation accuracy (%)")
    ax.legend(loc="lower right", frameon=False)
    caption(fig, "Fig. 1. Validation accuracy per epoch, mean of 5 seeds ± 1 SD. Cosine runs only finish decaying at the "
                 "last epoch, while Schedule-Free's averaged weights can be used at any epoch.")
    fig.savefig(os.path.join(args.out, "fig1_learning_curves.png"))
    plt.close(fig)

    # 2. CI plot of test accuracy
    fig, ax = plt.subplots(figsize=(5.5, 4))
    strip_ci(ax, B, "test_acc", "Test accuracy (%)")
    caption(fig, "Fig. 2. Test accuracy: filled marker = mean with 95% CI (t, df = 4); hollow markers = the 5 seeds.")
    fig.savefig(os.path.join(args.out, "fig2_test_accuracy_ci.png"))
    plt.close(fig)

    sp = os.path.join(args.results, "sharpness_final.csv")
    if os.path.exists(sp):
        S = pd.read_csv(sp)
        # 3. Sharpness
        fig, ax = plt.subplots(figsize=(5.5, 4))
        strip_ci(ax, S, "lambda_max", "Sharpness λ_max of training-loss Hessian")
        caption(fig, "Fig. 3. Largest Hessian eigenvalue at the final checkpoint (2,048 fixed training images, "
                     "power iteration). Mean with 95% CI and the 5 seeds.")
        fig.savefig(os.path.join(args.out, "fig3_sharpness.png"))
        plt.close(fig)
        # 4. Scatter sharpness vs accuracy
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for o in OPTS:
            g = S[S.optimizer == o]
            ax.scatter(g.lambda_max, g.test_acc, marker=MK[o], s=55, facecolor=COLOR[o], edgecolor="white",
                       linewidth=1.5, label=LABEL[o], zorder=3)
        rho, p = stats.spearmanr(S.lambda_max, S.test_acc)
        ax.set_xlabel("Sharpness λ_max")
        ax.set_ylabel("Test accuracy (%)")
        ax.legend(frameon=False, loc="best")
        ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        caption(fig, f"Fig. 4. Sharpness vs test accuracy, all {len(S)} runs. Spearman ρ = {rho:.2f} ({ptxt}); "
                     "n is small, so treat as suggestive.")
        fig.savefig(os.path.join(args.out, "fig4_sharpness_vs_accuracy.png"))
        plt.close(fig)

    # 5. Memory table as a figure-ready CSV (render it as a table in the report, not a chart)
    if len(B):
        mem = B.groupby("optimizer").agg(params_M=("n_params", lambda x: x.iloc[0] / 1e6),
                                         weights_MB_hand=("param_MB", "first"),
                                         opt_state_MB_code=("opt_state_MB", "mean"),
                                         peak_GPU_MB=("peak_mem_MB", "mean")).reindex(OPTS)
        n = mem.params_M.iloc[0] * 1e6
        mem.insert(2, "opt_state_MB_hand", [n * 4 * k / 2**20 for k in (1, 2, 2)])
        mem.round(1).to_csv(os.path.join(args.out, "table5_memory.csv"))
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
