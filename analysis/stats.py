"""Pre-registered statistics (docs/protocol.md section 5). Writes results/stats_report.md.

Usage: python analysis/stats.py --logs outputs/phaseA/logs outputs/phaseB/logs --sharpness results/sharpness.csv --out results
"""
import argparse
import glob
import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import load_config  # noqa: E402

OPTS = ["sgd", "adamw", "sfadamw"]
LABEL = {"sgd": "SGD", "adamw": "AdamW", "sfadamw": "Schedule-Free AdamW"}


def ci95(x):
    x = np.asarray(x, float)
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
    h = stats.t.ppf(0.975, len(x) - 1) * se
    return m, x.std(ddof=1), m - h, m + h


def welch_anova(groups):
    k = len(groups)
    n = np.array([len(g) for g in groups], float)
    m = np.array([np.mean(g) for g in groups])
    v = np.array([np.var(g, ddof=1) for g in groups])
    w = n / v
    mw = (w * m).sum() / w.sum()
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    tmp = (((1 - w / w.sum()) ** 2) / (n - 1)).sum()
    b = 1 + 2 * (k - 2) / (k ** 2 - 1) * tmp
    F_ = a / b
    df2 = (k ** 2 - 1) / (3 * tmp)
    return F_, k - 1, df2, stats.f.sf(F_, k - 1, df2)


def rm_anova(wide):
    """Repeated-measures one-way ANOVA; rows = seeds (subjects), cols = optimizers."""
    X = wide.values
    n, k = X.shape
    gm = X.mean()
    ss_cond = n * ((X.mean(0) - gm) ** 2).sum()
    ss_subj = k * ((X.mean(1) - gm) ** 2).sum()
    ss_err = ((X - gm) ** 2).sum() - ss_cond - ss_subj
    df1, df2 = k - 1, (k - 1) * (n - 1)
    F_ = (ss_cond / df1) / (ss_err / df2)
    return F_, df1, df2, stats.f.sf(F_, df1, df2)


def holm(pvals):
    p = np.asarray(pvals)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def tost_paired(a, b, margin):
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    md, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    df = n - 1
    p_low = stats.t.sf((md + margin) / se, df)   # H0: diff <= -margin
    p_up = stats.t.cdf((md - margin) / se, df)   # H0: diff >= +margin
    h = stats.t.ppf(0.95, df) * se                # 90% CI <-> TOST at alpha=.05
    return md, md - h, md + h, max(p_low, p_up)


def tost_welch(a, b, margin):
    a, b = np.asarray(a), np.asarray(b)
    va, vb, na, nb = a.var(ddof=1), b.var(ddof=1), len(a), len(b)
    se = np.sqrt(va / na + vb / nb)
    df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    md = a.mean() - b.mean()
    p = max(stats.t.sf((md + margin) / se, df), stats.t.cdf((md - margin) / se, df))
    h = stats.t.ppf(0.95, df) * se
    return md, md - h, md + h, p


def compare(df, col, alpha, margin, lines, do_tost):
    wide = df.pivot(index="seed", columns="optimizer", values=col)[OPTS].dropna()
    groups = [wide[o].values for o in OPTS]
    lines.append(f"\n### Descriptive: {col} (mean, SD, 95% CI with t, df = n-1)\n")
    lines.append("| Optimizer | n | Mean | SD | 95% CI |\n|---|---|---|---|---|")
    for o in OPTS:
        m, sd, lo, hi = ci95(wide[o])
        lines.append(f"| {LABEL[o]} | {len(wide)} | {m:.4g} | {sd:.3g} | [{lo:.4g}, {hi:.4g}] |")

    lev = stats.levene(*groups, center="median")
    F1, d1, d2, p1 = rm_anova(wide)
    F2, e1, e2, p2 = welch_anova(groups)
    lines.append(f"\n**Levene (equal variances):** W = {lev.statistic:.3f}, p = {lev.pvalue:.3f}")
    lines.append(f"\n**Primary: repeated-measures ANOVA** (runs paired by seed): F({d1},{d2}) = {F1:.3f}, p = {p1:.4f}")
    lines.append(f"\n**Robustness: Welch ANOVA** (unpaired, unequal variances): F({e1},{e2:.1f}) = {F2:.3f}, p = {p2:.4f}")

    pairs = list(combinations(OPTS, 2))
    pt = [stats.ttest_rel(wide[a], wide[b]) for a, b in pairs]
    wt = [stats.ttest_ind(wide[a], wide[b], equal_var=False) for a, b in pairs]
    ph, wh = holm([r.pvalue for r in pt]), holm([r.pvalue for r in wt])
    lines.append("\n| Pair | Mean diff | Paired t p (Holm) | Welch t p (Holm) |\n|---|---|---|---|")
    for (a, b), r, h1, r2, h2 in zip(pairs, pt, ph, wt, wh):
        lines.append(f"| {LABEL[a]} − {LABEL[b]} | {(wide[a]-wide[b]).mean():+.4g} | "
                     f"{r.pvalue:.4f} ({h1:.4f}) | {r2.pvalue:.4f} ({h2:.4f}) |")

    if do_tost:
        lines.append(f"\n**Equivalence (TOST, margin ±{margin} pp, α = {alpha}).** Equivalent if the 90% CI of the "
                     "difference lies entirely inside the margin.\n")
        lines.append("| Comparison | Diff (pp) | 90% CI paired | p paired | 90% CI Welch | p Welch | Verdict (primary = paired) |"
                     "\n|---|---|---|---|---|---|---|")
        for base in ["sgd", "adamw"]:
            md, lo, hi, p = tost_paired(wide["sfadamw"], wide[base], margin)
            _, lo2, hi2, p2 = tost_welch(wide["sfadamw"], wide[base], margin)
            verdict = "EQUIVALENT" if p < alpha else "not shown equivalent"
            lines.append(f"| SF-AdamW − {LABEL[base]} | {md:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.4f} | "
                         f"[{lo2:+.3f}, {hi2:+.3f}] | {p2:.4f} | {verdict} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", default=["outputs/phaseA/logs", "outputs/phaseB/logs"],
                    help="one or more log folders (Phase A and/or Phase B)")
    ap.add_argument("--sharpness", default="results/sharpness.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    alpha, margin = cfg["stats"]["alpha"], cfg["stats"]["equivalence_margin_pp"]
    os.makedirs(args.out, exist_ok=True)

    rows = [json.load(open(p)) for d in args.logs for p in glob.glob(os.path.join(d, "*_summary.json"))]
    if not rows:
        sys.exit(f"No *_summary.json files found in {args.logs}")
    runs = pd.DataFrame(rows)
    log_dir = {r["run_name"] + r["phase"]: d for d in args.logs for r in [json.load(open(p)) for p in glob.glob(os.path.join(d, "*_summary.json"))]}
    runs.to_csv(os.path.join(args.out, "all_runs.csv"), index=False)
    L = ["# Statistical results (auto-generated by analysis/stats.py)\n"]

    # Phase A: LR choice
    A = runs[runs.phase == "A"]
    if len(A):
        L.append("## Phase A: learning-rate selection (validation accuracy, seed 0)\n")
        L.append("| Optimizer | LR | Val acc (%) |\n|---|---|---|")
        for _, r in A.sort_values(["optimizer", "lr"]).iterrows():
            L.append(f"| {LABEL[r.optimizer]} | {r.lr:g} | {r.final_val_acc:.2f} |")
        for o in OPTS:
            sub = A[A.optimizer == o].sort_values("lr")
            if len(sub):
                best = sub.loc[sub.final_val_acc.idxmax()]
                edge = best.lr in (sub.lr.min(), sub.lr.max())
                L.append(f"\n{LABEL[o]}: best LR {best.lr:g}" + ("  **(edge of grid: extend one step)**" if edge else ""))

    B = runs[runs.phase == "B"].copy()
    if len(B) == 0:
        open(os.path.join(args.out, "stats_report.md"), "w").write("\n".join(L))
        return
    L.append("\n## Q1. Is Schedule-Free AdamW's test accuracy equivalent to tuned SGD / AdamW?")
    compare(B, "test_acc", alpha, margin, L, do_tost=True)

    # Anytime accuracy (the claimed BENEFIT of schedule-free): val acc at intermediate epochs
    L.append("\n## Benefit check: anytime accuracy (validation acc. at intermediate epochs of the 50-epoch runs)\n")
    L.append("Cosine runs are only 'finished' at the epoch they were planned for; Schedule-Free should be usable earlier.\n")
    ep_rows = []
    for _, r in B.iterrows():
        p = os.path.join(log_dir[r.run_name + "B"], f"{r.run_name}.csv")
        if os.path.exists(p):
            log = pd.read_csv(p)
            for e in sorted(set(cfg.get("extra_checkpoint_epochs", [])) | {int(log.epoch.max())}):
                if e in set(log.epoch):
                    ep_rows.append({"optimizer": r.optimizer, "seed": r.seed, "epoch": e,
                                    "val_acc": float(log.loc[log.epoch == e, "val_acc"].iloc[0])})
    if ep_rows:
        E = pd.DataFrame(ep_rows)
        L.append("| Epoch | " + " | ".join(LABEL[o] for o in OPTS) + " |\n|---|" + "---|" * len(OPTS))
        for e, g in E.groupby("epoch"):
            cells = []
            for o in OPTS:
                v = g[g.optimizer == o].val_acc
                if len(v) > 1:
                    m, _, lo, hi = ci95(v)
                    cells.append(f"{m:.2f} [{lo:.2f}, {hi:.2f}]")
                else:
                    cells.append("–")
            L.append(f"| {e} | " + " | ".join(cells) + " |")

    # Sharpness
    if os.path.exists(args.sharpness):
        S = pd.read_csv(args.sharpness)
        final_epoch = int(B.epochs.max())
        Sf = S[S.epoch == final_epoch].merge(B[["optimizer", "seed", "test_acc"]], on=["optimizer", "seed"])
        Sf.to_csv(os.path.join(args.out, "sharpness_final.csv"), index=False)
        if len(Sf):
            L.append("\n## Q2. Do the optimizers end in valleys of different sharpness?")
            compare(Sf, "lambda_max", alpha, margin, L, do_tost=False)
            rho, p = stats.spearmanr(Sf.lambda_max, Sf.test_acc)
            L.append(f"\n**Spearman ρ(λ_max, test acc), all {len(Sf)} runs:** ρ = {rho:.3f}, p = {p:.4f}. "
                     "Pooling optimizers mixes between- and within-optimizer variation; with n = 15 this is suggestive only.")
            L.append("\n**Within-optimizer Spearman ρ:** " + ", ".join(
                f"{LABEL[o]} ρ = {stats.spearmanr(g.lambda_max, g.test_acc)[0]:.2f}"
                for o, g in Sf.groupby("optimizer") if len(g) > 2))
            L.append("\n### Step-size stability (lr × curvature ÷ threshold; > 1 = unstable on a quadratic)\n")
            L.append("| Optimizer | Epoch | LR at epoch | mean λ_max | mean λ_max precond. | mean ratio |\n|---|---|---|---|---|---|")
            for (o, e), g in S.groupby(["optimizer", "epoch"]):
                pre = g.lambda_max_precond.mean() if "lambda_max_precond" in g and g.lambda_max_precond.notna().any() else float("nan")
                L.append(f"| {LABEL[o]} | {e} | {g.lr_at_epoch.mean():.3g} | {g.lambda_max.mean():.4g} | {pre:.4g} | {g.stability_ratio.mean():.3g} |")

    # Memory
    L.append("\n## Cost: memory and time (Phase B means)\n")
    L.append("| Optimizer | Params (M) | Weights MB (hand) | Optimizer state MB (by code) | Peak GPU MB | Train time / run (min) |"
             "\n|---|---|---|---|---|---|")
    for o in OPTS:
        g = B[B.optimizer == o]
        if len(g):
            L.append(f"| {LABEL[o]} | {g.n_params.iloc[0]/1e6:.2f} | {g.param_MB.iloc[0]:.1f} | {g.opt_state_MB.mean():.1f} | "
                     f"{g.peak_mem_MB.mean():.0f} | {g.total_time_sec.mean()/60:.1f} |")

    with open(os.path.join(args.out, "stats_report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
