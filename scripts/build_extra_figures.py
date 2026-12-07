"""Generate publication-grade figures with error bars, 95% CI whiskers, and paired block trajectories
directly from the verified results/*.csv tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIGS = ROOT / "figures"

plt.rcParams.update({
    "figure.dpi": 130,
    "font.size": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

NAVY = "#1B365D"
TEAL = "#1E7A8C"
ORANGE = "#D95F02"
SLATE = "#475569"


def plot_cv_with_whiskers(cv_csv: str, out_name: str, title: str, highlight: set[str]):
    df = pd.read_csv(RES / cv_csv)
    agg = (
        df.groupby("Model", sort=False)
        .agg(
            ll_mean=("LogLoss", "mean"),
            ll_sd=("LogLoss", "std"),
            f1_mean=("F1", "mean"),
            f1_sd=("F1", "std"),
        )
        .reset_index()
        .sort_values("ll_mean", ascending=False)
    )

    h = max(4.8, 0.34 * len(agg))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, h), sharey=True)
    y_pos = np.arange(len(agg))
    models = agg["Model"].tolist()

    # Panel 1: CV Log-loss (mean +/- 1 SD + fold dots)
    colors_ll = [ORANGE if m in highlight else "#3B75AF" for m in models]
    axes[0].errorbar(
        agg["ll_mean"], y_pos, xerr=agg["ll_sd"],
        fmt="o", color=NAVY, ecolor="#64748B", elinewidth=1.6, capsize=3.5, markersize=5.5, zorder=3
    )
    for i, m in enumerate(models):
        pts = df.loc[df["Model"] == m, "LogLoss"].values
        axes[0].scatter(pts, np.full_like(pts, i, dtype=float), color=colors_ll[i], alpha=0.45, s=18, zorder=2)
        if m in highlight:
            axes[0].scatter([agg.iloc[i]["ll_mean"]], [i], color=ORANGE, s=48, zorder=4)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(models, fontsize=8.8)
    axes[0].set_xlabel("5-Fold CV Log-Loss (mean ± 1 SD, lower is better)")
    axes[0].grid(axis="x", linestyle=":", alpha=0.45)

    # Panel 2: CV F1 (mean +/- 1 SD + fold dots)
    colors_f1 = [ORANGE if m in highlight else TEAL for m in models]
    axes[1].errorbar(
        agg["f1_mean"], y_pos, xerr=agg["f1_sd"],
        fmt="o", color=NAVY, ecolor="#64748B", elinewidth=1.6, capsize=3.5, markersize=5.5, zorder=3
    )
    for i, m in enumerate(models):
        pts = df.loc[df["Model"] == m, "F1"].values
        axes[1].scatter(pts, np.full_like(pts, i, dtype=float), color=colors_f1[i], alpha=0.45, s=18, zorder=2)
        if m in highlight:
            axes[1].scatter([agg.iloc[i]["f1_mean"]], [i], color=ORANGE, s=48, zorder=4)
    axes[1].set_xlabel("5-Fold CV F1 (mean ± 1 SD, higher is better)")
    axes[1].grid(axis="x", linestyle=":", alpha=0.45)

    fig.suptitle(title, fontsize=11.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIGS / f"{out_name}.png", dpi=180, bbox_inches="tight")
    plt.savefig(FIGS / f"{out_name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_forest_bootstrap():
    boot = pd.read_csv(RES / "paired_bootstrap.csv")
    pairs = [
        ("IQR median indicator", "Raw converged", "IQR med. ind. − Raw"),
        ("Polynomial C01", "IQR median indicator", "Poly C01 − IQR med. ind."),
        ("Polynomial C01", "Scaling only", "Poly C01 − Scaling only"),
        ("Full yeo-johnson", "Scaling only", "Full YJ − Scaling only"),
    ]
    metrics = [
        ("F1", "F1 difference (A − B)\n(> 0 favors A)", TEAL),
        ("ROC_AUC", "ROC-AUC difference (A − B)\n(> 0 favors A)", "#3B75AF"),
        ("LogLoss", "Log-loss difference (A − B)\n(< 0 favors A)", ORANGE),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), sharey=True)
    y_pos = np.arange(len(pairs))[::-1]
    labels = [p[2] for p in pairs]

    for ax, (metric, xlabel, col) in zip(axes, metrics):
        sub = boot[boot["Metric"] == metric]
        ax.axvline(0.0, color="#1E293B", linestyle="--", linewidth=1.2, alpha=0.75, zorder=1)
        for idx, (a, b, _) in enumerate(pairs):
            row = sub[(sub["A"] == a) & (sub["B"] == b)].iloc[0]
            y = y_pos[idx]
            diff, lo, hi = float(row["Difference"]), float(row["CI_low"]), float(row["CI_high"])
            ax.errorbar(
                diff, y, xerr=[[diff - lo], [hi - diff]],
                fmt="o", color=col, ecolor=col, elinewidth=2.2, capsize=4.5, markersize=6.5, zorder=3
            )
            ax.text(
                diff, y + 0.22, f"{diff:+.4f} [{lo:+.3f}, {hi:+.3f}]",
                ha="center", va="bottom", fontsize=7.6, color="#1E293B"
            )
        ax.set_xlabel(xlabel, fontsize=9.2)
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        ax.set_ylim(-0.6, len(pairs) - 0.2)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    fig.suptitle(
        "Paired Bootstrap 95% Confidence Intervals (B = 5,000 resamples on n = 390 holdout documents)",
        fontsize=11, fontweight="bold", y=1.03
    )
    plt.tight_layout()
    plt.savefig(FIGS / "lab3_forest_ci.png", dpi=180, bbox_inches="tight")
    plt.savefig(FIGS / "lab3_forest_ci.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_lab3_tests_upgraded():
    blocks = pd.read_csv(RES / "blocks_NegLogLoss.csv")
    nem = pd.read_csv(RES / "nemenyi_NegLogLoss.csv", index_col=0)
    focus = ["Raw converged", "Scaling only", "IQR median indicator", "Polynomial C01"]
    short = ["Raw conv.", "Scaling", "IQR ind.", "Poly C01"]
    palette = ["#475569", TEAL, "#2A9D8F", ORANGE]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3), gridspec_kw={"width_ratios": [1.35, 1.15, 1.1]})

    # Panel 1: Paired trajectory across 10 stratified test blocks (inspired by Team 1 & Team 10)
    x = np.arange(1, len(blocks) + 1)
    markers = ["o", "s", "^", "D"]
    for m, s_lbl, col, mk in zip(focus, short, palette, markers):
        axes[0].plot(x, blocks[m].values, marker=mk, lw=1.8, markersize=5, label=s_lbl, color=col, alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xlabel("Stratified holdout block (39 docs each)")
    axes[0].set_ylabel("Negative log-loss (higher is better)")
    axes[0].set_title("Paired performance across 10 test blocks")
    axes[0].grid(axis="y", linestyle=":", alpha=0.45)
    axes[0].legend(frameon=False, fontsize=8.2, loc="lower right")

    # Panel 2: Boxplots + overlaid individual block dots
    melted = blocks[focus].melt(var_name="Model", value_name="NegLogLoss")
    sns.boxplot(data=melted, x="Model", y="NegLogLoss", ax=axes[1], palette=palette, width=0.52, showfliers=False)
    sns.stripplot(data=melted, x="Model", y="NegLogLoss", ax=axes[1], color="#0F172A", size=4.2, jitter=0.14, alpha=0.8)
    axes[1].set_xticklabels(short, rotation=15, ha="right", fontsize=8.8)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Negative log-loss")
    axes[1].set_title("Block distributions (with individual blocks)")
    axes[1].grid(axis="y", linestyle=":", alpha=0.45)

    # Panel 3: Nemenyi p-value matrix
    sub_nem = nem.loc[focus, focus].copy()
    sub_nem.index = short
    sub_nem.columns = short
    sns.heatmap(sub_nem, annot=True, fmt=".3f", cmap="YlOrRd_r", vmin=0, vmax=1, ax=axes[2], cbar_kws={"shrink": 0.8}, annot_kws={"size": 8.5})
    axes[2].set_title("Nemenyi post-hoc p-values\n(all-31-model family)")
    axes[2].tick_params(labelsize=8.5)

    plt.tight_layout()
    plt.savefig(FIGS / "lab3_tests_revised.png", dpi=180, bbox_inches="tight")
    plt.savefig(FIGS / "lab3_tests_revised.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_cv_with_whiskers(
        "lab1_cv_folds.csv",
        "lab1_comparison_revised",
        "Lab 1 Univariate Candidates: 5-Fold Training CV (Mean ± 1 SD Whiskers & Fold Points)",
        highlight={"Scaling only", "IQR median indicator"},
    )
    plot_cv_with_whiskers(
        "lab2_cv_folds.csv",
        "lab2_comparison_revised",
        "Lab 2 Multivariate Candidates: 5-Fold Training CV (Mean ± 1 SD Whiskers & Fold Points)",
        highlight={"Polynomial C01", "RFE"},
    )
    plot_forest_bootstrap()
    plot_lab3_tests_upgraded()
    print("Generated upgraded figures with error bars, 95% CI forest plot, and paired block trajectories.")
