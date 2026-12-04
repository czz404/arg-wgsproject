#!/usr/bin/env python3
"""Generate IPM v2 curated model validation figures for the Overleaf report.

Reads from two local data files only — no model training, no server access.

Data sources (relative to repo root):
  output/ipm_minimal/analysis/curated_v2_v8_metric_summary_2026-05-09.tsv
  output/ipm_minimal/analysis/curated_ipm_features_2026-05-09_v2/evaluation/
    curated_v2_model_metrics_oof_me_constrained.tsv

Outputs (PNG + SVG) written to:
  doc/project/ipm_validation_report_overleaf_2026-05-06_v3/figures/

Run with the wgsproject venv:
  python \\
    scripts/make_v2_validation_figures.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

PERSPECTIVE_LABELS = {
    "random":      "Random\n(随机划分)",
    "ST2":         "Leave-ST2\n(ST2谱系留出)",
    "PRJNA384060": "PRJNA384060\n(留出)",
    "PRJNA545079": "PRJNA545079\n(留出)",
}
PERSPECTIVE_SHORT = {
    "random":      "Random",
    "ST2":         "Leave-ST2",
    "PRJNA384060": "PRJNA384060",
    "PRJNA545079": "PRJNA545079",
}

PERSPECTIVE_ORDER = ["random", "ST2", "PRJNA384060", "PRJNA545079"]

PERSPECTIVE_COLORS = {
    "random":      "#4C72B0",
    "ST2":         "#C44E52",
    "PRJNA384060": "#55A868",
    "PRJNA545079": "#DD8452",
}

VERSION_ORDER = ["v2", "v3", "v4", "v5", "v6", "v7", "v8"]


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def save_fig(fig: plt.Figure, out_prefix: Path) -> None:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".svg"), bbox_inches="tight")
    print(f"  Saved {out_prefix.stem}.png / .svg")


# ---------------------------------------------------------------------------
# Figure 2 – 4-perspective performance overview (AUC / ME / VME)
# ---------------------------------------------------------------------------

def figure2_4perspective_overview(summary: pd.DataFrame, outdir: Path) -> None:
    v2 = summary[summary["version"] == "v2"].copy()
    v2["eval"] = pd.Categorical(v2["eval"], categories=PERSPECTIVE_ORDER, ordered=True)
    v2 = v2.sort_values("eval")

    metrics = [
        ("AUC", "AUC  (ranking ability)", 0.0, 1.05,
         "Higher is better  (perfect = 1.0)"),
        ("ME",  "ME  (major error rate)\nSusceptible → predicted Resistant",
         0.0, 0.50, "Lower is better  (ideal = 0)"),
        ("VME", "VME  (very major error rate)\nResistant → predicted Susceptible",
         0.0, 0.50, "Lower is better  (ideal = 0)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    fig.suptitle(
        "IPM v2 Curated Model — 4-Perspective Validation Summary",
        fontsize=12, fontweight="bold",
    )

    for ax, (col, title, ymin, ymax, note) in zip(axes, metrics):
        colors = [PERSPECTIVE_COLORS[e] for e in v2["eval"]]
        bars = ax.bar(
            [PERSPECTIVE_SHORT[e] for e in v2["eval"]],
            v2[col],
            color=colors,
            edgecolor="white",
            linewidth=0.9,
            width=0.55,
        )
        for bar, val in zip(bars, v2[col]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.007,
                f"{val:.3f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
            )
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_ylabel(note, fontsize=8)
        ax.set_ylim(ymin, ymax)
        ax.grid(axis="y", alpha=0.28, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=8.5)
        if col == "AUC":
            ax.axhline(0.90, color="#888888", linestyle="--",
                       linewidth=0.9, alpha=0.7)
            ax.text(3.45, 0.905, "0.90", ha="right", fontsize=7.5,
                    color="#888888")

    legend_patches = [
        mpatches.Patch(color=PERSPECTIVE_COLORS[p], label=PERSPECTIVE_SHORT[p])
        for p in PERSPECTIVE_ORDER
    ]
    fig.legend(
        handles=legend_patches, loc="lower center", ncol=4,
        fontsize=8.5, bbox_to_anchor=(0.5, -0.04),
        framealpha=0.9,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save_fig(fig, outdir / "figure2_v2_4perspective_overview")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3 – Feature engineering ablation v2 → v8
# ---------------------------------------------------------------------------

def figure3_ablation(summary: pd.DataFrame, outdir: Path) -> None:
    df = summary.copy()
    df["version_idx"] = df["version"].map(
        {v: i for i, v in enumerate(VERSION_ORDER)}
    )
    df = df[df["version"].isin(VERSION_ORDER)].sort_values("version_idx")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Feature Engineering Ablation: All Versions After v2 Degrade Performance",
        fontsize=11.5, fontweight="bold",
    )

    for ax, col, ylabel in [
        (axes[0], "AUC",  "AUC"),
        (axes[1], "VME",  "VME  (very major error rate)"),
    ]:
        for p in PERSPECTIVE_ORDER:
            sub = df[df["eval"] == p]
            ax.plot(
                sub["version"],
                sub[col],
                marker="o",
                label=PERSPECTIVE_SHORT[p],
                color=PERSPECTIVE_COLORS[p],
                linewidth=1.8,
                markersize=6,
            )
        # shade v2 column
        ax.axvspan(-0.4, 0.4, color="#4C72B0", alpha=0.07, zorder=0)
        ax.set_xlabel("Feature engineering version", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="y", alpha=0.22, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8.5, loc="best")

    # Annotation
    axes[0].annotate(
        "v2 selected\n(current model)",
        xy=(0, df.loc[df["version"] == "v2", "AUC"].mean()),
        xytext=(1.0, df.loc[df["version"] == "v2", "AUC"].mean() - 0.10),
        arrowprops={"arrowstyle": "->", "color": "#333", "lw": 1.2},
        fontsize=8.5, color="#333",
    )

    caption = (
        "v2 = curated ARG + IS-ARG (OXA family collapse, name cleanup), 1140 features — the adopted version.\n"
        "v3–v8: progressive feature deletion experiments — all degraded at least one perspective. Archived."
    )
    fig.text(0.5, -0.03, caption, ha="center", fontsize=8.5, color="#555")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    save_fig(fig, outdir / "figure3_feature_ablation_v2_v8")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4 – FP / FN counts for v2 across 4 perspectives
# ---------------------------------------------------------------------------

def figure4_fp_fn_detail(summary: pd.DataFrame, outdir: Path) -> None:
    v2 = summary[summary["version"] == "v2"].copy()
    v2["eval"] = pd.Categorical(v2["eval"], categories=PERSPECTIVE_ORDER, ordered=True)
    v2 = v2.sort_values("eval")

    x = range(len(PERSPECTIVE_ORDER))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.suptitle(
        "IPM v2 Model — False Positive and False Negative Counts per Perspective",
        fontsize=11.5, fontweight="bold",
    )

    bars_fp = ax.bar(
        [i - width / 2 for i in x], v2["FP"],
        width=width, label="FP  (susceptible → predicted resistant)",
        color="#C44E52", edgecolor="white", linewidth=0.8,
    )
    bars_fn = ax.bar(
        [i + width / 2 for i in x], v2["FN"],
        width=width, label="FN  (resistant → predicted susceptible)",
        color="#4C72B0", edgecolor="white", linewidth=0.8,
    )

    for bar in list(bars_fp) + list(bars_fn):
        h = bar.get_height()
        if h >= 0:
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 0.25,
                str(int(h)),
                ha="center", va="bottom", fontsize=10, fontweight="bold",
            )

    ax.set_xticks(list(x))
    ax.set_xticklabels([PERSPECTIVE_SHORT[p] for p in PERSPECTIVE_ORDER], fontsize=9.5)
    ax.set_ylabel("Misclassified samples (count)", fontsize=10)
    ax.set_ylim(0, max(v2["FP"].max(), v2["FN"].max()) * 1.30 + 3)
    ax.grid(axis="y", alpha=0.25, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=9, loc="upper left", framealpha=0.9)

    note = (
        "ST2 perspective: FP=10 (10 susceptible strains misclassified as resistant), "
        "FN=25 (25 resistant strains missed).\n"
        "BioProject perspectives: FP and FN remain in single digits, indicating good "
        "score-ranking generalization to external sources."
    )
    fig.text(0.5, -0.06, note, ha="center", fontsize=8.5, color="#555")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_fig(fig, outdir / "figure4_fp_fn_detail")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5 – ME / VME comparison across perspectives (ST2 context)
# ---------------------------------------------------------------------------

def figure5_me_vme_comparison(summary: pd.DataFrame, outdir: Path) -> None:
    v2 = summary[summary["version"] == "v2"].copy()
    v2["eval"] = pd.Categorical(v2["eval"], categories=PERSPECTIVE_ORDER, ordered=True)
    v2 = v2.sort_values("eval")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.suptitle(
        "ST2 Lineage Hold-Out is the Main Failure Mode: ME Far Exceeds Other Perspectives",
        fontsize=11.5, fontweight="bold",
    )

    for ax, col, ylabel, ref_val, ref_label in [
        (axes[0], "ME",  "ME (%)\nSusceptible predicted Resistant", 10, "10% ref"),
        (axes[1], "VME", "VME (%)\nResistant predicted Susceptible",  5,  "5% ref"),
    ]:
        colors = [PERSPECTIVE_COLORS[e] for e in v2["eval"]]
        bars = ax.bar(
            [PERSPECTIVE_SHORT[e] for e in v2["eval"]],
            v2[col] * 100,
            color=colors, edgecolor="white", linewidth=0.9, width=0.55,
        )
        for bar, val in zip(bars, v2[col]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val*100:.1f}%",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold",
            )
        ax.axhline(ref_val, color="#888", linestyle="--",
                   linewidth=0.9, alpha=0.7)
        ax.text(3.45, ref_val + 0.5, ref_label, ha="right",
                fontsize=7.5, color="#888")
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_ylim(0, max(v2[col].max() * 100 + 5, ref_val + 8))
        ax.grid(axis="y", alpha=0.25, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", labelsize=9)

    caption = (
        "ST2 ME = 18.9%: of 53 susceptible ST2 strains, 10 are incorrectly called resistant.\n"
        "This is caused by lineage-background signal (ST2 strains tend to carry many resistance "
        "genes even when phenotypically susceptible to IPM)."
    )
    fig.text(0.5, -0.05, caption, ha="center", fontsize=8.5, color="#555")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save_fig(fig, outdir / "figure5_me_vme_comparison")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root", default="output/ipm_minimal",
        help="Root directory of output files.",
    )
    parser.add_argument(
        "--outdir",
        default="doc/project/ipm_validation_report_overleaf_2026-05-06_v3/figures",
        help="Directory to write figure files.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    outdir = Path(args.outdir)

    summary_path = (
        output_root / "analysis" / "curated_v2_v8_metric_summary_2026-05-09.tsv"
    )
    detailed_path = (
        output_root
        / "analysis"
        / "curated_ipm_features_2026-05-09_v2"
        / "evaluation"
        / "curated_v2_model_metrics_oof_me_constrained.tsv"
    )

    for p in (summary_path, detailed_path):
        if not p.exists():
            raise FileNotFoundError(f"Required file missing: {p}")

    summary = read_tsv(summary_path)
    detailed = read_tsv(detailed_path)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
    })

    outdir.mkdir(parents=True, exist_ok=True)
    print(f"Writing figures to: {outdir}/")

    figure2_4perspective_overview(summary, outdir)
    figure3_ablation(summary, outdir)
    figure4_fp_fn_detail(summary, outdir)
    figure5_me_vme_comparison(summary, outdir)

    print("All figures written.")


if __name__ == "__main__":
    main()
