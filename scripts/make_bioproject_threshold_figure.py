#!/usr/bin/env python3
"""Generate a readable BioProject threshold tradeoff figure.

This figure uses true ME/VME coordinates. Identical strategy results are not
jittered; overlapping points are annotated instead.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


MODEL_COLORS = {
    "ARG-only": "#1f77b4",
    "ARG+ISARG_aggregated": "#d62728",
}

STRATEGY_MARKERS = {
    "balanced": "o",
    "me_constrained": "s",
    "vme_first": "^",
    "max_balanced_accuracy": "D",
}

STRATEGY_LABELS = {
    "balanced": "balanced",
    "me_constrained": "ME constrained",
    "vme_first": "VME first",
    "max_balanced_accuracy": "max balanced acc.",
}

POINT_LABELS = {
    "balanced": "bal",
    "me_constrained": "me",
    "vme_first": "vme",
    "max_balanced_accuracy": "max",
}


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t")


def add_point_label(ax, x: float, y: float, label: str, dx: float, dy: float) -> None:
    ax.annotate(
        label,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=8.5,
        ha="center",
        va="center",
        arrowprops=None,
    )


def plot_figure(metrics: pd.DataFrame, out_prefix: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    holdouts = ["PRJNA384060", "PRJNA545079"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.6), sharex=True, sharey=True)

    label_offsets = {
        ("PRJNA384060", "ARG-only", "balanced"): (-15, -14),
        ("PRJNA384060", "ARG-only", "me_constrained"): (12, 0),
        ("PRJNA384060", "ARG-only", "vme_first"): (-8, -16),
        ("PRJNA384060", "ARG+ISARG_aggregated", "balanced"): (0, 15),
        ("PRJNA384060", "ARG+ISARG_aggregated", "me_constrained"): (13, 0),
        ("PRJNA384060", "ARG+ISARG_aggregated", "vme_first"): (-12, -14),
        ("PRJNA384060", "ARG+ISARG_aggregated", "max_balanced_accuracy"): (15, 8),
        ("PRJNA545079", "ARG-only", "balanced"): (-15, 0),
        ("PRJNA545079", "ARG-only", "me_constrained"): (12, 0),
        ("PRJNA545079", "ARG-only", "vme_first"): (0, -15),
        ("PRJNA545079", "ARG-only", "max_balanced_accuracy"): (0, 14),
        ("PRJNA545079", "ARG+ISARG_aggregated", "balanced"): (-18, -12),
        ("PRJNA545079", "ARG+ISARG_aggregated", "me_constrained"): (12, 0),
        ("PRJNA545079", "ARG+ISARG_aggregated", "vme_first"): (0, -15),
        ("PRJNA545079", "ARG+ISARG_aggregated", "max_balanced_accuracy"): (18, 0),
    }

    for ax, holdout in zip(axes, holdouts, strict=True):
        subset = metrics[metrics["holdout"] == holdout].copy()
        for _, row in subset.iterrows():
            model = row["model_id"]
            strategy = row["threshold_strategy"]
            x = float(row["me"])
            y = float(row["vme"])
            ax.scatter(
                x,
                y,
                s=125,
                marker=STRATEGY_MARKERS[strategy],
                color=MODEL_COLORS[model],
                edgecolor="black",
                linewidth=0.7,
                zorder=3,
            )
            if holdout == "PRJNA384060" and model == "ARG-only" and strategy == "max_balanced_accuracy":
                continue
            label = POINT_LABELS[strategy]
            if holdout == "PRJNA384060" and model == "ARG-only" and strategy == "vme_first":
                label = "vme=max"
            dx, dy = label_offsets.get((holdout, model, strategy), (8, 8))
            add_point_label(ax, x, y, label, dx, dy)

        ax.set_title(holdout, fontsize=12, fontweight="bold")
        ax.set_xlabel("ME: susceptible samples predicted resistant", fontsize=10)
        ax.grid(True, alpha=0.25, linewidth=0.8)
        ax.set_xlim(0.0, 0.205)
        ax.set_ylim(0.0, 0.56)
        ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
        ax.set_yticks([0.00, 0.10, 0.20, 0.30, 0.40, 0.50])

    axes[0].set_ylabel("VME: resistant samples predicted susceptible", fontsize=10)
    axes[0].annotate(
        "overlap: ARG-only VME first = max balanced acc.",
        xy=(0.086207, 0.116279),
        xytext=(0.122, 0.045),
        arrowprops={"arrowstyle": "->", "linewidth": 0.8, "color": "#555555"},
        fontsize=8.5,
        color="#333333",
    )

    model_handles = [
        Line2D([0], [0], marker="o", linestyle="", color=color, markeredgecolor="black", markersize=8, label=model)
        for model, color in MODEL_COLORS.items()
    ]
    strategy_handles = [
        Line2D(
            [0],
            [0],
            marker=marker,
            linestyle="",
            color="#777777",
            markeredgecolor="black",
            markersize=8,
            label=STRATEGY_LABELS[strategy],
        )
        for strategy, marker in STRATEGY_MARKERS.items()
    ]
    fig.legend(
        handles=model_handles + strategy_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle("BioProject holdout threshold tradeoff", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0.11, 1, 0.94])

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=320, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-tsv",
        default="output/ipm_minimal/analysis/bioproject_threshold_strategy_2026-05-05/threshold_strategy_test_metrics.tsv",
    )
    parser.add_argument(
        "--out-prefix",
        default="doc/project/ipm_validation_report_overleaf_2026-05-06_v3/figures/figure2_bioproject_threshold_tradeoff",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = read_tsv(Path(args.metrics_tsv))
    metrics = metrics[metrics["split"] == "test"].copy()
    plot_figure(metrics, Path(args.out_prefix))


if __name__ == "__main__":
    main()
