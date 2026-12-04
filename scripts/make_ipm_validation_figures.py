#!/usr/bin/env python3
"""Generate IPM validation tables and figures from existing analysis outputs.

This script is intentionally read-only with respect to model outputs: it does
not train models, select thresholds, or modify predictions.  It creates a
publication/report-ready bundle of TSV tables plus PNG/SVG figures.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for column in out.columns:
        if column in {
            "threshold",
            "n",
            "test_n",
            "test_R",
            "test_S",
            "train_n",
            "train_R",
            "train_S",
            "R",
            "S",
            "fold",
            "repeat",
            "folds",
            "auc",
            "weighted_mean_auc",
            "accuracy",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "me",
            "vme",
            "fp",
            "fn",
            "tp",
            "tn",
            "mean",
            "std",
            "median",
            "min",
            "max",
            "mean_delta",
            "median_delta",
            "n_positive_delta",
            "n_negative_delta",
            "n_zero_delta",
        }:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")


def load_inputs(output_root: Path) -> dict[str, pd.DataFrame]:
    paths = {
        "ipm_split": output_root / "ipm_split.tsv",
        "leave_prjna384060": output_root / "splits" / "leave_bioproject" / "ipm_leave_bioproject_PRJNA384060.tsv",
        "leave_prjna545079": output_root / "splits" / "leave_bioproject" / "ipm_leave_bioproject_PRJNA545079.tsv",
        "grouped_summary": output_root / "splits" / "mlst_grouped_repeated_cv_seed42_5x5" / "summary.tsv",
        "random_reference": output_root / "analysis" / "ipm_validation_status_2026-05-05" / "random_split_reference.tsv",
        "bioproject_balanced": output_root / "analysis" / "ipm_validation_status_2026-05-05" / "bioproject_balanced_threshold.tsv",
        "bioproject_thresholds": output_root / "analysis" / "bioproject_threshold_strategy_2026-05-05" / "threshold_strategy_test_metrics.tsv",
        "grouped_fold_metrics": output_root / "analysis" / "mlst_grouped_repeated_cv_summary_2026-05-05" / "fold_test_metrics.tsv",
        "grouped_fold_summary": output_root / "analysis" / "mlst_grouped_repeated_cv_summary_2026-05-05" / "fold_metric_summary.tsv",
        "grouped_deltas": output_root / "analysis" / "mlst_grouped_repeated_cv_summary_2026-05-05" / "paired_model_deltas.tsv",
    }
    for path in paths.values():
        require_file(path)
    return {name: numeric(read_tsv(path)) for name, path in paths.items()}


def split_count(split: pd.DataFrame, label_column: str = "imipenem") -> tuple[int, int, int]:
    test = split[split.get("split", pd.Series("", index=split.index)).astype(str).eq("test")].copy()
    if test.empty:
        test = split.copy()
    return (
        int(len(test)),
        int((test[label_column] == "R").sum()) if label_column in test.columns else 0,
        int((test[label_column] == "S").sum()) if label_column in test.columns else 0,
    )


def make_table1(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    ipm_split = inputs["ipm_split"]
    random_test = ipm_split[ipm_split["split"] == "test"].copy()
    rows = [
        {
            "validation_design": "Random split",
            "test_samples": int(len(random_test)),
            "test_R": int((random_test["imipenem"] == "R").sum()),
            "test_S": int((random_test["imipenem"] == "S").sum()),
            "grouping_variable": "none",
            "threshold_strategy": "OOF me_constrained",
            "formal_status": "formal",
            "notes": "Random split reference, not clone-aware proof",
        }
    ]
    for name, label in [
        ("leave_prjna384060", "Leave-BioProject PRJNA384060"),
        ("leave_prjna545079", "Leave-BioProject PRJNA545079"),
    ]:
        n, r_count, s_count = split_count(inputs[name])
        rows.append(
            {
                "validation_design": label,
                "test_samples": n,
                "test_R": r_count,
                "test_S": s_count,
                "grouping_variable": "bioproject",
                "threshold_strategy": "balanced main report",
                "formal_status": "formal" if r_count >= 10 and s_count >= 10 else "exploratory",
                "notes": "Formal BioProject holdout" if r_count >= 10 and s_count >= 10 else "Class count below 10",
            }
        )
    grouped = inputs["grouped_summary"]
    non_exploratory = grouped[grouped["test_exploratory"].astype(str).str.lower().eq("false")].copy()
    exploratory = grouped[grouped["test_exploratory"].astype(str).str.lower().eq("true")].copy()
    rows.append(
        {
            "validation_design": "MLST grouped repeated-CV",
            "test_samples": int(non_exploratory["test_n"].sum()),
            "test_R": int(non_exploratory["test_R"].sum()),
            "test_S": int(non_exploratory["test_S"].sum()),
            "grouping_variable": "mlst",
            "threshold_strategy": "OOF balanced",
            "formal_status": "formal folds only",
            "notes": f"{len(non_exploratory)} non-exploratory folds; {len(exploratory)} exploratory folds excluded",
        }
    )
    return pd.DataFrame(rows)


def make_table2(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    random_reference = inputs["random_reference"].copy()
    random_reference["validation_context"] = "Random split"
    random_reference["threshold_strategy"] = "OOF me_constrained"
    bioproject = inputs["bioproject_balanced"].copy()
    bioproject["validation_context"] = bioproject["holdout"]
    bioproject["threshold_strategy"] = "balanced"
    common = [
        "validation_context",
        "model_id",
        "threshold_strategy",
        "threshold",
        "auc",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "me",
        "vme",
        "fp",
        "fn",
    ]
    return pd.concat([random_reference[common], bioproject[common]], ignore_index=True)


def make_table3(inputs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    summary = inputs["grouped_fold_summary"].copy()
    pivot = summary[summary["metric"].isin(["auc", "balanced_accuracy", "sensitivity", "specificity", "me", "vme"])].copy()
    fold_counts = (
        pivot.groupby("model_id", dropna=False)["folds"]
        .max()
        .reset_index()
        .rename(columns={"folds": "folds"})
    )
    wide = pivot.pivot(index="model_id", columns="metric", values="mean").reset_index()
    wide = wide.merge(fold_counts, on="model_id", how="left")
    wide = wide[
        [
            "model_id",
            "folds",
            "auc",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "me",
            "vme",
        ]
    ].copy()
    deltas = inputs["grouped_deltas"].copy()
    focus = deltas[deltas["metric"].isin(["auc", "balanced_accuracy", "me", "vme"])].copy()
    delta_row = {
        "model_id": "ARG+ISARG_aggregated - ARG-only",
        "folds": int(focus["folds"].max()) if not focus.empty else 0,
    }
    for row in focus.itertuples(index=False):
        delta_row[f"{row.metric}_mean_delta"] = row.mean_delta
        delta_row[f"{row.metric}_median_delta"] = row.median_delta
    delta = pd.DataFrame([delta_row])
    return wide, delta


def save_fig(fig, out_prefix: Path) -> None:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".svg"), bbox_inches="tight")


def figure1_schematic(outdir: Path) -> None:
    mermaid = """flowchart LR
    A[A. baumannii WGS assemblies + AST labels] --> B[CARD ARG BLAST]
    A --> C[ISfinder IS BLAST]
    B --> D[ARG presence features]
    B --> E[IS-ARG proximity within 5 kb]
    C --> E
    D --> F[ARG-only model]
    D --> G[ARG+ISARG_aggregated model]
    E --> G
    F --> H[Random split]
    G --> H
    F --> I[Leave-BioProject-out]
    G --> I
    F --> J[MLST grouped repeated-CV]
    G --> J
    H --> K[WGS-side validation framework]
    I --> K
    J --> K
    K --> L[Read-based / mNGS AST migration planning]
"""
    (outdir / "figure1_validation_framework.mmd").write_text(mermaid, encoding="utf-8")
    # Lightweight SVG fallback that does not depend on graphviz/mermaid.
    svg = """<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="520" viewBox="0 0 1200 520">
<style>
  .box { fill: #f7f7f7; stroke: #333; stroke-width: 1.5; rx: 8; }
  .title { font: 700 18px Arial, sans-serif; fill: #111; }
  .text { font: 14px Arial, sans-serif; fill: #111; }
  .arrow { stroke: #333; stroke-width: 1.5; marker-end: url(#arrow); fill: none; }
</style>
<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#333"/></marker></defs>
<text x="40" y="36" class="title">IPM WGS validation framework</text>
<rect x="40" y="70" width="220" height="90" class="box"/><text x="60" y="105" class="text">A. baumannii WGS</text><text x="60" y="130" class="text">assemblies + AST labels</text>
<rect x="330" y="40" width="220" height="70" class="box"/><text x="350" y="78" class="text">CARD ARG BLAST</text>
<rect x="330" y="140" width="220" height="70" class="box"/><text x="350" y="178" class="text">ISfinder IS BLAST</text>
<rect x="620" y="40" width="230" height="70" class="box"/><text x="640" y="78" class="text">ARG-only features</text>
<rect x="620" y="140" width="230" height="70" class="box"/><text x="640" y="170" class="text">ARG + aggregated</text><text x="640" y="192" class="text">IS-ARG features</text>
<rect x="920" y="20" width="230" height="70" class="box"/><text x="940" y="58" class="text">Random split</text>
<rect x="920" y="120" width="230" height="70" class="box"/><text x="940" y="158" class="text">Leave-BioProject-out</text>
<rect x="920" y="220" width="230" height="70" class="box"/><text x="940" y="258" class="text">MLST grouped CV</text>
<rect x="620" y="340" width="300" height="90" class="box"/><text x="640" y="375" class="text">WGS-side validation framework</text><text x="640" y="400" class="text">for read-based / mNGS migration</text>
<path d="M260,100 C290,80 300,75 330,75" class="arrow"/>
<path d="M260,120 C290,150 300,175 330,175" class="arrow"/>
<path d="M550,75 L620,75" class="arrow"/>
<path d="M550,175 L620,175" class="arrow"/>
<path d="M850,75 L920,55" class="arrow"/>
<path d="M850,175 L920,155" class="arrow"/>
<path d="M850,175 C890,220 900,250 920,255" class="arrow"/>
<path d="M1035,290 C990,345 940,380 920,385" class="arrow"/>
</svg>
"""
    (outdir / "figure1_validation_framework.svg").write_text(svg, encoding="utf-8")


def figure2_threshold_tradeoff(inputs: dict[str, pd.DataFrame], outdir: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    df = inputs["bioproject_thresholds"].copy()
    strategies = ["balanced", "me_constrained", "vme_first", "max_balanced_accuracy"]
    markers = {
        "balanced": "o",
        "me_constrained": "s",
        "vme_first": "^",
        "max_balanced_accuracy": "D",
    }
    colors = {
        "ARG-only": "#1f77b4",
        "ARG+ISARG_aggregated": "#d62728",
    }
    holdouts = ["PRJNA384060", "PRJNA545079"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharex=True, sharey=True)
    for ax, holdout in zip(axes, holdouts, strict=True):
        subset = df[df["holdout"] == holdout]
        for model_id, model_group in subset.groupby("model_id"):
            for strategy in strategies:
                row = model_group[model_group["threshold_strategy"] == strategy]
                if row.empty:
                    continue
                ax.scatter(
                    row["me"],
                    row["vme"],
                    s=125,
                    marker=markers[strategy],
                    color=colors.get(model_id, "#333333"),
                    edgecolor="black",
                    linewidth=0.7,
                    alpha=0.9,
                )
        ax.set_title(holdout, fontsize=12, fontweight="bold")
        ax.set_xlabel("ME: susceptible samples predicted resistant", fontsize=10)
        ax.grid(True, alpha=0.25, linewidth=0.8)
        ax.set_xlim(0.0, 0.205)
        ax.set_ylim(0.0, 0.56)
        ax.set_xticks([0.00, 0.05, 0.10, 0.15, 0.20])
        ax.set_yticks([0.00, 0.10, 0.20, 0.30, 0.40, 0.50])
    axes[0].set_ylabel("VME: resistant samples predicted susceptible", fontsize=10)
    axes[0].annotate(
        "overlap: ARG-only vme_first = max_bal_acc",
        xy=(0.086207, 0.116279),
        xytext=(0.105, 0.055),
        arrowprops={"arrowstyle": "->", "linewidth": 0.8, "color": "#555555"},
        fontsize=8.5,
        color="#333333",
    )
    legend_handles = []
    for model_id in ["ARG-only", "ARG+ISARG_aggregated"]:
        for strategy in strategies:
            legend_handles.append(
                Line2D(
                    [0],
                    [0],
                    marker=markers[strategy],
                    linestyle="",
                    color=colors[model_id],
                    markeredgecolor="black",
                    markersize=8,
                    label=f"{model_id} / {strategy.replace('max_balanced_accuracy', 'max_bal_acc')}",
                )
            )
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=2,
        fontsize=8.5,
    )
    fig.suptitle("BioProject holdout threshold tradeoff", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0.17, 1, 0.94])
    save_fig(fig, outdir / "figure2_bioproject_threshold_tradeoff")
    plt.close(fig)


def figure3_grouped_cv_deltas(inputs: dict[str, pd.DataFrame], outdir: Path) -> None:
    import matplotlib.pyplot as plt

    df = inputs["grouped_fold_metrics"].copy()
    order = (
        df[["repeat", "fold", "test_R", "test_S"]]
        .drop_duplicates()
        .sort_values(["repeat", "fold"])
        .reset_index(drop=True)
    )
    order["fold_label"] = [f"R{int(r.repeat)}F{int(r.fold)}" for r in order.itertuples(index=False)]
    df = df.merge(order, on=["repeat", "fold", "test_R", "test_S"], how="left")
    metrics = [("auc", "AUC"), ("balanced_accuracy", "Balanced accuracy")]
    colors = {"ARG-only": "#1f77b4", "ARG+ISARG_aggregated": "#d62728"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.2), sharex=True)
    legend_handles = None
    legend_labels = None
    for ax, (metric, title) in zip(axes, metrics, strict=True):
        wide = df.pivot(index="fold_label", columns="model_id", values=metric).loc[order["fold_label"]]
        x = range(len(wide))
        for i, label in enumerate(wide.index):
            ax.plot(
                [i, i],
                [wide.loc[label, "ARG-only"], wide.loc[label, "ARG+ISARG_aggregated"]],
                color="#999999",
                linewidth=1,
                zorder=1,
            )
        ax.scatter(x, wide["ARG-only"], color=colors["ARG-only"], label="ARG-only", s=45, zorder=2)
        ax.scatter(
            x,
            wide["ARG+ISARG_aggregated"],
            color=colors["ARG+ISARG_aggregated"],
            label="ARG+ISARG_aggregated",
            s=45,
            zorder=2,
        )
        ax.set_ylabel(title)
        ax.grid(True, axis="y", alpha=0.25)
        if legend_handles is None:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
    axes[-1].set_xticks(list(range(len(order))))
    axes[-1].set_xticklabels(order["fold_label"], rotation=45, ha="right")
    fig.suptitle("MLST grouped repeated-CV paired fold performance")
    if legend_handles is not None and legend_labels is not None:
        fig.legend(legend_handles, legend_labels, loc="lower center", ncol=2, fontsize=9)
    fig.tight_layout(rect=[0, 0.08, 1, 0.95])
    save_fig(fig, outdir / "figure3_grouped_cv_paired_folds")
    plt.close(fig)


def figure4_st2_failure(inputs: dict[str, pd.DataFrame], outdir: Path) -> None:
    import matplotlib.pyplot as plt

    df = inputs["grouped_fold_metrics"].copy()
    st2 = df[(df["test_R"] == 163) & (df["test_S"] == 53) & (df["repeat"] == 1)].copy()
    model_order = ["ARG-only", "ARG+ISARG_aggregated"]
    st2["model_id"] = pd.Categorical(st2["model_id"], categories=model_order, ordered=True)
    st2 = st2.sort_values("model_id")
    metrics = ["specificity", "me", "vme"]
    x = range(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.9))
    colors = {"ARG-only": "#1f77b4", "ARG+ISARG_aggregated": "#d62728"}
    for offset, (_, row) in zip([-width / 2, width / 2], st2.iterrows(), strict=True):
        values = [row[metric] for metric in metrics]
        ax.bar(
            [i + offset for i in x],
            values,
            width=width,
            label=f"{row['model_id']} (FP/FN {int(row['fp'])}/{int(row['fn'])})",
            color=colors.get(str(row["model_id"]), "#777777"),
        )
    ax.set_xticks(list(x))
    ax.set_xticklabels(["Specificity", "ME", "VME"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("ST2 holdout failure mode")
    ax.grid(True, axis="y", alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=1, fontsize=8.5)
    fig.tight_layout(rect=[0, 0.16, 1, 1])
    save_fig(fig, outdir / "figure4_st2_failure_mode")
    plt.close(fig)


def write_readme(outdir: Path) -> None:
    lines = [
        "# IPM Validation Figure Bundle",
        "",
        "Generated from existing outputs only. No models were trained.",
        "",
        "## Main Tables",
        "",
        "- `table1_validation_split_summary.tsv`",
        "- `table2_main_model_performance.tsv`",
        "- `table3_mlst_grouped_cv_fold_means.tsv`",
        "- `table3_mlst_grouped_cv_paired_deltas.tsv`",
        "",
        "## Main Figures",
        "",
        "- `figure1_validation_framework.svg` and `figure1_validation_framework.mmd`",
        "- `figure2_bioproject_threshold_tradeoff.png/svg`",
        "- `figure3_grouped_cv_paired_folds.png/svg`",
        "- `figure4_st2_failure_mode.png/svg`",
        "",
        "Interpretation boundary: these figures describe the current WGS validation framework. They should not be presented as a clinically deployed mNGS AST model.",
        "",
        "Figure 2 uses true ME/VME coordinates. If strategies have identical results, their markers intentionally overlap; use the TSV tables for exact numeric values.",
    ]
    (outdir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def matplotlib_available() -> bool:
    try:
        import matplotlib.pyplot  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="output/ipm_minimal")
    parser.add_argument("--outdir", default="output/ipm_minimal/figures/ipm_validation_2026-05-05")
    parser.add_argument("--skip-figures", action="store_true", help="Only write TSV tables and README.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    outdir = Path(args.outdir)
    inputs = load_inputs(output_root)

    table1 = make_table1(inputs)
    table2 = make_table2(inputs)
    table3_means, table3_deltas = make_table3(inputs)

    write_tsv(table1, outdir / "table1_validation_split_summary.tsv")
    write_tsv(table2, outdir / "table2_main_model_performance.tsv")
    write_tsv(table3_means, outdir / "table3_mlst_grouped_cv_fold_means.tsv")
    write_tsv(table3_deltas, outdir / "table3_mlst_grouped_cv_paired_deltas.tsv")
    write_readme(outdir)

    if not args.skip_figures:
        figure1_schematic(outdir)
        if matplotlib_available():
            figure2_threshold_tradeoff(inputs, outdir)
            figure3_grouped_cv_deltas(inputs, outdir)
            figure4_st2_failure(inputs, outdir)
        else:
            print(
                "matplotlib is not available; wrote TSV tables and Figure 1 schematic only. "
                "Activate/install an environment with matplotlib and rerun without --skip-figures "
                "to generate Figures 2-4."
            )

    print(f"Wrote figure/table bundle: {outdir}")
    print("Tables:")
    for path in sorted(outdir.glob("table*.tsv")):
        print(f"  {path}")
    if not args.skip_figures:
        print("Figures:")
        for path in sorted(list(outdir.glob("figure*.png")) + list(outdir.glob("figure*.svg")) + list(outdir.glob("figure*.mmd"))):
            print(f"  {path}")


if __name__ == "__main__":
    main()
