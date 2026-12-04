#!/usr/bin/env python3
"""Create an integrated IPM validation-status report from existing outputs.

The report is a narrative and table bundle for the current WGS-side validation
framework.  It only reads existing metrics; it does not train models, select
thresholds, or modify predictions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


FOCUS_MODELS = ["ARG-only", "ARG+ISARG_aggregated"]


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
            "positives",
            "auc",
            "accuracy",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "precision",
            "f1",
            "me",
            "vme",
            "tp",
            "tn",
            "fp",
            "fn",
            "folds",
            "R",
            "S",
            "weighted_mean_auc",
            "mean",
            "std",
            "median",
            "min",
            "max",
            "mean_delta",
            "median_delta",
            "min_delta",
            "max_delta",
            "n_positive_delta",
            "n_negative_delta",
            "n_zero_delta",
        }:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def load_random_split(output_root: Path) -> pd.DataFrame:
    path = output_root / "analysis" / "is_arg_reduced_feature_model_metrics_oof_me_constrained.tsv"
    df = numeric(read_tsv(path))
    df = df[(df["split"] == "test") & (df["model_id"].isin(FOCUS_MODELS))].copy()
    df["validation_context"] = "random_split_oof_me_constrained"
    return df[
        [
            "validation_context",
            "model_id",
            "threshold",
            "auc",
            "accuracy",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "me",
            "vme",
            "fp",
            "fn",
        ]
    ]


def load_bioproject_balanced(output_root: Path) -> pd.DataFrame:
    path = output_root / "analysis" / "bioproject_threshold_strategy_2026-05-05" / "threshold_strategy_test_metrics.tsv"
    df = numeric(read_tsv(path))
    df = df[(df["threshold_strategy"] == "balanced") & (df["model_id"].isin(FOCUS_MODELS))].copy()
    return df[
        [
            "holdout",
            "model_id",
            "threshold_strategy",
            "threshold",
            "auc",
            "accuracy",
            "balanced_accuracy",
            "sensitivity",
            "specificity",
            "me",
            "vme",
            "fp",
            "fn",
        ]
    ].sort_values(["holdout", "model_id"])


def load_bioproject_pooled(output_root: Path) -> pd.DataFrame:
    path = output_root / "analysis" / "bioproject_threshold_strategy_2026-05-05" / "threshold_strategy_pooled_test_counts.tsv"
    df = numeric(read_tsv(path))
    df = df[(df["threshold_strategy"] == "balanced") & (df["model_id"].isin(FOCUS_MODELS))].copy()
    return df.sort_values(["model_id"])


def load_grouped_cv(output_root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = output_root / "analysis" / "mlst_grouped_repeated_cv_summary_2026-05-05"
    fold_summary = numeric(read_tsv(base / "fold_metric_summary.tsv"))
    pooled = numeric(read_tsv(base / "pooled_test_counts.tsv"))
    deltas = numeric(read_tsv(base / "paired_model_deltas.tsv"))
    fold_summary = fold_summary[
        fold_summary["metric"].isin(["auc", "balanced_accuracy", "sensitivity", "specificity", "me", "vme"])
        & fold_summary["model_id"].isin(FOCUS_MODELS)
    ].copy()
    pooled = pooled[pooled["model_id"].isin(FOCUS_MODELS)].copy()
    deltas = deltas[deltas["metric"].isin(["auc", "balanced_accuracy", "me", "vme", "fp", "fn"])].copy()
    return fold_summary, pooled, deltas


def load_high_quality_key_rows(output_root: Path) -> pd.DataFrame:
    path = output_root / "analysis" / "high_quality_subset_2026-05-05" / "bioproject_balanced_vs_me_constrained_subset_metrics.tsv"
    df = numeric(read_tsv(path))
    focus_subsets = {
        "hq_pass_basic_only",
        "hq_contig_le200_n50_ge50k_len3p7_4p3",
        "hq_contig_le150_n50_ge75k_len3p7_4p3",
        "hq_contig_le120_n50_ge100k_len3p75_4p25",
    }
    df = df[
        df["quality_subset"].isin(focus_subsets)
        & df["threshold_strategy"].isin(["balanced", "me_constrained"])
        & df["model_id"].isin(FOCUS_MODELS)
    ].copy()
    return df[
        [
            "holdout",
            "model_id",
            "threshold_strategy",
            "quality_subset",
            "test_R",
            "test_S",
            "exploratory",
            "balanced_accuracy",
            "me",
            "vme",
            "fp",
            "fn",
        ]
    ].sort_values(["holdout", "model_id", "quality_subset", "threshold_strategy"])


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "No rows."
    display = df[columns].copy()
    for column in display.columns:
        if pd.api.types.is_numeric_dtype(display[column]):
            if column in {
                "n",
                "R",
                "S",
                "fp",
                "fn",
                "folds",
                "test_R",
                "test_S",
                "n_positive_delta",
                "n_negative_delta",
                "n_zero_delta",
            }:
                display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{int(value)}")
            else:
                display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
        else:
            display[column] = display[column].fillna("").astype(str)
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in display.astype(str).itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def write_report(
    outdir: Path,
    random_split: pd.DataFrame,
    bioproject_balanced: pd.DataFrame,
    bioproject_pooled: pd.DataFrame,
    grouped_fold_summary: pd.DataFrame,
    grouped_pooled: pd.DataFrame,
    grouped_deltas: pd.DataFrame,
    high_quality: pd.DataFrame,
) -> None:
    random_columns = [
        "model_id",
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
    bioproject_columns = [
        "holdout",
        "model_id",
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
    pooled_columns = [
        "model_id",
        "n",
        "R",
        "S",
        "weighted_mean_auc",
        "balanced_accuracy",
        "sensitivity",
        "specificity",
        "me",
        "vme",
        "fp",
        "fn",
    ]
    grouped_summary_columns = ["model_id", "metric", "folds", "mean", "std", "median", "min", "max"]
    delta_columns = [
        "comparison",
        "metric",
        "folds",
        "mean_delta",
        "median_delta",
        "n_positive_delta",
        "n_negative_delta",
        "n_zero_delta",
    ]
    hq_columns = [
        "holdout",
        "model_id",
        "threshold_strategy",
        "quality_subset",
        "test_R",
        "test_S",
        "exploratory",
        "balanced_accuracy",
        "me",
        "vme",
        "fp",
        "fn",
    ]

    lines = [
        "# IPM Validation Status",
        "",
        "Generated from existing outputs only. No model was trained and no threshold was selected by this report.",
        "",
        "## Executive Conclusion",
        "",
        "- ARG-only remains the main baseline because it is simple and strong in random split and BioProject balanced-threshold reporting.",
        "- ARG+ISARG_aggregated is the current enhancement candidate: it improves random split VME/FN and grouped-CV mean AUC/balanced accuracy.",
        "- BioProject holdout reporting should use `balanced` as the main threshold strategy; `me_constrained` is too conservative and creates high FN/VME.",
        "- Grouped repeated-CV supports an ISARG enhancement signal, but the IPM ST2 holdout still has unacceptable specificity/ME despite sufficient holdout size (R 163 / S 53).",
        "- High-quality assembly filtering does not change the threshold-strategy conclusion or solve cross-MLST specificity failure.",
        "",
        "## Random Split Reference",
        "",
        markdown_table(random_split, random_columns),
        "",
        "## BioProject Holdout, Balanced Threshold",
        "",
        markdown_table(bioproject_balanced, bioproject_columns),
        "",
        "## BioProject Pooled Counts",
        "",
        "Descriptive only; per-holdout rows remain the primary BioProject evidence.",
        "",
        markdown_table(bioproject_pooled, pooled_columns),
        "",
        "## MLST Grouped Repeated-CV Fold Summary",
        "",
        markdown_table(grouped_fold_summary, grouped_summary_columns),
        "",
        "## MLST Grouped Repeated-CV Pooled Counts",
        "",
        "Descriptive only because repeated folds reuse samples.",
        "",
        markdown_table(grouped_pooled, pooled_columns),
        "",
        "## MLST Grouped Repeated-CV Paired Deltas",
        "",
        "`ARG+ISARG_aggregated - ARG-only`; for ME/VME/FP/FN, negative deltas are better.",
        "",
        markdown_table(grouped_deltas, delta_columns),
        "",
        "## High-Quality Assembly Subset Check",
        "",
        "Key rows only. Strict PRJNA545079 subset rows with `test_R < 10` are exploratory.",
        "",
        markdown_table(high_quality, hq_columns),
        "",
        "## Writeable Claims",
        "",
        "1. IPM WGS ARG-only is a strong random-split baseline and remains the main comparator.",
        "2. ARG+ISARG_aggregated provides a reproducible enhancement signal, especially in random split and grouped repeated-CV averages.",
        "3. The current practical bottleneck is threshold transfer and clone-aware specificity, not adding larger feature blocks.",
        "4. BioProject balanced-threshold reporting is more defensible than me_constrained for the current holdouts.",
        "5. The model is not a mature cross-clone solution because IPM ST2 holdout specificity/ME remains poor despite sufficient R/S support.",
        "",
        "## Claims To Avoid",
        "",
        "1. Do not claim robust cross-clone generalization.",
        "2. Do not treat pooled repeated-CV counts as independent-sample estimates.",
        "3. Do not claim ISARG coefficients are causal mechanisms.",
        "4. Do not claim high-quality filtering solves the validation failures.",
        "",
        "## Follow-up",
        "",
        "Exploratory grouped-CV folds should only be run if needed and must remain separate from formal non-exploratory results. Do not attribute the IPM ST2 failure to CAZ's exploratory R187/S4 holdout; the IPM ST2 holdout itself is formal (R 163 / S 53), and the remaining issue is threshold transfer / clone-background proxy.",
    ]
    (outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="output/ipm_minimal")
    parser.add_argument("--outdir", default="output/ipm_minimal/analysis/ipm_validation_status_2026-05-05")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    outdir = Path(args.outdir)

    random_split = load_random_split(output_root)
    bioproject_balanced = load_bioproject_balanced(output_root)
    bioproject_pooled = load_bioproject_pooled(output_root)
    grouped_fold_summary, grouped_pooled, grouped_deltas = load_grouped_cv(output_root)
    high_quality = load_high_quality_key_rows(output_root)

    write_tsv(random_split, outdir / "random_split_reference.tsv")
    write_tsv(bioproject_balanced, outdir / "bioproject_balanced_threshold.tsv")
    write_tsv(bioproject_pooled, outdir / "bioproject_balanced_pooled_counts.tsv")
    write_tsv(grouped_fold_summary, outdir / "mlst_grouped_cv_fold_summary.tsv")
    write_tsv(grouped_pooled, outdir / "mlst_grouped_cv_pooled_counts.tsv")
    write_tsv(grouped_deltas, outdir / "mlst_grouped_cv_paired_deltas.tsv")
    write_tsv(high_quality, outdir / "high_quality_subset_key_rows.tsv")
    write_report(
        outdir,
        random_split,
        bioproject_balanced,
        bioproject_pooled,
        grouped_fold_summary,
        grouped_pooled,
        grouped_deltas,
        high_quality,
    )
    print(f"Wrote: {outdir}")
    print((outdir / "report.md").read_text(encoding="utf-8").split("## Executive Conclusion", 1)[1].split("## Random Split", 1)[0].strip())


if __name__ == "__main__":
    main()
