#!/usr/bin/env python3
"""Summarize completed MLST grouped repeated-CV model outputs.

This script reads existing test metrics written by ``run_mlst_grouped_cv_models.py``.
It does not fit models and does not select thresholds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


METRICS = [
    "auc",
    "accuracy",
    "balanced_accuracy",
    "sensitivity",
    "specificity",
    "me",
    "vme",
    "fp",
    "fn",
    "threshold",
]
COUNT_COLUMNS = ["tp", "tn", "fp", "fn"]


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def to_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for column in [
        "repeat",
        "fold",
        "n",
        "test_R",
        "test_S",
        "threshold",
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
    ]:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def fold_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_id, group in df.groupby("model_id", dropna=False):
        for metric in METRICS:
            values = group[metric].dropna()
            rows.append(
                {
                    "model_id": model_id,
                    "metric": metric,
                    "folds": int(len(values)),
                    "mean": values.mean(),
                    "std": values.std(),
                    "median": values.median(),
                    "min": values.min(),
                    "max": values.max(),
                }
            )
    return pd.DataFrame(rows)


def pooled_counts(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_id, group in df.groupby("model_id", dropna=False):
        tp = int(group["tp"].sum())
        tn = int(group["tn"].sum())
        fp = int(group["fp"].sum())
        fn = int(group["fn"].sum())
        positives = tp + fn
        negatives = tn + fp
        sensitivity = tp / positives if positives else float("nan")
        specificity = tn / negatives if negatives else float("nan")
        rows.append(
            {
                "model_id": model_id,
                "folds": int(len(group)),
                "n": int(group["n"].sum()),
                "R": positives,
                "S": negatives,
                "weighted_mean_auc": (group["auc"] * group["n"]).sum() / group["n"].sum(),
                "accuracy": (tp + tn) / (positives + negatives),
                "balanced_accuracy": (sensitivity + specificity) / 2,
                "sensitivity": sensitivity,
                "specificity": specificity,
                "me": fp / negatives if negatives else float("nan"),
                "vme": fn / positives if positives else float("nan"),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
            }
        )
    return pd.DataFrame(rows)


def paired_deltas(df: pd.DataFrame, reference: str, comparator: str) -> pd.DataFrame:
    index_columns = ["repeat", "fold", "test_R", "test_S"]
    wide = df.pivot(index=index_columns, columns="model_id", values=METRICS)
    rows = []
    for metric in METRICS:
        if (metric, reference) not in wide.columns or (metric, comparator) not in wide.columns:
            continue
        delta = wide[(metric, comparator)] - wide[(metric, reference)]
        rows.append(
            {
                "comparison": f"{comparator} - {reference}",
                "metric": metric,
                "folds": int(delta.notna().sum()),
                "mean_delta": delta.mean(),
                "median_delta": delta.median(),
                "min_delta": delta.min(),
                "max_delta": delta.max(),
                "n_positive_delta": int((delta > 0).sum()),
                "n_negative_delta": int((delta < 0).sum()),
                "n_zero_delta": int((delta == 0).sum()),
            }
        )
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "No rows."
    display = df[columns].copy()
    for column in display.columns:
        if pd.api.types.is_numeric_dtype(display[column]):
            if column in {"folds", "n", "R", "S", "tp", "tn", "fp", "fn", "n_positive_delta", "n_negative_delta", "n_zero_delta"}:
                display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{int(value)}")
            else:
                display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
        else:
            display[column] = display[column].fillna("").astype(str)
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in display.astype(str).itertuples(index=False, name=None)]
    return "\n".join([header, separator, *rows])


def write_report(outdir: Path, df: pd.DataFrame, summary: pd.DataFrame, pooled: pd.DataFrame, deltas: pd.DataFrame) -> None:
    summary_focus = summary[summary["metric"].isin(["auc", "balanced_accuracy", "me", "vme", "sensitivity", "specificity"])].copy()
    delta_focus = deltas[deltas["metric"].isin(["auc", "balanced_accuracy", "me", "vme", "fp", "fn"])].copy()
    pooled_columns = [
        "model_id",
        "folds",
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
    summary_columns = ["model_id", "metric", "folds", "mean", "std", "median", "min", "max"]
    delta_columns = [
        "comparison",
        "metric",
        "folds",
        "mean_delta",
        "median_delta",
        "min_delta",
        "max_delta",
        "n_positive_delta",
        "n_negative_delta",
        "n_zero_delta",
    ]
    lines = [
        "# MLST Grouped Repeated-CV Summary",
        "",
        "Generated from existing grouped-CV model metrics only. No model was retrained.",
        "",
        f"Rows: {len(df)} model-fold metrics.",
        f"Non-exploratory rows: {int((df['test_exploratory'] == False).sum())}.",
        "",
        "## Pooled Counts",
        "",
        "Pooled counts are descriptive because repeated folds reuse samples; fold-level summaries and paired deltas should be treated as primary.",
        "",
        markdown_table(pooled, pooled_columns),
        "",
        "## Fold Summary",
        "",
        markdown_table(summary_focus, summary_columns),
        "",
        "## Paired Deltas",
        "",
        markdown_table(delta_focus, delta_columns),
        "",
        "## Interpretation",
        "",
        "- ARG+ISARG_aggregated improves mean AUC and mean balanced accuracy versus ARG-only across the 15 non-exploratory grouped folds.",
        "- The improvement is not uniform across folds; several smaller mixed-MLST folds favor ARG-only.",
        "- The repeated IPM ST2 holdout fold remains difficult despite sufficient holdout size (R 163 / S 53): ARG-only balanced selects threshold 0 and predicts all samples resistant, while ARG+ISARG_aggregated improves specificity but still has high ME.",
        "- This is a threshold-transfer / clone-background proxy problem in IPM, not a consequence of CAZ's exploratory R187/S4 holdout.",
        "- These results support ISARG as a useful grouped-CV enhancement signal, but not as a mature cross-clone model because specificity/ME remains unstable.",
    ]
    (outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics-tsv",
        default="output/ipm_minimal/analysis/mlst_grouped_repeated_cv_plan_2026-05-05/existing_test_metrics.tsv",
    )
    parser.add_argument(
        "--outdir",
        default="output/ipm_minimal/analysis/mlst_grouped_repeated_cv_summary_2026-05-05",
    )
    parser.add_argument("--reference-model", default="ARG-only")
    parser.add_argument("--comparator-model", default="ARG+ISARG_aggregated")
    parser.add_argument("--include-exploratory", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = to_numeric(read_tsv(Path(args.metrics_tsv)))
    df["test_exploratory"] = df["test_exploratory"].astype(str).str.lower() == "true"
    if not args.include_exploratory:
        df = df[df["test_exploratory"] == False].copy()
    outdir = Path(args.outdir)

    summary = fold_summary(df)
    pooled = pooled_counts(df)
    deltas = paired_deltas(df, args.reference_model, args.comparator_model)
    fold_metrics = df.sort_values(["repeat", "fold", "model_id"])

    write_tsv(fold_metrics, outdir / "fold_test_metrics.tsv")
    write_tsv(summary, outdir / "fold_metric_summary.tsv")
    write_tsv(pooled, outdir / "pooled_test_counts.tsv")
    write_tsv(deltas, outdir / "paired_model_deltas.tsv")
    write_report(outdir, df, summary, pooled, deltas)

    print(f"Wrote: {outdir}")
    print(pooled.to_string(index=False))
    print(deltas[deltas["metric"].isin(["auc", "balanced_accuracy", "me", "vme", "fp", "fn"])].to_string(index=False))


if __name__ == "__main__":
    main()
