#!/usr/bin/env python3
"""Summarize threshold-strategy behavior for existing BioProject holdouts.

The script reads model outputs that already contain
``metrics_by_threshold_strategy.tsv`` and ``threshold_tradeoff_summary.tsv``.
It does not train models and does not use test labels to choose a threshold.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_HOLDOUTS = ["PRJNA384060", "PRJNA545079"]
MODEL_DIR_TEMPLATES = {
    "ARG-only": "logistic_ipm_arg_threshold_leave_bioproject_{holdout}_oof_me_constrained",
    "ARG+ISARG_aggregated": (
        "logistic_ipm_arg_plus_isarg_aggregated_leave_bioproject_{holdout}_oof_me_constrained"
    ),
}
STRATEGY_ORDER = ["balanced", "max_balanced_accuracy", "vme_first", "me_constrained"]


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def to_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float("nan")
    return numerator / denominator


def load_strategy_outputs(output_root: Path, holdouts: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics_rows = []
    tradeoff_rows = []
    for holdout in holdouts:
        for model_id, template in MODEL_DIR_TEMPLATES.items():
            model_dir = output_root / "models" / template.format(holdout=holdout)
            metrics_path = model_dir / "metrics_by_threshold_strategy.tsv"
            tradeoff_path = model_dir / "threshold_tradeoff_summary.tsv"
            predictions_path = model_dir / "test_predictions.tsv"
            missing = [
                str(path)
                for path in [metrics_path, tradeoff_path, predictions_path]
                if not path.exists()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Missing expected output for {holdout} {model_id}: {', '.join(missing)}"
                )
            metrics = read_tsv(metrics_path)
            metrics["holdout"] = holdout
            metrics["model_id"] = model_id
            metrics["model_dir"] = str(model_dir)
            metrics_rows.append(metrics)

            tradeoff = read_tsv(tradeoff_path)
            tradeoff["holdout"] = holdout
            tradeoff["model_id"] = model_id
            tradeoff["model_dir"] = str(model_dir)
            tradeoff_rows.append(tradeoff)

    metrics = pd.concat(metrics_rows, ignore_index=True)
    tradeoff = pd.concat(tradeoff_rows, ignore_index=True)
    numeric_columns = [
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
    ]
    metrics = to_numeric(metrics, numeric_columns)
    tradeoff = to_numeric(tradeoff, numeric_columns)
    return metrics, tradeoff


def pooled_counts(test_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model_id, strategy), group in test_metrics.groupby(["model_id", "threshold_strategy"], dropna=False):
        tp = int(group["tp"].sum())
        tn = int(group["tn"].sum())
        fp = int(group["fp"].sum())
        fn = int(group["fn"].sum())
        positives = tp + fn
        negatives = tn + fp
        sensitivity = safe_div(tp, positives)
        specificity = safe_div(tn, negatives)
        rows.append(
            {
                "model_id": model_id,
                "threshold_strategy": strategy,
                "holdouts": int(group["holdout"].nunique()),
                "n": int(group["n"].sum()),
                "R": positives,
                "S": negatives,
                "weighted_mean_auc": (group["auc"] * group["n"]).sum() / group["n"].sum(),
                "accuracy": safe_div(tp + tn, tp + tn + fp + fn),
                "balanced_accuracy": (sensitivity + specificity) / 2,
                "sensitivity": sensitivity,
                "specificity": specificity,
                "me": safe_div(fp, negatives),
                "vme": safe_div(fn, positives),
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
            }
        )
    out = pd.DataFrame(rows)
    order_map = {value: index for index, value in enumerate(STRATEGY_ORDER)}
    out["_strategy_order"] = out["threshold_strategy"].map(order_map).fillna(99)
    out = out.sort_values(["model_id", "_strategy_order", "threshold_strategy"]).drop(columns="_strategy_order")
    return out


def best_per_holdout(test_metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (holdout, model_id), group in test_metrics.groupby(["holdout", "model_id"], dropna=False):
        ranked = group.sort_values(
            ["balanced_accuracy", "me", "vme", "threshold"],
            ascending=[False, True, True, False],
        )
        rows.append(ranked.iloc[0].to_dict())
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, columns: list[str]) -> str:
    if df.empty:
        return "No rows."
    display = df[columns].copy()
    for column in display.columns:
        if pd.api.types.is_numeric_dtype(display[column]):
            if column in {"n", "R", "S", "tp", "tn", "fp", "fn", "holdouts"}:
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
    test_metrics: pd.DataFrame,
    pooled: pd.DataFrame,
    best: pd.DataFrame,
) -> None:
    focus_columns = [
        "holdout",
        "model_id",
        "threshold_strategy",
        "threshold",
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
        "threshold_strategy",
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
    lines = [
        "# BioProject Holdout Threshold Strategy",
        "",
        "Generated from existing model outputs only. No model was retrained.",
        "",
        "## Test Metrics",
        "",
        markdown_table(test_metrics[focus_columns], focus_columns),
        "",
        "## Pooled Counts",
        "",
        "Pooled rows are descriptive; per-holdout rows remain the primary evidence.",
        "",
        markdown_table(pooled[pooled_columns], pooled_columns),
        "",
        "## Best Balanced Accuracy Per Holdout",
        "",
        markdown_table(best[focus_columns], focus_columns),
        "",
        "## Interpretation",
        "",
        "- `me_constrained` consistently uses higher thresholds and strongly suppresses ME, but it creates high FN/VME in BioProject holdouts.",
        "- `balanced` gives the most usable ME/VME tradeoff across the two formal BioProject holdouts.",
        "- `vme_first` and `max_balanced_accuracy` can reduce FN/VME further, but they often allow more FP/ME than is desirable.",
        "- ARG+ISARG_aggregated remains split-dependent; threshold choice has a larger practical effect than adding ISARG on these holdouts.",
    ]
    (outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="output/ipm_minimal")
    parser.add_argument("--outdir", default="output/ipm_minimal/analysis/bioproject_threshold_strategy_2026-05-05")
    parser.add_argument("--holdouts", nargs="+", default=DEFAULT_HOLDOUTS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    outdir = Path(args.outdir)
    metrics, tradeoff = load_strategy_outputs(output_root, args.holdouts)
    test_metrics = metrics[metrics["split"] == "test"].copy()
    order_map = {value: index for index, value in enumerate(STRATEGY_ORDER)}
    test_metrics["_strategy_order"] = test_metrics["threshold_strategy"].map(order_map).fillna(99)
    test_metrics = test_metrics.sort_values(
        ["holdout", "model_id", "_strategy_order", "threshold_strategy"]
    ).drop(columns="_strategy_order")
    tradeoff["_strategy_order"] = tradeoff["threshold_strategy"].map(order_map).fillna(99)
    tradeoff = tradeoff.sort_values(
        ["holdout", "model_id", "_strategy_order", "threshold_strategy"]
    ).drop(columns="_strategy_order")
    pooled = pooled_counts(test_metrics)
    best = best_per_holdout(test_metrics)

    write_tsv(test_metrics, outdir / "threshold_strategy_test_metrics.tsv")
    write_tsv(tradeoff, outdir / "threshold_strategy_selection_tradeoff.tsv")
    write_tsv(pooled, outdir / "threshold_strategy_pooled_test_counts.tsv")
    write_tsv(best, outdir / "threshold_strategy_best_by_holdout.tsv")
    write_report(outdir, test_metrics, pooled, best)

    print(f"Wrote: {outdir}")
    print(
        pooled[
            [
                "model_id",
                "threshold_strategy",
                "balanced_accuracy",
                "me",
                "vme",
                "fp",
                "fn",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
