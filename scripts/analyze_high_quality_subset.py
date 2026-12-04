#!/usr/bin/env python3
"""Evaluate assembly-quality subsets on existing holdout predictions.

This diagnostic uses existing prediction scores and stored threshold-strategy
thresholds.  It never downloads assemblies, reruns BLAST, or fits a model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


BIOPROJECT_MODEL_DIRS = {
    "PRJNA384060|ARG-only|oof": (
        "models/logistic_ipm_arg_threshold_leave_bioproject_PRJNA384060_oof_me_constrained"
    ),
    "PRJNA384060|ARG+ISARG_aggregated|oof": (
        "models/logistic_ipm_arg_plus_isarg_aggregated_leave_bioproject_PRJNA384060_oof_me_constrained"
    ),
    "PRJNA545079|ARG-only|oof": (
        "models/logistic_ipm_arg_threshold_leave_bioproject_PRJNA545079_oof_me_constrained"
    ),
    "PRJNA545079|ARG+ISARG_aggregated|oof": (
        "models/logistic_ipm_arg_plus_isarg_aggregated_leave_bioproject_PRJNA545079_oof_me_constrained"
    ),
}
MLST_MODEL_DIRS = {
    "leave-MLST2|ARG-only|train_fitted": "models/logistic_ipm_arg_leave_mlst2",
    "leave-MLST2|ARG+ISARG_aggregated|train_fitted": (
        "models/logistic_ipm_arg_plus_isarg_aggregated_leave_mlst2"
    ),
}


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float("nan")
    return numerator / denominator


def qc_distribution(qc: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for column in ["contig_count", "n50", "genome_length"]:
        values = to_numeric(qc[column]).dropna()
        rows.append(
            {
                "qc_column": column,
                "n": int(len(values)),
                "min": values.min(),
                "p10": values.quantile(0.10),
                "p25": values.quantile(0.25),
                "median": values.median(),
                "p75": values.quantile(0.75),
                "p90": values.quantile(0.90),
                "max": values.max(),
            }
        )
    return pd.DataFrame(rows)


def add_quality_flags(qc: pd.DataFrame) -> pd.DataFrame:
    out = qc.copy()
    out["contig_count_num"] = to_numeric(out["contig_count"])
    out["n50_num"] = to_numeric(out["n50"])
    out["genome_length_num"] = to_numeric(out["genome_length"])
    out["pass_basic_qc_flag"] = out["pass_basic_qc"].fillna("0").astype(str) == "1"
    out["hq_pass_basic_only"] = out["pass_basic_qc_flag"]
    out["hq_contig_le200_n50_ge50k_len3p7_4p3"] = (
        out["pass_basic_qc_flag"]
        & (out["contig_count_num"] <= 200)
        & (out["n50_num"] >= 50_000)
        & out["genome_length_num"].between(3_700_000, 4_300_000)
    )
    out["hq_contig_le150_n50_ge75k_len3p7_4p3"] = (
        out["pass_basic_qc_flag"]
        & (out["contig_count_num"] <= 150)
        & (out["n50_num"] >= 75_000)
        & out["genome_length_num"].between(3_700_000, 4_300_000)
    )
    out["hq_contig_le120_n50_ge100k_len3p75_4p25"] = (
        out["pass_basic_qc_flag"]
        & (out["contig_count_num"] <= 120)
        & (out["n50_num"] >= 100_000)
        & out["genome_length_num"].between(3_750_000, 4_250_000)
    )
    return out


def metric_row(df: pd.DataFrame, threshold: float) -> dict[str, object]:
    labels = to_numeric(df["label"]).astype(int)
    scores = to_numeric(df["score"])
    preds = (scores >= threshold).astype(int)
    tp = int(((labels == 1) & (preds == 1)).sum())
    tn = int(((labels == 0) & (preds == 0)).sum())
    fp = int(((labels == 0) & (preds == 1)).sum())
    fn = int(((labels == 1) & (preds == 0)).sum())
    test_r = tp + fn
    test_s = tn + fp
    sensitivity = safe_div(tp, test_r)
    specificity = safe_div(tn, test_s)
    return {
        "n": int(len(df)),
        "test_R": test_r,
        "test_S": test_s,
        "exploratory": bool(test_r < 10 or test_s < 10),
        "threshold": threshold,
        "accuracy": safe_div(tp + tn, len(df)),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "me": safe_div(fp, test_s),
        "vme": safe_div(fn, test_r),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def thresholds_for_model(model_dir: Path, selected_threshold: float) -> dict[str, float]:
    metrics_by_strategy = model_dir / "metrics_by_threshold_strategy.tsv"
    if not metrics_by_strategy.exists():
        return {"selected": selected_threshold}
    metrics = read_tsv(metrics_by_strategy)
    test_rows = metrics[metrics["split"] == "test"].copy()
    thresholds = {}
    for strategy, group in test_rows.groupby("threshold_strategy", dropna=False):
        thresholds[str(strategy)] = float(to_numeric(group["threshold"]).iloc[0])
    return thresholds


def parse_model_key(key: str) -> tuple[str, str, str]:
    holdout, model_id, threshold_mode = key.split("|", 2)
    return holdout, model_id, threshold_mode


def analyze_predictions(output_root: Path, qc: pd.DataFrame, include_mlst: bool) -> pd.DataFrame:
    model_dirs = dict(BIOPROJECT_MODEL_DIRS)
    if include_mlst:
        model_dirs.update(MLST_MODEL_DIRS)
    rows = []
    subset_columns = [column for column in qc.columns if column.startswith("hq_")]
    qc_keep = qc[
        [
            "strain_id",
            "contig_count",
            "n50",
            "genome_length",
            "pass_basic_qc",
            *subset_columns,
        ]
    ].copy()
    for key, relpath in model_dirs.items():
        holdout, model_id, threshold_mode = parse_model_key(key)
        model_dir = output_root / relpath
        predictions_path = model_dir / "test_predictions.tsv"
        if not predictions_path.exists():
            continue
        predictions = read_tsv(predictions_path)
        predictions = predictions.merge(qc_keep, on="strain_id", how="left")
        selected_threshold = float(to_numeric(predictions["threshold"]).dropna().iloc[0])
        thresholds = thresholds_for_model(model_dir, selected_threshold)
        for subset_column in subset_columns:
            subset = predictions[predictions[subset_column] == True].copy()
            for strategy, threshold in thresholds.items():
                row = metric_row(subset, threshold)
                rows.append(
                    {
                        "holdout": holdout,
                        "model_id": model_id,
                        "threshold_mode": threshold_mode,
                        "threshold_strategy": strategy,
                        "quality_subset": subset_column,
                        **row,
                        "model_dir": str(model_dir),
                    }
                )
    return pd.DataFrame(rows)


def subset_counts(qc: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    subset_columns = [column for column in qc.columns if column.startswith("hq_")]
    qc_flags = qc[["strain_id", *subset_columns]].copy()
    merged = split[["strain_id", "imipenem", "split", "bioproject", "mlst"]].merge(
        qc_flags,
        on="strain_id",
        how="left",
    )
    rows = []
    for subset_column in subset_columns:
        subset = merged[merged[subset_column] == True]
        rows.append(
            {
                "quality_subset": subset_column,
                "n": int(len(subset)),
                "R": int((subset["imipenem"] == "R").sum()),
                "S": int((subset["imipenem"] == "S").sum()),
                "PRJNA384060_n": int((subset["bioproject"] == "PRJNA384060").sum()),
                "PRJNA545079_n": int((subset["bioproject"] == "PRJNA545079").sum()),
                "MLST2_n": int((subset["mlst"] == "2").sum()),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", default="output/ipm_minimal")
    parser.add_argument("--outdir", default="output/ipm_minimal/analysis/high_quality_subset_2026-05-05")
    parser.add_argument("--include-mlst", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = Path(args.output_root)
    outdir = Path(args.outdir)
    qc = read_tsv(output_root / "qc_basic.tsv")
    split = read_tsv(output_root / "ipm_split.tsv")
    qc = add_quality_flags(qc)
    distribution = qc_distribution(qc)
    counts = subset_counts(qc, split)
    metrics = analyze_predictions(output_root, qc, include_mlst=args.include_mlst)

    write_tsv(distribution, outdir / "qc_distribution.tsv")
    write_tsv(counts, outdir / "quality_subset_counts.tsv")
    write_tsv(metrics, outdir / "quality_subset_metrics.tsv")

    focus = metrics[
        (metrics["holdout"].isin(["PRJNA384060", "PRJNA545079"]))
        & (metrics["threshold_strategy"].isin(["balanced", "me_constrained"]))
    ].copy()
    if not focus.empty:
        write_tsv(focus, outdir / "bioproject_balanced_vs_me_constrained_subset_metrics.tsv")

    print(f"Wrote: {outdir}")
    print(counts.to_string(index=False))
    if not focus.empty:
        print(
            focus[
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
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()
