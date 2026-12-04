#!/usr/bin/env python3
"""Diagnose holdout prediction errors without retraining models.

This script joins existing ``test_predictions.tsv`` files with split metadata
and optional feature matrices.  It is intended for clone/source-aware checks
after a model run already exists, for example IPM leave-MLST2 false-positive
analysis.  It never fits a model and never selects a threshold.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


FIXED_COLUMNS = {
    "strain_id",
    "model_drug",
    "model_label",
    "imipenem",
    "ceftazidime",
    "cefepime",
    "ciprofloxacin",
    "mlst",
    "source",
    "biosample",
    "bioproject",
    "isolation_country",
    "geographic_location",
    "download_source",
    "assembly_path",
    "assembly_found",
    "contig_count",
    "genome_length",
    "n50",
    "pass_basic_qc",
    "split",
    "train_test_label",
    "label",
}
DEFAULT_GROUP_COLUMNS = [
    "mlst",
    "source",
    "bioproject",
    "download_source",
    "isolation_country",
    "geographic_location",
]
QC_COLUMNS = ["contig_count", "genome_length", "n50"]
METRIC_COLUMNS = [
    "model_id",
    "split_name",
    "n",
    "test_R",
    "test_S",
    "exploratory",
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
    "model_dir",
]


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected name=/path format.")
    name, path = value.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("Name must not be empty.")
    return name, Path(path)


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float("nan")
    return numerator / denominator


def rank_auc(labels: pd.Series, scores: pd.Series) -> float:
    y = to_numeric(labels).astype("Int64")
    s = to_numeric(scores)
    valid = y.notna() & s.notna()
    y = y[valid].astype(int)
    s = s[valid]
    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = s.rank(method="average")
    positive_rank_sum = float(ranks[y == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def status_from_prediction(label: int, pred: int) -> str:
    if label == 1 and pred == 1:
        return "TP"
    if label == 1 and pred == 0:
        return "FN"
    if label == 0 and pred == 0:
        return "TN"
    if label == 0 and pred == 1:
        return "FP"
    raise ValueError(f"Unexpected label/pred pair: label={label}, pred={pred}")


def metric_row(
    model_id: str,
    model_dir: Path,
    predictions: pd.DataFrame,
    split_name: str,
    exploratory_min_class: int,
) -> dict[str, object]:
    labels = predictions["label_int"]
    preds = predictions["pred_int"]
    tp = int(((labels == 1) & (preds == 1)).sum())
    tn = int(((labels == 0) & (preds == 0)).sum())
    fp = int(((labels == 0) & (preds == 1)).sum())
    fn = int(((labels == 1) & (preds == 0)).sum())
    test_r = int((labels == 1).sum())
    test_s = int((labels == 0).sum())
    sensitivity = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    precision = safe_div(tp, tp + fp)
    f1 = safe_div(2 * precision * sensitivity, precision + sensitivity)
    threshold = ""
    if "threshold" in predictions.columns and not predictions.empty:
        values = predictions["threshold"].dropna().unique()
        threshold = values[0] if len(values) == 1 else ";".join(map(str, values))
    return {
        "model_id": model_id,
        "split_name": split_name,
        "n": int(len(predictions)),
        "test_R": test_r,
        "test_S": test_s,
        "exploratory": bool(test_r < exploratory_min_class or test_s < exploratory_min_class),
        "threshold": threshold,
        "auc": rank_auc(labels, predictions["score"]),
        "accuracy": safe_div(tp + tn, len(predictions)),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
        "me": safe_div(fp, tn + fp),
        "vme": safe_div(fn, tp + fn),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "model_dir": str(model_dir),
    }


def load_model_predictions(model_id: str, model_dir: Path, split: pd.DataFrame) -> pd.DataFrame:
    predictions_path = model_dir / "test_predictions.tsv"
    if not predictions_path.exists():
        raise FileNotFoundError(f"Missing test_predictions.tsv: {predictions_path}")
    predictions = read_tsv(predictions_path)
    required = {"strain_id", "label", "score", "threshold", "pred"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"{predictions_path} is missing columns: {', '.join(sorted(missing))}")

    merged = predictions.merge(split, on="strain_id", how="left", suffixes=("", "_split"))
    missing_metadata = merged["split"].isna() if "split" in merged.columns else pd.Series(True, index=merged.index)
    if missing_metadata.any():
        missing_ids = ", ".join(merged.loc[missing_metadata, "strain_id"].head(5).astype(str))
        raise ValueError(f"{predictions_path} has predictions missing split metadata: {missing_ids}")

    merged["model_id"] = model_id
    merged["model_dir"] = str(model_dir)
    merged["label_int"] = to_numeric(merged["label"]).astype(int)
    merged["pred_int"] = to_numeric(merged["pred"]).astype(int)
    merged["score_float"] = to_numeric(merged["score"])
    merged["threshold_float"] = to_numeric(merged["threshold"])
    merged["decision_margin"] = merged["score_float"] - merged["threshold_float"]
    merged["prediction_status"] = [
        status_from_prediction(label, pred)
        for label, pred in zip(merged["label_int"], merged["pred_int"], strict=True)
    ]
    return merged


def present_group_columns(df: pd.DataFrame, requested: list[str]) -> list[str]:
    return [column for column in requested if column in df.columns]


def split_group_balance(
    split: pd.DataFrame,
    label_column: str,
    group_columns: list[str],
    exploratory_min_class: int,
) -> pd.DataFrame:
    rows = []
    if label_column not in split.columns:
        return pd.DataFrame()
    for group_column in group_columns:
        if group_column not in split.columns:
            continue
        filled = split.copy()
        filled[group_column] = filled[group_column].fillna("NA").replace("", "NA")
        for group_value, group in filled.groupby(group_column, dropna=False):
            for split_value, split_group in group.groupby("split", dropna=False):
                labels = split_group[label_column]
                r_count = int((labels == "R").sum())
                s_count = int((labels == "S").sum())
                rows.append(
                    {
                        "group_column": group_column,
                        "group_value": group_value,
                        "split": split_value,
                        "n": int(len(split_group)),
                        "R": r_count,
                        "S": s_count,
                        "exploratory_if_test": bool(
                            r_count < exploratory_min_class or s_count < exploratory_min_class
                        ),
                    }
                )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["group_column", "split", "n", "group_value"], ascending=[True, True, False, True])


def holdout_group_candidates(
    split: pd.DataFrame,
    label_column: str,
    group_columns: list[str],
    exploratory_min_class: int,
) -> pd.DataFrame:
    rows = []
    if label_column not in split.columns:
        return pd.DataFrame()
    eligible = split[split[label_column].isin(["R", "S"])].copy()
    if "pass_basic_qc" in eligible.columns:
        eligible = eligible[eligible["pass_basic_qc"].fillna("1") == "1"].copy()
    total_r = int((eligible[label_column] == "R").sum())
    total_s = int((eligible[label_column] == "S").sum())
    for group_column in group_columns:
        if group_column not in eligible.columns:
            continue
        filled = eligible.copy()
        filled[group_column] = filled[group_column].fillna("NA").replace("", "NA")
        for group_value, group in filled.groupby(group_column, dropna=False):
            test_r = int((group[label_column] == "R").sum())
            test_s = int((group[label_column] == "S").sum())
            train_r = total_r - test_r
            train_s = total_s - test_s
            rows.append(
                {
                    "group_column": group_column,
                    "holdout_value": group_value,
                    "test_n": int(len(group)),
                    "test_R": test_r,
                    "test_S": test_s,
                    "train_R": train_r,
                    "train_S": train_s,
                    "exploratory_if_held_out": bool(
                        test_r < exploratory_min_class or test_s < exploratory_min_class
                    ),
                    "train_has_both_classes": bool(train_r > 0 and train_s > 0),
                    "test_has_both_classes": bool(test_r > 0 and test_s > 0),
                }
            )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["group_column", "exploratory_if_held_out", "test_n", "holdout_value"],
        ascending=[True, True, False, True],
    )


def metadata_error_distribution(
    predictions: pd.DataFrame,
    group_columns: list[str],
    exploratory_min_class: int,
) -> pd.DataFrame:
    rows = []
    for (model_id, model_dir), model_df in predictions.groupby(["model_id", "model_dir"], dropna=False):
        labels = model_df["label_int"]
        global_r = int((labels == 1).sum())
        global_s = int((labels == 0).sum())
        split_exploratory = bool(global_r < exploratory_min_class or global_s < exploratory_min_class)
        for group_column in group_columns:
            if group_column not in model_df.columns:
                continue
            filled = model_df.copy()
            filled[group_column] = filled[group_column].fillna("NA").replace("", "NA")
            for group_value, group in filled.groupby(group_column, dropna=False):
                status_counts = group["prediction_status"].value_counts()
                r_count = int((group["label_int"] == 1).sum())
                s_count = int((group["label_int"] == 0).sum())
                rows.append(
                    {
                        "model_id": model_id,
                        "group_column": group_column,
                        "group_value": group_value,
                        "n": int(len(group)),
                        "R": r_count,
                        "S": s_count,
                        "TP": int(status_counts.get("TP", 0)),
                        "TN": int(status_counts.get("TN", 0)),
                        "FP": int(status_counts.get("FP", 0)),
                        "FN": int(status_counts.get("FN", 0)),
                        "FP_rate_among_S": safe_div(int(status_counts.get("FP", 0)), s_count),
                        "FN_rate_among_R": safe_div(int(status_counts.get("FN", 0)), r_count),
                        "median_score": to_numeric(group["score"]).median(),
                        "split_exploratory": split_exploratory,
                        "group_small_class": bool(r_count < exploratory_min_class or s_count < exploratory_min_class),
                        "model_dir": model_dir,
                    }
                )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["model_id", "group_column", "FP", "FN", "n", "group_value"],
        ascending=[True, True, False, False, False, True],
    )


def qc_error_summary(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_id, model_df in predictions.groupby("model_id", dropna=False):
        for column in QC_COLUMNS:
            if column not in model_df.columns:
                continue
            model_df = model_df.copy()
            model_df[column] = to_numeric(model_df[column])
            for status, group in model_df.groupby("prediction_status", dropna=False):
                values = group[column].dropna()
                rows.append(
                    {
                        "model_id": model_id,
                        "qc_column": column,
                        "prediction_status": status,
                        "n": int(len(values)),
                        "median": values.median(),
                        "min": values.min(),
                        "max": values.max(),
                        "mean": values.mean(),
                    }
                )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["model_id", "qc_column", "prediction_status"])


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in FIXED_COLUMNS]


def load_feature_matrix(name: str, path: Path, sample_ids: pd.Series) -> tuple[str, pd.DataFrame, list[str]]:
    matrix = read_tsv(path)
    if "strain_id" not in matrix.columns:
        raise ValueError(f"{path} is missing strain_id")
    matrix = matrix.drop_duplicates("strain_id").set_index("strain_id", drop=False)
    missing = sorted(set(sample_ids.astype(str)) - set(matrix.index.astype(str)))
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} prediction samples; first missing: {missing[0]}")
    columns = feature_columns(matrix)
    if not columns:
        raise ValueError(f"{path} has no feature columns after metadata columns are removed.")
    return name, matrix, columns


def contrast_feature_enrichment(
    predictions: pd.DataFrame,
    feature_specs: list[tuple[str, Path]],
    top_n: int,
) -> pd.DataFrame:
    if not feature_specs:
        return pd.DataFrame()
    rows = []
    sample_ids = predictions["strain_id"].astype(str)
    matrices = [load_feature_matrix(name, path, sample_ids) for name, path in feature_specs]
    contrasts = [
        ("FP_vs_TN_sensitive", "FP", "TN", 0),
        ("FN_vs_TP_resistant", "FN", "TP", 1),
    ]
    for matrix_name, matrix, columns in matrices:
        numeric = matrix[columns].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
        for model_id, model_df in predictions.groupby("model_id", dropna=False):
            model_df = model_df.copy()
            model_df["strain_id"] = model_df["strain_id"].astype(str)
            for contrast_name, error_status, correct_status, label_value in contrasts:
                subset = model_df[
                    (model_df["label_int"] == label_value)
                    & (model_df["prediction_status"].isin([error_status, correct_status]))
                ].copy()
                error_ids = subset.loc[subset["prediction_status"] == error_status, "strain_id"].tolist()
                correct_ids = subset.loc[subset["prediction_status"] == correct_status, "strain_id"].tolist()
                if not error_ids or not correct_ids:
                    continue
                error_values = numeric.loc[error_ids]
                correct_values = numeric.loc[correct_ids]
                error_total = len(error_values)
                correct_total = len(correct_values)
                error_present = error_values.sum(axis=0)
                correct_present = correct_values.sum(axis=0)
                error_prev = error_present / error_total
                correct_prev = correct_present / correct_total
                delta = error_prev - correct_prev
                odds_ratio = (
                    ((error_present + 0.5) / (error_total - error_present + 0.5))
                    / ((correct_present + 0.5) / (correct_total - correct_present + 0.5))
                )
                table = pd.DataFrame(
                    {
                        "feature": columns,
                        "error_present": error_present.values,
                        "error_total": error_total,
                        "correct_present": correct_present.values,
                        "correct_total": correct_total,
                        "error_prevalence": error_prev.values,
                        "correct_prevalence": correct_prev.values,
                        "prevalence_delta": delta.values,
                        "odds_ratio_haldane": odds_ratio.values,
                    }
                )
                table = table[
                    (table["error_present"] > 0)
                    & (table["prevalence_delta"] > 0)
                ].copy()
                table = table.sort_values(
                    ["prevalence_delta", "error_present", "odds_ratio_haldane", "feature"],
                    ascending=[False, False, False, True],
                ).head(top_n)
                for row in table.itertuples(index=False):
                    rows.append(
                        {
                            "model_id": model_id,
                            "feature_matrix": matrix_name,
                            "contrast": contrast_name,
                            "error_status": error_status,
                            "correct_status": correct_status,
                            **row._asdict(),
                        }
                    )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["model_id", "feature_matrix", "contrast", "prevalence_delta", "error_present"],
        ascending=[True, True, True, False, False],
    )


def error_overlap(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metadata_columns = [
        column
        for column in [
            "strain_id",
            "phenotype",
            "mlst",
            "source",
            "bioproject",
            "download_source",
            "isolation_country",
            "geographic_location",
            "contig_count",
            "genome_length",
            "n50",
        ]
        if column in predictions.columns
    ]
    for strain_id, group in predictions.groupby("strain_id", dropna=False):
        base = group.iloc[0][metadata_columns].to_dict()
        status_by_model = {
            f"{row.model_id}_status": row.prediction_status
            for row in group.itertuples(index=False)
        }
        score_by_model = {
            f"{row.model_id}_score": row.score
            for row in group.itertuples(index=False)
        }
        fp_models = sorted(group.loc[group["prediction_status"] == "FP", "model_id"].astype(str).tolist())
        fn_models = sorted(group.loc[group["prediction_status"] == "FN", "model_id"].astype(str).tolist())
        rows.append(
            {
                **base,
                "n_models": int(group["model_id"].nunique()),
                "n_fp_models": len(fp_models),
                "n_fn_models": len(fn_models),
                "fp_models": ";".join(fp_models),
                "fn_models": ";".join(fn_models),
                **status_by_model,
                **score_by_model,
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["n_fp_models", "n_fn_models", "strain_id"], ascending=[False, False, True])


def write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return ""
    display = df.copy()
    for column in display.columns:
        if pd.api.types.is_float_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.4g}")
        else:
            display[column] = display[column].fillna("").astype(str)
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = [
        "| " + " | ".join(str(value).replace("\n", " ") for value in row) + " |"
        for row in display.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def write_report(
    outdir: Path,
    metrics: pd.DataFrame,
    metadata_distribution: pd.DataFrame,
    feature_enrichment: pd.DataFrame,
    split_balance: pd.DataFrame,
    holdout_candidates: pd.DataFrame,
) -> None:
    lines = [
        "# Holdout Prediction Diagnostics",
        "",
        "This report was generated from existing prediction files only. No model was retrained.",
        "",
        "## Model Metrics",
        "",
    ]
    if metrics.empty:
        lines.append("No metrics were generated.")
    else:
        display_columns = [
            "model_id",
            "n",
            "test_R",
            "test_S",
            "exploratory",
            "auc",
            "accuracy",
            "sensitivity",
            "specificity",
            "me",
            "vme",
            "fp",
            "fn",
        ]
        lines.append(markdown_table(metrics[display_columns]))
    lines.extend(["", "## Top FP Groups", ""])
    if metadata_distribution.empty:
        lines.append("No metadata distribution was generated.")
    else:
        top_fp = metadata_distribution[metadata_distribution["FP"] > 0].copy()
        top_fp = top_fp.sort_values(["model_id", "FP", "FP_rate_among_S", "n"], ascending=[True, False, False, False])
        columns = ["model_id", "group_column", "group_value", "n", "R", "S", "FP", "FP_rate_among_S", "FN"]
        lines.append(markdown_table(top_fp[columns].head(30)) if not top_fp.empty else "No FP groups.")
    lines.extend(["", "## Candidate Leave-Group-Out Splits", ""])
    if holdout_candidates.empty:
        lines.append("No holdout candidate table was generated.")
    else:
        candidates = holdout_candidates.copy()
        columns = [
            "group_column",
            "holdout_value",
            "test_n",
            "test_R",
            "test_S",
            "train_R",
            "train_S",
            "exploratory_if_held_out",
        ]
        lines.append(markdown_table(candidates[columns].head(40)))
    lines.extend(["", "## Current Split Group Balance", ""])
    if split_balance.empty:
        lines.append("No split balance table was generated.")
    else:
        current = split_balance[split_balance["split"] == "test"].copy()
        columns = ["group_column", "group_value", "n", "R", "S", "exploratory_if_test"]
        lines.append(markdown_table(current[columns].head(40)))
    lines.extend(["", "## Top FP-Enriched Features", ""])
    if feature_enrichment.empty:
        lines.append("No feature enrichment was generated.")
    else:
        top_features = feature_enrichment[feature_enrichment["contrast"] == "FP_vs_TN_sensitive"].copy()
        columns = [
            "model_id",
            "feature_matrix",
            "feature",
            "error_present",
            "error_total",
            "correct_present",
            "correct_total",
            "prevalence_delta",
        ]
        lines.append(markdown_table(top_features[columns].head(40)) if not top_features.empty else "No FP-enriched features.")
    (outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-tsv", required=True, help="Split metadata TSV used by the model run.")
    parser.add_argument("--outdir", required=True)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        type=parse_named_path,
        help="Model spec as name=/path/to/model_dir. Directory must contain test_predictions.tsv.",
    )
    parser.add_argument(
        "--feature-matrix",
        action="append",
        default=[],
        type=parse_named_path,
        help="Optional feature matrix spec as name=/path/to/matrix.tsv for error enrichment.",
    )
    parser.add_argument(
        "--label-column",
        default="auto",
        help="R/S label column in split TSV. auto uses prediction label_column, then model_label/imipenem.",
    )
    parser.add_argument(
        "--group-column",
        action="append",
        default=[],
        help="Metadata column for error distribution. Defaults cover MLST/source/bioproject/QC source fields.",
    )
    parser.add_argument("--top-features", type=int, default=50)
    parser.add_argument("--exploratory-min-class", type=int, default=10)
    return parser.parse_args()


def resolve_label_column(requested: str, split: pd.DataFrame, model_specs: list[tuple[str, Path]]) -> str:
    if requested != "auto":
        if requested not in split.columns:
            raise ValueError(f"Requested label column is missing from split TSV: {requested}")
        return requested
    for _, model_dir in model_specs:
        predictions_path = model_dir / "test_predictions.tsv"
        if predictions_path.exists():
            predictions = read_tsv(predictions_path)
            if "label_column" in predictions.columns:
                values = [value for value in predictions["label_column"].dropna().unique() if value in split.columns]
                if values:
                    return str(values[0])
    for candidate in ["model_label", "imipenem", "ceftazidime", "cefepime", "ciprofloxacin"]:
        if candidate in split.columns and split[candidate].isin(["R", "S"]).any():
            return candidate
    raise ValueError("Could not infer label column. Pass --label-column explicitly.")


def main() -> None:
    args = parse_args()
    split_path = Path(args.split_tsv)
    outdir = Path(args.outdir)
    split = read_tsv(split_path)
    if "strain_id" not in split.columns or "split" not in split.columns:
        raise ValueError(f"{split_path} must contain strain_id and split columns.")
    label_column = resolve_label_column(args.label_column, split, args.model)

    group_columns = args.group_column or DEFAULT_GROUP_COLUMNS
    group_columns = present_group_columns(split, group_columns)

    prediction_tables = [
        load_model_predictions(model_id, model_dir, split)
        for model_id, model_dir in args.model
    ]
    predictions = pd.concat(prediction_tables, ignore_index=True)
    metrics = pd.DataFrame(
        [
            metric_row(
                model_id,
                model_dir,
                table,
                split_name="test",
                exploratory_min_class=args.exploratory_min_class,
            )
            for (model_id, model_dir), table in predictions.groupby(["model_id", "model_dir"], dropna=False)
        ]
    )
    metrics = metrics[METRIC_COLUMNS]

    false_positives = predictions[predictions["prediction_status"] == "FP"].copy()
    false_negatives = predictions[predictions["prediction_status"] == "FN"].copy()
    metadata_distribution = metadata_error_distribution(
        predictions,
        group_columns,
        args.exploratory_min_class,
    )
    split_balance = split_group_balance(split, label_column, group_columns, args.exploratory_min_class)
    holdout_candidates = holdout_group_candidates(split, label_column, group_columns, args.exploratory_min_class)
    qc_summary = qc_error_summary(predictions)
    overlap = error_overlap(predictions)
    feature_enrichment = contrast_feature_enrichment(predictions, args.feature_matrix, args.top_features)

    outdir.mkdir(parents=True, exist_ok=True)
    write_table(metrics, outdir / "model_metrics.tsv")
    write_table(false_positives, outdir / "false_positive_samples.tsv")
    write_table(false_negatives, outdir / "false_negative_samples.tsv")
    write_table(metadata_distribution, outdir / "metadata_error_distribution.tsv")
    write_table(split_balance, outdir / "split_group_balance.tsv")
    write_table(holdout_candidates, outdir / "holdout_group_candidates.tsv")
    write_table(qc_summary, outdir / "qc_error_summary.tsv")
    write_table(overlap, outdir / "error_overlap_by_sample.tsv")
    if not feature_enrichment.empty:
        write_table(feature_enrichment, outdir / "feature_error_enrichment.tsv")
    write_report(outdir, metrics, metadata_distribution, feature_enrichment, split_balance, holdout_candidates)

    print(metrics[["model_id", "n", "test_R", "test_S", "exploratory", "auc", "specificity", "me", "vme", "fp", "fn"]])
    print(f"Label column: {label_column}")
    print(f"Output: {outdir}")


if __name__ == "__main__":
    main()
