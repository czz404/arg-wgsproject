#!/usr/bin/env python3
"""Summarize one drug ARG baseline run and extract test-set errors.

This is a lightweight server-side helper for A. baumannii WGS drug runs.
It reads the already generated QC/split/presence/model outputs and writes:

  - run_summary.json
  - models/logistic_ipm/error_samples.tsv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from wgs_project_paths import IPM_OUTPUT_DIR


FIXED_PRESENCE_COLUMNS = {
    "strain_id",
    "model_drug",
    "model_label",
    "imipenem",
    "ceftazidime",
    "cefepime",
    "ciprofloxacin",
    "mlst",
    "download_source",
    "assembly_path",
}


def read_tsv(path: Path, required: bool = True) -> pd.DataFrame:
    if not path.exists():
        if required:
            raise FileNotFoundError(f"Required file does not exist: {path}")
        return pd.DataFrame()
    return pd.read_csv(path, sep="\t", dtype=str)


def value_counts(series: pd.Series) -> dict[str, int]:
    return {str(k): int(v) for k, v in series.value_counts(dropna=False).items()}


def nested_counts(df: pd.DataFrame, columns: list[str]) -> dict[str, int]:
    if df.empty or any(column not in df.columns for column in columns):
        return {}
    counts = df.groupby(columns, dropna=False).size()
    out: dict[str, int] = {}
    for key, value in counts.items():
        if not isinstance(key, tuple):
            key = (key,)
        out["|".join(str(part) for part in key)] = int(value)
    return out


def records(df: pd.DataFrame, limit: int | None = None) -> list[dict[str, Any]]:
    if limit is not None:
        df = df.head(limit)
    df = df.loc[:, ~df.columns.duplicated()].copy()
    return json.loads(df.to_json(orient="records"))


def numeric_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def feature_columns(presence: pd.DataFrame) -> list[str]:
    return [column for column in presence.columns if column not in FIXED_PRESENCE_COLUMNS]


def unique_in_order(columns: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for column in columns:
        if column in seen:
            continue
        seen.add(column)
        unique.append(column)
    return unique


def build_error_samples(predictions: pd.DataFrame, split: pd.DataFrame, label_column: str) -> pd.DataFrame:
    pred = numeric_columns(predictions, ["label", "pred", "score"])
    metadata_columns = [
        "strain_id",
        "model_drug",
        "model_label",
        label_column,
        "imipenem",
        "ceftazidime",
        "cefepime",
        "ciprofloxacin",
        "mlst",
        "download_source",
        "assembly_path",
        "contig_count",
        "genome_length",
        "n50",
        "split",
    ]
    metadata_columns = unique_in_order(metadata_columns)
    available_metadata = [column for column in metadata_columns if column in split.columns]
    merged = pred.merge(split[available_metadata], on="strain_id", how="left")
    merged["error_type"] = ""
    merged.loc[(merged["label"] == 0) & (merged["pred"] == 1), "error_type"] = "FP"
    merged.loc[(merged["label"] == 1) & (merged["pred"] == 0), "error_type"] = "FN"
    errors = merged[merged["error_type"] != ""].copy()
    if not errors.empty:
        errors = errors.sort_values(["error_type", "score", "strain_id"])
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default=str(IPM_OUTPUT_DIR), help="IPM output directory.")
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Model output directory. Default: <outdir>/models/logistic_ipm.",
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Output JSON path. Default: <outdir>/run_summary.json.",
    )
    parser.add_argument(
        "--error-samples",
        default=None,
        help="Output error TSV path. Default: <model-dir>/error_samples.tsv.",
    )
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument(
        "--label-column",
        default="imipenem",
        help="Column containing R/S labels. Use model_label for drug-generic cohorts.",
    )
    parser.add_argument("--selected", default=None, help="Selected cohort TSV. Default: selected_ipm.tsv or selected_drug.tsv.")
    parser.add_argument(
        "--selected-dedup",
        default=None,
        help="Deduplicated selected cohort TSV. Default: selected_ipm.dedup.tsv or selected_drug.dedup.tsv.",
    )
    parser.add_argument("--split-tsv", default=None, help="Split TSV. Default: ipm_split.tsv or drug_split.tsv.")
    parser.add_argument(
        "--presence-tsv",
        default=None,
        help="Presence matrix TSV. Default: ipm_arg_presence.tsv or drug_arg_presence.tsv.",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    model_dir = Path(args.model_dir) if args.model_dir else outdir / "models" / "logistic_ipm"
    summary_json = Path(args.summary_json) if args.summary_json else outdir / "run_summary.json"
    error_samples_path = (
        Path(args.error_samples) if args.error_samples else model_dir / "error_samples.tsv"
    )

    selected_path = Path(args.selected) if args.selected else outdir / "selected_ipm.tsv"
    selected_dedup_path = (
        Path(args.selected_dedup) if args.selected_dedup else outdir / "selected_ipm.dedup.tsv"
    )
    if not selected_path.exists() and (outdir / "selected_drug.tsv").exists():
        selected_path = outdir / "selected_drug.tsv"
    if not selected_dedup_path.exists() and (outdir / "selected_drug.dedup.tsv").exists():
        selected_dedup_path = outdir / "selected_drug.dedup.tsv"
    split_path = Path(args.split_tsv) if args.split_tsv else outdir / "ipm_split.tsv"
    if not split_path.exists() and (outdir / "drug_split.tsv").exists():
        split_path = outdir / "drug_split.tsv"
    presence_path = Path(args.presence_tsv) if args.presence_tsv else outdir / "ipm_arg_presence.tsv"
    if not presence_path.exists() and (outdir / "drug_arg_presence.tsv").exists():
        presence_path = outdir / "drug_arg_presence.tsv"

    selected = read_tsv(selected_path, required=False)
    selected_dedup = read_tsv(selected_dedup_path, required=False)
    qc = read_tsv(outdir / "qc_basic.tsv")
    split = read_tsv(split_path)
    presence = read_tsv(presence_path)
    metrics = read_tsv(model_dir / "metrics.tsv")
    coefficients = read_tsv(model_dir / "coefficients.tsv")
    predictions = read_tsv(model_dir / "test_predictions.tsv")

    coefficients = numeric_columns(coefficients, ["coefficient", "abs_coefficient"])
    metrics_numeric_columns = [
        "n",
        "positives",
        "auc",
        "accuracy",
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
    metrics = numeric_columns(metrics, metrics_numeric_columns)

    features = feature_columns(presence)
    errors = build_error_samples(predictions, split, args.label_column)
    error_samples_path.parent.mkdir(parents=True, exist_ok=True)
    errors.to_csv(error_samples_path, sep="\t", index=False)

    duplicate_ids: list[str] = []
    if not selected.empty and "strain_id" in selected.columns:
        duplicated = selected.loc[selected["strain_id"].duplicated(), "strain_id"]
        duplicate_ids = sorted(set(str(value) for value in duplicated))

    missing_assemblies = []
    if "assembly_found" in qc.columns:
        missing_assemblies = records(qc[qc["assembly_found"] != "1"])

    summary: dict[str, Any] = {
        "paths": {
            "outdir": str(outdir),
            "model_dir": str(model_dir),
            "summary_json": str(summary_json),
            "error_samples": str(error_samples_path),
            "selected": str(selected_path),
            "selected_dedup": str(selected_dedup_path),
            "split": str(split_path),
            "presence": str(presence_path),
        },
        "label_column": args.label_column,
        "cohort": {
            "selected_rows": int(len(selected)) if not selected.empty else None,
            "selected_dedup_rows": int(len(selected_dedup)) if not selected_dedup.empty else None,
            "duplicate_strain_ids": duplicate_ids,
            "selected_label_counts": value_counts(selected[args.label_column])
            if args.label_column in selected.columns
            else {},
            "selected_source_counts": value_counts(selected["download_source"])
            if "download_source" in selected.columns
            else {},
        },
        "qc": {
            "rows": int(len(qc)),
            "assembly_found_counts": value_counts(qc["assembly_found"])
            if "assembly_found" in qc.columns
            else {},
            "pass_basic_qc_counts": value_counts(qc["pass_basic_qc"])
            if "pass_basic_qc" in qc.columns
            else {},
            "missing_assemblies": missing_assemblies,
        },
        "split": {
            "rows": int(len(split)),
            "split_counts": value_counts(split["split"]) if "split" in split.columns else {},
            "label_counts": value_counts(split[args.label_column]) if args.label_column in split.columns else {},
            "split_label_counts": nested_counts(split, ["split", args.label_column]),
            "source_counts": value_counts(split["download_source"])
            if "download_source" in split.columns
            else {},
        },
        "presence_matrix": {
            "samples": int(len(presence)),
            "features": int(len(features)),
            "label_counts": value_counts(presence[args.label_column])
            if args.label_column in presence.columns
            else {},
            "source_counts": value_counts(presence["download_source"])
            if "download_source" in presence.columns
            else {},
        },
        "model": {
            "metrics": records(metrics),
            "nonzero_coefficients": int(len(coefficients)),
            "top_positive_features": records(
                coefficients.sort_values("coefficient", ascending=False), args.top_n
            ),
            "top_negative_features": records(
                coefficients.sort_values("coefficient", ascending=True), args.top_n
            ),
            "test_prediction_rows": int(len(predictions)),
            "error_counts": value_counts(errors["error_type"]) if not errors.empty else {},
            "error_samples": records(errors),
        },
    }

    summary_json.parent.mkdir(parents=True, exist_ok=True)
    with summary_json.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(f"Summary JSON: {summary_json}")
    print(f"Error samples TSV: {error_samples_path}")
    print(f"Presence samples: {len(presence)}")
    print(f"Presence features: {len(features)}")
    print(f"Nonzero coefficients: {len(coefficients)}")
    print(f"Error samples: {len(errors)}")


if __name__ == "__main__":
    main()
