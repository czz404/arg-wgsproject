#!/usr/bin/env python3
"""Score samples with an existing L1-logistic WGS model.

The input is a feature presence matrix with one row per sample and a
``strain_id`` column.  The script aligns that matrix to the model's saved
feature list and writes per-sample scores. Incomplete or invalid rows receive
a no-call with a reason. Extra columns are ignored.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import pandas as pd


def read_tsv(path: Path) -> pd.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        header = next(csv.reader(fh, delimiter="\t"), [])
    if len(header) != len(set(header)):
        raise ValueError("The input matrix has duplicate column names.")
    return pd.read_csv(path, sep="\t", dtype=str)


def load_threshold(model_dir: Path, threshold_override: float | None) -> tuple[float, str]:
    if threshold_override is not None:
        return threshold_override, "command_line"
    threshold_info = model_dir / "threshold_info.json"
    if not threshold_info.exists():
        raise FileNotFoundError(
            f"Missing {threshold_info}; pass --threshold explicitly if the model has no threshold_info.json."
        )
    with threshold_info.open(encoding="utf-8") as fh:
        info = json.load(fh)
    return float(info["threshold"]), "threshold_info.json"


def load_model(model_dir: Path) -> tuple[object, list[str]]:
    model_path = model_dir / "logistic_l1_model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Missing model file: {model_path}")
    payload = joblib.load(model_path)
    if not isinstance(payload, dict) or "model" not in payload or "feature_columns" not in payload:
        raise ValueError(f"{model_path} does not contain expected keys: model, feature_columns")
    return payload["model"], list(payload["feature_columns"])


def write_json(obj: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, help="Directory containing logistic_l1_model.joblib.")
    parser.add_argument("--presence-tsv", required=True, help="Feature presence matrix for samples to score.")
    parser.add_argument("--out", required=True, help="Output prediction TSV.")
    parser.add_argument("--summary-json", default=None, help="Optional JSON summary path.")
    parser.add_argument("--threshold", type=float, default=None, help="Override model threshold.")
    parser.add_argument(
        "--sparse-zero", action="store_true",
        help="Use only for a verified sparse matrix where omitted model columns mean measured absence.",
    )
    parser.add_argument("--id-column", default="strain_id")
    parser.add_argument(
        "--keep-columns",
        nargs="*",
        default=["strain_id", "mlst", "bioproject", "download_source", "assembly_path"],
        help="Metadata columns to carry into the prediction TSV when present.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model_dir)
    presence_path = Path(args.presence_tsv)
    out_path = Path(args.out)

    model, feature_columns = load_model(model_dir)
    threshold, threshold_source = load_threshold(model_dir, args.threshold)
    presence = read_tsv(presence_path)
    if args.id_column not in presence.columns:
        raise ValueError(f"{presence_path} is missing id column: {args.id_column}")

    ids = presence[args.id_column]
    if ids.isna().any() or ids.str.strip().eq("").any() or ids.ne(ids.str.strip()).any() or ids.duplicated().any():
        raise ValueError("Sample IDs must be nonempty, unique and free of surrounding whitespace.")
    if not 0 <= threshold <= 1:
        raise ValueError("Decision threshold must be between 0 and 1.")
    if not feature_columns or len(set(feature_columns)) != len(feature_columns):
        raise ValueError("Model feature names must be nonempty and unique.")
    missing_features = [feature for feature in feature_columns if feature not in presence.columns]
    extra_feature_like_columns = [
        column
        for column in presence.columns
        if column not in set(args.keep_columns)
        and column != args.id_column
        and column not in feature_columns
    ]

    observed = [name for name in feature_columns if name in presence.columns]
    aligned = presence[observed].apply(pd.to_numeric, errors="coerce")
    valid_values = aligned.isin([0, 1])
    reasons = pd.Series("", index=presence.index, dtype=str)
    sparse_fill = bool(missing_features and observed and args.sparse_zero)
    if missing_features and not sparse_fill:
        reasons[:] = "missing_model_features: " + ", ".join(missing_features[:10])
    else:
        for idx in valid_values.index[~valid_values.all(axis=1)]:
            reasons.at[idx] = "invalid_or_missing_values: " + ", ".join(valid_values.columns[~valid_values.loc[idx]][:10])
    callable_rows = reasons.eq("")
    scores = pd.Series(float("nan"), index=presence.index)
    predictions = pd.Series(pd.NA, index=presence.index, dtype="Int64")
    if callable_rows.any():
        inputs = aligned.loc[callable_rows].reindex(columns=feature_columns, fill_value=0)
        scores.loc[callable_rows] = model.predict_proba(inputs.astype(int))[:, 1]
        predictions.loc[callable_rows] = scores.loc[callable_rows].ge(threshold).astype(int)

    keep_columns = [column for column in args.keep_columns if column in presence.columns]
    if args.id_column not in keep_columns:
        keep_columns.insert(0, args.id_column)
    out = presence[keep_columns].copy()
    if args.id_column != "strain_id":
        out = out.rename(columns={args.id_column: "strain_id"})
    out["score"] = scores
    out["threshold"] = threshold
    out["pred"] = predictions
    out["predicted_phenotype"] = predictions.map({1: "R", 0: "S"}).fillna("no_call")
    out["no_call_reason"] = reasons
    out["model_dir"] = str(model_dir)
    out["threshold_source"] = threshold_source

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False)

    summary = {
        "model_dir": str(model_dir),
        "presence_tsv": str(presence_path),
        "out": str(out_path),
        "n_samples": int(len(out)),
        "n_model_features": len(feature_columns),
        "n_missing_model_features_filled_zero": len(missing_features) if sparse_fill else 0,
        "n_no_call": int((~callable_rows).sum()),
        "n_extra_input_columns_ignored": len(extra_feature_like_columns),
        "threshold": threshold,
        "threshold_source": threshold_source,
        "predicted_R": int((out["pred"] == 1).sum()),
        "predicted_S": int((out["pred"] == 0).sum()),
        "missing_model_features_first20": missing_features[:20],
        "extra_input_columns_first20": extra_feature_like_columns[:20],
    }
    if args.summary_json:
        write_json(summary, Path(args.summary_json))

    print(f"Samples: {summary['n_samples']}")
    print(f"Model features: {summary['n_model_features']}")
    print(f"Missing model features filled as 0: {summary['n_missing_model_features_filled_zero']}")
    print(f"Extra input columns ignored: {summary['n_extra_input_columns_ignored']}")
    print(f"Threshold: {threshold} ({threshold_source})")
    print(f"Predicted R/S: {summary['predicted_R']} / {summary['predicted_S']}")
    print(f"No calls: {summary['n_no_call']}")
    print(f"Output: {out_path}")
    if args.summary_json:
        print(f"Summary: {args.summary_json}")


if __name__ == "__main__":
    main()
