#!/usr/bin/env python3
"""Summarize metrics from multiple feature-matrix model runs.

This helper is intentionally small: it does not retrain models or interpret
coefficients.  It just normalizes the output directories created by
``train_drug_logistic.py`` so ARG-only, ARG+IS, ARG+IS-ARG, and holdout runs can
be compared in one TSV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


METRIC_COLUMNS = [
    "model_id",
    "split",
    "threshold",
    "threshold_strategy",
    "threshold_selection_mode",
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
    "nonzero_coefficients",
    "threshold_selection_enabled",
    "threshold_selection_mode_info",
    "threshold_strategy_info",
    "threshold_selection_reason",
    "model_dir",
]


def parse_model_spec(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--model must use name=/path/to/model_dir")
    name, path = value.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("Model name must not be empty.")
    return name, Path(path)


def read_model_metrics(model_id: str, model_dir: Path) -> pd.DataFrame:
    metrics_path = model_dir / "metrics.tsv"
    coeff_path = model_dir / "coefficients.tsv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics.tsv: {metrics_path}")
    if not coeff_path.exists():
        raise FileNotFoundError(f"Missing coefficients.tsv: {coeff_path}")

    metrics = pd.read_csv(metrics_path, sep="\t")
    coeff = pd.read_csv(coeff_path, sep="\t")
    threshold_info = {}
    threshold_info_path = model_dir / "threshold_info.json"
    if threshold_info_path.exists():
        threshold_info = json.loads(threshold_info_path.read_text(encoding="utf-8"))

    metrics["model_id"] = model_id
    metrics["nonzero_coefficients"] = len(coeff)
    metrics["threshold_selection_enabled"] = threshold_info.get("selection_enabled", "")
    metrics["threshold_selection_mode_info"] = threshold_info.get("selection_mode", "")
    metrics["threshold_strategy_info"] = threshold_info.get("threshold_strategy", "")
    metrics["threshold_selection_reason"] = threshold_info.get("selection_reason", "")
    metrics["model_dir"] = str(model_dir)
    for column in METRIC_COLUMNS:
        if column not in metrics.columns:
            metrics[column] = ""
    return metrics[METRIC_COLUMNS]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        type=parse_model_spec,
        help="Model spec as name=/path/to/model_dir. Repeat for multiple runs.",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    tables = [read_model_metrics(name, path) for name, path in args.model]
    out = pd.concat(tables, ignore_index=True)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False)

    test = out[out["split"] == "test"].copy()
    print(test[["model_id", "auc", "accuracy", "sensitivity", "specificity", "me", "vme", "nonzero_coefficients"]])
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
