#!/usr/bin/env python3
"""Create a split TSV with selected MLST values held out as test."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_mlst_values(values: list[str]) -> set[str]:
    out: set[str] = set()
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if part:
                out.add(part)
    if not out:
        raise ValueError("At least one MLST value must be supplied.")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Input split TSV.")
    parser.add_argument("--mlst", action="append", required=True, help="MLST value to hold out; can repeat or comma-separate.")
    parser.add_argument("--out", required=True, help="Output split TSV.")
    parser.add_argument("--mlst-column", default="mlst")
    parser.add_argument("--label-column", default="model_label")
    args = parser.parse_args()

    table = pd.read_csv(args.input, sep="\t", dtype=str)
    for column in ["strain_id", args.mlst_column, args.label_column]:
        if column not in table.columns:
            raise ValueError(f"{args.input} is missing required column: {column}")

    held_out = parse_mlst_values(args.mlst)
    out = table.copy()
    out["split"] = out[args.mlst_column].astype(str).isin(held_out).map({True: "test", False: "train"})

    train = out[out["split"] == "train"]
    test = out[out["split"] == "test"]
    if train.empty or test.empty:
        raise ValueError("Both train and test splits must contain samples.")
    train_labels = set(train[args.label_column].dropna())
    test_labels = set(test[args.label_column].dropna())
    if not {"R", "S"}.issubset(train_labels) or not {"R", "S"}.issubset(test_labels):
        raise ValueError(
            "Both train and test splits must contain R and S labels. "
            f"train={sorted(train_labels)}, test={sorted(test_labels)}"
        )

    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, sep="\t", index=False)

    summary = (
        out.groupby(["split", args.label_column], dropna=False)
        .size()
        .reset_index(name="n")
        .sort_values(["split", args.label_column])
    )
    print(f"Wrote {path}")
    print(f"Held-out MLST values: {','.join(sorted(held_out))}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
