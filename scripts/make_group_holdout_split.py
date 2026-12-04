#!/usr/bin/env python3
"""Create a group-holdout split for clone/source shortcut checks.

Use this after basic QC when a standard MLST-stratified random split already
looks strong and you need a stricter validation.  For example, holding out
``mlst=2`` tests whether the model still works when the dominant clone is never
seen during training.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def label_counts(rows: list[dict[str, str]], label_column: str) -> Counter[tuple[str, str]]:
    return Counter((row["split"], row[label_column]) for row in rows)


def validate_labels(rows: list[dict[str, str]], label_column: str, allow_exploratory: bool) -> None:
    for split_name in ["train", "test"]:
        labels = {row[label_column] for row in rows if row["split"] == split_name}
        if labels != {"R", "S"} and not allow_exploratory:
            raise ValueError(
                f"{split_name} split must contain both R and S labels; got {sorted(labels)}. "
                "Pass --allow-exploratory to write the split anyway."
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-tsv", required=True, help="QC TSV or existing split TSV.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--group-column", default="mlst")
    parser.add_argument(
        "--holdout-value",
        action="append",
        required=True,
        help="Group value to place in test. Repeat for multiple held-out groups.",
    )
    parser.add_argument(
        "--label-column",
        default="model_label",
        help="Column containing R/S labels; use imipenem for the original IPM split.",
    )
    parser.add_argument(
        "--exploratory-min-class",
        type=int,
        default=10,
        help="Mark the split exploratory when test R or test S is below this count.",
    )
    parser.add_argument(
        "--allow-exploratory",
        action="store_true",
        help="Write splits even when train/test lacks both classes or test class counts are small.",
    )
    args = parser.parse_args()

    rows = read_tsv(Path(args.input_tsv))
    if not rows:
        raise ValueError(f"No rows found in {args.input_tsv}")
    missing = [
        column
        for column in [args.group_column, args.label_column, "strain_id"]
        if column not in rows[0]
    ]
    if missing:
        raise ValueError(f"Input TSV is missing columns: {', '.join(missing)}")

    holdout_values = set(args.holdout_value)
    split_rows = []
    for row in rows:
        if row.get("pass_basic_qc", "1") != "1" or row.get(args.label_column) not in {"R", "S"}:
            continue
        out = dict(row)
        out["split"] = "test" if out.get(args.group_column, "") in holdout_values else "train"
        split_rows.append(out)
    if not split_rows:
        raise ValueError("No QC-passing R/S rows remained after filtering.")

    train_count = sum(row["split"] == "train" for row in split_rows)
    test_count = sum(row["split"] == "test" for row in split_rows)
    if train_count == 0 or test_count == 0:
        raise ValueError(f"Both train and test must be non-empty; got train={train_count}, test={test_count}.")
    counts = label_counts(split_rows, args.label_column)
    test_r = counts[("test", "R")]
    test_s = counts[("test", "S")]
    train_r = counts[("train", "R")]
    train_s = counts[("train", "S")]
    test_exploratory = test_r < args.exploratory_min_class or test_s < args.exploratory_min_class
    if test_exploratory and not args.allow_exploratory:
        raise ValueError(
            f"Exploratory split: test R={test_r}, test S={test_s}, "
            f"minimum class count={args.exploratory_min_class}. "
            "Pass --allow-exploratory to write the split anyway."
        )
    validate_labels(split_rows, args.label_column, args.allow_exploratory)

    holdout_values_string = ",".join(sorted(holdout_values))
    for row in split_rows:
        row["holdout_group_column"] = args.group_column
        row["holdout_values"] = holdout_values_string
        row["test_R"] = str(test_r)
        row["test_S"] = str(test_s)
        row["test_exploratory"] = str(test_exploratory)

    write_tsv(Path(args.out), split_rows)
    print(f"Group column: {args.group_column}")
    print(f"Holdout values: {holdout_values_string}")
    print(f"Train rows: {train_count}")
    print(f"Test rows: {test_count}")
    print(f"Train labels: R={train_r}, S={train_s}")
    print(f"Test labels: R={test_r}, S={test_s}")
    print(f"Test exploratory: {test_exploratory}")
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
