#!/usr/bin/env python3
"""Create repeated group-CV train/test split TSVs.

The output is a directory of split TSVs plus a summary table.  Groups are kept
intact in each fold, and each fold is annotated as exploratory when test R or
test S is below the configured minimum.  This helper only creates splits; it
does not train models.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def group_label_counts(df: pd.DataFrame, group_column: str, label_column: str) -> pd.DataFrame:
    rows = []
    for group_value, group in df.groupby(group_column, dropna=False):
        rows.append(
            {
                "group_value": group_value,
                "n": int(len(group)),
                "R": int((group[label_column] == "R").sum()),
                "S": int((group[label_column] == "S").sum()),
            }
        )
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["n", "group_value"], ascending=[False, True])


def fold_cost(fold: dict[str, object], candidate: pd.Series, target_r: float, target_s: float) -> float:
    next_r = int(fold["R"]) + int(candidate["R"])
    next_s = int(fold["S"]) + int(candidate["S"])
    next_n = int(fold["n"]) + int(candidate["n"])
    return abs(next_r - target_r) + abs(next_s - target_s) + 0.01 * next_n


def assign_groups_to_folds(groups: pd.DataFrame, n_splits: int, rng: random.Random) -> list[list[str]]:
    if n_splits < 2:
        raise ValueError("--n-splits must be at least 2.")
    if len(groups) < n_splits:
        raise ValueError(f"Need at least {n_splits} groups; found {len(groups)}.")

    target_r = groups["R"].sum() / n_splits
    target_s = groups["S"].sum() / n_splits
    # Keep large groups early, but randomize same-sized groups across repeats.
    shuffled = groups.copy()
    shuffled["_tie"] = [rng.random() for _ in range(len(shuffled))]
    shuffled = shuffled.sort_values(["n", "_tie"], ascending=[False, True])

    folds = [{"groups": [], "n": 0, "R": 0, "S": 0} for _ in range(n_splits)]
    rows = list(shuffled.itertuples(index=False))
    for index, row in enumerate(rows):
        candidate = pd.Series(row._asdict())
        if index < n_splits:
            best_index = index
        else:
            best_index = min(
                range(n_splits),
                key=lambda fold_index: fold_cost(folds[fold_index], candidate, target_r, target_s),
            )
        fold = folds[best_index]
        fold["groups"].append(str(candidate["group_value"]))
        fold["n"] = int(fold["n"]) + int(candidate["n"])
        fold["R"] = int(fold["R"]) + int(candidate["R"])
        fold["S"] = int(fold["S"]) + int(candidate["S"])
    return [list(fold["groups"]) for fold in folds]


def make_split(
    df: pd.DataFrame,
    group_column: str,
    label_column: str,
    test_groups: set[str],
    repeat_index: int,
    fold_index: int,
    exploratory_min_class: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    out = df.copy()
    out[group_column] = out[group_column].fillna("NA").replace("", "NA").astype(str)
    out["split"] = out[group_column].map(lambda value: "test" if value in test_groups else "train")
    test = out[out["split"] == "test"]
    train = out[out["split"] == "train"]
    test_r = int((test[label_column] == "R").sum())
    test_s = int((test[label_column] == "S").sum())
    train_r = int((train[label_column] == "R").sum())
    train_s = int((train[label_column] == "S").sum())
    exploratory = test_r < exploratory_min_class or test_s < exploratory_min_class
    out["cv_group_column"] = group_column
    out["cv_repeat"] = str(repeat_index)
    out["cv_fold"] = str(fold_index)
    out["test_groups"] = ",".join(sorted(test_groups))
    out["test_R"] = str(test_r)
    out["test_S"] = str(test_s)
    out["test_exploratory"] = str(exploratory)
    summary = {
        "repeat": repeat_index,
        "fold": fold_index,
        "group_column": group_column,
        "test_groups": ",".join(sorted(test_groups)),
        "train_n": int(len(train)),
        "test_n": int(len(test)),
        "train_R": train_r,
        "train_S": train_s,
        "test_R": test_r,
        "test_S": test_s,
        "test_exploratory": exploratory,
        "train_has_both_classes": bool(train_r > 0 and train_s > 0),
        "test_has_both_classes": bool(test_r > 0 and test_s > 0),
    }
    return out, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-tsv", required=True, help="QC TSV or existing split TSV.")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--group-column", default="mlst")
    parser.add_argument("--label-column", default="model_label")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exploratory-min-class", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input_tsv)
    outdir = Path(args.outdir)
    df = read_tsv(input_path)
    missing = [
        column
        for column in ["strain_id", args.group_column, args.label_column]
        if column not in df.columns
    ]
    if missing:
        raise ValueError(f"{input_path} is missing columns: {', '.join(missing)}")
    df = df[df[args.label_column].isin(["R", "S"])].copy()
    if "pass_basic_qc" in df.columns:
        df = df[df["pass_basic_qc"].fillna("1") == "1"].copy()
    if df.empty:
        raise ValueError("No QC-passing R/S rows remained after filtering.")
    df[args.group_column] = df[args.group_column].fillna("NA").replace("", "NA").astype(str)
    groups = group_label_counts(df, args.group_column, args.label_column)

    summary_rows = []
    for repeat_index in range(1, args.repeats + 1):
        rng = random.Random(args.seed + repeat_index - 1)
        folds = assign_groups_to_folds(groups, args.n_splits, rng)
        for fold_index, test_group_list in enumerate(folds, start=1):
            test_groups = set(test_group_list)
            split, summary = make_split(
                df,
                args.group_column,
                args.label_column,
                test_groups,
                repeat_index,
                fold_index,
                args.exploratory_min_class,
            )
            split_path = outdir / f"repeat{repeat_index:02d}_fold{fold_index:02d}.tsv"
            write_tsv(split, split_path)
            summary["split_tsv"] = str(split_path)
            summary_rows.append(summary)

    summary = pd.DataFrame(summary_rows)
    summary_path = outdir / "summary.tsv"
    write_tsv(summary, summary_path)
    print(
        summary[
            [
                "repeat",
                "fold",
                "test_n",
                "test_R",
                "test_S",
                "test_exploratory",
                "test_groups",
            ]
        ].to_string(index=False)
    )
    print(f"Output: {outdir}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
