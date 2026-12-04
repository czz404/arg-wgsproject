#!/usr/bin/env python3
"""Create an 8:2 MLST-stratified split for one drug cohort.

The original IPM run used ``imipenem`` as the label column.  CAZ/CPM/CIP
expansions use the same split logic with ``model_label`` written by
``prepare_drug_cohort.py``.  The default remains IPM-compatible.
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from wgs_project_paths import IPM_OUTPUT_DIR


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qc-tsv", required=True)
    parser.add_argument("--out", default=str(IPM_OUTPUT_DIR / "ipm_split.tsv"))
    parser.add_argument(
        "--label-column",
        default="imipenem",
        help="Column containing R/S labels. Use model_label for drug-generic cohorts.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    args = parser.parse_args()

    rows = [r for r in read_tsv(Path(args.qc_tsv)) if r.get("pass_basic_qc") == "1"]
    if not rows:
        raise ValueError(f"No rows passed basic QC in {args.qc_tsv}")
    if args.label_column not in rows[0]:
        raise ValueError(f"Label column not found in QC TSV: {args.label_column}")

    rows = [r for r in rows if r.get(args.label_column) in {"R", "S"}]
    if not rows:
        raise ValueError(f"No QC-passing rows have R/S labels in {args.label_column}")

    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (row[args.label_column], row["mlst"] or "Unknown")
        groups[key].append(row)

    rng = random.Random(args.seed)
    split_rows = []
    for _, members in sorted(groups.items()):
        rng.shuffle(members)
        if len(members) == 1:
            test_count = 0
        else:
            test_count = max(1, round(len(members) * args.test_ratio))
            if test_count >= len(members):
                test_count = len(members) - 1
        for idx, member in enumerate(members):
            row = dict(member)
            row["split"] = "test" if idx < test_count else "train"
            split_rows.append(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(split_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(split_rows)

    train = sum(1 for r in split_rows if r["split"] == "train")
    test = sum(1 for r in split_rows if r["split"] == "test")
    label_counts = {
        label: sum(1 for r in split_rows if r[args.label_column] == label)
        for label in ("R", "S")
    }
    print("Split strategy: random within phenotype and MLST strata; the same MLST can appear in both sets.")
    print(f"Train: {train}, Test: {test}")
    print(f"Label column: {args.label_column}")
    print(f"Labels: R={label_counts['R']}, S={label_counts['S']}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
