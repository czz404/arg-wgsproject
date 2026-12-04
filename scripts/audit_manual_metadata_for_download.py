#!/usr/bin/env python3
"""Audit a manual species-drug metadata TSV before download.

This check is intentionally lightweight.  It validates the hand-curated or
paper-derived ``selected_drug.manual.tsv`` before it is converted into NCBI and
BV-BRC download lists.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path


VALID_LABELS = {"R", "S"}
NCBI_RE = re.compile(r"^GC[AF]_\d+\.\d+$")
BV_BRC_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._-]*$")


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"Input TSV has no header: {path}")
        missing = [column for column in ["strain_id", "model_label"] if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(missing)}")
        return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def infer_source(strain_id: str) -> str:
    if NCBI_RE.match(strain_id):
        return "ncbi"
    if BV_BRC_RE.match(strain_id):
        return "bvbrc"
    return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-tsv", required=True)
    parser.add_argument("--expected-species-latin", default="")
    parser.add_argument("--min-label-count", type=int, default=100)
    args = parser.parse_args()

    rows = read_tsv(Path(args.input_tsv))
    issues: list[str] = []
    warnings: list[str] = []

    if not rows:
        issues.append("metadata table has no data rows")

    labels = Counter()
    sources = Counter()
    strain_ids = []
    for line_no, row in enumerate(rows, start=2):
        strain_id = row.get("strain_id", "")
        model_label = row.get("model_label", "").upper()
        if not strain_id:
            issues.append(f"line {line_no}: empty strain_id")
            continue
        strain_ids.append(strain_id)
        if model_label not in VALID_LABELS:
            issues.append(f"line {line_no}: model_label must be R or S, got {model_label!r}")
        else:
            labels[model_label] += 1
        source = (row.get("download_source", "") or infer_source(strain_id)).lower()
        sources[source] += 1
        if source == "ncbi" and not NCBI_RE.match(strain_id):
            issues.append(f"line {line_no}: download_source=ncbi but strain_id is not GCA_/GCF_: {strain_id}")
        if source == "bvbrc" and not BV_BRC_RE.match(strain_id):
            issues.append(f"line {line_no}: download_source=bvbrc but strain_id is not BV-BRC genome id: {strain_id}")
        if source not in {"ncbi", "bvbrc"}:
            warnings.append(f"line {line_no}: download source could not be inferred for {strain_id}")

        if args.expected_species_latin:
            species_text = " ".join([row.get("species", ""), row.get("species_latin", "")]).lower()
            if args.expected_species_latin.lower() not in species_text:
                issues.append(
                    f"line {line_no}: species fields do not contain expected Latin name "
                    f"{args.expected_species_latin!r}"
                )

    duplicate_ids = sorted([strain_id for strain_id, count in Counter(strain_ids).items() if count > 1])
    if duplicate_ids:
        warnings.append(f"duplicate strain_id count before deduplication: {len(duplicate_ids)}")

    for label in ["R", "S"]:
        if labels[label] < args.min_label_count:
            warnings.append(
                f"{label} count {labels[label]} is below recommended --min-label-count={args.min_label_count}"
            )

    summary = {
        "input_tsv": args.input_tsv,
        "rows": len(rows),
        "label_counts": dict(labels),
        "download_source_counts": dict(sources),
        "duplicate_strain_ids": len(duplicate_ids),
        "issues": issues,
        "warnings": warnings,
        "usable_for_next_step": not issues and labels["R"] > 0 and labels["S"] > 0,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if summary["usable_for_next_step"]:
        print("AUDIT_PASS")
    else:
        print("AUDIT_FAIL")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
