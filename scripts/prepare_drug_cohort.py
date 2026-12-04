#!/usr/bin/env python3
"""Prepare a balanced public R/S cohort for one A. baumannii antibiotic.

This is the drug-generic successor to ``prepare_ipm_cohort.py``.  It is meant
for expanding the current IPM-only workflow to CAZ/CPM/CIP while preserving the
same metadata and download-list contracts used by the existing download, QC,
BLAST, and modeling scripts.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from openpyxl import load_workbook

from wgs_project_paths import DEFAULT_SUPPLEMENT_XLSX, OUTPUT_DIR


PUBLIC_SOURCE = "public"
VALID_BINARY_LABELS = {"R", "S"}
DRUG_COLUMNS = {
    "ipm": "imipenem",
    "imipenem": "imipenem",
    "caz": "ceftazidime",
    "ceftazidime": "ceftazidime",
    "cpm": "cefepime",
    "cefepime": "cefepime",
    "cip": "ciprofloxacin",
    "ciprofloxacin": "ciprofloxacin",
}


def normalize_drug(value: str) -> str:
    key = value.strip().lower()
    if key not in DRUG_COLUMNS:
        allowed = ", ".join(sorted(DRUG_COLUMNS))
        raise ValueError(f"Unsupported drug '{value}'. Allowed values: {allowed}")
    return DRUG_COLUMNS[key]


def drug_code(drug_column: str) -> str:
    return {
        "imipenem": "ipm",
        "ceftazidime": "caz",
        "cefepime": "cpm",
        "ciprofloxacin": "cip",
    }[drug_column]


def normalize_strain_id(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return format(Decimal(str(value)), "f").rstrip("0").rstrip(".")
    return str(value).strip()


def source_type(strain_id: str) -> str:
    if strain_id.startswith(("GCA_", "GCF_")):
        return "ncbi"
    return "bvbrc"


def read_rows(xlsx_path: Path) -> list[dict[str, str]]:
    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb["Supplementary Table 1"]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(x) if x is not None else "" for x in rows[1]]
    out: list[dict[str, str]] = []
    for row in rows[2:]:
        if not any(value is not None for value in row):
            continue
        rec = {header[i]: row[i] for i in range(len(header))}
        strain_id = normalize_strain_id(rec["Strain ID"])
        if not strain_id:
            continue
        out.append(
            {
                "strain_id": strain_id,
                "train_test_label": str(rec["Tr/Te"] or ""),
                "mlst": str(rec["MLST"] or ""),
                "source": str(rec["Source"] or ""),
                "biosample": str(rec["Biosample"] or ""),
                "bioproject": str(rec["Bioproject"] or ""),
                "imipenem": str(rec["imipenem"] or ""),
                "ceftazidime": str(rec["ceftazidime"] or ""),
                "cefepime": str(rec["cefepime"] or ""),
                "ciprofloxacin": str(rec["ciprofloxacin"] or ""),
                "isolation_country": str(rec["Isolation_country"] or ""),
                "geographic_location": str(rec["Geographic_location"] or ""),
                "download_source": source_type(strain_id),
            }
        )
    return out


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_list(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for value in values:
            fh.write(f"{value}\n")


def deduplicate_by_strain_id(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    seen = set()
    deduped: list[dict[str, str]] = []
    duplicates: list[dict[str, str]] = []
    for row in rows:
        strain_id = row["strain_id"]
        if strain_id in seen:
            duplicates.append(row)
            continue
        seen.add(strain_id)
        deduped.append(row)
    return deduped, duplicates


def select_balanced(rows: list[dict[str, str]], label_column: str, target_size: int) -> list[dict[str, str]]:
    half = target_size // 2
    label_targets = {"R": half, "S": half}
    if target_size % 2 == 1:
        label_targets["R"] += 1

    selected: list[dict[str, str]] = []
    for label in ("R", "S"):
        candidates = [row for row in rows if row[label_column] == label]
        candidates.sort(
            key=lambda row: (
                0 if row["download_source"] == "ncbi" else 1,
                row["bioproject"],
                row["strain_id"],
            )
        )
        selected.extend(candidates[: min(label_targets[label], len(candidates))])

    if len(selected) < target_size:
        remaining = [row for row in rows if row not in selected]
        remaining.sort(
            key=lambda row: (
                0 if row["download_source"] == "ncbi" else 1,
                row[label_column],
                row["bioproject"],
                row["strain_id"],
            )
        )
        selected.extend(remaining[: target_size - len(selected)])

    selected.sort(key=lambda row: (row[label_column], row["download_source"], row["strain_id"]))
    return selected


def add_model_label(rows: list[dict[str, str]], drug_column: str) -> list[dict[str, str]]:
    out = []
    for row in rows:
        rec = dict(row)
        rec["model_drug"] = drug_column
        rec["model_label"] = rec[drug_column]
        out.append(rec)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", default=str(DEFAULT_SUPPLEMENT_XLSX))
    parser.add_argument("--drug", required=True, help="ipm/imipenem, caz/ceftazidime, cpm/cefepime, or cip/ciprofloxacin")
    parser.add_argument("--target-size", type=int, default=500)
    parser.add_argument(
        "--outdir",
        default=None,
        help="Default: output/<drug_code>_minimal.",
    )
    args = parser.parse_args()

    drug_column = normalize_drug(args.drug)
    code = drug_code(drug_column)
    outdir = Path(args.outdir) if args.outdir else OUTPUT_DIR / f"{code}_minimal"

    rows = read_rows(Path(args.xlsx))
    public_drug = [
        row
        for row in rows
        if row["source"] == PUBLIC_SOURCE and row[drug_column] in VALID_BINARY_LABELS
    ]
    if len(public_drug) < args.target_size:
        raise ValueError(
            f"Requested {args.target_size} {drug_column} samples but only found {len(public_drug)}."
        )

    selected = add_model_label(select_balanced(public_drug, drug_column, args.target_size), drug_column)
    all_public = add_model_label(public_drug, drug_column)
    selected_dedup, duplicate_rows = deduplicate_by_strain_id(selected)

    write_tsv(outdir / f"all_public_{code}.tsv", all_public)
    write_tsv(outdir / f"selected_{code}.tsv", selected)
    write_tsv(outdir / f"selected_{code}.dedup.tsv", selected_dedup)
    # Generic filenames make downstream commands drug-agnostic.
    write_tsv(outdir / "selected_drug.tsv", selected)
    write_tsv(outdir / "selected_drug.dedup.tsv", selected_dedup)
    if duplicate_rows:
        write_tsv(outdir / f"duplicate_{code}_strain_ids.tsv", duplicate_rows)
        write_tsv(outdir / "duplicate_strain_ids.tsv", duplicate_rows)

    ncbi = [row["strain_id"] for row in selected if row["download_source"] == "ncbi"]
    bvbrc = [row["strain_id"] for row in selected if row["download_source"] == "bvbrc"]
    ncbi_unique = [row["strain_id"] for row in selected_dedup if row["download_source"] == "ncbi"]
    bvbrc_unique = [row["strain_id"] for row in selected_dedup if row["download_source"] == "bvbrc"]
    write_list(outdir / "ncbi_accessions.txt", ncbi)
    write_list(outdir / "bvbrc_genome_ids.txt", bvbrc)
    write_list(outdir / "ncbi_accessions.unique.txt", ncbi_unique)
    write_list(outdir / "bvbrc_genome_ids.unique.txt", bvbrc_unique)

    summary = {
        "xlsx": args.xlsx,
        "drug": drug_column,
        "drug_code": code,
        "target_size": args.target_size,
        "public_drug_total": len(public_drug),
        "public_drug_label_counts": Counter(row[drug_column] for row in public_drug),
        "selected_total": len(selected),
        "selected_label_counts": Counter(row[drug_column] for row in selected),
        "selected_download_source_counts": Counter(row["download_source"] for row in selected),
        "selected_unique_total": len(selected_dedup),
        "duplicate_strain_id_count": len(duplicate_rows),
        "duplicate_strain_ids": sorted({row["strain_id"] for row in duplicate_rows}),
        "selected_unique_label_counts": Counter(row[drug_column] for row in selected_dedup),
        "selected_unique_download_source_counts": Counter(row["download_source"] for row in selected_dedup),
    }
    with (outdir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
