#!/usr/bin/env python3
"""
Prepare the minimum IPM cohort for the A. baumannii WGS replication.

Outputs:
  - all public IPM R/S samples
  - a balanced selected cohort (default: 500)
  - a strain_id-deduplicated selected cohort for modeling
  - duplicate strain_id records for audit
  - NCBI accession list
  - BV-BRC genome-id list
  - a JSON summary
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from openpyxl import load_workbook

from wgs_project_paths import DEFAULT_SUPPLEMENT_XLSX, IPM_OUTPUT_DIR

PUBLIC_SOURCE = "public"
VALID_BINARY_LABELS = {"R", "S"}


def normalize_strain_id(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        # BV-BRC/PATRIC genome IDs in the supplement are often stored by Excel
        # as numeric cells such as 470.1749 or 1310555.3.  The generic "g"
        # formatter rounds to 6 significant digits and may emit scientific
        # notation, both of which corrupt genome IDs.
        return format(Decimal(str(value)), "f").rstrip("0").rstrip(".")
    return str(value).strip()


def source_type(strain_id: str) -> str:
    if strain_id.startswith(("GCA_", "GCF_")):
        return "ncbi"
    return "bvbrc"


def read_rows(xlsx_path: Path) -> list[dict[str, str]]:
    """Read the main isolate metadata sheet from the JCM supplement."""
    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    ws = wb["Supplementary Table 1"]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(x) if x is not None else "" for x in rows[1]]
    out: list[dict[str, str]] = []
    for row in rows[2:]:
        if not any(v is not None for v in row):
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
    """Keep the first selected row per strain_id and audit duplicate rows.

    Downstream matrices use strain_id as the sample key.  Keeping duplicate
    strain IDs would collapse rows during merges and silently corrupt train/test
    accounting, so the modeling metadata is explicitly deduplicated here.
    """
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


def select_balanced(rows: list[dict[str, str]], target_size: int) -> list[dict[str, str]]:
    """Select a deterministic R/S-balanced cohort, preferring NCBI assemblies."""
    half = target_size // 2
    label_targets = {"R": half, "S": half}
    if target_size % 2 == 1:
        label_targets["R"] += 1

    selected: list[dict[str, str]] = []
    for label in ("R", "S"):
        candidates = [r for r in rows if r["imipenem"] == label]
        candidates.sort(
            key=lambda r: (
                0 if r["download_source"] == "ncbi" else 1,
                r["bioproject"],
                r["strain_id"],
            )
        )
        take = min(label_targets[label], len(candidates))
        selected.extend(candidates[:take])

    # Fill any remainder if one label is short.
    if len(selected) < target_size:
        remaining = [r for r in rows if r not in selected]
        remaining.sort(
            key=lambda r: (
                0 if r["download_source"] == "ncbi" else 1,
                r["imipenem"],
                r["bioproject"],
                r["strain_id"],
            )
        )
        selected.extend(remaining[: target_size - len(selected)])

    selected.sort(key=lambda r: (r["imipenem"], r["download_source"], r["strain_id"]))
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", default=str(DEFAULT_SUPPLEMENT_XLSX))
    parser.add_argument("--target-size", type=int, default=500)
    parser.add_argument("--outdir", default=str(IPM_OUTPUT_DIR))
    args = parser.parse_args()

    rows = read_rows(Path(args.xlsx))
    public_ipm = [
        r
        for r in rows
        if r["source"] == PUBLIC_SOURCE and r["imipenem"] in VALID_BINARY_LABELS
    ]
    if len(public_ipm) < args.target_size:
        raise ValueError(
            f"Requested {args.target_size} IPM samples but only found {len(public_ipm)}."
        )
    selected = select_balanced(public_ipm, args.target_size)

    outdir = Path(args.outdir)
    write_tsv(outdir / "all_public_ipm.tsv", public_ipm)
    write_tsv(outdir / "selected_ipm.tsv", selected)
    selected_dedup, duplicate_rows = deduplicate_by_strain_id(selected)
    write_tsv(outdir / "selected_ipm.dedup.tsv", selected_dedup)
    if duplicate_rows:
        write_tsv(outdir / "duplicate_strain_ids.tsv", duplicate_rows)

    ncbi = [r["strain_id"] for r in selected if r["download_source"] == "ncbi"]
    bvbrc = [r["strain_id"] for r in selected if r["download_source"] == "bvbrc"]
    ncbi_unique = [r["strain_id"] for r in selected_dedup if r["download_source"] == "ncbi"]
    bvbrc_unique = [r["strain_id"] for r in selected_dedup if r["download_source"] == "bvbrc"]
    write_list(outdir / "ncbi_accessions.txt", ncbi)
    write_list(outdir / "bvbrc_genome_ids.txt", bvbrc)
    write_list(outdir / "ncbi_accessions.unique.txt", ncbi_unique)
    write_list(outdir / "bvbrc_genome_ids.unique.txt", bvbrc_unique)

    summary = {
        "xlsx": args.xlsx,
        "target_size": args.target_size,
        "public_ipm_total": len(public_ipm),
        "public_ipm_label_counts": Counter(r["imipenem"] for r in public_ipm),
        "selected_total": len(selected),
        "selected_label_counts": Counter(r["imipenem"] for r in selected),
        "selected_download_source_counts": Counter(r["download_source"] for r in selected),
        "selected_unique_total": len(selected_dedup),
        "duplicate_strain_id_count": len(duplicate_rows),
        "duplicate_strain_ids": sorted({r["strain_id"] for r in duplicate_rows}),
        "selected_unique_label_counts": Counter(r["imipenem"] for r in selected_dedup),
        "selected_unique_download_source_counts": Counter(
            r["download_source"] for r in selected_dedup
        ),
    }
    with (outdir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
