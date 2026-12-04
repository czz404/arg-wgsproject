#!/usr/bin/env python3
"""Build ECC imipenem metadata from the Table S2 paper supplement.

This parser reads the supplementary workbook for:

    Rapid prediction of antibiotic resistance in Enterobacter cloacae complex
    using whole-genome and metagenomic sequencing

and emits the download-prep manual metadata TSV expected by
``scripts/prepare_manual_download_task_inputs.py``.

Primary modeling rule:

- use imipenem R/S as the primary label
- exclude imipenem I / NA / blank / missing
- keep meropenem as an audit-only robustness/concordance field

Outputs:

- selected manual metadata TSV for the server download-prep step
- audit directory with selected, excluded, duplicate, and concordance tables
- summary JSON with label counts and concordance counts
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from wgs_project_paths import REPO_DIR, TMP_DIR


DEFAULT_XLSX = REPO_DIR / "paper" / (
    "Rapid prediction of antibiotic resistance in Enterobacter cloacae complex "
    "using whole-genome and metagenomic sequencing/msystems.00584-25-s0002.xlsx"
)
DEFAULT_TASK_ID = "ecloacae_complex_carbapenem_public"
DEFAULT_OUT_TSV = TMP_DIR / "ecloacae_complex_carbapenem_public.selected_drug.manual.tsv"
DEFAULT_AUDIT_DIR = TMP_DIR / "ecloacae_complex_carbapenem_public_metadata_audit"
DEFAULT_SHEET_NAME = "Table S2"
DEFAULT_SPECIES = "Enterobacter cloacae complex"
DEFAULT_MODEL_DRUG = "imipenem"
DEFAULT_DRUG_SCOPE = "carbapenem"
DEFAULT_AST_SOURCE = "msystems.00584-25-s0002.xlsx Table S2"

VALID_PRIMARY_LABELS = {"R", "S"}
VALID_AUDIT_LABELS = {"R", "S", "I", "NA"}
VALID_NCBI_PREFIX = ("GCA_", "GCF_")
NCBI_RE = re.compile(r"^GC[AF]_\d+\.\d+$")

OUTPUT_COLUMNS = [
    "strain_id",
    "species",
    "species_latin",
    "drug_scope",
    "model_drug",
    "model_label",
    "label_rule",
    "ast_source",
    "source",
    "culture",
    "ani",
    "mlst",
    "geographic_location",
    "collection_time",
    "isolation_source",
    "imipenem",
    "meropenem",
    "ipm_mem_pair_status",
    "ipm_mem_concordance",
    "download_source",
]

AUDIT_COLUMNS = OUTPUT_COLUMNS + ["exclude_reason", "sheet_row"]


def normalize_strain_id(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return format(Decimal(str(value)), "f").rstrip("0").rstrip(".")
    return str(value).strip()


def normalize_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return format(Decimal(str(value)), "f").rstrip("0").rstrip(".")
    return str(value).strip()


def valid_strain_id(strain_id: str) -> bool:
    return bool(strain_id) and not str(strain_id).startswith("Note:")


def infer_download_source(strain_id: str) -> str:
    if strain_id.startswith(VALID_NCBI_PREFIX):
        return "ncbi"
    return "bvbrc"


def write_tsv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_rows(xlsx_path: Path, sheet_name: str) -> tuple[list[dict[str, str]], list[str]]:
    wb = load_workbook(xlsx_path, read_only=True, data_only=True)
    if sheet_name not in wb.sheetnames:
        raise ValueError(f"Workbook does not contain sheet {sheet_name!r}. Found: {', '.join(wb.sheetnames)}")

    ws = wb[sheet_name]
    rows = list(ws.iter_rows(values_only=True))
    if not rows:
        raise ValueError(f"Sheet {sheet_name!r} is empty: {xlsx_path}")

    header_row = None
    header: list[str] = []
    for index, row in enumerate(rows[:10], start=1):
        values = [normalize_cell(value) for value in row]
        if "Strain ID" in values and "imipenem" in values and "meropenem" in values:
            header_row = index
            header = values
            break
    if header_row is None:
        raise ValueError(f"Could not find Table S2 header row in sheet {sheet_name!r}.")

    required = {"Strain ID", "imipenem", "meropenem", "MLST", "Culture", "ANI", "Geographic_location", "Collection_time", "Isolation_source"}
    missing = [name for name in required if name not in header]
    if missing:
        raise ValueError(f"Sheet {sheet_name!r} is missing required columns: {', '.join(missing)}")

    header_index = {name: idx for idx, name in enumerate(header) if name}
    records: list[dict[str, str]] = []
    for sheet_row, row in enumerate(rows[header_row:], start=header_row + 1):
        if not any(value is not None and str(value).strip() for value in row):
            continue
        rec = {name: normalize_cell(row[idx]) if idx < len(row) else "" for name, idx in header_index.items()}
        rec["sheet_row"] = str(sheet_row)
        strain_id = normalize_strain_id(rec.get("Strain ID", ""))
        if strain_id.startswith("Note:"):
            continue
        records.append(rec)
    return records, header


def label_status(value: str) -> str:
    if value in VALID_AUDIT_LABELS:
        return value
    if not value:
        return "blank"
    return f"other:{value}"


def build_rows(
    records: list[dict[str, str]],
    *,
    species: str,
    species_latin: str,
    drug_scope: str,
    model_drug: str,
    ast_source: str,
    source: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    all_valid_rows: list[dict[str, str]] = []
    selected_rows: list[dict[str, str]] = []
    excluded_rows: list[dict[str, str]] = []
    duplicate_rows: list[dict[str, str]] = []
    seen: set[str] = set()

    for rec in records:
        strain_id = normalize_strain_id(rec.get("Strain ID", ""))
        ipm = normalize_cell(rec.get("imipenem", "")).upper()
        mem = normalize_cell(rec.get("meropenem", "")).upper()
        culture = normalize_cell(rec.get("Culture", ""))
        ani = normalize_cell(rec.get("ANI", ""))
        mlst = normalize_cell(rec.get("MLST", "")) or "Unknown"
        geographic_location = normalize_cell(rec.get("Geographic_location", "")) or "Unknown"
        collection_time = normalize_cell(rec.get("Collection_time", "")) or "Unknown"
        isolation_source = normalize_cell(rec.get("Isolation_source", "")) or "Unknown"
        download_source = infer_download_source(strain_id) if valid_strain_id(strain_id) else ""

        ipm_mem_pair_status: str
        ipm_mem_concordance: str
        if ipm in VALID_PRIMARY_LABELS and mem in VALID_PRIMARY_LABELS:
            ipm_mem_pair_status = "both_binary_concordant" if ipm == mem else "both_binary_discordant"
            ipm_mem_concordance = "concordant" if ipm == mem else "discordant"
        elif ipm in VALID_PRIMARY_LABELS and mem not in VALID_PRIMARY_LABELS:
            ipm_mem_pair_status = "ipm_binary_mem_nonbinary"
            ipm_mem_concordance = "not_comparable"
        elif mem in VALID_PRIMARY_LABELS and ipm not in VALID_PRIMARY_LABELS:
            ipm_mem_pair_status = "mem_binary_ipm_nonbinary"
            ipm_mem_concordance = "not_comparable"
        else:
            ipm_mem_pair_status = "neither_binary"
            ipm_mem_concordance = "not_comparable"

        row = {
            "strain_id": strain_id,
            "species": species,
            "species_latin": species_latin,
            "drug_scope": drug_scope,
            "model_drug": model_drug,
            "model_label": ipm,
            "label_rule": (
                "primary_model=imipenem_R/S; "
                "exclude_imipenem_I_NA_blank_missing; "
                "meropenem_retained_for_robustness_and_concordance_audit_only"
            ),
            "ast_source": ast_source,
            "source": source,
            "culture": culture,
            "ani": ani,
            "mlst": mlst,
            "geographic_location": geographic_location,
            "collection_time": collection_time,
            "isolation_source": isolation_source,
            "imipenem": ipm,
            "meropenem": mem,
            "ipm_mem_pair_status": ipm_mem_pair_status,
            "ipm_mem_concordance": ipm_mem_concordance,
            "download_source": download_source,
            "sheet_row": rec.get("sheet_row", ""),
        }

        if not valid_strain_id(strain_id):
            excluded_rows.append({**row, "exclude_reason": "invalid_strain_id"})
            continue

        if strain_id in seen:
            duplicate_rows.append({**row, "exclude_reason": "duplicate_strain_id"})
            excluded_rows.append({**row, "exclude_reason": "duplicate_strain_id"})
            continue

        seen.add(strain_id)
        all_valid_rows.append(row)

        if ipm not in VALID_PRIMARY_LABELS:
            if ipm == "I":
                reason = "imipenem_intermediate"
            elif ipm == "NA":
                reason = "imipenem_not_available"
            elif not ipm:
                reason = "imipenem_missing"
            else:
                reason = "imipenem_nonbinary"
            excluded_rows.append({**row, "exclude_reason": reason})
            continue

        selected_rows.append(row)

    return all_valid_rows, selected_rows, excluded_rows, duplicate_rows


def summarize(rows: list[dict[str, str]], selected_rows: list[dict[str, str]], excluded_rows: list[dict[str, str]], duplicate_rows: list[dict[str, str]], *, xlsx_path: Path, sheet_name: str) -> dict[str, Any]:
    ipm_counts = Counter(row["imipenem"] for row in rows)
    mem_counts = Counter(row["meropenem"] for row in rows)
    download_source_counts = Counter(row["download_source"] for row in selected_rows)
    exclude_counts = Counter(row["exclude_reason"] for row in excluded_rows)
    pair_counts = Counter(row["ipm_mem_pair_status"] for row in rows)

    both_binary_rows = [row for row in rows if row["ipm_mem_pair_status"] in {"both_binary_concordant", "both_binary_discordant"}]
    concordance_counts = Counter(row["ipm_mem_concordance"] for row in both_binary_rows)

    summary = {
        "task_id": DEFAULT_TASK_ID,
        "xlsx": str(xlsx_path),
        "sheet_name": sheet_name,
        "total_valid_rows": len(rows),
        "selected_primary_rows": len(selected_rows),
        "excluded_rows": len(excluded_rows),
        "duplicate_rows": len(duplicate_rows),
        "duplicate_strain_ids": sorted({row["strain_id"] for row in duplicate_rows}),
        "ipm_counts": dict(ipm_counts),
        "mem_counts": dict(mem_counts),
        "selected_label_counts": dict(Counter(row["model_label"] for row in selected_rows)),
        "selected_download_source_counts": dict(download_source_counts),
        "exclude_reason_counts": dict(exclude_counts),
        "ipm_mem_pair_status_counts": dict(pair_counts),
        "ipm_mem_concordance_counts": dict(concordance_counts),
        "rows_with_binary_both_ipm_mem": len(both_binary_rows),
        "rows_with_ipm_binary_and_mem_nonbinary": pair_counts["ipm_binary_mem_nonbinary"],
        "rows_with_mem_binary_and_ipm_nonbinary": pair_counts["mem_binary_ipm_nonbinary"],
        "rows_with_neither_binary": pair_counts["neither_binary"],
    }
    return summary


def write_audit_tables(
    audit_dir: Path,
    all_valid_rows: list[dict[str, str]],
    selected_rows: list[dict[str, str]],
    excluded_rows: list[dict[str, str]],
    duplicate_rows: list[dict[str, str]],
) -> None:
    audit_dir.mkdir(parents=True, exist_ok=True)
    write_tsv(audit_dir / "selected_rows.tsv", selected_rows, OUTPUT_COLUMNS)
    write_tsv(audit_dir / "all_valid_rows.tsv", all_valid_rows, AUDIT_COLUMNS)
    write_tsv(audit_dir / "excluded_rows.tsv", excluded_rows, AUDIT_COLUMNS)
    if duplicate_rows:
        write_tsv(audit_dir / "duplicate_rows.tsv", duplicate_rows, AUDIT_COLUMNS)
    concordance_rows = [row for row in all_valid_rows if row["ipm_mem_pair_status"] in {"both_binary_concordant", "both_binary_discordant"}]
    write_tsv(
        audit_dir / "ipm_mem_concordance.tsv",
        concordance_rows,
        [
            "strain_id",
            "imipenem",
            "meropenem",
            "ipm_mem_pair_status",
            "ipm_mem_concordance",
            "download_source",
            "mlst",
            "geographic_location",
            "sheet_row",
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", default=DEFAULT_XLSX)
    parser.add_argument("--sheet-name", default=DEFAULT_SHEET_NAME)
    parser.add_argument("--out-tsv", default=DEFAULT_OUT_TSV)
    parser.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--task-id", default=DEFAULT_TASK_ID)
    parser.add_argument("--species", default=DEFAULT_SPECIES)
    parser.add_argument("--species-latin", default=DEFAULT_SPECIES)
    parser.add_argument("--drug-scope", default=DEFAULT_DRUG_SCOPE)
    parser.add_argument("--model-drug", default=DEFAULT_MODEL_DRUG)
    parser.add_argument("--ast-source", default=DEFAULT_AST_SOURCE)
    parser.add_argument("--source", default="paper_supplement")
    args = parser.parse_args()

    xlsx_path = Path(args.xlsx)
    out_tsv = Path(args.out_tsv)
    audit_dir = Path(args.audit_dir)

    records, _ = load_rows(xlsx_path, args.sheet_name)
    all_valid_rows, selected_rows, excluded_rows, duplicate_rows = build_rows(
        records,
        species=args.species,
        species_latin=args.species_latin,
        drug_scope=args.drug_scope,
        model_drug=args.model_drug,
        ast_source=args.ast_source,
        source=args.source,
    )

    if not selected_rows:
        raise ValueError("No imipenem R/S rows were selected for the manual metadata TSV.")

    write_tsv(out_tsv, selected_rows, OUTPUT_COLUMNS)
    write_audit_tables(audit_dir, all_valid_rows, selected_rows, excluded_rows, duplicate_rows)

    summary = summarize(
        all_valid_rows,
        selected_rows,
        excluded_rows,
        duplicate_rows,
        xlsx_path=xlsx_path,
        sheet_name=args.sheet_name,
    )
    summary.update(
        {
            "task_id": args.task_id,
            "species": args.species,
            "species_latin": args.species_latin,
            "drug_scope": args.drug_scope,
            "model_drug": args.model_drug,
            "ast_source": args.ast_source,
            "source": args.source,
            "out_tsv": str(out_tsv),
            "audit_dir": str(audit_dir),
        }
    )
    (audit_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Manual metadata TSV: {out_tsv}")
    print(f"Audit directory: {audit_dir}")


if __name__ == "__main__":
    main()
