#!/usr/bin/env python3
"""Build S. aureus methicillin/cefoxitin metadata from the Spectrum supplement.

This parser reads Table S1 from:

    Machine learning-selected minimal features drive high-accuracy rule-based
    antibiotic susceptibility predictions for Staphylococcus aureus via
    metagenomic sequencing

The recommended first label is cefoxitin R/S because cefoxitin is a standard
phenotypic proxy for mecA-mediated MRSA screening and the paper reports a
minimal mecA rule for cefoxitin.  Methicillin and oxacillin are retained as
audit/concordance columns, not merged into a composite label.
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
    "Machine learning-selected minimal features drive high-accuracy rule-based antibiotic "
    "susceptibility predictions for Staphylococcus aureus via metagenomic sequencing/"
    "spectrum.00556-25-s0002.xlsx"
)
DEFAULT_TASK_ID = "saureus_methicillin_public"
DEFAULT_OUT_TSV = TMP_DIR / "saureus_methicillin_public.selected_drug.manual.tsv"
DEFAULT_AUDIT_DIR = TMP_DIR / "saureus_methicillin_public_metadata_audit"
DEFAULT_SHEET_NAME = "Table S1"
DEFAULT_SPECIES = "Staphylococcus aureus"
DEFAULT_DRUG_SCOPE = "methicillin"
DEFAULT_AST_SOURCE = "spectrum.00556-25-s0002.xlsx Table S1"

VALID_PRIMARY_DRUGS = {"cefoxitin", "methicillin", "oxacillin"}
VALID_AUDIT_LABELS = {"R", "S", "I", "NA"}
VALID_PRIMARY_LABELS = {"R", "S"}
NCBI_RE = re.compile(r"^GC[AF]_\d+\.\d+$")
BV_BRC_RE = re.compile(r"^[0-9A-Za-z][0-9A-Za-z._-]*$")
# A BV-BRC genome ID is ``<taxon>.<genome>`` where both parts are numeric,
# e.g. ``1280.10948``.  This is stricter than ``BV_BRC_RE`` and is only used to
# sanity-check that the "Drug" column really holds genome IDs.
BV_BRC_GENOME_ID_RE = re.compile(r"^\d+\.\d+$")


def looks_like_genome_id(value: str) -> bool:
    """Return True if ``value`` looks like an NCBI or BV-BRC genome ID.

    Used as a defensive guard so a mislabeled/relocated ID column fails loudly
    instead of producing garbage strain_ids that still pass ``valid_strain_id``.
    """
    value = (value or "").strip()
    if not value:
        return False
    return bool(NCBI_RE.match(value) or BV_BRC_GENOME_ID_RE.match(value))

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
    "biosample",
    "bioproject",
    "collection_time",
    "isolation_country",
    "geographic_location",
    "host_name",
    "isolation_source",
    "cefoxitin",
    "methicillin",
    "oxacillin",
    "cefoxitin_methicillin_pair_status",
    "cefoxitin_methicillin_concordance",
    "cefoxitin_oxacillin_pair_status",
    "cefoxitin_oxacillin_concordance",
    "methicillin_oxacillin_pair_status",
    "methicillin_oxacillin_concordance",
    "download_source",
]

AUDIT_COLUMNS = OUTPUT_COLUMNS + ["exclude_reason", "sheet_row"]


def normalize_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return format(Decimal(str(value)), "f").rstrip("0").rstrip(".")
    return str(value).strip()


def normalize_label(value: Any) -> str:
    return normalize_cell(value).upper()


def infer_download_source(strain_id: str) -> str:
    if NCBI_RE.match(strain_id):
        return "ncbi"
    return "bvbrc"


def valid_strain_id(strain_id: str) -> bool:
    return bool(strain_id) and (NCBI_RE.match(strain_id) is not None or BV_BRC_RE.match(strain_id) is not None)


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
        if "Drug" in values and "BioSample Accession" in values and "cefoxitin" in values:
            header_row = index
            header = values
            break
    if header_row is None:
        raise ValueError(f"Could not find Table S1 header row in sheet {sheet_name!r}.")

    required = {
        "Drug",
        "BioProject Accession",
        "BioSample Accession",
        "Collection Date",
        "Isolation Country",
        "Geographic Location",
        "Host Name",
        "Isolation Source",
        "cefoxitin",
        "methicillin",
        "oxacillin",
    }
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
        strain_id = normalize_cell(rec.get("Drug", ""))
        if not strain_id:
            continue
        records.append(rec)

    # Defensive guard: in this specific workbook the column literally named
    # "Drug" holds the genome ID (NCBI GCA/GCF or a BV-BRC taxon.genome id such
    # as ``1280.10948``).  ``BV_BRC_RE`` is permissive enough to also match real
    # drug names, so a future workbook revision that puts an actual drug in the
    # "Drug" column would silently produce garbage strain_ids.  Fail loudly if
    # most "Drug" values do not look like genome IDs.
    candidate_ids = [normalize_cell(rec.get("Drug", "")) for rec in records]
    genome_like = [value for value in candidate_ids if looks_like_genome_id(value)]
    if candidate_ids:
        genome_like_fraction = len(genome_like) / len(candidate_ids)
        if genome_like_fraction < 0.9:
            sample = ", ".join(candidate_ids[:5])
            raise ValueError(
                "The 'Drug' column does not look like a genome-ID column "
                f"({len(genome_like)}/{len(candidate_ids)} values look like NCBI/BV-BRC "
                f"genome IDs). First values: {sample}. Confirm which column holds the "
                "genome accession before generating download inputs."
            )
    return records, header


def pair_status(left: str, right: str) -> tuple[str, str]:
    if left in VALID_PRIMARY_LABELS and right in VALID_PRIMARY_LABELS:
        if left == right:
            return "both_binary_concordant", "concordant"
        return "both_binary_discordant", "discordant"
    if left in VALID_PRIMARY_LABELS and right not in VALID_PRIMARY_LABELS:
        return "left_binary_right_nonbinary", "not_comparable"
    if right in VALID_PRIMARY_LABELS and left not in VALID_PRIMARY_LABELS:
        return "right_binary_left_nonbinary", "not_comparable"
    return "neither_binary", "not_comparable"


def exclusion_reason(primary_drug: str, label: str) -> str:
    if label == "I":
        return f"{primary_drug}_intermediate"
    if label == "NA":
        return f"{primary_drug}_not_available"
    if not label:
        return f"{primary_drug}_missing"
    return f"{primary_drug}_nonbinary"


def build_rows(
    records: list[dict[str, str]],
    *,
    primary_drug: str,
    species: str,
    species_latin: str,
    drug_scope: str,
    ast_source: str,
    source: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    all_valid_rows: list[dict[str, str]] = []
    selected_rows: list[dict[str, str]] = []
    excluded_rows: list[dict[str, str]] = []
    duplicate_rows: list[dict[str, str]] = []
    seen: set[str] = set()

    for rec in records:
        strain_id = normalize_cell(rec.get("Drug", ""))
        cefoxitin = normalize_label(rec.get("cefoxitin", ""))
        methicillin = normalize_label(rec.get("methicillin", ""))
        oxacillin = normalize_label(rec.get("oxacillin", ""))
        primary_label = {
            "cefoxitin": cefoxitin,
            "methicillin": methicillin,
            "oxacillin": oxacillin,
        }[primary_drug]

        fox_met_status, fox_met_concordance = pair_status(cefoxitin, methicillin)
        fox_oxa_status, fox_oxa_concordance = pair_status(cefoxitin, oxacillin)
        met_oxa_status, met_oxa_concordance = pair_status(methicillin, oxacillin)

        row = {
            "strain_id": strain_id,
            "species": species,
            "species_latin": species_latin,
            "drug_scope": drug_scope,
            "model_drug": primary_drug,
            "model_label": primary_label,
            "label_rule": (
                f"primary_model={primary_drug}_R/S; "
                f"exclude_{primary_drug}_I_NA_blank_missing; "
                "cefoxitin_methicillin_oxacillin_retained_for_concordance_audit_only; "
                "not_a_composite_label"
            ),
            "ast_source": ast_source,
            "source": source,
            "biosample": normalize_cell(rec.get("BioSample Accession", "")),
            "bioproject": normalize_cell(rec.get("BioProject Accession", "")),
            "collection_time": normalize_cell(rec.get("Collection Date", "")) or "Unknown",
            "isolation_country": normalize_cell(rec.get("Isolation Country", "")) or "Unknown",
            "geographic_location": normalize_cell(rec.get("Geographic Location", "")) or "Unknown",
            "host_name": normalize_cell(rec.get("Host Name", "")) or "Unknown",
            "isolation_source": normalize_cell(rec.get("Isolation Source", "")) or "Unknown",
            "cefoxitin": cefoxitin,
            "methicillin": methicillin,
            "oxacillin": oxacillin,
            "cefoxitin_methicillin_pair_status": fox_met_status,
            "cefoxitin_methicillin_concordance": fox_met_concordance,
            "cefoxitin_oxacillin_pair_status": fox_oxa_status,
            "cefoxitin_oxacillin_concordance": fox_oxa_concordance,
            "methicillin_oxacillin_pair_status": met_oxa_status,
            "methicillin_oxacillin_concordance": met_oxa_concordance,
            "download_source": infer_download_source(strain_id) if valid_strain_id(strain_id) else "",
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

        if primary_label not in VALID_PRIMARY_LABELS:
            excluded_rows.append({**row, "exclude_reason": exclusion_reason(primary_drug, primary_label)})
            continue

        selected_rows.append(row)

    return all_valid_rows, selected_rows, excluded_rows, duplicate_rows


def concordance_rows(rows: list[dict[str, str]], left: str, right: str) -> list[dict[str, str]]:
    status_col = f"{left}_{right}_pair_status"
    concordance_col = f"{left}_{right}_concordance"
    return [
        {
            "strain_id": row["strain_id"],
            left: row[left],
            right: row[right],
            "pair_status": row[status_col],
            "concordance": row[concordance_col],
            "model_label": row["model_label"],
            "download_source": row["download_source"],
            "biosample": row["biosample"],
            "bioproject": row["bioproject"],
            "sheet_row": row["sheet_row"],
        }
        for row in rows
        if row[status_col] in {"both_binary_concordant", "both_binary_discordant"}
    ]


def summarize(
    rows: list[dict[str, str]],
    selected_rows: list[dict[str, str]],
    excluded_rows: list[dict[str, str]],
    duplicate_rows: list[dict[str, str]],
    *,
    xlsx_path: Path,
    sheet_name: str,
    primary_drug: str,
) -> dict[str, Any]:
    summary = {
        "task_id": DEFAULT_TASK_ID,
        "xlsx": str(xlsx_path),
        "sheet_name": sheet_name,
        "primary_drug": primary_drug,
        "total_valid_rows": len(rows),
        "selected_primary_rows": len(selected_rows),
        "excluded_rows": len(excluded_rows),
        "duplicate_rows": len(duplicate_rows),
        "duplicate_strain_ids": sorted({row["strain_id"] for row in duplicate_rows}),
        "cefoxitin_counts": dict(Counter(row["cefoxitin"] for row in rows)),
        "methicillin_counts": dict(Counter(row["methicillin"] for row in rows)),
        "oxacillin_counts": dict(Counter(row["oxacillin"] for row in rows)),
        "selected_label_counts": dict(Counter(row["model_label"] for row in selected_rows)),
        "selected_download_source_counts": dict(Counter(row["download_source"] for row in selected_rows)),
        "exclude_reason_counts": dict(Counter(row["exclude_reason"] for row in excluded_rows)),
        "cefoxitin_methicillin_pair_status_counts": dict(
            Counter(row["cefoxitin_methicillin_pair_status"] for row in rows)
        ),
        "cefoxitin_methicillin_concordance_counts": dict(
            Counter(
                row["cefoxitin_methicillin_concordance"]
                for row in rows
                if row["cefoxitin_methicillin_pair_status"] in {"both_binary_concordant", "both_binary_discordant"}
            )
        ),
        "cefoxitin_oxacillin_pair_status_counts": dict(
            Counter(row["cefoxitin_oxacillin_pair_status"] for row in rows)
        ),
        "cefoxitin_oxacillin_concordance_counts": dict(
            Counter(
                row["cefoxitin_oxacillin_concordance"]
                for row in rows
                if row["cefoxitin_oxacillin_pair_status"] in {"both_binary_concordant", "both_binary_discordant"}
            )
        ),
        "methicillin_oxacillin_pair_status_counts": dict(
            Counter(row["methicillin_oxacillin_pair_status"] for row in rows)
        ),
        "methicillin_oxacillin_concordance_counts": dict(
            Counter(
                row["methicillin_oxacillin_concordance"]
                for row in rows
                if row["methicillin_oxacillin_pair_status"] in {"both_binary_concordant", "both_binary_discordant"}
            )
        ),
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

    pair_columns = [
        "strain_id",
        "cefoxitin",
        "methicillin",
        "pair_status",
        "concordance",
        "model_label",
        "download_source",
        "biosample",
        "bioproject",
        "sheet_row",
    ]
    write_tsv(
        audit_dir / "cefoxitin_methicillin_concordance.tsv",
        concordance_rows(all_valid_rows, "cefoxitin", "methicillin"),
        pair_columns,
    )
    pair_columns[2] = "oxacillin"
    write_tsv(
        audit_dir / "cefoxitin_oxacillin_concordance.tsv",
        concordance_rows(all_valid_rows, "cefoxitin", "oxacillin"),
        pair_columns,
    )
    pair_columns[1] = "methicillin"
    write_tsv(
        audit_dir / "methicillin_oxacillin_concordance.tsv",
        concordance_rows(all_valid_rows, "methicillin", "oxacillin"),
        pair_columns,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xlsx", default=DEFAULT_XLSX)
    parser.add_argument("--sheet-name", default=DEFAULT_SHEET_NAME)
    parser.add_argument("--primary-drug", default="cefoxitin", choices=sorted(VALID_PRIMARY_DRUGS))
    parser.add_argument("--out-tsv", default=DEFAULT_OUT_TSV)
    parser.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--task-id", default=DEFAULT_TASK_ID)
    parser.add_argument("--species", default=DEFAULT_SPECIES)
    parser.add_argument("--species-latin", default=DEFAULT_SPECIES)
    parser.add_argument("--drug-scope", default=DEFAULT_DRUG_SCOPE)
    parser.add_argument("--ast-source", default=DEFAULT_AST_SOURCE)
    parser.add_argument("--source", default="paper_supplement")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    xlsx_path = Path(args.xlsx)
    out_tsv = Path(args.out_tsv)
    audit_dir = Path(args.audit_dir)

    records, _ = load_rows(xlsx_path, args.sheet_name)
    all_valid_rows, selected_rows, excluded_rows, duplicate_rows = build_rows(
        records,
        primary_drug=args.primary_drug,
        species=args.species,
        species_latin=args.species_latin,
        drug_scope=args.drug_scope,
        ast_source=args.ast_source,
        source=args.source,
    )

    if not selected_rows:
        raise ValueError(f"No {args.primary_drug} R/S rows were selected for the manual metadata TSV.")

    write_tsv(out_tsv, selected_rows, OUTPUT_COLUMNS)
    write_audit_tables(audit_dir, all_valid_rows, selected_rows, excluded_rows, duplicate_rows)

    summary = summarize(
        all_valid_rows,
        selected_rows,
        excluded_rows,
        duplicate_rows,
        xlsx_path=xlsx_path,
        sheet_name=args.sheet_name,
        primary_drug=args.primary_drug,
    )
    summary.update(
        {
            "task_id": args.task_id,
            "species": args.species,
            "species_latin": args.species_latin,
            "drug_scope": args.drug_scope,
            "model_drug": args.primary_drug,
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
