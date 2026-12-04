#!/usr/bin/env python3
"""Build K. pneumoniae carbapenem download metadata from BV-BRC AST records.

This script is intended to run on the server where BV-BRC CLI is available and
the working directory is writable.  It creates the manual metadata TSV needed before
download:

    tmp/kpneumoniae_carbapenem_public.selected_drug.manual.tsv

It queries public BV-BRC genomes for ``Klebsiella pneumoniae``, retrieves
per-genome AST records for carbapenems, applies an explicit composite label
rule, and writes audit tables.

Composite rule:

- R if any selected carbapenem AST record is resistant.
- S if at least one selected carbapenem AST record exists and all selected
  carbapenem AST records are susceptible.
- Otherwise excluded and written to the excluded audit table.

This is a download-prep metadata builder, not a modeling script.

Use this BV-BRC metadata query only when a paper supplement or other curated
sample-level AST table is not available.  BV-BRC per-genome drug queries can be
very slow on large species cohorts; keep the audit directory so long runs can be
checked before download.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shlex
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

from wgs_project_paths import TMP_DIR


DEFAULT_TASK_ID = "kpneumoniae_carbapenem_public"
DEFAULT_OUT_TSV = TMP_DIR / "kpneumoniae_carbapenem_public.selected_drug.manual.tsv"
DEFAULT_AUDIT_DIR = TMP_DIR / "kpneumoniae_carbapenem_public_metadata_audit"
CARBAPENEMS = ["imipenem", "meropenem", "ertapenem", "doripenem"]
NCBI_ACCESSION_RE = re.compile(r"^GC[AF]_\d+\.\d+$")


GENOME_FIELDS = [
    "genome_id",
    "genome_name",
    "assembly_accession",
    "biosample_accession",
    "bioproject_accession",
    "mlst",
    "isolation_country",
    "geographic_location",
]
DRUG_FIELDS = [
    "antibiotic",
    "resistant_phenotype",
    "measurement",
    "measurement_sign",
    "measurement_value",
    "measurement_unit",
    "testing_standard",
    "testing_standard_year",
    "source",
    "evidence",
]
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
    "mlst",
    "isolation_country",
    "geographic_location",
    "download_source",
    "bvbrc_genome_id",
    "assembly_accession",
    "genome_name",
    "carbapenem_antibiotics_tested",
    "carbapenem_phenotypes",
    "carbapenem_measurements",
    "testing_standards",
]


def run_command(command: list[str], log_path: Path | None = None) -> str:
    rendered = shlex.join(command)
    print(f"$ {rendered}", flush=True)
    result = subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if log_path is not None:
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"$ {rendered}\n")
            if result.stderr:
                fh.write(result.stderr)
                if not result.stderr.endswith("\n"):
                    fh.write("\n")
    return result.stdout


def parse_tsv_text(text: str) -> list[dict[str, str]]:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return []
    reader = csv.DictReader(lines, delimiter="\t")
    return [{key: (value or "").strip() for key, value in row.items()} for row in reader]


def normalize_header(row: dict[str, str]) -> dict[str, str]:
    out = {}
    for key, value in row.items():
        clean_key = key
        for prefix in ["genome.", "genome_drug."]:
            if clean_key.startswith(prefix):
                clean_key = clean_key[len(prefix) :]
        out[clean_key] = value
    return out


def write_tsv(path: Path, rows: list[dict[str, str]], columns: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        if rows:
            seen = []
            for row in rows:
                for key in row:
                    if key not in seen:
                        seen.append(key)
            columns = seen
        else:
            columns = []
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def get_kp_genomes(args: argparse.Namespace, audit_dir: Path) -> list[dict[str, str]]:
    command = [
        "p3-all-genomes",
        "--public",
        "--eq",
        "species,Klebsiella pneumoniae",
        "--required",
        "antimicrobial_resistance",
    ]
    for field in GENOME_FIELDS:
        command.extend(["--attr", field])
    if args.max_genomes:
        command.extend(["--count"])
    if args.max_genomes:
        # Count is handled separately below; do not combine --count with output retrieval.
        command.remove("--count")
    text = run_command(command, audit_dir / "commands.log")
    rows = [normalize_header(row) for row in parse_tsv_text(text)]
    if args.max_genomes:
        rows = rows[: args.max_genomes]
    return rows


def get_drug_rows_for_antibiotic(
    genome_input: Path,
    antibiotic: str,
    audit_dir: Path,
) -> list[dict[str, str]]:
    command = [
        "p3-get-genome-drugs",
        "--input",
        str(genome_input),
        "--col",
        "genome_id",
        "--eq",
        f"antibiotic,{antibiotic}",
    ]
    for field in DRUG_FIELDS:
        command.extend(["--attr", field])
    text = run_command(command, audit_dir / "commands.log")
    rows = [normalize_header(row) for row in parse_tsv_text(text)]
    for row in rows:
        row["queried_antibiotic"] = antibiotic
    return rows


def phenotype_to_label(value: str) -> str:
    normalized = value.strip().lower()
    if normalized == "resistant":
        return "R"
    if normalized == "susceptible":
        return "S"
    return ""


def build_output_rows(
    genomes: list[dict[str, str]],
    drug_rows: list[dict[str, str]],
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    genome_by_id = {row["genome_id"]: row for row in genomes if row.get("genome_id")}
    drugs_by_genome: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in drug_rows:
        genome_id = row.get("genome_id", "")
        if genome_id:
            drugs_by_genome[genome_id].append(row)

    included: list[dict[str, str]] = []
    excluded: list[dict[str, str]] = []
    for genome_id, genome in genome_by_id.items():
        records = drugs_by_genome.get(genome_id, [])
        phenotypes = [phenotype_to_label(row.get("resistant_phenotype", "")) for row in records]
        phenotypes = [value for value in phenotypes if value]
        if not records:
            excluded.append({**genome, "exclude_reason": "no_selected_carbapenem_ast"})
            continue
        if "R" in phenotypes:
            model_label = "R"
        elif phenotypes and all(value == "S" for value in phenotypes):
            model_label = "S"
        else:
            excluded.append({**genome, "exclude_reason": "no_binary_R_or_S_carbapenem_phenotype"})
            continue

        assembly_accession = genome.get("assembly_accession", "")
        if NCBI_ACCESSION_RE.match(assembly_accession):
            strain_id = assembly_accession
            download_source = "ncbi"
        else:
            # BV-BRC sometimes returns unversioned GCA_/GCF_ accessions.  Keep
            # those in the audit columns, but use the BV-BRC genome id as the
            # canonical download/sample id so downstream FASTA matching is stable.
            strain_id = genome_id
            download_source = "bvbrc"
        antibiotics = []
        phenotype_notes = []
        measurements = []
        standards = []
        ast_sources = []
        for row in records:
            antibiotic = row.get("antibiotic", "") or row.get("queried_antibiotic", "")
            phenotype = row.get("resistant_phenotype", "")
            antibiotics.append(antibiotic)
            phenotype_notes.append(f"{antibiotic}:{phenotype}")
            measurement_bits = [
                row.get("measurement", ""),
                row.get("measurement_sign", ""),
                row.get("measurement_value", ""),
                row.get("measurement_unit", ""),
            ]
            measurements.append(f"{antibiotic}:{' '.join(bit for bit in measurement_bits if bit)}")
            standard = " ".join(
                bit
                for bit in [row.get("testing_standard", ""), row.get("testing_standard_year", "")]
                if bit
            )
            if standard:
                standards.append(f"{antibiotic}:{standard}")
            if row.get("source", ""):
                ast_sources.append(row["source"])

        included.append(
            {
                "strain_id": strain_id,
                "species": "Klebsiella pneumoniae",
                "species_latin": "Klebsiella pneumoniae",
                "drug_scope": "carbapenem",
                "model_drug": "carbapenem",
                "model_label": model_label,
                "label_rule": "carbapenem_R_if_any_IPM_MEM_ETP_DOR_resistant; carbapenem_S_if_all_available_IPM_MEM_ETP_DOR_susceptible",
                "ast_source": ";".join(sorted(set(ast_sources))) or "BV-BRC genome_drug",
                "source": "public",
                "biosample": genome.get("biosample_accession", ""),
                "bioproject": genome.get("bioproject_accession", ""),
                "mlst": genome.get("mlst", "") or "Unknown",
                "isolation_country": genome.get("isolation_country", "") or "Unknown",
                "geographic_location": genome.get("geographic_location", "") or "Unknown",
                "download_source": download_source,
                "bvbrc_genome_id": genome_id,
                "assembly_accession": assembly_accession,
                "genome_name": genome.get("genome_name", ""),
                "carbapenem_antibiotics_tested": ";".join(sorted(set(antibiotics))),
                "carbapenem_phenotypes": ";".join(phenotype_notes),
                "carbapenem_measurements": ";".join(measurements),
                "testing_standards": ";".join(sorted(set(standards))),
            }
        )
    return included, excluded


def deduplicate_by_strain_id(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    seen = set()
    deduped = []
    duplicates = []
    for row in sorted(rows, key=lambda r: (r["strain_id"], r["model_label"], r.get("bvbrc_genome_id", ""))):
        strain_id = row["strain_id"]
        if strain_id in seen:
            duplicates.append(row)
            continue
        seen.add(strain_id)
        deduped.append(row)
    return deduped, duplicates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-tsv", default=DEFAULT_OUT_TSV)
    parser.add_argument("--audit-dir", default=DEFAULT_AUDIT_DIR)
    parser.add_argument("--max-genomes", type=int, default=0, help="Optional small test cap.")
    parser.add_argument("--min-label-count", type=int, default=1)
    args = parser.parse_args()

    out_tsv = Path(args.out_tsv)
    audit_dir = Path(args.audit_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)

    genomes = get_kp_genomes(args, audit_dir)
    if not genomes:
        raise RuntimeError("No K. pneumoniae genomes with antimicrobial_resistance found.")
    genome_input = audit_dir / "kpneumoniae_genomes_for_drug_query.tsv"
    write_tsv(genome_input, genomes, ["genome_id"] + [field for field in GENOME_FIELDS if field != "genome_id"])

    all_drug_rows: list[dict[str, str]] = []
    for antibiotic in CARBAPENEMS:
        rows = get_drug_rows_for_antibiotic(genome_input, antibiotic, audit_dir)
        write_tsv(audit_dir / f"drug_rows_{antibiotic}.tsv", rows)
        all_drug_rows.extend(rows)
    write_tsv(audit_dir / "drug_rows_all_carbapenems.tsv", all_drug_rows)

    included, excluded = build_output_rows(genomes, all_drug_rows)
    deduped, duplicates = deduplicate_by_strain_id(included)
    counts = Counter(row["model_label"] for row in deduped)
    for label in ["R", "S"]:
        if counts[label] < args.min_label_count:
            raise RuntimeError(
                f"Only {counts[label]} {label} rows after deduplication; "
                f"below --min-label-count={args.min_label_count}."
            )

    write_tsv(out_tsv, deduped, OUTPUT_COLUMNS)
    write_tsv(audit_dir / "selected_drug.all_included_before_dedup.tsv", included, OUTPUT_COLUMNS)
    write_tsv(audit_dir / "duplicate_strain_ids.tsv", duplicates, OUTPUT_COLUMNS)
    write_tsv(audit_dir / "excluded_genomes.tsv", excluded)

    summary = {
        "task_id": DEFAULT_TASK_ID,
        "out_tsv": str(out_tsv),
        "audit_dir": str(audit_dir),
        "queried_genomes": len(genomes),
        "drug_ast_rows": len(all_drug_rows),
        "included_before_dedup": len(included),
        "deduped_rows": len(deduped),
        "duplicate_rows": len(duplicates),
        "excluded_genomes": len(excluded),
        "label_counts": dict(counts),
        "download_source_counts": dict(Counter(row["download_source"] for row in deduped)),
        "antibiotics": CARBAPENEMS,
    }
    (audit_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote manual metadata: {out_tsv}")
    print(f"Wrote audit directory: {audit_dir}")


if __name__ == "__main__":
    main()
