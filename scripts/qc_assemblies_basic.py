#!/usr/bin/env python3
"""
Compute basic assembly QC metrics for the selected cohort.

This implements the reproducible subset of the paper's assembly-level QC:
  - contig count
  - genome length
  - N50

It does not try to reproduce ANI / taxonomy / 16S checks yet.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from wgs_project_paths import (
    DEFAULT_BVBRC_ASSEMBLY_DIR,
    DEFAULT_NCBI_ASSEMBLY_DIR,
    IPM_OUTPUT_DIR,
)


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def find_assembly(strain_id: str, download_source: str, ncbi_dir: Path, bvbrc_dir: Path) -> Path | None:
    if download_source == "ncbi":
        matches = sorted(ncbi_dir.glob(f"{strain_id}_*_genomic.fna"))
        if matches:
            return matches[0]
    else:
        candidate = bvbrc_dir / f"{strain_id}.fna"
        if candidate.exists():
            return candidate
    return None


def assembly_metrics(fasta_path: Path) -> tuple[int, int, int]:
    """Return contig count, total length, and N50 for one FASTA assembly."""
    lengths = []
    current = 0
    with fasta_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.startswith(">"):
                if current:
                    lengths.append(current)
                current = 0
            else:
                current += len(line.strip())
    if current:
        lengths.append(current)

    contigs = len(lengths)
    genome_length = sum(lengths)
    half = genome_length / 2
    running = 0
    n50 = 0
    for length in sorted(lengths, reverse=True):
        running += length
        if running >= half:
            n50 = length
            break
    return contigs, genome_length, n50


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, help="selected_ipm.tsv from prepare_ipm_cohort.py")
    parser.add_argument("--ncbi-dir", default=str(DEFAULT_NCBI_ASSEMBLY_DIR))
    parser.add_argument("--bvbrc-dir", default=str(DEFAULT_BVBRC_ASSEMBLY_DIR))
    parser.add_argument("--out", default=str(IPM_OUTPUT_DIR / "qc_basic.tsv"))
    args = parser.parse_args()

    rows = read_tsv(Path(args.metadata))
    if not rows:
        raise ValueError(f"No metadata rows found in {args.metadata}")
    out_rows = []
    for row in rows:
        fasta_path = find_assembly(
            row["strain_id"],
            row["download_source"],
            Path(args.ncbi_dir),
            Path(args.bvbrc_dir),
        )
        out = dict(row)
        out["assembly_path"] = str(fasta_path) if fasta_path else ""
        out["assembly_found"] = "1" if fasta_path else "0"
        out["contig_count"] = ""
        out["genome_length"] = ""
        out["n50"] = ""
        out["pass_basic_qc"] = "0"
        if fasta_path:
            contigs, genome_length, n50 = assembly_metrics(fasta_path)
            out["contig_count"] = str(contigs)
            out["genome_length"] = str(genome_length)
            out["n50"] = str(n50)
            pass_basic = n50 >= 5000 and contigs <= 2000
            out["pass_basic_qc"] = "1" if pass_basic else "0"
        out_rows.append(out)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(out_rows)

    passed = sum(1 for r in out_rows if r["pass_basic_qc"] == "1")
    found = sum(1 for r in out_rows if r["assembly_found"] == "1")
    print(f"Assemblies found: {found}/{len(out_rows)}")
    print(f"Pass basic QC: {passed}/{len(out_rows)}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
