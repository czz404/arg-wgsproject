#!/usr/bin/env python3
"""Run ARG BLAST for every QC-passing assembly in a split/QC TSV.

The input table is parsed by column name, not by physical column position.  This
keeps the command stable when upstream metadata fields are added for handoff.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from wgs_project_paths import DEFAULT_ARG_BLAST_DIR, DEFAULT_ARG_DB_PREFIX, IPM_OUTPUT_DIR


BLAST_SEARCH_OPTIONS = ("-evalue", "1e-5", "-max_target_seqs", "10000")
BLAST_OUTFMT = (
    "6 qseqid sseqid pident length bitscore qlen slen "
    "qstart qend sstart send evalue"
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def selected_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return rows that should have BLAST outputs."""
    return [row for row in rows if row.get("pass_basic_qc") == "1"]


def blast_database_exists(prefix: Path) -> bool:
    """Check for common nucleotide BLAST database sidecar files."""
    suffix_groups = [(".nhr", ".nin", ".nsq"), (".ndb", ".ntf", ".nto")]
    return any(all((prefix.parent / f"{prefix.name}{suffix}").exists() for suffix in group) for group in suffix_groups)


def file_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def cache_matches(result: Path, receipt: Path, inputs: dict) -> bool:
    if not result.is_file() or not receipt.is_file():
        return False
    try:
        saved = json.loads(receipt.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError):
        return False
    return isinstance(saved, dict) and saved.get("inputs") == inputs and saved.get("sha256") == file_digest(result)


def run_blast(sample_id: str, assembly_path: Path, blast_db: Path, out_path: Path, threads: int) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "blastn",
        "-query",
        str(assembly_path),
        "-db",
        str(blast_db),
        *BLAST_SEARCH_OPTIONS,
        "-num_threads",
        str(threads),
        "-outfmt",
        BLAST_OUTFMT,
    ]
    print(f"blastn {sample_id}")
    with tempfile.TemporaryDirectory(dir=out_path.parent) as directory:
        staged = Path(directory) / "result"
        with staged.open("w", encoding="utf-8") as handle:
            subprocess.run(command, check=True, stdout=handle)
        digest = file_digest(staged)
        staged.replace(out_path)
        return digest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-tsv", default=str(IPM_OUTPUT_DIR / "ipm_split.tsv"))
    parser.add_argument("--blast-db", default=str(DEFAULT_ARG_DB_PREFIX))
    parser.add_argument("--outdir", default=str(DEFAULT_ARG_BLAST_DIR))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reuse-only", action="store_true", help="Require verified completed outputs for every sample.")
    args = parser.parse_args()

    if not args.reuse_only and shutil.which("blastn") is None:
        raise RuntimeError("blastn not found in PATH.")

    blast_db = Path(args.blast_db)
    if not blast_database_exists(blast_db):
        raise FileNotFoundError(f"BLAST database files not found for prefix: {blast_db}")

    db_files = sorted(blast_db.parent.glob(blast_db.name + ".*"))
    reference = {p.name: file_digest(p) for p in db_files if p.is_file() and p.suffix.startswith(".n")}
    rows = selected_rows(read_rows(Path(args.input_tsv)))
    if not rows:
        raise ValueError(f"No QC-passing rows found in {args.input_tsv}")

    outdir = Path(args.outdir)
    completed = 0
    reused = 0
    for row in rows:
        sample_id = row["strain_id"]
        assembly_path = Path(row["assembly_path"])
        if not assembly_path.exists():
            raise FileNotFoundError(f"Assembly FASTA does not exist for {sample_id}: {assembly_path}")

        out_path = outdir / f"{sample_id}.blast.tsv"
        receipt = out_path.with_suffix(".complete.json")
        inputs = {
            "format": BLAST_OUTFMT,
            "options": list(BLAST_SEARCH_OPTIONS),
            "assembly_sha256": file_digest(assembly_path),
            "reference_files": reference,
        }
        if not args.overwrite and cache_matches(out_path, receipt, inputs):
            print(f"reuse existing BLAST output {sample_id}")
            reused += 1
            continue

        if args.reuse_only:
            raise ValueError(f"Missing, stale or unverified BLAST output for {sample_id}. Rerun without --skip-blast/--reuse-only.")
        digest = run_blast(sample_id, assembly_path, blast_db, out_path, args.threads)
        with tempfile.TemporaryDirectory(dir=outdir) as directory:
            staged = Path(directory) / "receipt"
            staged.write_text(json.dumps({"inputs": inputs, "sha256": digest}), encoding="utf-8")
            staged.replace(receipt)
        completed += 1

    print(f"BLAST completed: {completed}")
    print(f"BLAST reused: {reused}")
    print(f"Output directory: {outdir}")


if __name__ == "__main__":
    main()
