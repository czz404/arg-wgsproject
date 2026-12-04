#!/usr/bin/env python3
"""Build a BLAST-ready ARG nucleotide reference from curated FASTA inputs.

The script keeps the FASTA identifiers stable and BLAST-safe, records every
input record in a manifest, removes exact sequence duplicates, and then creates
a nucleotide BLAST database with makeblastdb.  It does not download or invent
ARG sequences; production runs must pass a real source FASTA such as CARD.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from wgs_project_paths import (
    DEFAULT_ARG_DB_PREFIX,
    DEFAULT_ARG_FASTA,
    DEFAULT_ARG_MANIFEST,
    DEFAULT_CARD_SOURCE_FASTA,
)


SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_.-]+")
MAX_BLAST_LOCAL_ID_LENGTH = 50
VALID_NT = set("ACGTRYSWKMBDHVN")


@dataclass(frozen=True)
class FastaRecord:
    source_path: Path
    source_role: str
    source_index: int
    original_id: str
    header: str
    sequence: str


@dataclass(frozen=True)
class ManifestRow:
    source_path: str
    source_role: str
    source_index: int
    original_id: str
    original_header: str
    candidate_id: str
    new_id: str
    length: int
    sequence_md5: str
    kept: str
    duplicate_of: str


def require_nonempty_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"FASTA input does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"FASTA input is not a file: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"FASTA input is empty: {path}")


def first_token(header: str) -> str:
    token = header.split()[0] if header.split() else ""
    if not token:
        raise ValueError(f"Encountered FASTA header without an ID: >{header}")
    return token


def normalize_sequence(raw_sequence: list[str], path: Path, header: str) -> str:
    sequence = "".join(part.strip() for part in raw_sequence).upper().replace("U", "T")
    if not sequence:
        raise ValueError(f"{path}: record has no sequence: >{header}")
    invalid = sorted(set(sequence) - VALID_NT)
    if invalid:
        raise ValueError(
            f"{path}: record {first_token(header)} contains non-IUPAC nucleotide characters: "
            f"{''.join(invalid)}"
        )
    return sequence


def parse_fasta(path: Path, source_role: str) -> list[FastaRecord]:
    require_nonempty_file(path)
    records: list[FastaRecord] = []
    header: str | None = None
    sequence_parts: list[str] = []
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append(
                        FastaRecord(
                            source_path=path,
                            source_role=source_role,
                            source_index=len(records) + 1,
                            original_id=first_token(header),
                            header=header,
                            sequence=normalize_sequence(sequence_parts, path, header),
                        )
                    )
                header = line[1:].strip()
                if not header:
                    raise ValueError(f"{path}:{line_number} has an empty FASTA header.")
                sequence_parts = []
            else:
                if header is None:
                    raise ValueError(f"{path}:{line_number} has sequence before the first header.")
                sequence_parts.append(line)

    if header is not None:
        records.append(
            FastaRecord(
                source_path=path,
                source_role=source_role,
                source_index=len(records) + 1,
                original_id=first_token(header),
                header=header,
                sequence=normalize_sequence(sequence_parts, path, header),
            )
        )

    if not records:
        raise ValueError(f"FASTA input has no valid records: {path}")
    return records


def blast_safe_id(original_id: str) -> str:
    safe = SAFE_ID_RE.sub("_", original_id).strip("._:-")
    if not safe:
        raise ValueError(f"Could not build a BLAST-safe ID from original ID: {original_id!r}")
    if safe[0].isdigit():
        safe = f"ARG_{safe}"
    if len(safe) > MAX_BLAST_LOCAL_ID_LENGTH:
        suffix = hashlib.sha1(original_id.encode("utf-8")).hexdigest()[:8]
        prefix_len = MAX_BLAST_LOCAL_ID_LENGTH - len(suffix) - 1
        safe = f"{safe[:prefix_len].rstrip('._-')}_{suffix}"
    return safe


def sequence_md5(sequence: str) -> str:
    return hashlib.md5(sequence.encode("ascii")).hexdigest()


def build_records(records: list[FastaRecord]) -> tuple[list[tuple[str, str]], list[ManifestRow]]:
    seen_original_ids: dict[str, Path] = {}
    seen_candidate_ids: dict[str, str] = {}
    seen_sequences: dict[str, str] = {}
    fasta_records: list[tuple[str, str]] = []
    manifest_rows: list[ManifestRow] = []

    for record in records:
        previous_path = seen_original_ids.get(record.original_id)
        if previous_path is not None:
            raise ValueError(
                f"Duplicate FASTA ID {record.original_id!r} in {record.source_path}; "
                f"already seen in {previous_path}."
            )
        seen_original_ids[record.original_id] = record.source_path

        candidate_id = blast_safe_id(record.original_id)
        previous_original = seen_candidate_ids.get(candidate_id)
        if previous_original is not None:
            raise ValueError(
                f"Normalized FASTA ID collision for {candidate_id!r}: "
                f"{previous_original!r} and {record.original_id!r}."
            )
        seen_candidate_ids[candidate_id] = record.original_id

        digest = sequence_md5(record.sequence)
        duplicate_of = seen_sequences.get(digest, "")
        if duplicate_of:
            new_id = duplicate_of
            kept = "0"
        else:
            new_id = candidate_id
            kept = "1"
            seen_sequences[digest] = new_id
            fasta_records.append((new_id, record.sequence))

        manifest_rows.append(
            ManifestRow(
                source_path=str(record.source_path),
                source_role=record.source_role,
                source_index=record.source_index,
                original_id=record.original_id,
                original_header=record.header,
                candidate_id=candidate_id,
                new_id=new_id,
                length=len(record.sequence),
                sequence_md5=digest,
                kept=kept,
                duplicate_of=duplicate_of,
            )
        )

    if not fasta_records:
        raise ValueError("No non-duplicate sequences remained for the ARG reference.")
    return fasta_records, manifest_rows


def write_fasta(path: Path, records: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for seq_id, sequence in records:
            fh.write(f">{seq_id}\n")
            for start in range(0, len(sequence), 80):
                fh.write(f"{sequence[start:start + 80]}\n")


def write_manifest(path: Path, rows: list[ManifestRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_path",
        "source_role",
        "source_index",
        "original_id",
        "original_header",
        "candidate_id",
        "new_id",
        "length",
        "sequence_md5",
        "kept",
        "duplicate_of",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


def makeblastdb(out_fasta: Path, prefix: Path) -> None:
    if shutil.which("makeblastdb") is None:
        raise RuntimeError("makeblastdb not found in PATH.")
    prefix.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "makeblastdb",
        "-in",
        str(out_fasta),
        "-dbtype",
        "nucl",
        "-parse_seqids",
        "-out",
        str(prefix),
    ]
    subprocess.run(command, check=True)


def collect_inputs(source_fastas: list[str], manual_fastas: list[str]) -> list[FastaRecord]:
    records: list[FastaRecord] = []
    for source_fasta in source_fastas:
        records.extend(parse_fasta(Path(source_fasta), "source"))
    for manual_fasta in manual_fastas:
        records.extend(parse_fasta(Path(manual_fasta), "manual"))
    if not records:
        raise ValueError("No FASTA inputs were provided.")
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-fasta",
        action="append",
        default=[],
        help=(
            "Primary ARG source FASTA. May be supplied multiple times. "
            f"Default: {DEFAULT_CARD_SOURCE_FASTA}"
        ),
    )
    parser.add_argument(
        "--manual-fasta",
        action="append",
        default=[],
        help="Optional manually curated ARG FASTA. May be supplied multiple times.",
    )
    parser.add_argument("--out-fasta", default=str(DEFAULT_ARG_FASTA))
    parser.add_argument("--manifest", default=str(DEFAULT_ARG_MANIFEST))
    parser.add_argument("--makeblastdb-prefix", default=str(DEFAULT_ARG_DB_PREFIX))
    parser.add_argument(
        "--skip-makeblastdb",
        action="store_true",
        help="Write FASTA/manifest only. Use only for local validation when BLAST is unavailable.",
    )
    args = parser.parse_args()

    source_fastas = args.source_fasta or [str(DEFAULT_CARD_SOURCE_FASTA)]
    records = collect_inputs(source_fastas, args.manual_fasta)
    fasta_records, manifest_rows = build_records(records)

    out_fasta = Path(args.out_fasta)
    manifest = Path(args.manifest)
    write_fasta(out_fasta, fasta_records)
    write_manifest(manifest, manifest_rows)
    if not args.skip_makeblastdb:
        makeblastdb(out_fasta, Path(args.makeblastdb_prefix))

    duplicate_count = sum(1 for row in manifest_rows if row.kept == "0")
    print(f"Input records: {len(manifest_rows)}")
    print(f"Unique sequences written: {len(fasta_records)}")
    print(f"Exact duplicate sequences: {duplicate_count}")
    print(f"Reference FASTA: {out_fasta}")
    print(f"Manifest: {manifest}")
    if args.skip_makeblastdb:
        print("BLAST database: skipped")
    else:
        print(f"BLAST database prefix: {Path(args.makeblastdb_prefix)}")


if __name__ == "__main__":
    main()
