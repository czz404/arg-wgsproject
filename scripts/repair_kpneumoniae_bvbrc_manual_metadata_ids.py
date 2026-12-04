#!/usr/bin/env python3
"""Repair K. pneumoniae BV-BRC manual metadata download IDs.

BV-BRC can return unversioned assembly_accession values such as
``GCA_900180645``.  Those are useful audit metadata, but they are not stable
sample/download IDs for this pipeline: the NCBI downloader writes versioned
FASTA filenames, while QC looks files up by ``strain_id``.

For affected rows, this script switches the canonical download/sample key from
the unversioned NCBI accession to ``bvbrc_genome_id`` and sets
``download_source=bvbrc``.  It preserves ``assembly_accession`` for audit.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
from collections import Counter
from pathlib import Path


NCBI_ACCESSION_RE = re.compile(r"^GC[AF]_\d+\.\d+$")
NCBI_PREFIX_RE = re.compile(r"^GC[AF]_\d+$")


def read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"Input TSV has no header: {path}")
        rows = [{key: (value or "").strip() for key, value in row.items()} for row in reader]
    return list(reader.fieldnames), rows


def write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def repair_rows(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], Counter[str]]:
    counts: Counter[str] = Counter()
    repaired: list[dict[str, str]] = []
    seen_after: Counter[str] = Counter()
    for row in rows:
        out = dict(row)
        strain_id = out.get("strain_id", "")
        download_source = out.get("download_source", "").lower()
        bvbrc_genome_id = out.get("bvbrc_genome_id", "")

        if download_source == "ncbi" and NCBI_PREFIX_RE.match(strain_id):
            if not bvbrc_genome_id:
                raise ValueError(f"Cannot repair unversioned NCBI id without bvbrc_genome_id: {strain_id}")
            out["strain_id"] = bvbrc_genome_id
            out["download_source"] = "bvbrc"
            counts["repaired_unversioned_ncbi_to_bvbrc"] += 1
        elif download_source == "ncbi" and not NCBI_ACCESSION_RE.match(strain_id):
            counts["other_invalid_ncbi_rows"] += 1

        seen_after[out.get("strain_id", "")] += 1
        repaired.append(out)

    counts["rows"] = len(rows)
    counts["duplicate_strain_ids_after_repair"] = sum(1 for count in seen_after.values() if count > 1)
    counts.update({f"download_source_after_{key}": value for key, value in Counter(r.get("download_source", "") for r in repaired).items()})
    return repaired, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-tsv", required=True)
    parser.add_argument("--output-tsv", default="")
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite --input-tsv after writing a .pre_id_repair.tsv backup.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_tsv)
    if args.in_place and args.output_tsv:
        raise ValueError("Use either --in-place or --output-tsv, not both.")
    output_path = input_path if args.in_place else Path(args.output_tsv)
    if not args.in_place and not args.output_tsv:
        raise ValueError("Provide --output-tsv or --in-place.")

    fieldnames, rows = read_tsv(input_path)
    missing = [column for column in ["strain_id", "download_source", "bvbrc_genome_id"] if column not in fieldnames]
    if missing:
        raise ValueError(f"Input TSV is missing required columns: {', '.join(missing)}")

    repaired, counts = repair_rows(rows)
    if args.in_place:
        backup = input_path.with_suffix(input_path.suffix + ".pre_id_repair.tsv")
        shutil.copy2(input_path, backup)
        counts["backup"] = str(backup)

    write_tsv(output_path, fieldnames, repaired)
    counts["output_tsv"] = str(output_path)
    print(json.dumps(dict(counts), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
