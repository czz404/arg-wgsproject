#!/usr/bin/env python3
"""Build IS presence and IS-ARG pair features from per-sample BLAST hits.

This script is the second-stage feature extractor for A. baumannii WGS models.
It keeps the existing ARG-only baseline unchanged and adds two optional feature
blocks:

  - IS|<is_id>|presence
  - ISARG|<is_id>|<arg_id>|within_<N>bp|<relative_position>

The input BLAST files must use the same outfmt as ``run_arg_blast.py``:

  qseqid sseqid pident length bitscore qlen slen qstart qend sstart send evalue

The query is the assembly FASTA, so ``qseqid/qstart/qend`` define genomic
coordinates on an assembly contig.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

from wgs_project_paths import DEFAULT_ARG_BLAST_DIR, IPM_OUTPUT_DIR


BLAST_COLUMNS = [
    "qseqid",
    "sseqid",
    "pident",
    "length",
    "bitscore",
    "qlen",
    "slen",
    "qstart",
    "qend",
    "sstart",
    "send",
    "evalue",
]
FIXED_COLUMNS = [
    "strain_id",
    "model_drug",
    "model_label",
    "imipenem",
    "ceftazidime",
    "cefepime",
    "ciprofloxacin",
    "mlst",
    "download_source",
    "assembly_path",
    "pass_basic_qc",
    "split",
    "label",
]
FIXED_COLUMN_SET = set(FIXED_COLUMNS)


@dataclass(frozen=True)
class Hit:
    sample_id: str
    contig: str
    feature_id: str
    qstart: int
    qend: int
    start: int
    end: int
    strand: str
    pident: float
    subject_coverage: float
    bitscore: float


def read_metadata(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def qc_sample_ids(rows: list[dict[str, str]]) -> set[str]:
    return {
        row["strain_id"]
        for row in rows
        if row.get("pass_basic_qc", "1") == "1" and row.get("split", "train") in {"train", "test"}
    }


def parse_blast_hits(
    sample_id: str,
    path: Path,
    min_identity: float,
    min_subject_coverage: float,
) -> list[Hit]:
    hits: list[Hit] = []
    with path.open(encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(BLAST_COLUMNS):
                raise ValueError(
                    f"{path}:{line_number} has {len(parts)} columns; expected {len(BLAST_COLUMNS)}."
                )
            rec = dict(zip(BLAST_COLUMNS, parts, strict=True))
            pident = float(rec["pident"])
            length = int(rec["length"])
            slen = int(rec["slen"])
            subject_coverage = 100.0 * length / slen if slen else 0.0
            if pident < min_identity or subject_coverage < min_subject_coverage:
                continue
            qstart = int(rec["qstart"])
            qend = int(rec["qend"])
            hits.append(
                Hit(
                    sample_id=sample_id,
                    contig=rec["qseqid"],
                    feature_id=rec["sseqid"],
                    qstart=qstart,
                    qend=qend,
                    start=min(qstart, qend),
                    end=max(qstart, qend),
                    strand="+" if qstart <= qend else "-",
                    pident=pident,
                    subject_coverage=subject_coverage,
                    bitscore=float(rec["bitscore"]),
                )
            )
    return hits


def read_blast_dir(
    blast_dir: Path,
    required_sample_ids: set[str],
    min_identity: float,
    min_subject_coverage: float,
) -> dict[str, list[Hit]]:
    by_sample: dict[str, list[Hit]] = {}
    for path in sorted(blast_dir.glob("*.blast.tsv")):
        sample_id = path.name.replace(".blast.tsv", "")
        if sample_id not in required_sample_ids:
            continue
        by_sample[sample_id] = parse_blast_hits(sample_id, path, min_identity, min_subject_coverage)

    missing = sorted(required_sample_ids - set(by_sample))
    if missing:
        raise FileNotFoundError(
            f"Missing BLAST outputs in {blast_dir} for {len(missing)} samples. "
            f"First missing: {missing[0]}"
        )
    return by_sample


def interval_distance(left: Hit, right: Hit) -> int:
    if left.end < right.start:
        return right.start - left.end
    if right.end < left.start:
        return left.start - right.end
    return 0


def relative_to_arg(is_hit: Hit, arg_hit: Hit) -> str:
    """Return IS position relative to ARG transcription direction."""
    if interval_distance(is_hit, arg_hit) == 0:
        return "overlap"
    is_before_arg = is_hit.end < arg_hit.start
    if arg_hit.strand == "+":
        return "upstream" if is_before_arg else "downstream"
    return "downstream" if is_before_arg else "upstream"


def pair_hits(
    arg_hits_by_sample: dict[str, list[Hit]],
    is_hits_by_sample: dict[str, list[Hit]],
    max_distance_bp: int,
) -> tuple[dict[str, set[str]], list[dict[str, object]]]:
    features_by_sample: dict[str, set[str]] = {sample_id: set() for sample_id in arg_hits_by_sample}
    detail_rows: list[dict[str, object]] = []
    for sample_id, arg_hits in arg_hits_by_sample.items():
        is_hits = is_hits_by_sample.get(sample_id, [])
        is_by_contig: dict[str, list[Hit]] = {}
        for is_hit in is_hits:
            is_by_contig.setdefault(is_hit.contig, []).append(is_hit)

        for arg_hit in arg_hits:
            for is_hit in is_by_contig.get(arg_hit.contig, []):
                distance = interval_distance(is_hit, arg_hit)
                if distance > max_distance_bp:
                    continue
                relative = relative_to_arg(is_hit, arg_hit)
                feature = (
                    f"ISARG|{is_hit.feature_id}|{arg_hit.feature_id}|"
                    f"within_{max_distance_bp}bp|{relative}"
                )
                features_by_sample[sample_id].add(feature)
                detail_rows.append(
                    {
                        "strain_id": sample_id,
                        "pair_feature": feature,
                        "contig": arg_hit.contig,
                        "distance_bp": distance,
                        "relative_to_arg": relative,
                        "is_feature": is_hit.feature_id,
                        "is_start": is_hit.start,
                        "is_end": is_hit.end,
                        "is_strand": is_hit.strand,
                        "is_pident": is_hit.pident,
                        "is_subject_coverage": is_hit.subject_coverage,
                        "arg_feature": arg_hit.feature_id,
                        "arg_start": arg_hit.start,
                        "arg_end": arg_hit.end,
                        "arg_strand": arg_hit.strand,
                        "arg_pident": arg_hit.pident,
                        "arg_subject_coverage": arg_hit.subject_coverage,
                    }
                )
    return features_by_sample, detail_rows


def write_matrix(
    path: Path,
    metadata_rows: list[dict[str, str]],
    required_sample_ids: set[str],
    feature_sets: dict[str, set[str]],
) -> None:
    features = sorted(set().union(*feature_sets.values())) if feature_sets else []
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_columns = [column for column in FIXED_COLUMNS if metadata_rows and column in metadata_rows[0]]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(metadata_columns + features)
        for row in metadata_rows:
            sample_id = row["strain_id"]
            if sample_id not in required_sample_ids:
                continue
            sample_features = feature_sets.get(sample_id, set())
            writer.writerow(
                [
                    *[
                        sample_id if column == "strain_id" else row.get(column, "")
                        for column in metadata_columns
                    ],
                    *["1" if feature in sample_features else "0" for feature in features],
                ]
            )


def write_pair_details(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "strain_id",
        "pair_feature",
        "contig",
        "distance_bp",
        "relative_to_arg",
        "is_feature",
        "is_start",
        "is_end",
        "is_strand",
        "is_pident",
        "is_subject_coverage",
        "arg_feature",
        "arg_start",
        "arg_end",
        "arg_strand",
        "arg_pident",
        "arg_subject_coverage",
    ]
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def read_presence_matrix(path: Path) -> tuple[list[dict[str, str]], list[str], list[str]]:
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    if not rows:
        raise ValueError(f"Presence matrix has no rows: {path}")
    fixed = [column for column in columns if column in FIXED_COLUMN_SET]
    features = [column for column in columns if column not in FIXED_COLUMN_SET]
    if "strain_id" not in fixed:
        raise ValueError(f"Presence matrix is missing strain_id: {path}")
    return rows, fixed, features


def write_arg_combined_matrix(
    path: Path,
    arg_presence_tsv: Path,
    required_sample_ids: set[str],
    extra_feature_sets: dict[str, set[str]],
) -> None:
    """Append one optional feature block to an existing ARG presence matrix.

    The ARG matrix remains the source of row order and metadata.  This prevents
    subtle drift when downstream model training joins the matrix back to the
    split TSV.
    """
    arg_rows, fixed_columns, arg_features = read_presence_matrix(arg_presence_tsv)
    arg_by_sample = {row["strain_id"]: row for row in arg_rows}
    missing = sorted(required_sample_ids - set(arg_by_sample))
    if missing:
        raise ValueError(
            f"ARG presence matrix is missing {len(missing)} required samples. "
            f"First missing: {missing[0]}"
        )

    extra_features = sorted(set().union(*extra_feature_sets.values())) if extra_feature_sets else []
    duplicate_features = sorted(set(arg_features) & set(extra_features))
    if duplicate_features:
        raise ValueError(
            "ARG and extra feature names overlap; refusing to write ambiguous matrix. "
            f"First overlap: {duplicate_features[0]}"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(fixed_columns + arg_features + extra_features)
        for row in arg_rows:
            sample_id = row["strain_id"]
            if sample_id not in required_sample_ids:
                continue
            extras = extra_feature_sets.get(sample_id, set())
            writer.writerow(
                [
                    *[row.get(column, "") for column in fixed_columns],
                    *[row.get(feature, "0") for feature in arg_features],
                    *["1" if feature in extras else "0" for feature in extra_features],
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", default=str(IPM_OUTPUT_DIR / "ipm_split.tsv"))
    parser.add_argument("--arg-blast-dir", default=str(DEFAULT_ARG_BLAST_DIR))
    parser.add_argument(
        "--is-blast-dir",
        required=True,
        help="Directory containing per-sample IS BLAST outputs from an IS reference database.",
    )
    parser.add_argument(
        "--arg-presence-tsv",
        default=None,
        help=(
            "Optional ARG presence matrix. When provided, the script also writes "
            "ARG+IS, ARG+IS-ARG, and ARG+IS+IS-ARG training matrices."
        ),
    )
    parser.add_argument("--out-prefix", default=str(IPM_OUTPUT_DIR / "ipm_is_arg"))
    parser.add_argument("--max-distance-bp", type=int, default=5000)
    parser.add_argument("--min-arg-identity", type=float, default=90.0)
    parser.add_argument("--min-arg-subject-coverage", type=float, default=90.0)
    parser.add_argument("--min-is-identity", type=float, default=90.0)
    parser.add_argument("--min-is-subject-coverage", type=float, default=90.0)
    args = parser.parse_args()

    metadata_rows = read_metadata(Path(args.metadata))
    required_ids = qc_sample_ids(metadata_rows)
    if not required_ids:
        raise ValueError(f"No QC-passing train/test samples found in {args.metadata}")

    arg_hits = read_blast_dir(
        Path(args.arg_blast_dir),
        required_ids,
        args.min_arg_identity,
        args.min_arg_subject_coverage,
    )
    is_hits = read_blast_dir(
        Path(args.is_blast_dir),
        required_ids,
        args.min_is_identity,
        args.min_is_subject_coverage,
    )

    is_features = {
        sample_id: {f"IS|{hit.feature_id}|presence" for hit in hits}
        for sample_id, hits in is_hits.items()
    }
    pair_features, pair_detail_rows = pair_hits(arg_hits, is_hits, args.max_distance_bp)
    combined_features = {
        sample_id: is_features.get(sample_id, set()) | pair_features.get(sample_id, set())
        for sample_id in required_ids
    }

    prefix = Path(args.out_prefix)
    write_matrix(prefix.with_name(prefix.name + "_is_presence.tsv"), metadata_rows, required_ids, is_features)
    write_matrix(prefix.with_name(prefix.name + "_is_arg_pair_presence.tsv"), metadata_rows, required_ids, pair_features)
    write_matrix(prefix.with_name(prefix.name + "_is_plus_pair_presence.tsv"), metadata_rows, required_ids, combined_features)
    write_pair_details(prefix.with_name(prefix.name + "_pair_hits.tsv"), pair_detail_rows)

    if args.arg_presence_tsv:
        arg_presence_tsv = Path(args.arg_presence_tsv)
        write_arg_combined_matrix(
            prefix.with_name(prefix.name + "_arg_plus_is_presence.tsv"),
            arg_presence_tsv,
            required_ids,
            is_features,
        )
        write_arg_combined_matrix(
            prefix.with_name(prefix.name + "_arg_plus_is_arg_pair_presence.tsv"),
            arg_presence_tsv,
            required_ids,
            pair_features,
        )
        write_arg_combined_matrix(
            prefix.with_name(prefix.name + "_arg_plus_is_plus_pair_presence.tsv"),
            arg_presence_tsv,
            required_ids,
            combined_features,
        )

    is_feature_count = len(set().union(*is_features.values())) if is_features else 0
    pair_feature_count = len(set().union(*pair_features.values())) if pair_features else 0
    print(f"Samples: {len(required_ids)}")
    print(f"IS features: {is_feature_count}")
    print(f"IS-ARG pair features: {pair_feature_count}")
    print(f"Pair hit rows: {len(pair_detail_rows)}")
    if args.arg_presence_tsv:
        print("ARG-combined matrices: written")
    print(f"Output prefix: {prefix}")


if __name__ == "__main__":
    main()
