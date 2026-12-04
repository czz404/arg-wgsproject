#!/usr/bin/env python3
"""Build strand-aware refined IS-ARG features from ARG and IS BLAST hits."""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path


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
            if not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) != len(BLAST_COLUMNS):
                raise ValueError(f"{path}:{line_number} has {len(parts)} columns; expected {len(BLAST_COLUMNS)}.")
            rec = dict(zip(BLAST_COLUMNS, parts, strict=True))
            pident = float(rec["pident"])
            length = int(rec["length"])
            slen = int(rec["slen"])
            coverage = 100.0 * length / slen if slen else 0.0
            if pident < min_identity or coverage < min_subject_coverage:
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
                    subject_coverage=coverage,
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
        sample_id = path.name.removesuffix(".blast.tsv")
        if sample_id not in required_sample_ids:
            continue
        by_sample[sample_id] = parse_blast_hits(sample_id, path, min_identity, min_subject_coverage)
    missing = sorted(required_sample_ids - set(by_sample))
    if missing:
        raise FileNotFoundError(
            f"Missing BLAST outputs in {blast_dir} for {len(missing)} samples. First missing: {missing[0]}"
        )
    return by_sample


def interval_distance(left: Hit, right: Hit) -> int:
    if left.end < right.start:
        return right.start - left.end
    if right.end < left.start:
        return left.start - right.end
    return 0


def relative_to_arg(is_hit: Hit, arg_hit: Hit) -> str:
    if interval_distance(is_hit, arg_hit) == 0:
        return "overlap"
    is_before_arg = is_hit.end < arg_hit.start
    if arg_hit.strand == "+":
        return "upstream" if is_before_arg else "downstream"
    return "downstream" if is_before_arg else "upstream"


def clean_token(value: str) -> str:
    token = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    return token.strip("_") or "unknown"


def gene_name(feature_id: str) -> str:
    """Extract the biological name from CARD/ISfinder-like BLAST subject IDs."""
    text = str(feature_id)
    # CARD IDs in this project look like:
    # gb_AY055428.1_-_20268-21084_ARO_3000412_sul2
    # gb_AB013298.1_2295-3195_ARO_3000319_mphC
    # Keep the full suffix after ARO_<number> so names such as tet_B and
    # AAC_6_-Ian are not truncated to B or -Ian.
    match = re.search(r"(?:^|_)ARO_\d+_(.+)$", text)
    if match:
        return match.group(1)
    match = re.search(r"(?:^|_)ARO[:_]\d+[_ ](.+)$", text)
    if match:
        return match.group(1)
    # Normalized ISfinder IDs usually start with the IS family/name.  Preserve
    # that token instead of taking the final underscore-delimited fragment.
    match = re.search(r"(IS[A-Za-z0-9][A-Za-z0-9_.-]*)", text)
    if match:
        return match.group(1)
    parts = text.split("_")
    return parts[-1] if parts else text


def is_family(feature_id: str) -> str:
    name = gene_name(feature_id)
    match = re.search(r"(IS[A-Za-z0-9][A-Za-z0-9.-]*)", name)
    return match.group(1) if match else name


def arg_family(feature_id: str) -> str:
    name = gene_name(feature_id)
    upper = name.upper()
    for token in ["OXA", "ADC", "NDM", "IMP", "VIM", "KPC", "GES", "TEM", "SHV", "PER"]:
        if upper.startswith(token):
            return token
    for token in ["AAC", "APH", "ANT", "AAD", "ARM", "SUL", "TET", "MPH", "MSR", "CAT", "DFR", "QAC"]:
        if upper.startswith(token):
            return token
    return name.split("-")[0]


def orientation_relation(is_hit: Hit, arg_hit: Hit) -> str:
    if is_hit.strand == arg_hit.strand:
        return "same_strand"
    if is_hit.strand in {"+", "-"} and arg_hit.strand in {"+", "-"}:
        return "opposite_strand"
    return "unknown"


def orientation_compatible(is_hit: Hit, arg_hit: Hit, relative: str) -> str:
    if relative != "upstream":
        return "not_applicable"
    if is_hit.strand == arg_hit.strand:
        return "compatible_same_strand"
    if is_hit.strand in {"+", "-"} and arg_hit.strand in {"+", "-"}:
        return "incompatible_opposite_strand"
    return "unknown"


def known_promoter_candidate(is_hit: Hit, arg_hit: Hit, relative: str, distance: int) -> str:
    if relative != "upstream" or distance > 1000:
        return "0"
    is_name = is_family(is_hit.feature_id).upper()
    arg_name = gene_name(arg_hit.feature_id).upper()
    if "ISABA1" in is_name and (arg_name.startswith("OXA") or arg_name.startswith("ADC")):
        return "1"
    if "ISABA1" in is_name and ("OXA-23" in arg_name or "ADC" in arg_name):
        return "1"
    return "0"


def refined_feature_names(is_hit: Hit, arg_hit: Hit, relative: str, distance: int) -> set[str]:
    is_name = clean_token(is_family(is_hit.feature_id))
    arg_name = clean_token(arg_family(arg_hit.feature_id))
    base = f"ISARG|{is_name}|{arg_name}"
    features = {f"{base}|any_direction_5kb"}
    if relative == "overlap":
        features.add(f"{base}|overlap")
    elif relative == "upstream":
        if distance <= 500:
            features.add(f"{base}|upstream_500bp")
        if distance <= 1000:
            features.add(f"{base}|upstream_1kb")
        features.add(f"{base}|upstream_5kb")
    elif relative == "downstream":
        if distance <= 1000:
            features.add(f"{base}|downstream_1kb")
        features.add(f"{base}|downstream_5kb")
    orientation = orientation_compatible(is_hit, arg_hit, relative)
    if orientation == "compatible_same_strand":
        features.add(f"{base}|orientation_compatible")
    if known_promoter_candidate(is_hit, arg_hit, relative, distance) == "1":
        features.add(f"{base}|known_promoter_candidate")
    return features


def pair_hits(
    arg_hits_by_sample: dict[str, list[Hit]],
    is_hits_by_sample: dict[str, list[Hit]],
    max_distance_bp: int,
) -> tuple[dict[str, set[str]], list[dict[str, object]]]:
    features_by_sample = {sample_id: set() for sample_id in arg_hits_by_sample}
    detail_rows: list[dict[str, object]] = []
    for sample_id, arg_hits in arg_hits_by_sample.items():
        is_by_contig: dict[str, list[Hit]] = {}
        for is_hit in is_hits_by_sample.get(sample_id, []):
            is_by_contig.setdefault(is_hit.contig, []).append(is_hit)
        for arg_hit in arg_hits:
            for is_hit in is_by_contig.get(arg_hit.contig, []):
                distance = interval_distance(is_hit, arg_hit)
                if distance > max_distance_bp:
                    continue
                relative = relative_to_arg(is_hit, arg_hit)
                feature_names = refined_feature_names(is_hit, arg_hit, relative, distance)
                features_by_sample[sample_id].update(feature_names)
                detail_rows.append(
                    {
                        "strain_id": sample_id,
                        "contig": arg_hit.contig,
                        "distance_bp": distance,
                        "relative_to_arg": relative,
                        "orientation_relation": orientation_relation(is_hit, arg_hit),
                        "orientation_compatible": orientation_compatible(is_hit, arg_hit, relative),
                        "known_promoter_candidate": known_promoter_candidate(is_hit, arg_hit, relative, distance),
                        "refined_features": ";".join(sorted(feature_names)),
                        "is_feature": is_hit.feature_id,
                        "is_family": is_family(is_hit.feature_id),
                        "is_start": is_hit.start,
                        "is_end": is_hit.end,
                        "is_strand": is_hit.strand,
                        "is_pident": is_hit.pident,
                        "is_subject_coverage": is_hit.subject_coverage,
                        "arg_feature": arg_hit.feature_id,
                        "arg_gene": gene_name(arg_hit.feature_id),
                        "arg_family": arg_family(arg_hit.feature_id),
                        "arg_start": arg_hit.start,
                        "arg_end": arg_hit.end,
                        "arg_strand": arg_hit.strand,
                        "arg_pident": arg_hit.pident,
                        "arg_subject_coverage": arg_hit.subject_coverage,
                    }
                )
    return features_by_sample, detail_rows


def read_presence_matrix(path: Path) -> tuple[list[dict[str, str]], list[str], list[str]]:
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        rows = list(reader)
        columns = list(reader.fieldnames or [])
    fixed = [column for column in columns if column in FIXED_COLUMN_SET]
    features = [column for column in columns if column not in FIXED_COLUMN_SET]
    if "strain_id" not in fixed:
        raise ValueError(f"Presence matrix is missing strain_id: {path}")
    return rows, fixed, features


def write_matrix(
    path: Path,
    metadata_rows: list[dict[str, str]],
    required_sample_ids: set[str],
    feature_sets: dict[str, set[str]],
) -> None:
    features = sorted(set().union(*feature_sets.values())) if feature_sets else []
    metadata_columns = [column for column in FIXED_COLUMNS if metadata_rows and column in metadata_rows[0]]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(metadata_columns + features)
        for row in metadata_rows:
            sample_id = row["strain_id"]
            if sample_id not in required_sample_ids:
                continue
            sample_features = feature_sets.get(sample_id, set())
            writer.writerow(
                [row.get(column, "") for column in metadata_columns]
                + ["1" if feature in sample_features else "0" for feature in features]
            )


def write_arg_combined_matrix(
    path: Path,
    arg_presence_tsv: Path,
    required_sample_ids: set[str],
    extra_feature_sets: dict[str, set[str]],
) -> None:
    rows, fixed_columns, arg_features = read_presence_matrix(arg_presence_tsv)
    missing = sorted(required_sample_ids - {row["strain_id"] for row in rows})
    if missing:
        raise ValueError(f"ARG presence matrix is missing {len(missing)} samples. First missing: {missing[0]}")
    extra_features = sorted(set().union(*extra_feature_sets.values())) if extra_feature_sets else []
    duplicate = sorted(set(arg_features) & set(extra_features))
    if duplicate:
        raise ValueError(f"ARG and refined IS-ARG feature names overlap. First overlap: {duplicate[0]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(fixed_columns + arg_features + extra_features)
        for row in rows:
            sample_id = row["strain_id"]
            if sample_id not in required_sample_ids:
                continue
            sample_features = extra_feature_sets.get(sample_id, set())
            writer.writerow(
                [row.get(column, "") for column in fixed_columns]
                + [row.get(feature, "0") for feature in arg_features]
                + ["1" if feature in sample_features else "0" for feature in extra_features]
            )


def write_pair_details(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "strain_id",
        "contig",
        "distance_bp",
        "relative_to_arg",
        "orientation_relation",
        "orientation_compatible",
        "known_promoter_candidate",
        "refined_features",
        "is_feature",
        "is_family",
        "is_start",
        "is_end",
        "is_strand",
        "is_pident",
        "is_subject_coverage",
        "arg_feature",
        "arg_gene",
        "arg_family",
        "arg_start",
        "arg_end",
        "arg_strand",
        "arg_pident",
        "arg_subject_coverage",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_summary(path: Path, pair_rows: list[dict[str, object]], feature_sets: dict[str, set[str]]) -> None:
    feature_counts: dict[str, int] = {}
    for features in feature_sets.values():
        for feature in features:
            feature_counts[feature] = feature_counts.get(feature, 0) + 1
    rows = [
        {"feature": feature, "sample_count_present": count}
        for feature, count in sorted(feature_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["feature", "sample_count_present"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--arg-blast-dir", required=True)
    parser.add_argument("--is-blast-dir", required=True)
    parser.add_argument("--arg-presence-tsv", required=True)
    parser.add_argument("--outdir", required=True)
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
    refined_features, pair_rows = pair_hits(arg_hits, is_hits, args.max_distance_bp)

    outdir = Path(args.outdir)
    write_pair_details(outdir / "ipm_refined_is_arg_pair_hits.tsv", pair_rows)
    write_matrix(outdir / "ipm_refined_isarg_presence.tsv", metadata_rows, required_ids, refined_features)
    write_arg_combined_matrix(
        outdir / "ipm_arg_plus_refined_isarg_presence.tsv",
        Path(args.arg_presence_tsv),
        required_ids,
        refined_features,
    )
    write_summary(outdir / "ipm_refined_isarg_summary.tsv", pair_rows, refined_features)

    feature_count = len(set().union(*refined_features.values())) if refined_features else 0
    print(f"Samples: {len(required_ids)}")
    print(f"Refined IS-ARG features: {feature_count}")
    print(f"Pair hit rows: {len(pair_rows)}")
    print(f"Output directory: {outdir}")


if __name__ == "__main__":
    main()
