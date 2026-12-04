#!/usr/bin/env python3
"""Aggregate CARD ARG subtype features into family-level presence features.

The first IPM baseline uses one BLAST subject ID per feature.  CARD contains
many near-identical beta-lactamase subtypes, so the L1 model can spread signal
across hundreds of correlated columns.  This helper builds an OR-aggregated
matrix keyed by a CARD annotation column such as ``AMR Gene Family``.
"""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path

import pandas as pd

from wgs_project_paths import DEFAULT_ARG_MANIFEST, IPM_OUTPUT_DIR


FIXED_PRESENCE_COLUMNS = [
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
]
CARD_COLUMNS = [
    "ARO Accession",
    "ARO Name",
    "Model Name",
    "AMR Gene Family",
    "Drug Class",
    "Resistance Mechanism",
    "CARD Short Name",
]


def read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file does not exist: {path}")
    return pd.read_csv(path, sep="\t", dtype=str)


def extract_aro(value: object) -> str:
    match = re.search(r"ARO[:_](\d+)", "" if pd.isna(value) else str(value))
    return f"ARO:{match.group(1)}" if match else ""


def clean_text(value: object) -> str:
    return "" if pd.isna(value) else str(value)


def safe_feature_name(prefix: str, value: str) -> str:
    """Build a compact matrix column name while preserving readable labels."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._-")
    if not cleaned:
        cleaned = "unannotated"
    name = f"{prefix}_{cleaned}"
    if len(name) > 120:
        suffix = hashlib.sha1(value.encode("utf-8")).hexdigest()[:10]
        name = f"{name[:109].rstrip('._-')}_{suffix}"
    return name


def collapse_card_index(aro_index: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in CARD_COLUMNS if column not in aro_index.columns]
    if missing:
        raise ValueError(f"aro_index.tsv is missing columns: {', '.join(missing)}")

    card = aro_index[CARD_COLUMNS].copy()
    for column in CARD_COLUMNS:
        card[column] = card[column].map(clean_text)

    rows: list[dict[str, str]] = []
    for accession, group in card.groupby("ARO Accession", dropna=False):
        row = {"aro_accession": accession}
        for column in CARD_COLUMNS[1:]:
            values = sorted({value for value in group[column] if value})
            row[column] = "; ".join(values)
        rows.append(row)
    return pd.DataFrame(rows)


def feature_annotation_map(manifest_tsv: Path, aro_index_tsv: Path) -> pd.DataFrame:
    manifest = read_tsv(manifest_tsv)
    required = ["new_id", "original_id", "original_header"]
    missing = [column for column in required if column not in manifest.columns]
    if missing:
        raise ValueError(f"ARG manifest is missing columns: {', '.join(missing)}")

    manifest = manifest.rename(columns={"new_id": "feature"}).copy()
    manifest["aro_accession"] = manifest["original_id"].map(extract_aro)
    manifest = manifest[["feature", "original_id", "original_header", "aro_accession"]].drop_duplicates(
        "feature"
    )
    return manifest.merge(collapse_card_index(read_tsv(aro_index_tsv)), on="aro_accession", how="left")


def choose_group_value(row: pd.Series, group_by: str) -> str:
    value = clean_text(row.get(group_by, ""))
    if value:
        return value

    # Keep unannotated rows usable rather than silently dropping model features.
    for fallback in ["CARD Short Name", "ARO Name", "aro_accession", "feature"]:
        value = clean_text(row.get(fallback, ""))
        if value:
            return value
    return clean_text(row["feature"])


def aggregate_presence(
    presence_tsv: Path,
    manifest_tsv: Path,
    aro_index_tsv: Path,
    group_by: str,
    prefix: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if group_by not in CARD_COLUMNS[1:]:
        raise ValueError(
            f"--group-by must be one of: {', '.join(CARD_COLUMNS[1:])}. Got: {group_by}"
        )

    presence = read_tsv(presence_tsv)
    fixed = [column for column in FIXED_PRESENCE_COLUMNS if column in presence.columns]
    feature_cols = [column for column in presence.columns if column not in set(FIXED_PRESENCE_COLUMNS)]
    if not feature_cols:
        raise ValueError("Presence matrix contains no ARG feature columns.")
    presence[feature_cols] = presence[feature_cols].astype(int)

    annotations = feature_annotation_map(manifest_tsv, aro_index_tsv)
    annotations = annotations[annotations["feature"].isin(feature_cols)].copy()
    missing_annotations = sorted(set(feature_cols) - set(annotations["feature"]))
    if missing_annotations:
        rows = [
            {"feature": feature, "original_id": "", "original_header": "", "aro_accession": ""}
            for feature in missing_annotations
        ]
        annotations = pd.concat([annotations, pd.DataFrame(rows)], ignore_index=True)

    annotations["group_value"] = annotations.apply(lambda row: choose_group_value(row, group_by), axis=1)
    group_values = sorted(set(annotations["group_value"]))
    base_names = {value: safe_feature_name(prefix, value) for value in group_values}
    base_counts = pd.Series(list(base_names.values())).value_counts()
    duplicate_bases = {
        name
        for name in base_names.values()
        if base_counts[name] > 1
    }
    value_to_name = {}
    for value, base_name in base_names.items():
        if base_name in duplicate_bases:
            suffix = hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]
            base_name = f"{base_name}_{suffix}"
        value_to_name[value] = base_name
    annotations["aggregate_feature"] = annotations["group_value"].map(value_to_name)

    out = presence[fixed].copy()
    summary_rows: list[dict[str, object]] = []
    for aggregate_feature, group in annotations.groupby("aggregate_feature"):
        source_features = sorted(set(group["feature"]) & set(feature_cols))
        out[aggregate_feature] = presence[source_features].max(axis=1)
        summary_rows.append(
            {
                "aggregate_feature": aggregate_feature,
                "group_by": group_by,
                "group_value": group["group_value"].iloc[0],
                "source_feature_count": len(source_features),
                "overall_present": int(out[aggregate_feature].sum()),
            }
        )

    feature_map = annotations.sort_values(["aggregate_feature", "feature"])
    summary = pd.DataFrame(summary_rows).sort_values(
        ["source_feature_count", "overall_present", "aggregate_feature"],
        ascending=[False, False, True],
    )
    return out, feature_map, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presence-tsv", default=str(IPM_OUTPUT_DIR / "ipm_arg_presence.tsv"))
    parser.add_argument("--manifest", default=str(DEFAULT_ARG_MANIFEST))
    parser.add_argument(
        "--aro-index",
        required=True,
        help="CARD aro_index.tsv from the same CARD download used to build the reference.",
    )
    parser.add_argument("--out", default=str(IPM_OUTPUT_DIR / "ipm_arg_family_presence.tsv"))
    parser.add_argument("--feature-map-out", default=str(IPM_OUTPUT_DIR / "ipm_arg_family_feature_map.tsv"))
    parser.add_argument("--summary-out", default=str(IPM_OUTPUT_DIR / "ipm_arg_family_summary.tsv"))
    parser.add_argument("--group-by", default="AMR Gene Family")
    parser.add_argument("--prefix", default="arg_family")
    args = parser.parse_args()

    matrix, feature_map, summary = aggregate_presence(
        Path(args.presence_tsv),
        Path(args.manifest),
        Path(args.aro_index),
        args.group_by,
        args.prefix,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(out, sep="\t", index=False)
    feature_map.to_csv(args.feature_map_out, sep="\t", index=False)
    summary.to_csv(args.summary_out, sep="\t", index=False)

    print(f"Input features: {len(feature_map)}")
    print(f"Aggregated features: {len([c for c in matrix.columns if c not in FIXED_PRESENCE_COLUMNS])}")
    print(f"Matrix: {out}")
    print(f"Feature map: {Path(args.feature_map_out)}")
    print(f"Summary: {Path(args.summary_out)}")


if __name__ == "__main__":
    main()
