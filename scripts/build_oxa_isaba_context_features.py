#!/usr/bin/env python3
"""Build OXA/ADC carbapenemase + ISAba1 mechanism context features for v9 Stage 1.

Reads the existing IS-ARG pair-hit table produced earlier in the pipeline
(`ipm_is_arg_pair_hits.tsv`) and emits a per-strain mechanism context feature
matrix. Optionally joins with the v2 curated model-ready matrix to produce the
v9 Stage 1 input matrix.

Design notes:
- Family classification is regex on the ARG `arg_feature` string. The CARD
  reference names follow the pattern `..._ARO_<id>_<gene>` so the `<gene>`
  segment is sufficient. Patterns covering OXA-23-like / OXA-24-40-like /
  OXA-58-like / OXA-143-like / OXA-235-like / OXA-51-like / ADC / NDM / IMP /
  VIM / KPC / GES are conservative; new alleles can be added by editing
  ARG_FAMILY_PATTERNS.
- Pair-hit rows already restrict to `within_5000bp`, so distance bins use the
  numeric `distance_bp` column rather than the existing `pair_feature` token.
- IS family normalization keeps the original IS family name plus a coarse
  ISAba1/ISAba2/ISAba3/ISAba125/IS26 grouping. Other IS families fold to
  `other_IS`; they are kept as a single column so they remain auditable but do
  not blow up the feature count.
- Strand consistency is checked only when both IS and ARG strands are present.

Output schema is intentionally compatible with `train_ipm_logistic.py`'s
`presence-tsv` contract: identifier columns first, then 0/1 (or numeric)
feature columns. All feature columns are prefixed `mech|`.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd

from wgs_project_paths import IPM_OUTPUT_DIR

ARG_FAMILY_PATTERNS: dict[str, re.Pattern[str]] = {
    "OXA-23-like":     re.compile(r"OXA[-_](23|49|73|103|105|133|134|146|165|166|167|168|169|170|171|172|225|420|423)\b", re.IGNORECASE),
    "OXA-24-40-like":  re.compile(r"OXA[-_](24|25|26|40|72|139|160|207|225|237|255|434|496|653|659|833)\b", re.IGNORECASE),
    "OXA-58-like":     re.compile(r"OXA[-_](58|96|97|164)\b", re.IGNORECASE),
    "OXA-143-like":    re.compile(r"OXA[-_](143|182|231|253|255|499)\b", re.IGNORECASE),
    "OXA-235-like":    re.compile(r"OXA[-_](235|236|237|278)\b", re.IGNORECASE),
    "OXA-51-like":     re.compile(r"OXA[-_](51|64|65|66|67|68|69|70|71|75|76|77|78|79|80|82|83|84|86|87|88|89|90|91|92|94|95|98|100|104|106|107|108|109|110|111|112|113|115|116|117|120|121|123|124|125|126|127|128|129|130|131|132)\b", re.IGNORECASE),
    "ADC":             re.compile(r"ADC[-_]\d+\b", re.IGNORECASE),
    "NDM":             re.compile(r"NDM[-_]\d+\b", re.IGNORECASE),
    "IMP":             re.compile(r"IMP[-_]\d+\b", re.IGNORECASE),
    "VIM":             re.compile(r"VIM[-_]\d+\b", re.IGNORECASE),
    "KPC":             re.compile(r"KPC[-_]\d+\b", re.IGNORECASE),
    "GES":             re.compile(r"GES[-_]\d+\b", re.IGNORECASE),
}

IS_FAMILY_GROUPS: dict[str, re.Pattern[str]] = {
    "ISAba1":   re.compile(r"^ISAba1\b", re.IGNORECASE),
    "ISAba2":   re.compile(r"^ISAba2\b", re.IGNORECASE),
    "ISAba3":   re.compile(r"^ISAba3\b", re.IGNORECASE),
    "ISAba125": re.compile(r"^ISAba125\b", re.IGNORECASE),
    "IS26":     re.compile(r"^IS26\b", re.IGNORECASE),
}

DISTANCE_BUCKETS: list[tuple[str, int]] = [
    ("le500bp", 500),
    ("le2000bp", 2000),
    ("le5000bp", 5000),
]


def classify_arg(arg_feature: str) -> list[str]:
    """Return all matching ARG family labels (carbapenemase classes)."""
    families: list[str] = []
    for family, pattern in ARG_FAMILY_PATTERNS.items():
        if pattern.search(arg_feature):
            families.append(family)
    return families


def classify_is(is_feature: str) -> str:
    for family, pattern in IS_FAMILY_GROUPS.items():
        if pattern.search(is_feature):
            return family
    return "other_IS"


def feature_columns_for_arg_family(arg_family: str) -> list[str]:
    """Generate the deterministic feature column set for one ARG family."""
    cols: list[str] = [f"mech|carbapenemase|{arg_family}|present"]
    for is_family in [*IS_FAMILY_GROUPS.keys(), "other_IS"]:
        for direction in ("upstream", "downstream"):
            for bucket_name, _ in DISTANCE_BUCKETS:
                cols.append(f"mech|{is_family}|{direction}|{bucket_name}|{arg_family}")
        cols.append(f"mech|{is_family}|upstream_le500bp_strand_consistent|{arg_family}")
    return cols


def all_feature_columns() -> list[str]:
    cols: list[str] = []
    for family in ARG_FAMILY_PATTERNS.keys():
        cols.extend(feature_columns_for_arg_family(family))
    cols.extend([
        "mech|any_class_A_carbapenemase|present",
        "mech|any_class_B_carbapenemase|present",
        "mech|any_OXA_carbapenemase|present",
        "mech|isaba1_upstream_le500bp_any_OXA_or_ADC",
        "mech|isaba1_upstream_le500bp_strand_consistent_any_OXA_or_ADC",
    ])
    return cols


def build_per_strain_features(pair_hits: pd.DataFrame, strain_ids: Iterable[str]) -> pd.DataFrame:
    columns = all_feature_columns()
    out = pd.DataFrame(0, index=list(strain_ids), columns=columns, dtype=int)
    out.index.name = "strain_id"

    if pair_hits.empty:
        return out.reset_index()

    pair_hits = pair_hits.copy()
    pair_hits["distance_bp"] = pd.to_numeric(pair_hits["distance_bp"], errors="coerce")
    pair_hits = pair_hits.dropna(subset=["distance_bp"])
    pair_hits["distance_bp"] = pair_hits["distance_bp"].astype(int)
    pair_hits["is_group"] = pair_hits["is_feature"].map(classify_is)

    pair_hits["arg_families"] = pair_hits["arg_feature"].map(classify_arg)
    pair_hits = pair_hits[pair_hits["arg_families"].map(len) > 0].copy()
    if pair_hits.empty:
        return out.reset_index()

    pair_hits = pair_hits.explode("arg_families").rename(columns={"arg_families": "arg_family"})

    class_a = {"KPC", "GES"}
    class_b = {"NDM", "IMP", "VIM"}
    oxa_carb = {"OXA-23-like", "OXA-24-40-like", "OXA-58-like", "OXA-143-like", "OXA-235-like"}
    oxa_or_adc = oxa_carb | {"ADC", "OXA-51-like"}

    for (strain_id, arg_family), rows in pair_hits.groupby(["strain_id", "arg_family"], sort=False):
        if strain_id not in out.index:
            continue
        col = f"mech|carbapenemase|{arg_family}|present"
        out.at[strain_id, col] = 1
        if arg_family in class_a:
            out.at[strain_id, "mech|any_class_A_carbapenemase|present"] = 1
        if arg_family in class_b:
            out.at[strain_id, "mech|any_class_B_carbapenemase|present"] = 1
        if arg_family in oxa_carb:
            out.at[strain_id, "mech|any_OXA_carbapenemase|present"] = 1

        for _, row in rows.iterrows():
            is_group = row["is_group"]
            direction = row["relative_to_arg"]
            distance = int(row["distance_bp"])
            for bucket_name, max_bp in DISTANCE_BUCKETS:
                if distance <= max_bp:
                    bucket_col = f"mech|{is_group}|{direction}|{bucket_name}|{arg_family}"
                    if bucket_col in out.columns:
                        out.at[strain_id, bucket_col] = 1
            if direction == "upstream" and distance <= 500:
                strand_consistent = (
                    pd.notna(row.get("is_strand")) and pd.notna(row.get("arg_strand"))
                    and str(row["is_strand"]) == str(row["arg_strand"])
                )
                if strand_consistent:
                    consistent_col = f"mech|{is_group}|upstream_le500bp_strand_consistent|{arg_family}"
                    if consistent_col in out.columns:
                        out.at[strain_id, consistent_col] = 1
                    if is_group == "ISAba1" and arg_family in oxa_or_adc:
                        out.at[strain_id, "mech|isaba1_upstream_le500bp_strand_consistent_any_OXA_or_ADC"] = 1
                if is_group == "ISAba1" and arg_family in oxa_or_adc:
                    out.at[strain_id, "mech|isaba1_upstream_le500bp_any_OXA_or_ADC"] = 1

    return out.reset_index()


def join_with_v2(mechanism: pd.DataFrame, v2_matrix: pd.DataFrame) -> pd.DataFrame:
    overlap = set(mechanism.columns) & set(v2_matrix.columns) - {"strain_id"}
    if overlap:
        raise ValueError(f"Mechanism columns collide with v2 columns: {sorted(overlap)[:5]} ...")
    merged = v2_matrix.merge(mechanism, on="strain_id", how="left")
    feature_cols = [c for c in mechanism.columns if c != "strain_id"]
    merged[feature_cols] = merged[feature_cols].fillna(0).astype(int)
    return merged


def write_manifest(features: pd.DataFrame, mechanism_only: pd.DataFrame, manifest_path: Path) -> None:
    feature_cols = [c for c in features.columns if c.startswith("mech|") or c.startswith("curated|") or c.startswith("ARGFAM|") or c.startswith("ARG|") or c.startswith("ISARG") or c.startswith("IS|") or c.startswith("IS_")]
    rows = []
    mech_cols = set(mechanism_only.columns) - {"strain_id"}
    for col in feature_cols:
        source = "mechanism_v9" if col in mech_cols else "v2_curated"
        rows.append({
            "feature": col,
            "source": source,
            "samples_present": int((features[col] > 0).sum()) if col in features.columns else 0,
        })
    pd.DataFrame(rows).to_csv(manifest_path, sep="\t", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair-hits-tsv",
        default=str(IPM_OUTPUT_DIR / "features/ipm_is_arg_pair_hits.tsv"),
        help="IS-ARG pair hit table.",
    )
    parser.add_argument(
        "--strain-list-tsv",
        default=str(IPM_OUTPUT_DIR / "ipm_split.tsv"),
        help="Source of the canonical strain_id universe (any TSV with a strain_id column).",
    )
    parser.add_argument(
        "--curated-v2-tsv",
        default=str(IPM_OUTPUT_DIR / "analysis/curated_ipm_features_2026-05-09_v2/ipm_curated_arg_plus_isarg_model_ready_presence.tsv"),
        help="v2 curated model-ready matrix to join with mechanism features.",
    )
    parser.add_argument(
        "--outdir",
        default=str(IPM_OUTPUT_DIR / "features"),
        help="Output directory for mechanism context and v9 Stage 1 matrices.",
    )
    parser.add_argument(
        "--no-join",
        action="store_true",
        help="Only emit the mechanism table; skip joining with v2 curated matrix.",
    )
    args = parser.parse_args()

    pair_hits_path = Path(args.pair_hits_tsv)
    strain_list_path = Path(args.strain_list_tsv)
    if not pair_hits_path.exists():
        raise FileNotFoundError(f"Pair hits TSV not found: {pair_hits_path}")
    if not strain_list_path.exists():
        raise FileNotFoundError(f"Strain list TSV not found: {strain_list_path}")

    pair_hits = pd.read_csv(pair_hits_path, sep="\t", dtype=str)
    strain_table = pd.read_csv(strain_list_path, sep="\t", dtype=str, usecols=["strain_id"])
    strain_ids = strain_table["strain_id"].drop_duplicates().tolist()

    mechanism = build_per_strain_features(pair_hits, strain_ids)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    mech_path = outdir / "ipm_oxa_isaba_context_presence.tsv"
    mechanism.to_csv(mech_path, sep="\t", index=False)
    print(f"Mechanism context written: {mech_path}", flush=True)
    print(f"Mechanism feature count: {sum(c.startswith('mech|') for c in mechanism.columns)}", flush=True)
    print(f"Strains: {len(mechanism)}", flush=True)

    if args.no_join:
        return

    v2_path = Path(args.curated_v2_tsv)
    if not v2_path.exists():
        print(f"WARN: v2 curated matrix not found, skipping join: {v2_path}", file=sys.stderr)
        return
    v2_matrix = pd.read_csv(v2_path, sep="\t", dtype=str)
    feature_cols = [c for c in v2_matrix.columns if c not in {"strain_id", "imipenem", "mlst", "download_source", "assembly_path"}]
    v2_matrix[feature_cols] = v2_matrix[feature_cols].fillna(0).astype(int)
    merged = join_with_v2(mechanism, v2_matrix)
    merged_path = outdir / "ipm_v9_stage1_presence.tsv"
    merged.to_csv(merged_path, sep="\t", index=False)
    print(f"v9 Stage 1 matrix written: {merged_path}", flush=True)

    manifest_path = outdir / "ipm_v9_stage1_feature_manifest.tsv"
    write_manifest(merged, mechanism, manifest_path)
    print(f"Feature manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
