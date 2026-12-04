#!/usr/bin/env python3
"""Reduce high-dimensional IS-ARG pair features for downstream WGS models.

The first-pass IS-ARG matrix can contain thousands of sparse pair columns.  This
script keeps that full matrix as provenance and writes smaller matrices for
model comparison:

  - raw pair features with sample prevalence >= N
  - IS + ARG-family aggregated pair features
  - target IS-ARG mechanism/proxy feature groups

When an ARG presence matrix is supplied, each reduced IS-ARG block is also
appended to the ARG baseline matrix so it can be passed directly to
``train_drug_logistic.py``.
"""

from __future__ import annotations

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


FIXED_COLUMNS = {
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
}
DRUG_LABEL_COLUMNS = {
    "ipm": "imipenem",
    "imipenem": "imipenem",
    "caz": "ceftazidime",
    "ceftazidime": "ceftazidime",
    "cpm": "cefepime",
    "fep": "cefepime",
    "cefepime": "cefepime",
    "cip": "ciprofloxacin",
    "ciprofloxacin": "ciprofloxacin",
}
KNOWN_LABEL_COLUMNS = ["model_label", "imipenem", "ceftazidime", "cefepime", "ciprofloxacin"]


@dataclass(frozen=True)
class TargetRule:
    feature: str
    is_regex: str
    arg_regex: str
    description: str
    interpretation: str


TARGET_RULES = [
    TargetRule(
        feature="target_ISARG|ISAba1|OXA-23-like",
        is_regex=r"(^|[^A-Za-z0-9])ISAba1([^A-Za-z0-9]|$)",
        arg_regex=r"OXA[-_]?23|OXA-23-like",
        description="ISAba1 near OXA-23-like ARG",
        interpretation="carbapenem mechanism candidate",
    ),
    TargetRule(
        feature="target_ISARG|ISAba1|OXA-169",
        is_regex=r"(^|[^A-Za-z0-9])ISAba1([^A-Za-z0-9]|$)",
        arg_regex=r"OXA[-_]?169",
        description="ISAba1 near OXA-169 ARG",
        interpretation="carbapenem mechanism candidate",
    ),
    TargetRule(
        feature="target_ISARG|ISAba1|ADC-family",
        is_regex=r"(^|[^A-Za-z0-9])ISAba1([^A-Za-z0-9]|$)",
        arg_regex=r"ADC",
        description="ISAba1 near ADC family ARG",
        interpretation="beta-lactamase regulation candidate",
    ),
    TargetRule(
        feature="target_ISARG|ISAba1|OXA-51-like",
        is_regex=r"(^|[^A-Za-z0-9])ISAba1([^A-Za-z0-9]|$)",
        arg_regex=r"OXA[-_]?51|OXA-51-like",
        description="ISAba1 near OXA-51-like ARG",
        interpretation="carbapenem mechanism candidate",
    ),
    TargetRule(
        feature="target_ISARG|ISAba125|NDM-context",
        is_regex=r"(^|[^A-Za-z0-9])ISAba125([^A-Za-z0-9]|$)",
        arg_regex=r"NDM",
        description="ISAba125 near NDM ARG",
        interpretation="carbapenem mechanism candidate",
    ),
    TargetRule(
        feature="target_ISARG|ISAba125|APH-context",
        is_regex=r"(^|[^A-Za-z0-9])ISAba125([^A-Za-z0-9]|$)",
        arg_regex=r"APH",
        description="ISAba125 near APH ARG",
        interpretation="mobile element / co-resistance proxy",
    ),
    TargetRule(
        feature="target_ISARG|ISAba24|mphE-msrE-armA-context",
        is_regex=r"(^|[^A-Za-z0-9])ISAba24([^A-Za-z0-9]|$)",
        arg_regex=r"mphE|msrE|armA",
        description="ISAba24 near mphE/msrE/armA context",
        interpretation="proxy, not a direct beta-lactam mechanism",
    ),
]


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in FIXED_COLUMNS]


def numeric_feature_frame(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame(index=df.index)
    return df[columns].fillna("0").astype("int8")


def has_rs_values(df: pd.DataFrame, column: str) -> bool:
    return column in df.columns and df[column].isin(["R", "S"]).any()


def resolve_label_column(requested_label_column: str | None, df: pd.DataFrame, *paths: Path) -> str | None:
    if not requested_label_column:
        requested_label_column = "auto"
    if requested_label_column != "auto":
        return requested_label_column if has_rs_values(df, requested_label_column) else None

    candidates: list[str] = []
    candidates.extend(KNOWN_LABEL_COLUMNS)
    if "model_drug" in df.columns:
        for value in df["model_drug"].dropna().unique():
            column = DRUG_LABEL_COLUMNS.get(str(value).strip().lower())
            if column and column not in candidates:
                candidates.append(column)
    haystack = " ".join(path.name.lower() for path in paths)
    for token, column in DRUG_LABEL_COLUMNS.items():
        if token in haystack and column not in candidates:
            candidates.append(column)

    for candidate in candidates:
        if has_rs_values(df, candidate):
            return candidate
    return None


def parse_pair_feature(pair_feature: str) -> tuple[str, str, str, str]:
    parts = pair_feature.split("|")
    if len(parts) < 5 or parts[0] != "ISARG":
        raise ValueError(f"Unexpected IS-ARG feature name: {pair_feature}")
    return parts[1], parts[2], parts[3], parts[4]


def safe_feature_token(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "unknown"


def read_arg_family_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    mapping: dict[str, str] = {}
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        required = {"feature", "aggregate_feature"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            feature = row.get("feature", "")
            aggregate = row.get("aggregate_feature", "")
            if feature and aggregate:
                mapping[feature] = aggregate
    return mapping


def infer_family_map_path(arg_presence_tsv: Path | None) -> Path | None:
    if arg_presence_tsv is None:
        return None
    name = arg_presence_tsv.name
    candidates = []
    if name.endswith("_arg_presence.tsv"):
        candidates.append(arg_presence_tsv.with_name(name.replace("_arg_presence.tsv", "_arg_family_feature_map.tsv")))
    candidates.append(arg_presence_tsv.with_name("ipm_arg_family_feature_map.tsv"))
    candidates.append(arg_presence_tsv.with_name("caz_arg_family_feature_map.tsv"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def write_matrix(path: Path, metadata: pd.DataFrame, features: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = pd.concat([metadata.reset_index(drop=True), features.reset_index(drop=True)], axis=1)
    out.to_csv(path, sep="\t", index=False)


def write_arg_plus_matrix(
    path: Path,
    arg_presence_tsv: Path,
    sample_order: pd.Series,
    extra_features: pd.DataFrame,
) -> None:
    arg = read_tsv(arg_presence_tsv)
    arg = arg.set_index("strain_id", drop=False)
    missing = sorted(set(sample_order) - set(arg.index))
    if missing:
        raise ValueError(
            f"ARG presence matrix is missing {len(missing)} samples; first missing: {missing[0]}"
        )
    arg = arg.loc[list(sample_order)].reset_index(drop=True)
    arg_feature_set = set(feature_columns(arg))
    overlap = sorted(arg_feature_set & set(extra_features.columns))
    if overlap:
        raise ValueError(f"ARG and reduced IS-ARG feature names overlap; first overlap: {overlap[0]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([arg, extra_features.reset_index(drop=True)], axis=1).to_csv(path, sep="\t", index=False)


def frequency_filter(pair_df: pd.DataFrame, min_frequency: int) -> pd.DataFrame:
    columns = feature_columns(pair_df)
    values = numeric_feature_frame(pair_df, columns)
    keep = values.columns[values.sum(axis=0) >= min_frequency].tolist()
    return values[keep]


def build_aggregated_matrix(
    pair_hits_tsv: Path,
    pair_df: pd.DataFrame,
    arg_family_map: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hits = read_tsv(pair_hits_tsv)
    required = {"strain_id", "is_feature", "arg_feature", "relative_to_arg"}
    missing = required - set(hits.columns)
    if missing:
        raise ValueError(f"{pair_hits_tsv} is missing columns: {', '.join(sorted(missing))}")

    sample_order = pair_df["strain_id"].tolist()
    sample_set = set(sample_order)
    feature_sets = {sample_id: set() for sample_id in sample_order}
    summary_rows = []
    for row in hits.itertuples(index=False):
        sample_id = str(getattr(row, "strain_id"))
        if sample_id not in sample_set:
            continue
        is_feature = str(getattr(row, "is_feature"))
        arg_feature = str(getattr(row, "arg_feature"))
        relative = str(getattr(row, "relative_to_arg"))
        family = arg_family_map.get(arg_feature, f"arg_unmapped_{safe_feature_token(arg_feature)}")
        aggregate_feature = (
            f"ISARGFAM|{is_feature}|{family}|within_5000bp|{safe_feature_token(relative)}"
        )
        feature_sets[sample_id].add(aggregate_feature)

    aggregate_features = sorted(set().union(*feature_sets.values())) if feature_sets else []
    data = {
        feature: [1 if feature in feature_sets[sample_id] else 0 for sample_id in sample_order]
        for feature in aggregate_features
    }
    matrix = pd.DataFrame(data, index=pair_df.index, dtype="int8")
    for feature in aggregate_features:
        try:
            _, is_feature, family, _, relative = feature.split("|", 4)
        except ValueError:
            is_feature, family, relative = "", "", ""
        summary_rows.append(
            {
                "aggregate_feature": feature,
                "is_feature": is_feature,
                "arg_family_feature": family,
                "relative_to_arg": relative,
                "samples_present": int(matrix[feature].sum()),
            }
        )
    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values(["samples_present", "aggregate_feature"], ascending=[False, True])
    return matrix, summary


def compile_target_patterns() -> list[tuple[TargetRule, re.Pattern[str], re.Pattern[str]]]:
    return [
        (rule, re.compile(rule.is_regex, re.IGNORECASE), re.compile(rule.arg_regex, re.IGNORECASE))
        for rule in TARGET_RULES
    ]


def build_target_matrix(
    pair_hits_tsv: Path,
    pair_df: pd.DataFrame,
    label_column: str | None,
    arg_family_map: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    hits = read_tsv(pair_hits_tsv)
    required = {"strain_id", "is_feature", "arg_feature", "pair_feature"}
    missing = required - set(hits.columns)
    if missing:
        raise ValueError(f"{pair_hits_tsv} is missing columns: {', '.join(sorted(missing))}")

    sample_order = pair_df["strain_id"].tolist()
    sample_set = set(sample_order)
    sample_features = {sample_id: set() for sample_id in sample_order}
    matched_pairs = {rule.feature: set() for rule in TARGET_RULES}
    compiled_rules = compile_target_patterns()

    for row in hits.itertuples(index=False):
        sample_id = str(getattr(row, "strain_id"))
        if sample_id not in sample_set:
            continue
        is_feature = str(getattr(row, "is_feature"))
        arg_feature = str(getattr(row, "arg_feature"))
        pair_feature = str(getattr(row, "pair_feature"))
        arg_context = f"{arg_feature} {arg_family_map.get(arg_feature, '')}"
        for rule, is_pattern, arg_pattern in compiled_rules:
            if is_pattern.search(is_feature) and arg_pattern.search(arg_context):
                sample_features[sample_id].add(rule.feature)
                matched_pairs[rule.feature].add(pair_feature)

    columns = [rule.feature for rule in TARGET_RULES]
    matrix = pd.DataFrame(
        {
            feature: [1 if feature in sample_features[sample_id] else 0 for sample_id in sample_order]
            for feature in columns
        },
        index=pair_df.index,
        dtype="int8",
    )

    summary_rows = []
    for rule in TARGET_RULES:
        present_mask = matrix[rule.feature] == 1
        row = {
            "target_feature": rule.feature,
            "description": rule.description,
            "interpretation": rule.interpretation,
            "matched_pair_columns": len(matched_pairs[rule.feature]),
            "samples_present": int(present_mask.sum()),
        }
        if label_column and label_column in pair_df.columns:
            row["R_present"] = int(((pair_df[label_column] == "R") & present_mask).sum())
            row["S_present"] = int(((pair_df[label_column] == "S") & present_mask).sum())
            row["R_total"] = int((pair_df[label_column] == "R").sum())
            row["S_total"] = int((pair_df[label_column] == "S").sum())
        if "mlst" in pair_df.columns:
            row["MLST2_present"] = int(((pair_df["mlst"].astype(str) == "2") & present_mask).sum())
            row["MLST2_total"] = int((pair_df["mlst"].astype(str) == "2").sum())
        summary_rows.append(row)
    return matrix, pd.DataFrame(summary_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-presence-tsv", required=True)
    parser.add_argument("--pair-hits-tsv", required=True)
    parser.add_argument("--arg-presence-tsv", default=None)
    parser.add_argument(
        "--arg-family-feature-map",
        default=None,
        help="Feature map from build_arg_family_matrix.py. Inferred from --arg-presence-tsv when omitted.",
    )
    parser.add_argument("--out-prefix", required=True)
    parser.add_argument("--freq-threshold", type=int, action="append", default=[5, 10])
    parser.add_argument(
        "--label-column",
        default="auto",
        help="Optional R/S label column for target summary. auto handles model_label and legacy drug columns.",
    )
    args = parser.parse_args()

    pair_presence_tsv = Path(args.pair_presence_tsv)
    pair_hits_tsv = Path(args.pair_hits_tsv)
    arg_presence_tsv = Path(args.arg_presence_tsv) if args.arg_presence_tsv else None
    family_map_path = Path(args.arg_family_feature_map) if args.arg_family_feature_map else infer_family_map_path(arg_presence_tsv)
    arg_family_map = read_arg_family_map(family_map_path)

    pair_df = read_tsv(pair_presence_tsv)
    if "strain_id" not in pair_df.columns:
        raise ValueError(f"{pair_presence_tsv} is missing strain_id")
    metadata_columns = [column for column in pair_df.columns if column in FIXED_COLUMNS]
    metadata = pair_df[metadata_columns].copy()
    label_column = resolve_label_column(args.label_column, pair_df, pair_presence_tsv, pair_hits_tsv)

    prefix = Path(args.out_prefix)
    print(f"Samples: {len(pair_df)}")
    print(f"Input pair features: {len(feature_columns(pair_df))}")
    if family_map_path:
        print(f"ARG family map: {family_map_path} ({len(arg_family_map)} features)")
    else:
        print("ARG family map: not found; aggregated matrix will use per-ARG fallback labels")

    for min_frequency in sorted(set(args.freq_threshold)):
        reduced = frequency_filter(pair_df, min_frequency)
        out = prefix.with_name(prefix.name + f"_is_arg_pair_freq{min_frequency}_presence.tsv")
        write_matrix(out, metadata, reduced)
        print(f"freq>={min_frequency} features: {len(reduced.columns)} -> {out}")
        if arg_presence_tsv:
            arg_out = prefix.with_name(prefix.name + f"_arg_plus_is_arg_pair_freq{min_frequency}_presence.tsv")
            write_arg_plus_matrix(arg_out, arg_presence_tsv, pair_df["strain_id"], reduced)
            print(f"ARG+freq>={min_frequency}: {arg_out}")

    aggregated, aggregated_summary = build_aggregated_matrix(pair_hits_tsv, pair_df, arg_family_map)
    aggregated_out = prefix.with_name(prefix.name + "_is_arg_pair_aggregated_is_argfamily_presence.tsv")
    write_matrix(aggregated_out, metadata, aggregated)
    print(f"Aggregated IS-ARG family features: {len(aggregated.columns)} -> {aggregated_out}")
    if not aggregated_summary.empty:
        aggregated_summary_out = prefix.with_name(prefix.name + "_is_arg_pair_aggregated_is_argfamily_summary.tsv")
        aggregated_summary.to_csv(aggregated_summary_out, sep="\t", index=False)
        print(f"Aggregated summary: {aggregated_summary_out}")
    if arg_presence_tsv:
        arg_aggregated_out = prefix.with_name(
            prefix.name + "_arg_plus_is_arg_pair_aggregated_is_argfamily_presence.tsv"
        )
        write_arg_plus_matrix(arg_aggregated_out, arg_presence_tsv, pair_df["strain_id"], aggregated)
        print(f"ARG+aggregated: {arg_aggregated_out}")

    target, target_summary = build_target_matrix(pair_hits_tsv, pair_df, label_column, arg_family_map)
    target_out = prefix.with_name(prefix.name + "_target_is_arg_presence.tsv")
    target_summary_out = prefix.with_name(prefix.name + "_target_is_arg_summary.tsv")
    write_matrix(target_out, metadata, target)
    target_summary.to_csv(target_summary_out, sep="\t", index=False)
    print(f"Target IS-ARG features: {len(target.columns)} -> {target_out}")
    print(f"Target summary: {target_summary_out}")
    if arg_presence_tsv:
        arg_target_out = prefix.with_name(prefix.name + "_arg_plus_target_is_arg_presence.tsv")
        write_arg_plus_matrix(arg_target_out, arg_presence_tsv, pair_df["strain_id"], target)
        print(f"ARG+target: {arg_target_out}")


if __name__ == "__main__":
    main()
