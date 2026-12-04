#!/usr/bin/env python3
"""Annotate ARG model coefficients with CARD metadata and R/S prevalence."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import pandas as pd

from wgs_project_paths import DEFAULT_ARG_MANIFEST, IPM_OUTPUT_DIR


FIXED_PRESENCE_COLUMNS = {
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
}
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


def collapse_card_index(aro_index: pd.DataFrame) -> pd.DataFrame:
    missing = [column for column in CARD_COLUMNS if column not in aro_index.columns]
    if missing:
        raise ValueError(f"aro_index.tsv is missing columns: {', '.join(missing)}")

    rows: list[dict[str, str]] = []
    card = aro_index[CARD_COLUMNS].copy()
    for column in CARD_COLUMNS:
        card[column] = card[column].map(clean_text)

    for accession, group in card.groupby("ARO Accession", dropna=False):
        row = {"aro_accession": accession}
        for column in CARD_COLUMNS[1:]:
            values = sorted({value for value in group[column] if value})
            row[column] = "; ".join(values)
        rows.append(row)
    return pd.DataFrame(rows)


def manifest_annotations(manifest_tsv: Path) -> pd.DataFrame:
    manifest = read_tsv(manifest_tsv)
    required = ["new_id", "original_id", "original_header", "length", "sequence_md5"]
    missing = [column for column in required if column not in manifest.columns]
    if missing:
        raise ValueError(f"ARG manifest is missing columns: {', '.join(missing)}")

    out = manifest.rename(columns={"new_id": "feature"}).copy()
    out["aro_accession"] = out["original_id"].map(extract_aro)
    return out[
        ["feature", "original_id", "original_header", "aro_accession", "length", "sequence_md5"]
    ].drop_duplicates("feature")


def feature_columns(presence: pd.DataFrame) -> list[str]:
    return [column for column in presence.columns if column not in FIXED_PRESENCE_COLUMNS]


def prevalence_table(presence: pd.DataFrame, features: list[str], label_column: str) -> pd.DataFrame:
    missing = sorted(set(features) - set(presence.columns))
    if missing:
        raise ValueError(f"Presence matrix is missing coefficient features. First missing: {missing[0]}")
    if label_column not in presence.columns:
        raise ValueError(f"Presence matrix is missing label column: {label_column}")

    out = pd.DataFrame({"feature": features})
    labels = presence[label_column]
    for label in ["R", "S"]:
        mask = labels == label
        denom = int(mask.sum())
        sums = presence.loc[mask, features].astype(int).sum(axis=0)
        out[f"{label}_present"] = out["feature"].map(sums.to_dict()).astype(int)
        out[f"{label}_total"] = denom
        out[f"{label}_prevalence"] = out[f"{label}_present"] / denom if denom else 0.0

    overall = presence[features].astype(int).sum(axis=0)
    out["prevalence_diff_R_minus_S"] = out["R_prevalence"] - out["S_prevalence"]
    out["overall_present"] = out["feature"].map(overall.to_dict()).astype(int)
    out["overall_prevalence"] = out["overall_present"] / len(presence) if len(presence) else 0.0
    return out


def mechanism_flags(row: pd.Series) -> str:
    text = " ".join(
        clean_text(row.get(column, ""))
        for column in [
            "feature",
            "original_header",
            "ARO Name",
            "Model Name",
            "AMR Gene Family",
            "Drug Class",
            "Resistance Mechanism",
            "CARD Short Name",
        ]
    ).lower()
    patterns_by_label = {
        "carbapenem/beta-lactamase": [
            r"\boxa[-_0-9a-z]*\b",
            r"\bndm[-_0-9a-z]*\b",
            r"\bimp[-_0-9a-z]*\b",
            r"\bvim[-_0-9a-z]*\b",
            r"\bkpc[-_0-9a-z]*\b",
            r"\badc[-_0-9a-z]*\b",
            r"\bges[-_0-9a-z]*\b",
            r"\bper[-_0-9a-z]*\b",
            r"\btem[-_0-9a-z]*\b",
            r"\bshv[-_0-9a-z]*\b",
            r"beta-lactam",
        ],
        "aminoglycoside/clonal-proxy": [
            r"\barma\b",
            r"\baac[\(_-]",
            r"\baph[\(_-]",
            r"\baad[a-z0-9-]*\b",
            r"aminoglycoside",
        ],
        "efflux": [r"efflux", r"\bade[a-z0-9-]*\b", r"\babe[a-z0-9-]*\b"],
        "sulfonamide/trimethoprim": [r"\bsul[0-9a-z-]*\b", r"\bdfr[a-z0-9-]*\b", r"trimethoprim"],
        "tetracycline": [r"\btet[\(_-]", r"tetracycline"],
    }
    flags = [
        label
        for label, patterns in patterns_by_label.items()
        if any(re.search(pattern, text) for pattern in patterns)
    ]
    return "; ".join(flags)


def annotate_coefficients(
    coefficients_tsv: Path,
    presence_tsv: Path,
    manifest_tsv: Path,
    aro_index_tsv: Path,
    label_column: str,
) -> pd.DataFrame:
    coefficients = read_tsv(coefficients_tsv)
    for column in ["feature", "coefficient", "abs_coefficient"]:
        if column not in coefficients.columns:
            raise ValueError(f"Coefficient table is missing column: {column}")
    coefficients["coefficient"] = pd.to_numeric(coefficients["coefficient"])
    coefficients["abs_coefficient"] = pd.to_numeric(coefficients["abs_coefficient"])

    presence = read_tsv(presence_tsv)
    if label_column not in presence.columns:
        raise ValueError(f"Presence matrix must contain label column: {label_column}")
    present_features = feature_columns(presence)
    presence[present_features] = presence[present_features].astype(int)

    prevalence = prevalence_table(presence, list(coefficients["feature"]), label_column)
    annotated = coefficients.merge(prevalence, on="feature", how="left")
    annotated = annotated.merge(manifest_annotations(manifest_tsv), on="feature", how="left")
    annotated = annotated.merge(collapse_card_index(read_tsv(aro_index_tsv)), on="aro_accession", how="left")
    annotated["direction"] = annotated["coefficient"].map(
        lambda value: "R-associated" if value > 0 else "S-associated"
    )
    annotated["mechanism_flag"] = annotated.apply(mechanism_flags, axis=1)
    return annotated.sort_values("abs_coefficient", ascending=False)


def family_summary(annotated: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "AMR Gene Family",
        "nonzero_features",
        "positive_features",
        "negative_features",
        "max_abs_coefficient",
        "mean_abs_coefficient",
        "max_R_prevalence",
        "max_S_prevalence",
    ]
    rows: list[dict[str, object]] = []
    data = annotated.copy()
    data["AMR Gene Family"] = data["AMR Gene Family"].fillna("")
    for family, group in data.groupby("AMR Gene Family"):
        if not family:
            continue
        rows.append(
            {
                "AMR Gene Family": family,
                "nonzero_features": len(group),
                "positive_features": int((group["coefficient"] > 0).sum()),
                "negative_features": int((group["coefficient"] < 0).sum()),
                "max_abs_coefficient": group["abs_coefficient"].max(),
                "mean_abs_coefficient": group["abs_coefficient"].mean(),
                "max_R_prevalence": group["R_prevalence"].max(),
                "max_S_prevalence": group["S_prevalence"].max(),
            }
        )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["max_abs_coefficient", "nonzero_features"], ascending=False
    )


def write_error_feature_table(
    annotated: pd.DataFrame,
    presence_tsv: Path,
    error_samples_tsv: Path,
    out_tsv: Path,
    top_n: int,
    label_column: str,
) -> None:
    if not error_samples_tsv.exists():
        return

    presence = read_tsv(presence_tsv)
    feature_cols = feature_columns(presence)
    presence[feature_cols] = presence[feature_cols].astype(int)
    errors = read_tsv(error_samples_tsv)
    if errors.empty:
        pd.DataFrame().to_csv(out_tsv, sep="\t", index=False, quoting=csv.QUOTE_MINIMAL)
        return

    top = annotated.head(top_n)[
        [
            "feature",
            "coefficient",
            "abs_coefficient",
            "direction",
            "ARO Name",
            "CARD Short Name",
            "AMR Gene Family",
            "Drug Class",
            "mechanism_flag",
        ]
    ]
    merged = errors.merge(presence[["strain_id"] + list(top["feature"])], on="strain_id", how="left")
    indexed = top.set_index("feature")
    rows: list[dict[str, object]] = []
    sample_columns = [
        "strain_id",
        "error_type",
        "label",
        "score",
        "pred",
        "label_column",
        "phenotype",
        label_column,
        "imipenem",
        "model_label",
        "mlst",
        "download_source",
    ]
    for _, sample in merged.iterrows():
        sample_data = {column: sample.get(column, "") for column in sample_columns}
        for feature in top["feature"]:
            if int(sample.get(feature, 0)) != 1:
                continue
            rows.append({**sample_data, "feature": feature, **indexed.loc[feature].to_dict()})
    pd.DataFrame(rows).to_csv(out_tsv, sep="\t", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_model_dir = IPM_OUTPUT_DIR / "models" / "logistic_ipm"
    parser.add_argument("--coefficients", default=str(default_model_dir / "coefficients.tsv"))
    parser.add_argument("--presence-tsv", default=str(IPM_OUTPUT_DIR / "ipm_arg_presence.tsv"))
    parser.add_argument(
        "--label-column",
        default="imipenem",
        help="Column containing R/S labels. Use model_label for drug-generic cohorts.",
    )
    parser.add_argument("--manifest", default=str(DEFAULT_ARG_MANIFEST))
    parser.add_argument(
        "--aro-index",
        required=True,
        help="CARD aro_index.tsv from the same CARD download used to build the reference.",
    )
    parser.add_argument("--out", default=str(default_model_dir / "coefficients_annotated.tsv"))
    parser.add_argument("--family-summary-out", default=str(default_model_dir / "family_summary.tsv"))
    parser.add_argument("--top-n", type=int, default=80)
    parser.add_argument("--error-samples", default=str(default_model_dir / "error_samples.tsv"))
    parser.add_argument("--error-feature-out", default=str(default_model_dir / "error_sample_top_features.tsv"))
    args = parser.parse_args()

    annotated = annotate_coefficients(
        Path(args.coefficients),
        Path(args.presence_tsv),
        Path(args.manifest),
        Path(args.aro_index),
        args.label_column,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    annotated.to_csv(out, sep="\t", index=False)

    family_out = Path(args.family_summary_out)
    family_summary(annotated).to_csv(family_out, sep="\t", index=False)

    write_error_feature_table(
        annotated,
        Path(args.presence_tsv),
        Path(args.error_samples),
        Path(args.error_feature_out),
        args.top_n,
        args.label_column,
    )

    print(f"Annotated coefficients: {len(annotated)}")
    print(f"Coefficient annotation: {out}")
    print(f"Family summary: {family_out}")
    if Path(args.error_samples).exists():
        print(f"Error top-feature table: {Path(args.error_feature_out)}")


if __name__ == "__main__":
    main()
