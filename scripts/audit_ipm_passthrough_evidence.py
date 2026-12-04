#!/usr/bin/env python3
"""Build an evidence table for IPM curated passthrough policy decisions.

This is an exploratory audit tool. It does not train a model and does not
select a production feature set. It combines existing curated matrix summaries,
coefficient tables, prediction errors, and feature prevalence into a single
table that can be used for passthrough audits, risk annotation, or experimental
policy definitions. The v7/v8 results showed that this table is better used as
calibration/risk evidence than as a hard minimal feature filter.
"""

from __future__ import annotations

import argparse
import re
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
    "source",
    "biosample",
    "bioproject",
    "isolation_country",
    "geographic_location",
    "download_source",
    "assembly_path",
    "assembly_found",
    "contig_count",
    "genome_length",
    "n50",
    "pass_basic_qc",
    "split",
    "train_test_label",
    "label",
    "phenotype",
}

EVAL_SUFFIXES = {
    "random": "random_oof_me_constrained",
    "ST2": "leave_mlst2_oof_me_constrained",
    "PRJNA384060": "leave_bioproject_PRJNA384060_oof_me_constrained",
    "PRJNA545079": "leave_bioproject_PRJNA545079_oof_me_constrained",
}

CORESISTANCE_PATTERNS = {
    "sulfonamide": r"(?<![A-Za-z0-9])sul\d*(?![A-Za-z0-9])|sulfonamide",
    "qac_integron": r"(?<![A-Za-z0-9])qacE(?:delta1)?(?![A-Za-z0-9])",
    "macrolide": r"(?<![A-Za-z0-9])(?:mphE|msrE)(?![A-Za-z0-9])|macrolide|macrolide_phosphotransferase_MPH|msr-type_ABC-F",
    "aminoglycoside": (
        r"(?<![A-Za-z0-9])(?:APH|AAC|ANT)[_(-]?[A-Za-z0-9]*(?![A-Za-z0-9])|arg_family_(?:APH|AAC|ANT)|"
        r"aminoglycoside|(?<![A-Za-z0-9])aad[A-Z0-9]*(?![A-Za-z0-9])|(?<![A-Za-z0-9])aadT(?![A-Za-z0-9])"
    ),
    "16s_methyltransferase": r"16S_rRNA_methyltransferase|(?<![A-Za-z0-9])(?:armA|rmt[A-H]|npmA)(?![A-Za-z0-9])",
    "chloramphenicol": (
        r"chloramphenicol|chloramphenicol_acetyltransferase_CAT|"
        r"(?<![A-Za-z0-9])(?:CAT|cat[A-Z]?\d*|floR|cmlA\d*|pp-flo)(?![A-Za-z0-9])"
    ),
    "tetracycline": r"(?<![A-Za-z0-9])tet[A-Z0-9]*(?![A-Za-z0-9])|tetracycline",
    "trimethoprim": r"(?<![A-Za-z0-9])dfr[A-Z0-9]*(?![A-Za-z0-9])|trimethoprim",
}

BETA_LACTAM_PATTERNS = {
    "carbapenemase": r"(?<![A-Za-z0-9])(?:NDM|IMP|VIM|KPC|GES|OXA-\d+)(?![A-Za-z0-9])|BRP_MBL|metallo",
    "beta_lactamase": r"beta-lactamase|(?<![A-Za-z0-9])(?:PER|VEB|TEM|SHV|CTX-M|CMY|CARB)-?\d*(?![A-Za-z0-9])",
    "adc": r"(?<![A-Za-z0-9])ADC-\d+(?![A-Za-z0-9])|ADC_beta-lactamase|ampC-type_beta-lactamase",
}


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def numeric_frame(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return df[columns].apply(pd.to_numeric, errors="coerce").fillna(0).astype("int8")


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in FIXED_COLUMNS]


def classify_feature(feature: str) -> tuple[str, str]:
    text = str(feature)
    for family, pattern in CORESISTANCE_PATTERNS.items():
        if re.search(pattern, text, re.IGNORECASE):
            return "co_resistance", family
    for family, pattern in BETA_LACTAM_PATTERNS.items():
        if re.search(pattern, text, re.IGNORECASE):
            return "beta_lactam_or_carbapenem", family
    if text.startswith("ISARGFAM|"):
        return "mobile_context", "isargfam_other"
    if re.search(r"(?<![A-Za-z0-9])ade[A-Z]?(?![A-Za-z0-9])|efflux|RND|MFS", text, re.IGNORECASE):
        return "efflux_or_background", "efflux_background"
    return "uncurated", "other"


def load_coefficients(model_root: Path, versions: list[str]) -> pd.DataFrame:
    rows = []
    for version in versions:
        for eval_name, suffix in EVAL_SUFFIXES.items():
            path = model_root / f"logistic_ipm_curated_{version}_{suffix}" / "coefficients.tsv"
            if not path.exists():
                continue
            table = read_tsv(path)
            if "feature" not in table.columns:
                continue
            coef_col = "coefficient" if "coefficient" in table.columns else table.columns[-1]
            part = table[["feature", coef_col]].copy()
            part["coefficient"] = pd.to_numeric(part[coef_col], errors="coerce").fillna(0.0)
            part["version"] = version
            part["eval"] = eval_name
            rows.append(part[["version", "eval", "feature", "coefficient"]])
    if not rows:
        return pd.DataFrame(columns=["version", "eval", "feature", "coefficient"])
    return pd.concat(rows, ignore_index=True)


def load_prediction_errors(model_root: Path, version: str, eval_name: str) -> pd.DataFrame:
    suffix = EVAL_SUFFIXES[eval_name]
    path = model_root / f"logistic_ipm_curated_{version}_{suffix}" / "test_predictions.tsv"
    if not path.exists():
        return pd.DataFrame()
    df = read_tsv(path)
    for column in ["label", "pred"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    conditions = [
        (df["label"].eq(0) & df["pred"].eq(0), "TN"),
        (df["label"].eq(0) & df["pred"].eq(1), "FP"),
        (df["label"].eq(1) & df["pred"].eq(0), "FN"),
        (df["label"].eq(1) & df["pred"].eq(1), "TP"),
    ]
    df["status"] = ""
    for mask, value in conditions:
        df.loc[mask, "status"] = value
    return df


def prevalence_in_status(
    matrix: pd.DataFrame,
    predictions: pd.DataFrame,
    features: list[str],
    status_a: str,
    status_b: str,
    prefix: str,
) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame({"feature": features})
    indexed = matrix.drop_duplicates("strain_id").set_index("strain_id", drop=False)
    ids_a = predictions.loc[predictions["status"].eq(status_a), "strain_id"].astype(str).tolist()
    ids_b = predictions.loc[predictions["status"].eq(status_b), "strain_id"].astype(str).tolist()
    ids_a = [sample_id for sample_id in ids_a if sample_id in indexed.index]
    ids_b = [sample_id for sample_id in ids_b if sample_id in indexed.index]
    values = numeric_frame(indexed, features)
    total_a = len(ids_a)
    total_b = len(ids_b)
    present_a = values.loc[ids_a].sum(axis=0) if ids_a else pd.Series(0, index=features)
    present_b = values.loc[ids_b].sum(axis=0) if ids_b else pd.Series(0, index=features)
    prev_a = present_a / total_a if total_a else pd.Series(0.0, index=features)
    prev_b = present_b / total_b if total_b else pd.Series(0.0, index=features)
    odds = ((present_a + 0.5) / (total_a - present_a + 0.5)) / (
        (present_b + 0.5) / (total_b - present_b + 0.5)
    ) if total_a and total_b else pd.Series(1.0, index=features)
    return pd.DataFrame(
        {
            "feature": features,
            f"{prefix}_{status_a}_present": present_a.values,
            f"{prefix}_{status_a}_total": total_a,
            f"{prefix}_{status_b}_present": present_b.values,
            f"{prefix}_{status_b}_total": total_b,
            f"{prefix}_{status_a}_prevalence": prev_a.values,
            f"{prefix}_{status_b}_prevalence": prev_b.values,
            f"{prefix}_prevalence_delta": (prev_a - prev_b).values,
            f"{prefix}_odds_ratio": odds.values,
        }
    )


def recommendation(row: pd.Series) -> str:
    mechanism_class = row["mechanism_class"]
    policy_family = row["policy_family"]
    st2_delta = float(row.get("st2_fp_vs_tn_prevalence_delta", 0) or 0)
    st2_fp_present = int(float(row.get("st2_fp_vs_tn_FP_present", 0) or 0))
    positive_support = int(row.get("positive_support_count", 0) or 0)
    negative_support = int(row.get("negative_support_count", 0) or 0)
    sign_flips = int(row.get("sign_flip", 0) or 0)
    r_delta = float(row.get("r_minus_s_prevalence", 0) or 0)
    mlst2_prevalence = float(row.get("mlst2_prevalence", 0) or 0)

    if mechanism_class == "beta_lactam_or_carbapenem":
        if policy_family == "adc" and mlst2_prevalence > 0.35:
            return "inspect_beta_lactam_context"
        return "keep_beta_lactam_context"

    if mechanism_class == "co_resistance":
        if st2_fp_present >= 3 and st2_delta >= 0.25 and positive_support <= 1:
            return "audit_only_high_st2_proxy"
        if positive_support >= 2 and r_delta > 0:
            return "interaction_only_recall_context"
        if sign_flips or negative_support >= positive_support:
            return "audit_only_unstable_coresistance"
        return "audit_only_coresistance"

    if mechanism_class in {"mobile_context", "efflux_or_background"}:
        if st2_fp_present >= 3 and st2_delta >= 0.20:
            return "audit_only_high_st2_proxy"
        return "inspect_background_context"

    if positive_support >= 2 and r_delta > 0.10 and mlst2_prevalence < 0.35:
        return "inspect_recall_signal"
    return "audit_only_uncurated"


def build_evidence(args: argparse.Namespace) -> pd.DataFrame:
    matrix = read_tsv(Path(args.audit_matrix))
    label_column = args.label_column
    if label_column not in matrix.columns:
        label_column = "imipenem" if "imipenem" in matrix.columns else label_column
    resistant_total = int(matrix[label_column].eq("R").sum()) if label_column in matrix.columns else 0
    susceptible_total = int(matrix[label_column].eq("S").sum()) if label_column in matrix.columns else 0
    mlst2_total = int(matrix["mlst"].astype(str).eq("2").sum()) if "mlst" in matrix.columns else 0

    feature_summary = read_tsv(Path(args.feature_summary))
    feature_summary = feature_summary[feature_summary["source"].eq("passthrough")].copy()
    for column in ["samples_present", "R_present", "S_present", "MLST2_present"]:
        if column in feature_summary.columns:
            feature_summary[column] = pd.to_numeric(feature_summary[column], errors="coerce").fillna(0)

    features = feature_summary["feature"].tolist()
    classes = [classify_feature(feature) for feature in features]
    feature_summary["mechanism_class"] = [item[0] for item in classes]
    feature_summary["policy_family"] = [item[1] for item in classes]
    if {"R_present", "S_present"}.issubset(feature_summary.columns) and resistant_total and susceptible_total:
        feature_summary["r_minus_s_prevalence"] = (
            feature_summary["R_present"] / resistant_total
            - feature_summary["S_present"] / susceptible_total
        )
    else:
        feature_summary["r_minus_s_prevalence"] = 0.0
    feature_summary["mlst2_prevalence"] = (
        feature_summary["MLST2_present"] / mlst2_total
        if "MLST2_present" in feature_summary.columns and mlst2_total
        else 0.0
    )

    coeffs = load_coefficients(Path(args.model_root), args.versions)
    if coeffs.empty:
        coeff_summary = pd.DataFrame({"feature": features})
    else:
        coeffs["positive_support"] = coeffs["coefficient"] > args.positive_coefficient_threshold
        coeffs["negative_support"] = coeffs["coefficient"] < -args.positive_coefficient_threshold
        coeff_summary = coeffs.groupby("feature").agg(
            positive_support_count=("positive_support", "sum"),
            negative_support_count=("negative_support", "sum"),
            max_abs_coefficient=("coefficient", lambda values: float(values.abs().max())),
            mean_coefficient=("coefficient", "mean"),
        ).reset_index()
        nonzero = coeffs[coeffs["coefficient"].abs() > 1e-12].copy()
        sign_counts = nonzero.assign(sign=nonzero["coefficient"].gt(0).map({True: "pos", False: "neg"}))
        sign_pivot = sign_counts.pivot_table(index="feature", columns="sign", values="coefficient", aggfunc="size", fill_value=0)
        sign_pivot["sign_flip"] = ((sign_pivot.get("pos", 0) > 0) & (sign_pivot.get("neg", 0) > 0)).astype(int)
        sign_pivot = sign_pivot.reset_index()[["feature", "sign_flip"]]
        coeff_summary = coeff_summary.merge(sign_pivot, on="feature", how="left")

    evidence = feature_summary.merge(coeff_summary, on="feature", how="left")
    for column in ["positive_support_count", "negative_support_count", "max_abs_coefficient", "mean_coefficient", "sign_flip"]:
        if column in evidence.columns:
            evidence[column] = pd.to_numeric(evidence[column], errors="coerce").fillna(0)

    available_features = [feature for feature in features if feature in matrix.columns]
    st2_predictions = load_prediction_errors(Path(args.model_root), args.error_version, "ST2")
    st2_evidence = prevalence_in_status(
        matrix,
        st2_predictions,
        available_features,
        "FP",
        "TN",
        "st2_fp_vs_tn",
    )
    evidence = evidence.merge(st2_evidence, on="feature", how="left")

    v5_manifest_path = Path(args.v5_passthrough_manifest)
    if v5_manifest_path.exists():
        v5_manifest = read_tsv(v5_manifest_path)
        v5_reasons = v5_manifest.groupby("feature")["reason"].agg(lambda values: ";".join(sorted(set(values)))).reset_index()
        v5_reasons = v5_reasons.rename(columns={"reason": "v5_filter_reason"})
        evidence = evidence.merge(v5_reasons, on="feature", how="left")
    else:
        evidence["v5_filter_reason"] = ""

    evidence["recommendation"] = evidence.apply(recommendation, axis=1)
    sort_columns = ["recommendation", "mechanism_class", "policy_family", "max_abs_coefficient", "samples_present", "feature"]
    return evidence.sort_values(sort_columns, ascending=[True, True, True, False, False, True])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-summary", default="output/ipm_minimal/analysis/curated_ipm_features_2026-05-09_v4/curated_feature_summary.tsv")
    parser.add_argument("--audit-matrix", default="output/ipm_minimal/analysis/curated_ipm_features_2026-05-09_v4/ipm_curated_arg_plus_isarg_audit_presence.tsv")
    parser.add_argument("--v5-passthrough-manifest", default="output/ipm_minimal/analysis/curated_ipm_features_2026-05-09_v5/passthrough_filter_manifest.tsv")
    parser.add_argument("--model-root", default="output/ipm_minimal/models")
    parser.add_argument("--outdir", default="output/ipm_minimal/analysis/ipm_passthrough_evidence_2026-05-09")
    parser.add_argument("--versions", nargs="+", default=["v2", "v3", "v4", "v5"])
    parser.add_argument("--error-version", default="v4", help="Curated model version used for ST2 FP-vs-TN enrichment.")
    parser.add_argument("--positive-coefficient-threshold", type=float, default=0.25)
    parser.add_argument("--label-column", default="imipenem")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    evidence = build_evidence(args)
    write_tsv(evidence, outdir / "passthrough_evidence.tsv")
    summary = evidence.groupby(["mechanism_class", "policy_family", "recommendation"]).size().reset_index(name="features")
    write_tsv(summary, outdir / "passthrough_evidence_summary.tsv")
    print(f"Evidence rows: {len(evidence)}")
    print(f"Evidence table: {outdir / 'passthrough_evidence.tsv'}")
    print(f"Summary: {outdir / 'passthrough_evidence_summary.tsv'}")


if __name__ == "__main__":
    main()
