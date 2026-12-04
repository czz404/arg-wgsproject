#!/usr/bin/env python3
"""Annotate ARG pattern groups with ST2/MLST robustness diagnostics."""

from __future__ import annotations

import argparse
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


def read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    return pd.read_csv(path, sep="\t", dtype=str)


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def feature_columns(matrix: pd.DataFrame) -> list[str]:
    return [column for column in matrix.columns if column not in FIXED_COLUMNS]


def split_gene_set(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def prevalence(values: pd.Series, labels: pd.Series, label: str) -> tuple[int, int, float]:
    mask = labels.eq(label)
    total = int(mask.sum())
    present = int(values.loc[mask].sum()) if total else 0
    return present, total, present / total if total else 0.0


def pattern_presence(matrix: pd.DataFrame, features: list[str]) -> pd.Series:
    missing = [feature for feature in features if feature not in matrix.columns]
    if missing:
        raise ValueError(f"Presence matrix is missing pattern feature {missing[0]}")
    if not features:
        raise ValueError("Pattern group has no features.")
    values = matrix[features].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    return values.max(axis=1)


def load_coefficients(path: Path, coefficient_name: str) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=["feature", coefficient_name])
    table = read_tsv(path)
    if table.empty:
        return pd.DataFrame(columns=["feature", coefficient_name])
    if "feature" not in table.columns or "coefficient" not in table.columns:
        raise ValueError(f"{path} must contain feature and coefficient columns.")
    out = table[["feature", "coefficient"]].copy()
    out[coefficient_name] = numeric(out["coefficient"])
    return out[["feature", coefficient_name]]


def direction_from_delta(delta: float, min_delta: float) -> str:
    if pd.isna(delta):
        return "unknown"
    if delta >= min_delta:
        return "R_associated"
    if delta <= -min_delta:
        return "S_associated"
    return "weak_or_neutral"


def risk_label(row: pd.Series, min_delta: float) -> tuple[str, str, str]:
    direction = str(row["direction"])
    non_st2_dir = direction_from_delta(float(row["non_st2_delta_R_minus_S"]), min_delta)
    st2_dir = direction_from_delta(float(row["st2_delta_R_minus_S"]), min_delta)
    leave_sum = row.get("leave_st2_sum_coefficient", 0.0)
    leave_sum = 0.0 if pd.isna(leave_sum) else float(leave_sum)
    random_sum = float(row["sum_coefficient"])

    if int(row["non_st2_n_R"]) < 20 or int(row["non_st2_n_S"]) < 20:
        return "unknown", "unknown_sample_size", "Non-ST2 R/S sample size is too small for a stable proxy-risk call."

    leave_same_direction = (direction == "R_associated" and leave_sum > 0) or (
        direction == "S_associated" and leave_sum < 0
    )
    non_st2_same_direction = non_st2_dir == direction
    st2_same_direction = st2_dir == direction or st2_dir == "weak_or_neutral"

    if leave_same_direction and non_st2_same_direction:
        return "low", "yes", "Signal persists in leave-ST2 coefficients and non-ST2 R/S prevalence direction."
    if non_st2_same_direction and st2_same_direction:
        return "medium", "prevalence_only", "Direction is consistent within non-ST2/ST2 strata, but leave-ST2 L1 coefficient is weak or absent."
    if abs(float(row["non_st2_delta_R_minus_S"])) < min_delta and abs(random_sum) > 0:
        return "high", "no", "Random-split weight has weak non-ST2 R/S prevalence support; likely ST2/lineage proxy risk."
    return "high", "unstable", "Within-stratum prevalence direction is weak or inconsistent with the random-split coefficient."


def build_summary(
    handoff: pd.DataFrame,
    pattern_groups: pd.DataFrame,
    presence: pd.DataFrame,
    split: pd.DataFrame,
    random_coefficients: pd.DataFrame,
    leave_st2_coefficients: pd.DataFrame,
    st2_value: str,
    label_column: str,
    min_delta: float,
) -> pd.DataFrame:
    if "strain_id" not in presence.columns:
        raise ValueError("Presence matrix is missing strain_id.")
    for column in ["strain_id", "mlst", label_column]:
        if column not in split.columns:
            raise ValueError(f"Split TSV is missing column: {column}")

    matrix = presence.drop(columns=["split", "mlst", label_column], errors="ignore").merge(
        split[["strain_id", "mlst", label_column]], on="strain_id", how="inner"
    )
    matrix = matrix[matrix[label_column].isin(["R", "S"])].copy()
    features = feature_columns(presence)
    matrix[features] = matrix[features].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    random_coef_map = random_coefficients.set_index("feature")["random_coefficient"].to_dict()
    leave_coef_map = leave_st2_coefficients.set_index("feature")["leave_st2_coefficient"].to_dict()

    pattern_by_id = pattern_groups.set_index("pattern_group_id", drop=False)
    rows: list[dict[str, object]] = []
    for row in handoff.itertuples(index=False):
        group_id = str(getattr(row, "feature_group_id"))
        pattern = pattern_by_id.loc[group_id]
        group_features = []
        representative = str(getattr(row, "representative_feature", ""))
        if representative:
            group_features.append(representative)
        group_features.extend(split_gene_set(pattern.get("gene_set", "")))
        # gene_set contains gene names, not feature IDs.  Use representative
        # feature plus any exact feature ids that appear in the CARD-level
        # group only when present.  The representative is enough because all
        # members in a pattern group have identical sample presence.
        group_features = [feature for feature in group_features if feature in matrix.columns]
        if not group_features:
            rep = str(pattern.get("representative_feature_by_abs_coef", ""))
            group_features = [rep] if rep in matrix.columns else []
        values = pattern_presence(matrix, group_features)
        labels = matrix[label_column]
        is_st2 = matrix["mlst"].astype(str).eq(st2_value)

        st2_present_r, st2_total_r, st2_prev_r = prevalence(values.loc[is_st2], labels.loc[is_st2], "R")
        st2_present_s, st2_total_s, st2_prev_s = prevalence(values.loc[is_st2], labels.loc[is_st2], "S")
        non_present_r, non_total_r, non_prev_r = prevalence(values.loc[~is_st2], labels.loc[~is_st2], "R")
        non_present_s, non_total_s, non_prev_s = prevalence(values.loc[~is_st2], labels.loc[~is_st2], "S")

        member_features = [str(pattern.get("representative_feature_by_abs_coef", ""))]
        random_sum = sum(float(random_coef_map.get(feature, 0.0) or 0.0) for feature in member_features)
        leave_sum = sum(float(leave_coef_map.get(feature, 0.0) or 0.0) for feature in member_features)

        rows.append(
            {
                "feature_group_id": group_id,
                "representative_gene": getattr(row, "representative_gene"),
                "representative_feature": getattr(row, "representative_feature"),
                "direction": getattr(row, "direction"),
                "max_abs_coefficient": float(getattr(row, "max_abs_coefficient")),
                "sum_coefficient": float(getattr(row, "sum_coefficient")),
                "random_representative_coefficient": random_sum,
                "leave_st2_sum_coefficient": leave_sum,
                "st2_count_R_present": st2_present_r,
                "st2_n_R": st2_total_r,
                "st2_prevalence_R": st2_prev_r,
                "st2_count_S_present": st2_present_s,
                "st2_n_S": st2_total_s,
                "st2_prevalence_S": st2_prev_s,
                "st2_delta_R_minus_S": st2_prev_r - st2_prev_s,
                "non_st2_count_R_present": non_present_r,
                "non_st2_n_R": non_total_r,
                "non_st2_prevalence_R": non_prev_r,
                "non_st2_count_S_present": non_present_s,
                "non_st2_n_S": non_total_s,
                "non_st2_prevalence_S": non_prev_s,
                "non_st2_delta_R_minus_S": non_prev_r - non_prev_s,
            }
        )

    summary = pd.DataFrame(rows)
    risk = summary.apply(lambda row: risk_label(row, min_delta), axis=1)
    summary["st2_proxy_risk"] = [item[0] for item in risk]
    summary["robust_after_st2_check"] = [item[1] for item in risk]
    summary["st2_proxy_note"] = [item[2] for item in risk]
    return summary.sort_values(["max_abs_coefficient", "feature_group_id"], ascending=[False, True])


def update_handoff(handoff: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "feature_group_id",
        "st2_proxy_risk",
        "robust_after_st2_check",
        "st2_proxy_note",
        "leave_st2_sum_coefficient",
        "st2_prevalence_R",
        "st2_prevalence_S",
        "st2_delta_R_minus_S",
        "non_st2_prevalence_R",
        "non_st2_prevalence_S",
        "non_st2_delta_R_minus_S",
    ]
    drop = [column for column in columns if column in handoff.columns and column != "feature_group_id"]
    out = handoff.drop(columns=drop, errors="ignore").merge(summary[columns], on="feature_group_id", how="left")
    if "notes" in out.columns:
        out["notes"] = out["notes"].fillna("") + " ST2 check: " + out["st2_proxy_note"].fillna("not assessed")
    return out


def markdown_table(table: pd.DataFrame) -> str:
    if table.empty:
        return "_No rows._"
    columns = list(table.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in table.itertuples(index=False):
        values = [str(value).replace("|", "\\|") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_markdown(summary: pd.DataFrame, path: Path) -> None:
    counts = summary["st2_proxy_risk"].value_counts().rename_axis("st2_proxy_risk").reset_index(name="n")
    top = summary.head(20)[
        [
            "feature_group_id",
            "representative_gene",
            "direction",
            "max_abs_coefficient",
            "leave_st2_sum_coefficient",
            "non_st2_delta_R_minus_S",
            "st2_proxy_risk",
            "robust_after_st2_check",
        ]
    ].copy()
    for column in ["max_abs_coefficient", "leave_st2_sum_coefficient", "non_st2_delta_R_minus_S"]:
        top[column] = top[column].map(lambda value: f"{float(value):.4f}")
    lines = [
        "# ST2 Robustness Summary",
        "",
        "This table annotates ARG pattern groups using leave-ST2 model coefficients plus ST2/non-ST2 R/S prevalence diagnostics.",
        "",
        "## Risk Counts",
        "",
        markdown_table(counts),
        "",
        "## Top 20 Groups",
        "",
        markdown_table(top),
        "",
        "Interpretation: `low` means the signal persisted in the leave-ST2 coefficient and in non-ST2 R/S prevalence; `medium` means prevalence support remains but L1 coefficient support is weak/absent; `high` means likely ST2/lineage proxy or unstable direction.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", required=True)
    parser.add_argument("--pattern-groups", required=True)
    parser.add_argument("--presence", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--random-coefficients", required=True)
    parser.add_argument("--leave-st2-coefficients", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--st2-value", default="2")
    parser.add_argument("--label-column", default="model_label")
    parser.add_argument("--min-delta", type=float, default=0.05)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    handoff = read_tsv(Path(args.handoff))
    pattern_groups = read_tsv(Path(args.pattern_groups))
    presence = read_tsv(Path(args.presence))
    split = read_tsv(Path(args.split))
    random_coefficients = load_coefficients(Path(args.random_coefficients), "random_coefficient")
    leave_coefficients = load_coefficients(Path(args.leave_st2_coefficients), "leave_st2_coefficient")

    for column in ["max_abs_coefficient", "sum_coefficient"]:
        handoff[column] = numeric(handoff[column])

    summary = build_summary(
        handoff,
        pattern_groups,
        presence,
        split,
        random_coefficients,
        leave_coefficients,
        args.st2_value,
        args.label_column,
        args.min_delta,
    )
    updated = update_handoff(handoff, summary)

    summary_path = outdir / "st2_robustness_summary.tsv"
    updated_path = outdir / "abaumannii_ipm_arg_weight_handoff_v1.st2_annotated.tsv"
    md_path = outdir / "st2_robustness_summary.md"
    summary.to_csv(summary_path, sep="\t", index=False)
    updated.to_csv(updated_path, sep="\t", index=False)
    write_markdown(summary, md_path)

    print(f"Wrote {summary_path}")
    print(f"Wrote {updated_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
