#!/usr/bin/env python3
"""Build an mNGS-facing ARG-only weight handoff table.

The model coefficients are learned on CARD reference-level ARG features.  This
script uses the pattern-group table as the primary handoff surface because
fully synchronized reference hits should be interpreted as a subgroup/family
signal rather than independent allele evidence.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


TASK_ID = "abaumannii_ipm_full_public_jcm"
SPECIES = "Acinetobacter baumannii"
DRUG = "imipenem"
DRUG_SCOPE_NOTE = "IPM/imipenem only; not a formal all-carbapenem composite label."
OXA_CARBAPENEMASE_LIKE = {
    "OXA-23",
    "OXA-24",
    "OXA-25",
    "OXA-26",
    "OXA-27",
    "OXA-40",
    "OXA-49",
    "OXA-58",
    "OXA-72",
    "OXA-143",
    "OXA-235",
}


def read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    return pd.read_csv(path, sep="\t", dtype=str)


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def split_gene_set(value: object) -> set[str]:
    if pd.isna(value):
        return set()
    return {part.strip() for part in str(value).split(";") if part.strip()}


def text_has(text: str, tokens: list[str]) -> bool:
    upper = text.upper()
    return any(token.upper() in upper for token in tokens)


def normalize_gene(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    text = text.replace("_", "-")
    if text.lower().startswith("bla"):
        text = text[3:]
    return text


def mechanism_group_from_gene(value: object) -> str:
    gene = normalize_gene(value)
    upper = gene.upper()
    if not gene:
        return ""
    if upper in OXA_CARBAPENEMASE_LIKE:
        return "A_baumannii_OXA_carbapenemase_like"
    if upper.startswith("OXA-"):
        return "OXA_other_or_context"
    for prefix in ["NDM", "IMP", "VIM", "KPC", "GES"]:
        if upper == prefix or upper.startswith(f"{prefix}-"):
            return prefix
    for prefix in ["ADC", "AAC", "APH", "ANT", "AAD", "SUL", "TET", "DFR", "CAT", "QAC", "MPH", "MSR"]:
        if upper == prefix or upper.startswith(prefix):
            return prefix
    return gene.split("-", 1)[0]


def mechanism_level(row: pd.Series) -> str:
    direction = str(row.get("direction_by_sum", ""))
    text = " ".join(
        [
            str(row.get("representative_gene_by_abs_coef", "")),
            str(row.get("gene_set", "")),
            str(row.get("family_set", "")),
        ]
    )
    if direction != "R_associated":
        return "caution_or_s_associated"
    if text_has(
        text,
        [
            "OXA-23",
            "OXA-24",
            "OXA-25",
            "OXA-26",
            "OXA-27",
            "OXA-40",
            "OXA-49",
            "OXA-58",
            "OXA-72",
            "OXA-143",
            "OXA-235",
            "NDM",
            "IMP",
            "VIM",
            "KPC",
            "GES",
        ],
    ):
        return "high_direct_carbapenemase"
    if text_has(text, ["ADC", "AMPC", "ADE", "EFFLUX", "BETA-LACTAMASE", "OXA"]):
        return "medium_context_or_carbapenem_related"
    if text_has(
        text,
        ["AAC", "APH", "ANT", "AADA", "MPHE", "MSRA", "SUL", "TET", "CAT", "DFR", "QAC", "TEM", "SHV"],
    ):
        return "background_or_coresistance"
    return "background_or_coresistance"


def mngs_detectability(row: pd.Series) -> str:
    level = row["mechanism_level"]
    family = str(row.get("mechanism_family", ""))
    if level == "high_direct_carbapenemase":
        return "direct_ARG_sequence_target; subtype-specific read evidence recommended"
    if "IS" in family:
        return "requires_linkage_or_junction_evidence"
    if level == "medium_context_or_carbapenem_related":
        return "direct_ARG_sequence_target_but_not_standalone_IPM_call"
    if str(row.get("direction", "")) == "S_associated":
        return "not_suitable_as_resistance_target_without_context"
    return "direct_ARG_sequence_target_for_background_or_coresistance_context"


def interpretation_confidence(row: pd.Series) -> str:
    level = row["mechanism_level"]
    prev_r = float(row.get("prevalence_R", 0.0) or 0.0)
    prev_s = float(row.get("prevalence_S", 0.0) or 0.0)
    direction = str(row.get("direction", ""))
    if level == "high_direct_carbapenemase" and direction == "R_associated" and (prev_r - prev_s) >= 0.05:
        return "high_for_prioritization"
    if level == "medium_context_or_carbapenem_related" and direction == "R_associated":
        return "medium_context_dependent"
    if direction == "S_associated":
        return "low_or_protective_proxy_review"
    return "low_background_or_proxy_review"


def notes(row: pd.Series) -> str:
    level = row["mechanism_level"]
    direction = str(row.get("direction", ""))
    caution = str(row.get("interpretation_caution", "") or "")
    parts: list[str] = []
    if level == "high_direct_carbapenemase":
        parts.append("Mechanistically plausible carbapenemase signal; still requires mNGS read-level specificity/coverage.")
    elif level == "medium_context_or_carbapenem_related":
        parts.append("Carbapenem-related context or background signal; do not use as a standalone IPM mechanism.")
    elif level == "background_or_coresistance":
        parts.append("Likely MDR background, co-resistance, or lineage/source proxy for IPM.")
    if direction == "S_associated":
        parts.append("S-associated coefficient; not a resistance target without additional biological review.")
    if caution:
        parts.append(caution)
    return " ".join(parts)


def dictionary_rows() -> list[dict[str, str]]:
    return [
        {
            "field": "drug_scope_note",
            "value": DRUG_SCOPE_NOTE,
            "meaning": "The current label is imipenem only; do not report as all carbapenems.",
        },
        {
            "field": "mechanism_level",
            "value": "high_direct_carbapenemase",
            "meaning": "R-associated OXA/NDM/IMP/VIM/KPC/GES-like carbapenemase signal prioritized for mNGS targeting.",
        },
        {
            "field": "mechanism_level",
            "value": "medium_context_or_carbapenem_related",
            "meaning": "ADC/AmpC, efflux, broad beta-lactamase, or OXA context signal needing careful interpretation.",
        },
        {
            "field": "mechanism_level",
            "value": "background_or_coresistance",
            "meaning": "Co-resistance or MDR-background marker; useful for context, not direct IPM mechanism.",
        },
        {
            "field": "mechanism_level",
            "value": "caution_or_s_associated",
            "meaning": "S-associated or otherwise cautionary model signal; not a resistance target by itself.",
        },
        {
            "field": "mechanism_group",
            "value": "A_baumannii_OXA_carbapenemase_like",
            "meaning": "Collapsed OXA-23/24/40/58/72-like carbapenemase group for Acinetobacter baumannii IPM handoff.",
        },
        {
            "field": "st2_proxy_risk",
            "value": "pending_st2_check",
            "meaning": "Initial ARG-only handoff before leave-ST2/non-ST2 robustness annotation.",
        },
        {
            "field": "isarg_support",
            "value": "not_assessed_arg_only",
            "meaning": "ARG-only table; IS upstream/linkage support is not yet encoded in this row.",
        },
    ]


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


def build_handoff(pattern_groups: pd.DataFrame) -> pd.DataFrame:
    required = [
        "pattern_group_id",
        "representative_gene_by_abs_coef",
        "gene_set",
        "family_set",
        "max_abs_coefficient",
        "sum_coefficient",
        "direction_by_sum",
        "prevalence_R",
        "prevalence_S",
        "count_R_present",
        "count_S_present",
        "n_R",
        "n_S",
    ]
    missing = [column for column in required if column not in pattern_groups.columns]
    if missing:
        raise ValueError(f"Pattern-group table is missing columns: {', '.join(missing)}")

    out = pd.DataFrame(
        {
            "task_id": TASK_ID,
            "species": SPECIES,
            "drug": DRUG,
            "drug_scope_note": DRUG_SCOPE_NOTE,
            "feature_group_id": pattern_groups["pattern_group_id"],
            "representative_gene": pattern_groups["representative_gene_by_abs_coef"],
            "mechanism_group": pattern_groups["gene_set"].map(
                lambda value: ";".join(
                    sorted({mechanism_group_from_gene(gene) for gene in split_gene_set(value) if mechanism_group_from_gene(gene)})
                )
            ),
            "representative_feature": pattern_groups.get("representative_feature_by_abs_coef", ""),
            "gene_set": pattern_groups["gene_set"],
            "n_reference_features": pattern_groups.get("n_reference_features", ""),
            "mechanism_family": pattern_groups["family_set"],
            "max_abs_coefficient": numeric(pattern_groups["max_abs_coefficient"]),
            "sum_coefficient": numeric(pattern_groups["sum_coefficient"]),
            "coefficient_summary": (
                "max_abs="
                + numeric(pattern_groups["max_abs_coefficient"]).round(6).astype(str)
                + ";sum="
                + numeric(pattern_groups["sum_coefficient"]).round(6).astype(str)
            ),
            "direction": pattern_groups["direction_by_sum"],
            "prevalence_R": numeric(pattern_groups["prevalence_R"]),
            "prevalence_S": numeric(pattern_groups["prevalence_S"]),
            "prevalence_delta_R_minus_S": numeric(pattern_groups["prevalence_R"])
            - numeric(pattern_groups["prevalence_S"]),
            "count_R_present": numeric(pattern_groups["count_R_present"]).astype("Int64"),
            "count_S_present": numeric(pattern_groups["count_S_present"]).astype("Int64"),
            "n_R": numeric(pattern_groups["n_R"]).astype("Int64"),
            "n_S": numeric(pattern_groups["n_S"]).astype("Int64"),
            "st2_proxy_risk": "pending_st2_check",
            "robust_after_st2_check": "pending_st2_check",
            "isarg_support": "not_assessed_arg_only",
        }
    )
    out["mechanism_level"] = pattern_groups.apply(mechanism_level, axis=1)
    out["mngs_detectability"] = out.apply(mngs_detectability, axis=1)
    out["interpretation_confidence"] = out.apply(interpretation_confidence, axis=1)
    with_source = pd.concat([out, pattern_groups[["interpretation_caution"]].reset_index(drop=True)], axis=1)
    out["notes"] = with_source.apply(notes, axis=1)
    out = out.sort_values(
        ["max_abs_coefficient", "feature_group_id"],
        ascending=[False, True],
        kind="mergesort",
    )
    return out[
        [
            "task_id",
            "species",
            "drug",
            "drug_scope_note",
            "feature_group_id",
            "representative_gene",
            "mechanism_group",
            "representative_feature",
            "gene_set",
            "n_reference_features",
            "mechanism_family",
            "coefficient_summary",
            "max_abs_coefficient",
            "sum_coefficient",
            "direction",
            "prevalence_R",
            "prevalence_S",
            "prevalence_delta_R_minus_S",
            "count_R_present",
            "count_S_present",
            "n_R",
            "n_S",
            "mechanism_level",
            "mngs_detectability",
            "interpretation_confidence",
            "st2_proxy_risk",
            "robust_after_st2_check",
            "isarg_support",
            "notes",
        ]
    ]


def build_mechanism_group_handoff(handoff: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    expanded: list[dict[str, object]] = []
    for _, row in handoff.iterrows():
        groups = [value for value in str(row.get("mechanism_group", "")).split(";") if value]
        if not groups:
            groups = ["unclassified_or_background"]
        for group_name in groups:
            current = row.to_dict()
            current["mechanism_group_single"] = group_name
            expanded.append(current)
    table = pd.DataFrame(expanded)
    for mechanism_group, group in table.groupby("mechanism_group_single", sort=True):
        if not mechanism_group:
            mechanism_group = "unclassified_or_background"
        representative_idx = pd.to_numeric(group["max_abs_coefficient"], errors="coerce").idxmax()
        representative = group.loc[representative_idx]
        count_r = int(pd.to_numeric(group["count_R_present"], errors="coerce").max())
        count_s = int(pd.to_numeric(group["count_S_present"], errors="coerce").max())
        n_r = int(pd.to_numeric(group["n_R"], errors="coerce").max())
        n_s = int(pd.to_numeric(group["n_S"], errors="coerce").max())
        prevalence_r = count_r / n_r if n_r else 0.0
        prevalence_s = count_s / n_s if n_s else 0.0
        sum_coefficient = float(pd.to_numeric(group["sum_coefficient"], errors="coerce").sum())
        max_abs = float(pd.to_numeric(group["max_abs_coefficient"], errors="coerce").max())
        direction = "R_associated" if sum_coefficient > 0 else "S_associated"
        if mechanism_group == "A_baumannii_OXA_carbapenemase_like" and direction == "R_associated":
            mechanism_level_value = "high_direct_carbapenemase"
        elif mechanism_group in {"NDM", "IMP", "VIM", "KPC", "GES"} and direction == "R_associated":
            mechanism_level_value = "high_direct_carbapenemase"
        elif direction != "R_associated":
            mechanism_level_value = "caution_or_s_associated"
        elif mechanism_group in {"OXA_other_or_context", "ADC"}:
            mechanism_level_value = "medium_context_or_carbapenem_related"
        else:
            mechanism_level_value = "background_or_coresistance"
        delta = prevalence_r - prevalence_s
        if mechanism_level_value == "high_direct_carbapenemase" and delta >= 0.05 and count_r >= 10:
            confidence_value = "high_for_prioritization"
        elif mechanism_level_value == "caution_or_s_associated":
            confidence_value = "low_or_protective_proxy_review"
        elif delta > 0 and count_r >= 10:
            confidence_value = "medium_context_dependent"
        else:
            confidence_value = "low_background_or_proxy_review"
        if direction != "R_associated":
            priority_rank = 90
        elif confidence_value == "high_for_prioritization" and mechanism_level_value == "high_direct_carbapenemase":
            priority_rank = 10
        elif mechanism_level_value == "high_direct_carbapenemase":
            priority_rank = 30
        elif mechanism_level_value == "medium_context_or_carbapenem_related":
            priority_rank = 50
        else:
            priority_rank = 70
        rows.append(
            {
                "task_id": TASK_ID,
                "species": SPECIES,
                "drug": DRUG,
                "drug_scope_note": DRUG_SCOPE_NOTE,
                "mechanism_group": mechanism_group,
                "representative_gene": representative.get("representative_gene", ""),
                "representative_feature_group_id": representative.get("feature_group_id", ""),
                "n_feature_groups": int(group["feature_group_id"].nunique()),
                "n_reference_features": int(pd.to_numeric(group["n_reference_features"], errors="coerce").fillna(0).sum()),
                "gene_set": ";".join(
                    sorted(
                        {
                            value
                            for values in group["gene_set"].fillna("").astype(str)
                            for value in values.split(";")
                            if value
                        }
                    )
                ),
                "coefficient_summary": f"max_abs={max_abs:.6f};sum={sum_coefficient:.6f}",
                "max_abs_coefficient": max_abs,
                "sum_coefficient": sum_coefficient,
                "direction": direction,
                "prevalence_R": prevalence_r,
                "prevalence_S": prevalence_s,
                "prevalence_delta_R_minus_S": delta,
                "count_R_present": count_r,
                "count_S_present": count_s,
                "n_R": n_r,
                "n_S": n_s,
                "mechanism_level": mechanism_level_value,
                "mngs_detectability": (
                    "direct_ARG_sequence_target; subtype-specific read evidence recommended"
                    if mechanism_level_value == "high_direct_carbapenemase"
                    else "context_or_background_ARG; not standalone phenotype call"
                ),
                "interpretation_confidence": confidence_value,
                "mngs_priority_rank": priority_rank,
                "st2_proxy_risk": "pending_st2_check",
                "robust_after_st2_check": "pending_st2_check",
                "isarg_support": "not_assessed_arg_only",
                "notes": (
                    "Mechanism-group summary collapsed from ARG pattern groups; use this as the primary mNGS-facing interpretation surface."
                ),
            }
        )
    out = pd.DataFrame(rows)
    return out.sort_values(
        ["mngs_priority_rank", "prevalence_delta_R_minus_S", "max_abs_coefficient", "mechanism_group"],
        ascending=[True, False, False, True],
        kind="mergesort",
    )


def write_markdown(handoff: pd.DataFrame, metrics: pd.DataFrame, path: Path, top_n: int) -> None:
    metric_lines: list[str] = []
    if not metrics.empty and "split" in metrics.columns:
        for row in metrics.itertuples(index=False):
            split = getattr(row, "split")
            metric_lines.append(
                f"- {split}: n={getattr(row, 'n')}, AUC={float(getattr(row, 'auc')):.3f}, "
                f"balanced_accuracy={float(getattr(row, 'balanced_accuracy')):.3f}, "
                f"ME={float(getattr(row, 'me')):.3f}, VME={float(getattr(row, 'vme')):.3f}"
            )

    top = handoff.head(top_n)[
        [
            "feature_group_id",
            "representative_gene",
            "mechanism_group",
            "mechanism_family",
            "max_abs_coefficient",
            "direction",
            "prevalence_R",
            "prevalence_S",
            "mechanism_level",
            "interpretation_confidence",
        ]
    ].copy()
    for column in ["max_abs_coefficient", "prevalence_R", "prevalence_S"]:
        top[column] = top[column].map(lambda value: f"{float(value):.4f}")

    lines = [
        "# Acinetobacter baumannii Public IPM ARG Weight Handoff v1",
        "",
        f"- Task: `{TASK_ID}`",
        f"- Species: {SPECIES}",
        f"- Drug label: {DRUG}",
        f"- Scope note: {DRUG_SCOPE_NOTE}",
        "- Interpretation: WGS-derived model association weights for mNGS prioritization; not causal proof or a final clinical mNGS-AST model.",
        "- Pattern groups fold CARD reference features with identical sample presence/absence; interpret rows as subgroup/family signals.",
        "- ST2/MLST robustness is initially pending and should be filled by `annotate_st2_proxy_risk.py`.",
        "",
        "## Model Metrics",
        "",
        *(metric_lines or ["- Metrics file not provided."]),
        "",
        f"## Top {top_n} Pattern Groups By Absolute Weight",
        "",
        markdown_table(top),
        "",
        "## mNGS Notes",
        "",
        "- High direct carbapenemase rows are priority ARG sequence targets, but mNGS reporting still needs read-level coverage, species attribution, and subtype specificity.",
        "- ADC/AmpC, efflux, aminoglycoside, sulfonamide, macrolide, and other co-resistance markers should be reported as context/background unless separately validated.",
        "- IS-ARG support is not represented in the ARG-only table; upstream/junction/linkage evidence must be added from refined IS-ARG features.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern-groups", required=True)
    parser.add_argument("--coefficients", required=False, help="Accepted for provenance; not required by v1 table.")
    parser.add_argument("--presence", required=False, help="Accepted for provenance; pattern groups already carry prevalence.")
    parser.add_argument("--split", required=False, help="Accepted for provenance.")
    parser.add_argument("--metrics", required=False)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--top-n", type=int, default=20)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    pattern_groups = read_tsv(Path(args.pattern_groups))
    metrics = read_tsv(Path(args.metrics)) if args.metrics else pd.DataFrame()
    handoff = build_handoff(pattern_groups)
    mechanism_handoff = build_mechanism_group_handoff(handoff)

    handoff_tsv = outdir / "abaumannii_ipm_arg_weight_handoff_v1.tsv"
    mechanism_handoff_tsv = outdir / "abaumannii_ipm_arg_mechanism_group_handoff_v1.tsv"
    handoff_md = outdir / "abaumannii_ipm_arg_weight_handoff_v1.md"
    dictionary_tsv = outdir / "feature_interpretation_dictionary.tsv"

    handoff.to_csv(handoff_tsv, sep="\t", index=False)
    mechanism_handoff.to_csv(mechanism_handoff_tsv, sep="\t", index=False)
    pd.DataFrame(dictionary_rows()).to_csv(dictionary_tsv, sep="\t", index=False)
    write_markdown(handoff, metrics, handoff_md, args.top_n)

    print(f"Wrote {handoff_tsv}")
    print(f"Wrote {mechanism_handoff_tsv}")
    print(f"Wrote {handoff_md}")
    print(f"Wrote {dictionary_tsv}")


if __name__ == "__main__":
    main()
