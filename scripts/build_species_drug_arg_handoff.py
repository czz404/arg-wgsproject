#!/usr/bin/env python3
"""Build a species-drug ARG weight handoff table for mNGS transfer.

This is the generic successor to the A. baumannii IPM-specific handoff builder.
It consumes the standard outputs from:

1. ``train_drug_logistic.py`` -> ``coefficients.tsv``
2. ``annotate_arg_coefficients.py`` -> ``coefficients_annotated.tsv``
3. ``blast_to_presence_matrix.py`` -> ARG presence matrix with R/S labels

The output is one row per grouped ARG feature.  By default features are grouped
by CARD Short Name, with fallbacks to ARO Name and feature id.  This keeps the
mNGS-facing surface interpretable without requiring one model per gene.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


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
    "pass_basic_qc",
    "split",
    "label",
}
ANNOTATION_TEXT_COLUMNS = [
    "feature",
    "original_id",
    "original_header",
    "aro_accession",
    "ARO Name",
    "Model Name",
    "AMR Gene Family",
    "Drug Class",
    "Resistance Mechanism",
    "CARD Short Name",
    "mechanism_flag",
]
CARBAPENEMASE_PREFIXES = [
    "KPC",
    "NDM",
    "VIM",
    "IMP",
    "IMI",
    "NmcA",
    "SME",
    "GES",
    "FRI",
    "SFC",
    "SFO",
]
OXA_48_LIKE = {
    "OXA-48",
    "OXA-162",
    "OXA-163",
    "OXA-181",
    "OXA-204",
    "OXA-232",
    "OXA-244",
    "OXA-245",
    "OXA-247",
    "OXA-370",
    "OXA-405",
    "OXA-416",
    "OXA-436",
    "OXA-438",
    "OXA-484",
    "OXA-505",
    "OXA-514",
    "OXA-519",
    "OXA-535",
    "OXA-538",
    "OXA-546",
    "OXA-547",
    "OXA-566",
    "OXA-567",
    "OXA-793",
}
OXA_ABAUMANNII_CARBAPENEMASE_LIKE = {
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


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def split_priority_genes(value: str) -> list[str]:
    genes = []
    for token in re.split(r"[;,，、\s]+", value):
        token = token.strip()
        if token:
            genes.append(token.upper())
    return genes


def safe_id(prefix: str, text: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._-")
    if not cleaned:
        cleaned = "feature"
    if len(cleaned) > 80:
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:10]
        cleaned = f"{cleaned[:69].rstrip('._-')}_{digest}"
    return f"{prefix}_{cleaned}"


def normalize_gene_token(value: object) -> str:
    text = clean_text(value)
    text = re.sub(r"^bla", "", text, flags=re.IGNORECASE)
    text = text.replace("_", "-")
    return text


def gene_family_group(value: object) -> str:
    gene = normalize_gene_token(value)
    upper = gene.upper()
    if not gene:
        return ""
    if upper in OXA_48_LIKE:
        return "OXA-48-like"
    if upper in OXA_ABAUMANNII_CARBAPENEMASE_LIKE:
        return "A_baumannii_OXA_carbapenemase_like"
    if upper.startswith("OXA-"):
        return "OXA_other_or_context"
    for prefix in CARBAPENEMASE_PREFIXES:
        if upper == prefix.upper() or upper.startswith(f"{prefix.upper()}-"):
            return prefix
    for prefix in ["CTX-M", "TEM", "SHV", "ACT", "MIR", "CMY", "ADC", "LEN", "LAP"]:
        if upper == prefix or upper.startswith(f"{prefix}-"):
            return prefix
    for prefix in ["MCR", "MEC", "VAN", "QNR", "AAC", "APH", "ANT", "AAD", "SUL", "TET", "DFR", "CAT", "CMR", "CML"]:
        if upper == prefix or upper.startswith(prefix):
            return prefix
    return re.split(r"[-_(]", gene, maxsplit=1)[0] or gene


def first_nonempty(row: pd.Series, columns: list[str]) -> str:
    for column in columns:
        value = clean_text(row.get(column, ""))
        if value:
            return value
    return clean_text(row.get("feature", ""))


def feature_columns(presence: pd.DataFrame) -> list[str]:
    return [column for column in presence.columns if column not in FIXED_PRESENCE_COLUMNS]


def normalize_binary_matrix(presence: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    missing = sorted(set(features) - set(presence.columns))
    if missing:
        raise ValueError(f"Presence matrix is missing annotated coefficient features. First missing: {missing[0]}")
    out = presence.copy()
    out[features] = out[features].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    return out


def contains_any(text: str, tokens: list[str]) -> bool:
    upper = text.upper()
    return any(token and token in upper for token in tokens)


def classify_mechanism(text: str, drug_scope: str, priority_genes: list[str], direction: str) -> str:
    upper = text.upper()
    scope = drug_scope.lower()
    if direction != "R_associated":
        return "caution_or_s_associated"

    if contains_any(upper, priority_genes):
        return "high_priority_ppt_mechanism"

    carbapenemase_tokens = ["KPC", "NDM", "OXA-48", "OXA48", "IMP", "VIM", "GES", "OXA-23", "OXA-24", "OXA-58"]
    esbl_tokens = ["CTX-M", "CTXM", "TEM", "SHV", "ESBL", "BETA-LACTAMASE"]
    mec_tokens = ["MECA", "MECC", "SCCMEC"]
    van_tokens = ["VANA", "VANB", "VANCOMYCIN"]
    mcr_tokens = ["MCR"]

    if "carbapenem" in scope and contains_any(upper, carbapenemase_tokens):
        return "high_direct_carbapenemase"
    if ("3gc" in scope or "cephalosporin" in scope or "头孢" in scope) and contains_any(upper, esbl_tokens):
        return "high_direct_esbl_or_betalactamase"
    if "methicillin" in scope and contains_any(upper, mec_tokens):
        return "high_direct_mec"
    if "vancomycin" in scope and contains_any(upper, van_tokens):
        return "high_direct_van_operon"
    if "polymyxin" in scope and contains_any(upper, mcr_tokens):
        return "high_direct_mcr_only_partial_mechanism"

    if contains_any(upper, ["BETA-LACTAMASE", "AMPC", "ADC", "OXA", "TEM", "SHV", "CTX-M"]):
        return "medium_drug_class_context"
    if contains_any(upper, ["EFFLUX", "PORIN", "OPRD", "ADE"]):
        return "medium_context_not_arg_only_sufficient"
    return "background_or_coresistance"


def classify_mechanism_group(
    mechanism_group: str,
    direction: str,
    drug_scope: str,
    priority_genes: list[str],
) -> str:
    if direction != "R_associated":
        return "caution_or_s_associated"
    group_upper = mechanism_group.upper()
    scope = drug_scope.lower()
    priority_upper = {gene.upper() for gene in priority_genes}
    if "methicillin" in scope and group_upper == "MEC":
        return "high_direct_mec"
    if "vancomycin" in scope and group_upper == "VAN":
        return "high_direct_van_operon"
    if "polymyxin" in scope and group_upper == "MCR":
        return "high_direct_mcr_only_partial_mechanism"
    if group_upper in priority_upper:
        return "high_priority_ppt_mechanism"
    if group_upper in {"KPC", "NDM", "VIM", "IMP", "GES", "OXA-48-LIKE"}:
        return "high_direct_carbapenemase"
    if group_upper in {"A_BAUMANNII_OXA_CARBAPENEMASE_LIKE", "IMI", "NMCA", "SME", "FRI", "SFC", "SFO"}:
        return "medium_direct_or_species_context_carbapenemase"
    if "carbapenem" in scope and group_upper in {"OXA_OTHER_OR_CONTEXT", "ACT", "MIR", "CMY", "ADC"}:
        return "medium_drug_class_context"
    if group_upper in {"CTX-M", "TEM", "SHV"}:
        return "medium_drug_class_context"
    if group_upper in {"MCR", "MEC", "VAN"}:
        return "medium_context_not_arg_only_sufficient"
    return "background_or_coresistance"


def detectability(mechanism_level: str, feature_type_note: str) -> str:
    if mechanism_level.startswith("high_direct") or mechanism_level.startswith("medium_direct"):
        return "direct_ARG_sequence_target; requires species attribution and read-level coverage"
    if mechanism_level == "high_priority_ppt_mechanism":
        return "direct_ARG_sequence_target; prioritize subtype-specific evidence"
    if "context" in mechanism_level:
        return "context_or_background_ARG; not standalone phenotype call"
    if mechanism_level == "caution_or_s_associated":
        return "not_suitable_as_resistance_target_without_review"
    if feature_type_note:
        return feature_type_note
    return "background_or_coresistance_context"


def confidence(mechanism_level: str, prevalence_delta: float, count_r: int, count_s: int) -> str:
    if (
        mechanism_level.startswith("high_direct")
        or mechanism_level.startswith("medium_direct")
        or mechanism_level == "high_priority_ppt_mechanism"
    ):
        if prevalence_delta >= 0.05 and count_r >= 10:
            return "high_for_prioritization"
        if prevalence_delta > 0 and count_r >= 3:
            return "medium_low_count_or_low_delta"
        return "low_sparse_or_not_R_enriched"
    if mechanism_level == "caution_or_s_associated":
        return "low_or_protective_proxy_review"
    if prevalence_delta > 0 and count_r >= 10:
        return "medium_context_dependent"
    return "low_background_or_proxy_review"


def mngs_priority_rank(mechanism_level: str, direction: str, confidence_label: str) -> int:
    if direction != "R_associated":
        return 90
    if confidence_label == "high_for_prioritization" and (
        mechanism_level == "high_priority_ppt_mechanism" or mechanism_level.startswith("high_direct")
    ):
        return 10
    if mechanism_level.startswith("medium_direct"):
        return 20
    if mechanism_level == "high_priority_ppt_mechanism" or mechanism_level.startswith("high_direct"):
        return 30
    if mechanism_level == "medium_drug_class_context":
        return 50
    if mechanism_level == "background_or_coresistance":
        return 70
    return 80


def ppv_r(count_r: int, count_s: int) -> float:
    support_total = count_r + count_s
    if support_total == 0:
        return 0.0
    return count_r / support_total


def feature_resolution_demand(mechanism_group: str, mechanism_level: str, direction: str) -> str:
    if direction != "R_associated":
        return "not_a_resistance_call_target"

    group_upper = mechanism_group.upper()
    if mechanism_level == "high_priority_ppt_mechanism" or mechanism_level.startswith("high_direct"):
        if group_upper in {"OXA_OTHER_OR_CONTEXT", "A_BAUMANNII_OXA_CARBAPENEMASE_LIKE"}:
            return "subtype_level_or_curated_family_resolution_required"
        if group_upper in {"KPC", "NDM", "VIM", "IMP", "GES", "OXA-48-LIKE"}:
            return "mechanism_group_or_subtype_level_ARG_detection_required"
        return "direct_ARG_sequence_resolution_required"

    if mechanism_level.startswith("medium_direct"):
        return "species_context_specific_subtype_resolution_required"

    if mechanism_level == "medium_drug_class_context":
        return "mechanism_specific_resolution_required_before_standalone_call"

    if mechanism_level == "medium_context_not_arg_only_sufficient":
        return "gene_or_operon_resolution_required_plus_companion_mechanism_review"

    return "context_only_not_sufficient_for_standalone_call"


def possible_cross_species_plasmid(mechanism_group: str, mechanism_level: str, direction: str) -> str:
    if direction != "R_associated":
        return "not_applicable_for_resistance_call"

    group_upper = mechanism_group.upper()
    mobile_arg_groups = {
        "KPC",
        "NDM",
        "VIM",
        "IMP",
        "GES",
        "OXA-48-LIKE",
        "MCR",
        "CTX-M",
        "TEM",
        "SHV",
        "AAC",
        "APH",
        "ANT",
        "AAD",
        "SUL",
        "TET",
        "DFR",
        "CAT",
    }
    if group_upper in mobile_arg_groups:
        return "yes; plasmid/mobile ARG possible, require target-species attribution"
    if mechanism_level in {"background_or_coresistance", "medium_drug_class_context"}:
        return "possible; review as plasmid/background context, not standalone phenotype evidence"
    if mechanism_level.startswith("high_direct") or mechanism_level.startswith("medium_direct"):
        return "possible; require target-species attribution"
    return "uncertain; review before mNGS scoring"


def mngs_call_rule(mechanism_level: str, direction: str) -> str:
    s_call_rule = (
        "S call only when target pathogen coverage is sufficient and key resistance features are absent"
    )
    no_call_rule = (
        "no-call if target coverage is insufficient or ARG species attribution is ambiguous"
    )

    if direction != "R_associated":
        return (
            "Do not use this S-associated/proxy feature as a resistance call target; "
            f"{s_call_rule}; {no_call_rule}."
        )

    if (
        mechanism_level == "high_priority_ppt_mechanism"
        or mechanism_level.startswith("high_direct")
        or mechanism_level.startswith("medium_direct")
    ):
        return (
            "R call can be supported when the direct ARG/subtype is detected at required resolution "
            "and assigned to the target species; "
            f"{s_call_rule}; {no_call_rule}."
        )

    return (
        "Use as scoring/context evidence only, not a standalone R call; "
        f"{s_call_rule}; {no_call_rule}."
    )


def handoff_layer(mechanism_level: str, direction: str) -> str:
    if direction != "R_associated":
        return "caution_or_S_associated_proxy_layer"
    if (
        mechanism_level == "high_priority_ppt_mechanism"
        or mechanism_level.startswith("high_direct")
        or mechanism_level.startswith("medium_direct")
    ):
        return "ARG_mechanism_group_scoring_ready_primary"
    return "ARG_context_or_background_scoring_support_layer"


def group_value(row: pd.Series, group_by: str) -> str:
    if group_by == "auto":
        return first_nonempty(row, ["CARD Short Name", "ARO Name", "Model Name", "feature"])
    return first_nonempty(row, [group_by, "CARD Short Name", "ARO Name", "feature"])


def build_handoff(
    annotated: pd.DataFrame,
    presence: pd.DataFrame,
    label_column: str,
    task_id: str,
    species: str,
    drug: str,
    drug_scope_note: str,
    drug_scope: str,
    priority_genes: list[str],
    group_by: str,
    feature_type_note: str,
) -> pd.DataFrame:
    required = ["feature", "coefficient", "abs_coefficient"]
    missing = [column for column in required if column not in annotated.columns]
    if missing:
        raise ValueError(f"Annotated coefficient table is missing columns: {', '.join(missing)}")
    if label_column not in presence.columns:
        raise ValueError(f"Presence matrix is missing label column: {label_column}")

    annotated = annotated.copy()
    annotated["coefficient"] = numeric(annotated["coefficient"])
    annotated["abs_coefficient"] = numeric(annotated["abs_coefficient"])
    annotated = annotated.dropna(subset=["feature", "coefficient", "abs_coefficient"])
    annotated = annotated[annotated["feature"].astype(str) != ""].copy()
    annotated["group_value"] = annotated.apply(lambda row: group_value(row, group_by), axis=1)
    annotated["feature_group_id"] = annotated["group_value"].map(lambda value: safe_id("ARGGROUP", value))

    features = sorted(annotated["feature"].unique())
    presence = normalize_binary_matrix(presence, features)
    labels = presence[label_column].astype(str)
    r_mask = labels == "R"
    s_mask = labels == "S"
    n_r = int(r_mask.sum())
    n_s = int(s_mask.sum())
    if n_r == 0 or n_s == 0:
        raise ValueError(f"Presence matrix must contain both R and S labels in {label_column}; got R={n_r}, S={n_s}")

    rows: list[dict[str, object]] = []
    for feature_group_id, group in annotated.groupby("feature_group_id", sort=True):
        source_features = sorted(group["feature"].astype(str).unique())
        source_matrix = presence[source_features]
        present_any = source_matrix.max(axis=1)
        count_r = int(present_any[r_mask].sum())
        count_s = int(present_any[s_mask].sum())
        prevalence_r = count_r / n_r
        prevalence_s = count_s / n_s
        prevalence_delta = prevalence_r - prevalence_s
        max_idx = group["abs_coefficient"].astype(float).idxmax()
        representative = group.loc[max_idx]
        sum_coefficient = float(group["coefficient"].sum())
        max_abs = float(group["abs_coefficient"].max())
        direction = "R_associated" if sum_coefficient > 0 else "S_associated"
        gene_values = sorted(
            {
                first_nonempty(row, ["CARD Short Name", "ARO Name", "feature"])
                for _, row in group.iterrows()
                if first_nonempty(row, ["CARD Short Name", "ARO Name", "feature"])
            }
        )
        mechanism_groups = sorted({gene_family_group(value) for value in gene_values if gene_family_group(value)})
        family_values = sorted(
            {
                clean_text(row.get("AMR Gene Family", ""))
                for _, row in group.iterrows()
                if clean_text(row.get("AMR Gene Family", ""))
            }
        )
        text = " ".join(
            clean_text(representative.get(column, ""))
            for column in ANNOTATION_TEXT_COLUMNS
        )
        mechanism_level = classify_mechanism(text + " " + ";".join(gene_values), drug_scope, priority_genes, direction)
        mngs_detectability = detectability(mechanism_level, feature_type_note)
        interp_confidence = confidence(mechanism_level, prevalence_delta, count_r, count_s)
        notes = []
        if len(source_features) > 1:
            notes.append("Grouped source ARG reference features; interpret as family/subtype signal, not independent allele proof.")
        if direction == "S_associated":
            notes.append("S-associated coefficient; do not use as resistance target without biological review.")
        if mechanism_level in {"background_or_coresistance", "medium_drug_class_context"}:
            notes.append("May reflect co-resistance, plasmid/background, lineage, or source proxy.")
        if mechanism_level == "high_direct_mcr_only_partial_mechanism":
            notes.append("mcr is direct ARG evidence but polymyxin phenotypes can also require chromosomal variant evidence.")

        rows.append(
            {
                "task_id": task_id,
                "species": species,
                "drug": drug,
                "drug_scope_note": drug_scope_note,
                "feature_group_id": feature_group_id,
                "feature_group_label": group["group_value"].iloc[0],
                "representative_gene_or_feature": first_nonempty(
                    representative,
                    ["CARD Short Name", "ARO Name", "Model Name", "feature"],
                ),
                "source_features": ";".join(source_features),
                "gene_set": ";".join(gene_values),
                "mechanism_group": ";".join(mechanism_groups),
                "n_reference_features": len(source_features),
                "mechanism_family": ";".join(family_values),
                "coefficient_summary": f"max_abs={max_abs:.6f};sum={sum_coefficient:.6f}",
                "max_abs_coefficient": max_abs,
                "sum_coefficient": sum_coefficient,
                "direction": direction,
                "prevalence_R": prevalence_r,
                "prevalence_S": prevalence_s,
                "prevalence_delta_R_minus_S": prevalence_delta,
                "count_R_present": count_r,
                "count_S_present": count_s,
                "n_R": n_r,
                "n_S": n_s,
                "mechanism_level": mechanism_level,
                "mngs_detectability": mngs_detectability,
                "interpretation_confidence": interp_confidence,
                "robustness_label": "pending_clone_source_holdout",
                "evidence_layer": "ARG_only_primary_weight; add IS/promoter/variant layers separately when biology requires",
                "notes": " ".join(notes),
            }
        )

    out = pd.DataFrame(rows)
    return out.sort_values(
        ["max_abs_coefficient", "prevalence_delta_R_minus_S", "feature_group_id"],
        ascending=[False, False, True],
        kind="mergesort",
    )


def build_mechanism_group_handoff(
    handoff: pd.DataFrame,
    presence: pd.DataFrame,
    label_column: str,
    task_id: str,
    species: str,
    drug: str,
    drug_scope_note: str,
    drug_scope: str,
    priority_genes: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    expanded: list[dict[str, object]] = []
    for _, row in handoff.iterrows():
        groups = [value for value in str(row.get("mechanism_group", "")).split(";") if value]
        if not groups:
            groups = ["unclassified_or_background"]
        for group in groups:
            current = row.to_dict()
            current["mechanism_group_single"] = group
            expanded.append(current)
    if not expanded:
        return pd.DataFrame()
    table = pd.DataFrame(expanded)
    labels = presence[label_column].astype(str)
    r_mask = labels == "R"
    s_mask = labels == "S"
    n_r = int(r_mask.sum())
    n_s = int(s_mask.sum())
    for mechanism_group, group in table.groupby("mechanism_group_single", sort=True):
        representative_idx = pd.to_numeric(group["max_abs_coefficient"], errors="coerce").idxmax()
        representative = group.loc[representative_idx]
        source_features = sorted(
            {
                feature
                for values in group["source_features"].fillna("").astype(str)
                for feature in values.split(";")
                if feature
            }
        )
        missing_features = [feature for feature in source_features if feature not in presence.columns]
        if missing_features:
            raise ValueError(
                f"Presence matrix is missing mechanism-group source feature {missing_features[0]} "
                f"for {mechanism_group}"
            )
        if source_features:
            feature_matrix = presence[source_features].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
            present_any = feature_matrix.max(axis=1)
            count_r = int(present_any[r_mask].sum())
            count_s = int(present_any[s_mask].sum())
        else:
            count_r = int(pd.to_numeric(group["count_R_present"], errors="coerce").max())
            count_s = int(pd.to_numeric(group["count_S_present"], errors="coerce").max())
        prevalence_r = count_r / n_r if n_r else 0.0
        prevalence_s = count_s / n_s if n_s else 0.0
        prevalence_delta = prevalence_r - prevalence_s
        sum_coefficient = float(pd.to_numeric(group["sum_coefficient"], errors="coerce").sum())
        max_abs = float(pd.to_numeric(group["max_abs_coefficient"], errors="coerce").max())
        direction = "R_associated" if sum_coefficient > 0 else "S_associated"
        mechanism_level = classify_mechanism_group(mechanism_group, direction, drug_scope, priority_genes)
        confidence_label = confidence(mechanism_level, prevalence_delta, count_r, count_s)
        priority_rank = mngs_priority_rank(mechanism_level, direction, confidence_label)
        support_total_present = count_r + count_s
        notes = [
            "Mechanism-group summary collapsed from CARD reference/allele rows; use this as the primary mNGS-facing interpretation surface."
        ]
        if mechanism_group == "OXA_other_or_context":
            notes.append("OXA group is not OXA-48-like; interpret as context unless species-specific biology supports carbapenemase activity.")
        if direction == "S_associated":
            notes.append("S-associated mechanism group; do not use as a resistance target without review.")
        if mechanism_level in {"background_or_coresistance", "medium_drug_class_context"}:
            notes.append("May reflect lineage, plasmid, source, or co-resistance background.")

        rows.append(
            {
                "task_id": task_id,
                "species": species,
                "drug": drug,
                "drug_scope_note": drug_scope_note,
                "mechanism_group_id": safe_id("MECHGROUP", mechanism_group),
                "mechanism_group": mechanism_group,
                "representative_gene_or_feature": representative.get("representative_gene_or_feature", ""),
                "representative_feature_group_id": representative.get("feature_group_id", ""),
                "n_feature_groups": int(group["feature_group_id"].nunique()),
                "n_reference_features": int(pd.to_numeric(group["n_reference_features"], errors="coerce").fillna(0).sum()),
                "feature_group_labels": ";".join(sorted(group["feature_group_label"].astype(str).unique())),
                "source_features": ";".join(source_features),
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
                "mechanism_family": ";".join(
                    sorted(
                        {
                            value
                            for values in group["mechanism_family"].fillna("").astype(str)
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
                "prevalence_delta_R_minus_S": prevalence_delta,
                "count_R_present": count_r,
                "count_S_present": count_s,
                "support_total_present": support_total_present,
                "ppv_R": ppv_r(count_r, count_s),
                "n_R": n_r,
                "n_S": n_s,
                "mechanism_level": mechanism_level,
                "mngs_detectability": detectability(mechanism_level, ""),
                "interpretation_confidence": confidence_label,
                "mngs_priority_rank": priority_rank,
                "feature_resolution_demand": feature_resolution_demand(mechanism_group, mechanism_level, direction),
                "species_attribution_required": "yes; assign detected ARG reads/contigs to the target pathogen before R scoring",
                "possible_cross_species_plasmid": possible_cross_species_plasmid(mechanism_group, mechanism_level, direction),
                "minimum_target_genome_coverage_for_S_call": "not_estimated_from_this_WGS_run",
                "mngs_call_rule": mngs_call_rule(mechanism_level, direction),
                "handoff_layer": handoff_layer(mechanism_level, direction),
                "robustness_label": "pending_clone_source_holdout",
                "evidence_layer": "ARG_only_mechanism_group_primary; allele/reference table is secondary detail",
                "notes": " ".join(notes),
            }
        )

    out = pd.DataFrame(rows)
    return out.sort_values(
        ["mngs_priority_rank", "prevalence_delta_R_minus_S", "max_abs_coefficient", "mechanism_group_id"],
        ascending=[True, False, False, True],
        kind="mergesort",
    )


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows._"
    columns = list(df.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in df.itertuples(index=False):
        values = [str(value).replace("|", "\\|") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def threshold_metric_lines(threshold_metrics: pd.DataFrame) -> list[str]:
    if threshold_metrics.empty:
        return []
    required = {"threshold_strategy", "split", "threshold", "balanced_accuracy", "me", "vme", "tp", "tn", "fp", "fn"}
    if not required.issubset(set(threshold_metrics.columns)):
        return []
    rows = []
    for row in threshold_metrics.itertuples(index=False):
        if str(getattr(row, "split")) != "test":
            continue
        selected = ""
        if hasattr(row, "selected_for_model") and str(getattr(row, "selected_for_model")).lower() == "true":
            selected = " selected"
        rows.append(
            f"- {getattr(row, 'threshold_strategy')}{selected}: threshold={float(getattr(row, 'threshold')):.3f}, "
            f"balanced_accuracy={float(getattr(row, 'balanced_accuracy')):.3f}, "
            f"ME={float(getattr(row, 'me')):.3f}, VME={float(getattr(row, 'vme')):.3f}, "
            f"TP/TN/FP/FN={int(getattr(row, 'tp'))}/{int(getattr(row, 'tn'))}/"
            f"{int(getattr(row, 'fp'))}/{int(getattr(row, 'fn'))}"
        )
    return rows


def write_readme(
    path: Path,
    handoff: pd.DataFrame,
    mechanism_handoff: pd.DataFrame,
    metrics: pd.DataFrame,
    threshold_metrics: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    metric_lines: list[str] = []
    if not metrics.empty and "split" in metrics.columns:
        for row in metrics.itertuples(index=False):
            try:
                metric_lines.append(
                    f"- {getattr(row, 'split')}: n={getattr(row, 'n')}, "
                    f"AUC={float(getattr(row, 'auc')):.3f}, "
                    f"balanced_accuracy={float(getattr(row, 'balanced_accuracy')):.3f}, "
                    f"ME={float(getattr(row, 'me')):.3f}, VME={float(getattr(row, 'vme')):.3f}"
                )
            except Exception:
                metric_lines.append(f"- {row}")
    top_mechanisms = mechanism_handoff.head(args.top_n)[
        [
            "mechanism_group",
            "representative_gene_or_feature",
            "max_abs_coefficient",
            "direction",
            "prevalence_R",
            "prevalence_S",
            "ppv_R",
            "support_total_present",
            "mechanism_level",
            "interpretation_confidence",
            "mngs_priority_rank",
            "feature_resolution_demand",
            "handoff_layer",
        ]
    ].copy()
    for column in ["max_abs_coefficient", "prevalence_R", "prevalence_S", "ppv_R"]:
        if column in top_mechanisms.columns:
            top_mechanisms[column] = pd.to_numeric(top_mechanisms[column], errors="coerce").map(lambda value: f"{value:.4f}")
    top = handoff.head(args.top_n)[
        [
            "feature_group_id",
            "feature_group_label",
            "representative_gene_or_feature",
            "max_abs_coefficient",
            "direction",
            "prevalence_R",
            "prevalence_S",
            "mechanism_level",
            "interpretation_confidence",
        ]
    ].copy()
    for column in ["max_abs_coefficient", "prevalence_R", "prevalence_S"]:
        top[column] = pd.to_numeric(top[column], errors="coerce").map(lambda value: f"{value:.4f}")
    threshold_lines = threshold_metric_lines(threshold_metrics)

    lines = [
        f"# {args.task_id} ARG Weight Handoff",
        "",
        f"- Species: {args.species}",
        f"- Drug / drug class: {args.drug}",
        f"- Scope note: {args.drug_scope_note}",
        f"- Label column: `{args.label_column}`",
        f"- Feature grouping: `{args.group_by}`",
        "- Interpretation: WGS-derived association weights for mNGS prioritization; not causal proof or a final clinical mNGS-AST model.",
        "- Clone/source robustness is marked pending unless a separate holdout run is added.",
        "",
        "## Model Metrics",
        "",
        *(metric_lines or ["- Metrics file not provided."]),
        "",
        "## Threshold Audit",
        "",
        *(threshold_lines or ["- Threshold strategy comparison file not provided."]),
        "",
        f"## Top {args.top_n} Mechanism Groups",
        "",
        markdown_table(top_mechanisms),
        "",
        f"## Top {args.top_n} Reference/Allele Feature Groups",
        "",
        markdown_table(top),
        "",
        "## Public-Cohort Prevalence Boundary",
        "",
        "- `prevalence_R`, `prevalence_S`, and `ppv_R` reflect **this specific public WGS cohort**, NOT a "
        "population-representative or PPT clinical-surveillance isolation rate. Read every `prevalence_R` as "
        "`prevalence_R_in_this_public_WGS_cohort`.",
        "- Public cohort composition and resistance prevalence can differ from clinical surveillance.",
        "- This table is the L1-nonzero-coefficient subset, not a complete mechanism catalog: a real mechanism that is "
        "collinear with a stronger feature can be silently dropped. For a model-independent isolation-rate catalog over "
        "every PPT target mechanism (including absent ones), see `ppt_prevalence_supplement.tsv` "
        "(built by `build_ppt_gene_prevalence_supplement.py`).",
        "- mNGS clinical validation (retrospective + prospective cohorts) is the authoritative source for population-level rates.",
        "",
        "## mNGS Boundary Rules",
        "",
        "- R call: detected direct ARG/subtype assigned to the target species can support resistance scoring.",
        "- S call: only when target pathogen coverage is sufficient and key resistance features are absent.",
        "- No-call: insufficient target coverage, ambiguous species attribution, or below required feature resolution.",
        "- This WGS-only handoff does not estimate mNGS coverage cutoffs; `minimum_target_genome_coverage_for_S_call` is an explicit placeholder.",
        "- Direct ARG rows still need read-level coverage, species attribution, and subtype-specific evidence.",
        "- Background/co-resistance rows should not be used as standalone phenotype calls.",
        "- IS/promoter, porin, efflux, SNP, or operon evidence must be provided in separate evidence-layer tables when the biology requires it.",
        "- Composite drug-class labels are valid only if the cohort metadata explicitly defines the R/S rule.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_dictionary(path: Path) -> None:
    rows = [
        {
            "field": "mechanism_level",
            "value": "high_priority_ppt_mechanism",
            "meaning": "R-associated feature matching a gene/mechanism named in the PPT priority list.",
        },
        {
            "field": "mechanism_level",
            "value": "high_direct_carbapenemase",
            "meaning": "R-associated carbapenemase-like ARG signal such as KPC/NDM/OXA-48/IMP/VIM/GES.",
        },
        {
            "field": "mechanism_level",
            "value": "medium_direct_or_species_context_carbapenemase",
            "meaning": "R-associated carbapenemase-like signal that is species/context dependent or low-support, e.g. IMI/NmcA in Enterobacter.",
        },
        {
            "field": "mechanism_level",
            "value": "high_direct_esbl_or_betalactamase",
            "meaning": "R-associated ESBL/beta-lactamase signal for 3GC-style tasks.",
        },
        {
            "field": "mechanism_level",
            "value": "high_direct_mec",
            "meaning": "R-associated mecA/mecC/SCCmec-like signal for methicillin/MRSA-scope tasks.",
        },
        {
            "field": "mechanism_level",
            "value": "high_direct_van_operon",
            "meaning": "R-associated vanA/vanB-like operon signal for vancomycin-scope tasks.",
        },
        {
            "field": "mechanism_level",
            "value": "high_direct_mcr_only_partial_mechanism",
            "meaning": "R-associated mcr signal for polymyxin-scope tasks; direct ARG evidence but not the full chromosomal-variant phenotype model.",
        },
        {
            "field": "mechanism_level",
            "value": "background_or_coresistance",
            "meaning": "Likely MDR background, co-resistance, lineage, plasmid, or source proxy.",
        },
        {
            "field": "mechanism_group",
            "value": "mechanism-group summary",
            "meaning": "Primary mNGS-facing collapsed interpretation of CARD reference/allele rows; reference-level rows remain secondary detail.",
        },
        {
            "field": "prevalence_R",
            "value": "count_R_present / n_R (this public WGS cohort)",
            "meaning": "Fraction of R-labeled samples in THIS public WGS cohort carrying the mechanism (sample-level union over the group's reference features). Read as prevalence_R_in_this_public_WGS_cohort; it is NOT a population or PPT clinical-surveillance rate. Mechanisms absent from the cohort never appear here; see ppt_prevalence_supplement.tsv for the complete model-independent catalog.",
        },
        {
            "field": "prevalence_S",
            "value": "count_S_present / n_S (this public WGS cohort)",
            "meaning": "Fraction of S-labeled samples in THIS public WGS cohort carrying the mechanism. Same cohort-composition caveat as prevalence_R.",
        },
        {
            "field": "ppv_R",
            "value": "count_R_present / support_total_present",
            "meaning": "WGS cohort proportion of mechanism-present samples that are resistant; useful for prioritization, not an mNGS clinical PPV estimate.",
        },
        {
            "field": "support_total_present",
            "value": "count_R_present + count_S_present",
            "meaning": "Total WGS cohort samples carrying any source feature in the mechanism group.",
        },
        {
            "field": "feature_resolution_demand",
            "value": "resolution requirement",
            "meaning": "Minimum ARG family/subtype/context specificity expected before using the row for mNGS scoring.",
        },
        {
            "field": "species_attribution_required",
            "value": "yes",
            "meaning": "Detected ARG reads/contigs must be assigned to the target pathogen; ambiguous species attribution is a no-call boundary.",
        },
        {
            "field": "possible_cross_species_plasmid",
            "value": "plasmid/mobile warning",
            "meaning": "Flags ARG groups where cross-species plasmid carriage can make species attribution essential.",
        },
        {
            "field": "minimum_target_genome_coverage_for_S_call",
            "value": "not_estimated_from_this_WGS_run",
            "meaning": "WGS-only models do not estimate mNGS coverage cutoffs; S calls must be coverage-gated by later mNGS validation.",
        },
        {
            "field": "mngs_call_rule",
            "value": "R/S/no-call boundary",
            "meaning": "Human-readable rule for R scoring support, coverage-gated S calls, and no-call on insufficient coverage or ambiguous species attribution.",
        },
        {
            "field": "handoff_layer",
            "value": "ARG_mechanism_group_scoring_ready_primary",
            "meaning": "Primary scoring-ready mechanism group layer; context/proxy rows are marked separately.",
        },
        {
            "field": "robustness_label",
            "value": "pending_clone_source_holdout",
            "meaning": "Primary random split handoff; run clone/source holdout before high-confidence deployment.",
        },
    ]
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coefficients-annotated", required=True)
    parser.add_argument("--presence-tsv", required=True)
    parser.add_argument("--metrics", default="")
    parser.add_argument("--threshold-metrics", default="")
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--species", required=True)
    parser.add_argument("--drug", required=True)
    parser.add_argument("--drug-scope", required=True)
    parser.add_argument("--drug-scope-note", required=True)
    parser.add_argument("--label-column", default="model_label")
    parser.add_argument("--priority-genes", default="", help="Semicolon/comma/space separated genes from the PPT row.")
    parser.add_argument("--group-by", default="auto", help="auto, CARD Short Name, ARO Name, AMR Gene Family, or feature.")
    parser.add_argument("--feature-type-note", default="")
    parser.add_argument("--top-n", type=int, default=25)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    annotated = read_tsv(Path(args.coefficients_annotated))
    presence = read_tsv(Path(args.presence_tsv))
    metrics = read_tsv(Path(args.metrics)) if args.metrics else pd.DataFrame()
    threshold_metrics = read_tsv(Path(args.threshold_metrics)) if args.threshold_metrics else pd.DataFrame()
    priority_genes = split_priority_genes(args.priority_genes)

    handoff = build_handoff(
        annotated,
        presence,
        args.label_column,
        args.task_id,
        args.species,
        args.drug,
        args.drug_scope_note,
        args.drug_scope,
        priority_genes,
        args.group_by,
        args.feature_type_note,
    )
    mechanism_handoff = build_mechanism_group_handoff(
        handoff,
        presence,
        args.label_column,
        args.task_id,
        args.species,
        args.drug,
        args.drug_scope_note,
        args.drug_scope,
        priority_genes,
    )

    handoff_path = outdir / f"{args.task_id}_arg_weight_handoff.tsv"
    mechanism_handoff_path = outdir / f"{args.task_id}_arg_mechanism_group_handoff.tsv"
    readme_path = outdir / "README.md"
    dictionary_path = outdir / "feature_interpretation_dictionary.tsv"
    manifest_path = outdir / "handoff_inputs.json"

    handoff.to_csv(handoff_path, sep="\t", index=False)
    mechanism_handoff.to_csv(mechanism_handoff_path, sep="\t", index=False)
    write_readme(readme_path, handoff, mechanism_handoff, metrics, threshold_metrics, args)
    write_dictionary(dictionary_path)
    manifest_path.write_text(
        json.dumps(
            {
                "task_id": args.task_id,
                "species": args.species,
                "drug": args.drug,
                "drug_scope": args.drug_scope,
                "drug_scope_note": args.drug_scope_note,
                "coefficients_annotated": args.coefficients_annotated,
                "presence_tsv": args.presence_tsv,
                "metrics": args.metrics,
                "threshold_metrics": args.threshold_metrics,
                "priority_genes": priority_genes,
                "label_column": args.label_column,
                "group_by": args.group_by,
                "reference_or_allele_handoff": str(handoff_path),
                "mechanism_group_handoff": str(mechanism_handoff_path),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Handoff rows: {len(handoff)}")
    print(f"Handoff table: {handoff_path}")
    print(f"Mechanism-group rows: {len(mechanism_handoff)}")
    print(f"Mechanism-group table: {mechanism_handoff_path}")
    print(f"README: {readme_path}")
    print(f"Dictionary: {dictionary_path}")


if __name__ == "__main__":
    main()
