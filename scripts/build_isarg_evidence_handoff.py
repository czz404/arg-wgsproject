#!/usr/bin/env python3
"""Build an mNGS-facing refined IS-ARG evidence-layer handoff table.

The ARG-only pattern-group table remains the primary handoff surface. This
script summarizes strand-aware refined IS-ARG features as an evidence layer
aligned to the same ARG pattern groups.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


METADATA_COLUMNS = {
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

CATEGORIES = [
    "known_promoter_candidate",
    "upstream_500bp",
    "upstream_1kb",
    "upstream_5kb",
    "orientation_compatible",
    "any_direction_5kb",
    "downstream_or_overlap",
]


@dataclass(frozen=True)
class Prevalence:
    n_features: int
    count_R_present: int
    count_S_present: int
    n_R: int
    n_S: int
    prevalence_R: float
    prevalence_S: float
    count_non_st2_R_present: int
    count_non_st2_S_present: int
    n_non_st2_R: int
    n_non_st2_S: int
    non_st2_prevalence_R: float
    non_st2_prevalence_S: float


def read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    return pd.read_csv(path, sep="\t", dtype=str)


def split_semicolon(value: object) -> list[str]:
    if pd.isna(value):
        return []
    return [part.strip() for part in str(value).split(";") if part.strip()]


def parse_isarg_feature(feature: str) -> tuple[str, str, str] | None:
    parts = feature.split("|")
    if len(parts) != 4 or parts[0] != "ISARG":
        return None
    return parts[1], parts[2], parts[3]


def category_of(feature: str) -> str | None:
    parsed = parse_isarg_feature(feature)
    if parsed is None:
        return None
    category = parsed[2]
    if category in {"downstream_1kb", "downstream_5kb", "overlap"}:
        return "downstream_or_overlap"
    if category in CATEGORIES:
        return category
    return None


def safe_float(value: object) -> float:
    try:
        if pd.isna(value):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def prevalence_for_features(presence: pd.DataFrame, features: list[str]) -> Prevalence:
    present_features = [feature for feature in features if feature in presence.columns]
    labels = presence["model_label"].astype(str)
    is_r = labels == "R"
    is_s = labels == "S"
    is_non_st2 = presence["mlst"].astype(str) != "2"
    is_non_st2_r = is_non_st2 & is_r
    is_non_st2_s = is_non_st2 & is_s

    n_R = int(is_r.sum())
    n_S = int(is_s.sum())
    n_non_st2_R = int(is_non_st2_r.sum())
    n_non_st2_S = int(is_non_st2_s.sum())

    if present_features:
        matrix = presence[present_features].apply(pd.to_numeric, errors="coerce").fillna(0)
        present = matrix.gt(0).any(axis=1)
    else:
        present = pd.Series(False, index=presence.index)

    count_R_present = int((present & is_r).sum())
    count_S_present = int((present & is_s).sum())
    count_non_st2_R_present = int((present & is_non_st2_r).sum())
    count_non_st2_S_present = int((present & is_non_st2_s).sum())

    return Prevalence(
        n_features=len(features),
        count_R_present=count_R_present,
        count_S_present=count_S_present,
        n_R=n_R,
        n_S=n_S,
        prevalence_R=count_R_present / n_R if n_R else 0.0,
        prevalence_S=count_S_present / n_S if n_S else 0.0,
        count_non_st2_R_present=count_non_st2_R_present,
        count_non_st2_S_present=count_non_st2_S_present,
        n_non_st2_R=n_non_st2_R,
        n_non_st2_S=n_non_st2_S,
        non_st2_prevalence_R=count_non_st2_R_present / n_non_st2_R if n_non_st2_R else 0.0,
        non_st2_prevalence_S=count_non_st2_S_present / n_non_st2_S if n_non_st2_S else 0.0,
    )


def feature_stats(presence: pd.DataFrame, features: list[str]) -> str:
    parts: list[str] = []
    for feature in features:
        prev = prevalence_for_features(presence, [feature])
        parts.append(
            f"{feature}:R={prev.prevalence_R:.4f},S={prev.prevalence_S:.4f},"
            f"nonST2_R={prev.non_st2_prevalence_R:.4f},"
            f"nonST2_S={prev.non_st2_prevalence_S:.4f}"
        )
    return ";".join(parts)


def sort_features(features: set[str], sample_counts: dict[str, int], max_features: int) -> str:
    ordered = sorted(features, key=lambda f: (-sample_counts.get(f, 0), f))
    if max_features > 0 and len(ordered) > max_features:
        shown = ordered[:max_features]
        return ";".join(shown) + f";...(+{len(ordered) - max_features} more)"
    return ";".join(ordered)


def all_feature_columns(presence: pd.DataFrame) -> set[str]:
    return {column for column in presence.columns if column not in METADATA_COLUMNS}


def matching_pair_features(pair_hits: pd.DataFrame, gene_set: set[str], representative_feature: str) -> set[str]:
    gene_match = pair_hits["arg_gene"].isin(gene_set)
    if representative_feature:
        feature_match = pair_hits["arg_feature"].eq(representative_feature)
        matched = pair_hits[gene_match | feature_match]
    else:
        matched = pair_hits[gene_match]

    features: set[str] = set()
    for value in matched["refined_features"].dropna():
        features.update(split_semicolon(value))
    return features


def best_evidence_level(row: dict[str, object]) -> str:
    known_prev = row["known_promoter_candidate_prev"]
    assert isinstance(known_prev, Prevalence)
    has_known_r_signal = (
        known_prev.n_features > 0
        and known_prev.prevalence_R > known_prev.prevalence_S
        and known_prev.non_st2_prevalence_R > known_prev.non_st2_prevalence_S
    )
    mechanism_level = str(row["arg_mechanism_level"])
    st2_risk = str(row["arg_st2_proxy_risk"])
    direction = str(row["arg_direction"])

    if (
        has_known_r_signal
        and mechanism_level == "high_direct_carbapenemase"
        and st2_risk != "high"
    ):
        return "high_promoter_candidate"
    if not row["all_features"]:
        return "none_detected"
    if mechanism_level != "high_direct_carbapenemase" or direction != "R_associated" or st2_risk == "high":
        return "background_or_downstream_only"
    if row["upstream_500bp_features"] or row["upstream_1kb_features"] or row["orientation_compatible_features"]:
        return "medium_upstream_context"
    if row["any_direction_5kb_features"] or row["upstream_5kb_features"]:
        return "mobile_context_only"
    return "background_or_downstream_only"


def transfer_note(level: str) -> str:
    if level == "high_promoter_candidate":
        return "prioritize_ARG_sequence_plus_IS_ARG_junction_orientation; do_not_call_from_unlinked_IS_and_ARG_reads_only"
    if level == "medium_upstream_context":
        return "requires_local_linkage_or_junction_and_orientation_support_before_promoter_interpretation"
    if level == "mobile_context_only":
        return "report_as_mobile_context_only_if_supported; not_standalone_promoter_or_IPM_call"
    if level == "background_or_downstream_only":
        return "background_or_structural_context_only; not_suitable_as_IPM_resistance_target_without_additional_validation"
    return "no_refined_ISARG_support_detected_for_this_ARG_pattern_group"


def interpretation_note(row: dict[str, object], level: str) -> str:
    known_features = row["known_promoter_candidate_features"]
    known_prev = row["known_promoter_candidate_prev"]
    assert isinstance(known_prev, Prevalence)
    parts: list[str] = []
    if "ISARG|ISAba1|OXA|known_promoter_candidate" in known_features:
        parts.append(
            "Includes ISAba1-OXA known promoter candidate evidence; low-frequency but R-enriched, including non-ST2, so mNGS should test linkage/junction/orientation."
        )
    if "ISARG|ISAba19|OXA|known_promoter_candidate" in known_features:
        parts.append("Includes ISAba19-OXA known promoter candidate evidence; treat as exploratory low-frequency linkage target.")
    if "ISARG|ISAba1|ADC|known_promoter_candidate" in known_features:
        if known_prev.prevalence_R <= known_prev.prevalence_S or known_prev.non_st2_prevalence_R <= known_prev.non_st2_prevalence_S:
            parts.append("Includes ISAba1-ADC known promoter candidate, but cohort prevalence is not IPM R-enriched; do not use as IPM resistance-enhancement evidence.")
        else:
            parts.append("Includes ISAba1-ADC known promoter candidate; interpret only as ADC expression-context evidence, not a standalone IPM call.")

    if level == "high_promoter_candidate":
        parts.append("Known promoter candidate has R>S prevalence in all samples and non-ST2 samples.")
    elif level == "medium_upstream_context":
        parts.append("Upstream or orientation-compatible IS-ARG context exists, but promoter/enhancement interpretation requires linked reads or local assembly.")
    elif level == "mobile_context_only":
        parts.append("Evidence is limited to 5 kb proximity/mobile context; do not describe as expression enhancement.")
    elif level == "background_or_downstream_only":
        parts.append("Evidence is downstream/overlap, co-resistance background, or high ST2/proxy-risk context; keep as background evidence.")
    else:
        parts.append("No refined IS-ARG evidence was detected for this ARG pattern group in the current pair-hit table.")
    return " ".join(parts)


def add_prev_columns(out: dict[str, object], prefix: str, prev: Prevalence) -> None:
    out[f"{prefix}_n_features"] = prev.n_features
    out[f"{prefix}_R_prevalence"] = prev.prevalence_R
    out[f"{prefix}_S_prevalence"] = prev.prevalence_S
    out[f"{prefix}_delta_R_minus_S"] = prev.prevalence_R - prev.prevalence_S
    out[f"{prefix}_count_R_present"] = prev.count_R_present
    out[f"{prefix}_count_S_present"] = prev.count_S_present
    out[f"{prefix}_non_st2_R_prevalence"] = prev.non_st2_prevalence_R
    out[f"{prefix}_non_st2_S_prevalence"] = prev.non_st2_prevalence_S
    out[f"{prefix}_non_st2_delta_R_minus_S"] = prev.non_st2_prevalence_R - prev.non_st2_prevalence_S
    out[f"{prefix}_count_non_st2_R_present"] = prev.count_non_st2_R_present
    out[f"{prefix}_count_non_st2_S_present"] = prev.count_non_st2_S_present


def build_handoff(
    arg_handoff: pd.DataFrame,
    pair_hits: pd.DataFrame,
    isarg_summary: pd.DataFrame,
    presence: pd.DataFrame,
    max_features_per_cell: int,
) -> pd.DataFrame:
    required_arg = {
        "feature_group_id",
        "representative_gene",
        "representative_feature",
        "gene_set",
        "mechanism_family",
        "mechanism_level",
        "direction",
        "st2_proxy_risk",
        "robust_after_st2_check",
    }
    missing_arg = sorted(required_arg - set(arg_handoff.columns))
    if missing_arg:
        raise ValueError(f"ARG handoff table is missing columns: {', '.join(missing_arg)}")

    required_pairs = {"arg_feature", "arg_gene", "arg_family", "refined_features"}
    missing_pairs = sorted(required_pairs - set(pair_hits.columns))
    if missing_pairs:
        raise ValueError(f"Pair-hit table is missing columns: {', '.join(missing_pairs)}")

    if not {"model_label", "mlst"}.issubset(presence.columns):
        raise ValueError("Combined presence table must contain model_label and mlst columns")

    sample_counts = {
        row.feature: int(row.sample_count_present)
        for row in isarg_summary.itertuples(index=False)
        if hasattr(row, "feature") and hasattr(row, "sample_count_present")
    }
    presence_features = all_feature_columns(presence)
    rows: list[dict[str, object]] = []

    for arg_row in arg_handoff.itertuples(index=False):
        arg_dict = arg_row._asdict()
        gene_set = set(split_semicolon(arg_dict["gene_set"]))
        representative_feature = str(arg_dict.get("representative_feature", "") or "")
        matched_features = matching_pair_features(pair_hits, gene_set, representative_feature)
        matched_features = {feature for feature in matched_features if feature in presence_features}

        by_category: dict[str, set[str]] = {category: set() for category in CATEGORIES}
        for feature in matched_features:
            category = category_of(feature)
            if category is not None:
                by_category[category].add(feature)

        out: dict[str, object] = {
            "feature_group_id": arg_dict["feature_group_id"],
            "representative_gene": arg_dict["representative_gene"],
            "gene_set": arg_dict["gene_set"],
            "arg_family": arg_dict["mechanism_family"],
            "arg_mechanism_level": arg_dict["mechanism_level"],
            "arg_direction": arg_dict["direction"],
            "arg_st2_proxy_risk": arg_dict["st2_proxy_risk"],
            "arg_robust_after_st2_check": arg_dict["robust_after_st2_check"],
            "all_features": matched_features,
        }

        for category in CATEGORIES:
            features = by_category[category]
            out[f"{category}_features"] = features
            prev = prevalence_for_features(presence, sorted(features))
            out[f"{category}_prev"] = prev
            add_prev_columns(out, category, prev)

        known_features_sorted = sorted(by_category["known_promoter_candidate"], key=lambda f: (-sample_counts.get(f, 0), f))
        out["known_promoter_candidate_feature_stats"] = feature_stats(presence, known_features_sorted)
        level = best_evidence_level(out)
        out["best_isarg_evidence_level"] = level
        out["mngs_isarg_transfer_note"] = transfer_note(level)
        out["interpretation_note"] = interpretation_note(out, level)
        out["isarg_prevalence_note"] = (
            "Prevalence values are OR across refined ISARG feature columns assigned to this ARG pattern by gene_set/pair-hit evidence; "
            "they are evidence-layer summaries, not allele-specific causal estimates."
        )

        for category in CATEGORIES:
            out[f"{category}_features"] = sort_features(
                out[f"{category}_features"],
                sample_counts,
                max_features_per_cell,
            )
            out.pop(f"{category}_prev")
        out.pop("all_features")
        rows.append(out)

    result = pd.DataFrame(rows)
    sort_key = {
        "high_promoter_candidate": 0,
        "medium_upstream_context": 1,
        "mobile_context_only": 2,
        "background_or_downstream_only": 3,
        "none_detected": 4,
    }
    result["_sort"] = result["best_isarg_evidence_level"].map(sort_key).fillna(9)
    result["_abs_arg_delta"] = result["known_promoter_candidate_delta_R_minus_S"].map(safe_float).abs()
    result = result.sort_values(["_sort", "_abs_arg_delta", "feature_group_id"], ascending=[True, False, True])
    return result.drop(columns=["_sort", "_abs_arg_delta"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arg-handoff", required=True)
    parser.add_argument("--isarg-summary", required=True)
    parser.add_argument("--pair-hits", required=True)
    parser.add_argument("--combined-presence", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-features-per-cell", type=int, default=20)
    args = parser.parse_args()

    arg_handoff = read_tsv(Path(args.arg_handoff))
    isarg_summary = read_tsv(Path(args.isarg_summary))
    pair_hits = read_tsv(Path(args.pair_hits))
    presence = read_tsv(Path(args.combined_presence))

    out = build_handoff(
        arg_handoff=arg_handoff,
        pair_hits=pair_hits,
        isarg_summary=isarg_summary,
        presence=presence,
        max_features_per_cell=args.max_features_per_cell,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False)
    print(f"Wrote {out_path}")
    print(f"Rows: {len(out)}")


if __name__ == "__main__":
    main()
