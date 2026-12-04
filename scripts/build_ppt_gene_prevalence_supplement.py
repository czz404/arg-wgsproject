#!/usr/bin/env python3
"""Model-independent ARG prevalence supplement for the mNGS handoff.

The primary handoff table (``build_species_drug_arg_handoff.py``) only contains
features that the L1-logistic model kept with a non-zero coefficient.  For a
reference/weight table whose stated PPT purpose is "耐药株中各基因的分离率"
(isolation rate of each gene among resistant strains), that is a model-selected
subset, not a complete mechanism catalog: a real mechanism can be dropped by L1
collinearity, and a PPT-listed mechanism that is simply absent from the public
cohort never appears at all.

This script recomputes sample-level union prevalence for mechanism groups
directly from the ARG presence matrix, independent of any model.  For every
PPT target gene it emits a row even when prevalence is 0, so the mNGS group can
tell "absent in this public cohort" apart from "not selected by the model".

It is descriptive epidemiology over the supplied cohort; it does NOT estimate
clinical isolation rates and does NOT use the logistic model.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_species_drug_arg_handoff import gene_family_group  # noqa: E402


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
# Trailing CARD short name in a presence-matrix column header, e.g.
# ``gb_KC243783.1_0-2007_ARO_3000617_mecA`` -> ``mecA``.
SHORT_NAME_RE = re.compile(r"_ARO_\d+_(.+)$")


def read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input does not exist: {path}")
    return pd.read_csv(path, sep="\t", dtype=str)


def feature_short_name(column: str) -> str:
    match = SHORT_NAME_RE.search(column)
    if match:
        return match.group(1)
    return column


def split_priority_genes(value: str) -> list[str]:
    genes: list[str] = []
    for token in re.split(r"[;,，、\s]+", value or ""):
        token = token.strip()
        if token and token not in genes:
            genes.append(token)
    return genes


def resolve_label_column(presence: pd.DataFrame, requested: str) -> str:
    if requested != "auto":
        if requested in presence.columns and presence[requested].isin(["R", "S"]).any():
            return requested
        raise ValueError(f"Label column {requested!r} not found with R/S values in presence matrix.")
    for candidate in ["model_label", "imipenem", "ceftazidime", "cefepime", "ciprofloxacin"]:
        if candidate in presence.columns and presence[candidate].isin(["R", "S"]).any():
            return candidate
    raise ValueError("Could not auto-detect an R/S label column; pass --label-column.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presence-tsv", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--species", required=True)
    parser.add_argument("--drug", required=True)
    parser.add_argument("--label-column", default="auto")
    parser.add_argument(
        "--priority-genes",
        default="",
        help="Semicolon/comma/space separated PPT target genes; each is reported even when absent.",
    )
    parser.add_argument(
        "--model-mechanism-handoff",
        default="",
        help="Optional existing *_arg_mechanism_group_handoff.tsv to flag which groups the L1 model kept.",
    )
    args = parser.parse_args()

    presence = read_tsv(Path(args.presence_tsv))
    label_column = resolve_label_column(presence, args.label_column)
    labels = presence[label_column].astype(str)
    r_mask = labels == "R"
    s_mask = labels == "S"
    n_r = int(r_mask.sum())
    n_s = int(s_mask.sum())
    if n_r == 0 or n_s == 0:
        raise ValueError(f"Presence matrix must contain both R and S in {label_column}; got R={n_r}, S={n_s}")

    feature_cols = [c for c in presence.columns if c not in FIXED_PRESENCE_COLUMNS]
    binary = presence[feature_cols].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    # Group features by mechanism group derived from the CARD short name in the header.
    group_to_features: dict[str, list[str]] = {}
    group_to_genes: dict[str, set[str]] = {}
    for column in feature_cols:
        short = feature_short_name(column)
        group = gene_family_group(short) or short
        group_to_features.setdefault(group, []).append(column)
        group_to_genes.setdefault(group, set()).add(short)

    model_groups: set[str] = set()
    if args.model_mechanism_handoff:
        model_tbl = read_tsv(Path(args.model_mechanism_handoff))
        if "mechanism_group" in model_tbl.columns:
            model_groups = set(model_tbl["mechanism_group"].astype(str))

    priority = split_priority_genes(args.priority_genes)
    # Map each PPT token to the mechanism group it would fall in.
    priority_to_group = {gene: (gene_family_group(gene) or gene) for gene in priority}
    priority_groups = set(priority_to_group.values())

    rows: list[dict[str, object]] = []
    all_groups = sorted(set(group_to_features) | priority_groups)
    for group in all_groups:
        cols = group_to_features.get(group, [])
        if cols:
            present_any = binary[cols].max(axis=1)
            count_r = int(present_any[r_mask].sum())
            count_s = int(present_any[s_mask].sum())
            coverage = "present_in_cohort" if (count_r + count_s) > 0 else "feature_present_zero_hits"
        else:
            count_r = count_s = 0
            coverage = "absent_in_cohort"
        support = count_r + count_s
        matched_targets = sorted(g for g, grp in priority_to_group.items() if grp == group)
        rows.append(
            {
                "task_id": args.task_id,
                "species": args.species,
                "drug": args.drug,
                "mechanism_group": group,
                "is_ppt_target": "yes" if group in priority_groups else "no",
                "ppt_target_tokens": ";".join(matched_targets),
                "n_reference_features": len(cols),
                "gene_set": ";".join(sorted(group_to_genes.get(group, set()))),
                "count_R_present": count_r,
                "count_S_present": count_s,
                "support_total_present": support,
                "prevalence_R_in_this_public_WGS_cohort": count_r / n_r,
                "prevalence_S_in_this_public_WGS_cohort": count_s / n_s,
                "prevalence_delta_R_minus_S": count_r / n_r - count_s / n_s,
                "ppv_R_in_cohort": (count_r / support) if support else 0.0,
                "n_R": n_r,
                "n_S": n_s,
                "coverage_status": coverage,
                "in_l1_model_handoff": (
                    "yes" if group in model_groups else ("no" if model_groups else "unknown_no_model_table")
                ),
                "interpretation_note": (
                    "Model-independent cohort isolation rate; reflects THIS public WGS cohort composition, "
                    "not PPT clinical surveillance rate. Absent rows mean the mechanism was not detected in "
                    "this cohort, not that it is clinically irrelevant."
                ),
            }
        )

    out = pd.DataFrame(rows).sort_values(
        ["is_ppt_target", "support_total_present", "prevalence_delta_R_minus_S"],
        ascending=[False, False, False],
        kind="mergesort",
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, sep="\t", index=False)

    missing_targets = [
        gene
        for gene, grp in priority_to_group.items()
        if grp not in group_to_features or not group_to_features.get(grp)
    ]
    print(f"Task: {args.task_id}  label_column={label_column}  n_R={n_r} n_S={n_s}")
    print(f"Mechanism groups reported: {len(out)}  (PPT targets: {len(priority_groups)})")
    if missing_targets:
        print(f"PPT target genes ABSENT in this cohort: {', '.join(missing_targets)}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
