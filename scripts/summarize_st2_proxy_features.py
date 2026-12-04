#!/usr/bin/env python3
"""Summarize ST2 proxy-feature candidates from existing holdout diagnostics.

This script is intentionally post hoc: it reads existing holdout diagnostic
outputs, feature matrices, and coefficient tables.  It does not fit a model,
does not change thresholds, and does not select features for production use.
The goal is to separate durable error modes such as common false-resistant
calls from model-transition effects such as errors fixed or introduced by an
enhanced feature set.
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
TRANSITIONS = [
    ("common_FP", "ARG-only_status", "FP", "ARG+ISARG_aggregated_status", "FP"),
    ("stable_TN", "ARG-only_status", "TN", "ARG+ISARG_aggregated_status", "TN"),
    ("arg_fp_fixed_by_isarg", "ARG-only_status", "FP", "ARG+ISARG_aggregated_status", "TN"),
    ("isarg_new_FP", "ARG-only_status", "TN", "ARG+ISARG_aggregated_status", "FP"),
    ("common_FN", "ARG-only_status", "FN", "ARG+ISARG_aggregated_status", "FN"),
    ("stable_TP", "ARG-only_status", "TP", "ARG+ISARG_aggregated_status", "TP"),
    ("arg_fn_fixed_by_isarg", "ARG-only_status", "FN", "ARG+ISARG_aggregated_status", "TP"),
    ("isarg_new_FN", "ARG-only_status", "TP", "ARG+ISARG_aggregated_status", "FN"),
]
CONTRASTS = [
    ("common_FP_vs_stable_TN", "common_FP", "stable_TN"),
    ("arg_fp_fixed_by_isarg_vs_common_FP", "arg_fp_fixed_by_isarg", "common_FP"),
    ("isarg_new_FP_vs_stable_TN", "isarg_new_FP", "stable_TN"),
    ("common_FN_vs_stable_TP", "common_FN", "stable_TP"),
    ("arg_fn_fixed_by_isarg_vs_common_FN", "arg_fn_fixed_by_isarg", "common_FN"),
    ("isarg_new_FN_vs_stable_TP", "isarg_new_FN", "stable_TP"),
]
CONTRAST_CLASS = {
    "common_FP_vs_stable_TN": "residual_error",
    "isarg_new_FP_vs_stable_TN": "introduced_error",
    "common_FN_vs_stable_TP": "residual_error",
    "isarg_new_FN_vs_stable_TP": "introduced_error",
    "arg_fp_fixed_by_isarg_vs_common_FP": "beneficial_transition",
    "arg_fn_fixed_by_isarg_vs_common_FN": "beneficial_transition",
}


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected name=/path format.")
    name, path = value.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("Name must not be empty.")
    return name, Path(path)


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in FIXED_COLUMNS]


def load_feature_matrix(path: Path, sample_ids: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    matrix = read_tsv(path)
    if "strain_id" not in matrix.columns:
        raise ValueError(f"{path} is missing strain_id")
    matrix = matrix.drop_duplicates("strain_id").set_index("strain_id", drop=False)
    missing = sorted(set(sample_ids.astype(str)) - set(matrix.index.astype(str)))
    if missing:
        raise ValueError(f"{path} is missing {len(missing)} samples; first missing: {missing[0]}")
    columns = feature_columns(matrix)
    if not columns:
        raise ValueError(f"{path} has no feature columns after metadata columns are removed.")
    numeric = matrix[columns].apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)
    return numeric, columns


def load_coefficients(specs: list[tuple[str, Path]]) -> pd.DataFrame:
    rows = []
    for model_id, path in specs:
        table = read_tsv(path)
        if "feature" not in table.columns:
            raise ValueError(f"{path} is missing feature column")
        coefficient_column = "coefficient"
        if coefficient_column not in table.columns:
            matches = [column for column in table.columns if "coef" in column.lower()]
            if not matches:
                raise ValueError(f"{path} is missing coefficient column")
            coefficient_column = matches[0]
        table = table[["feature", coefficient_column]].copy()
        table["coefficient"] = pd.to_numeric(table[coefficient_column], errors="coerce")
        table["model_id"] = model_id
        rows.append(table[["model_id", "feature", "coefficient"]])
    if not rows:
        return pd.DataFrame(columns=["model_id", "feature", "coefficient"])
    return pd.concat(rows, ignore_index=True).drop_duplicates(["model_id", "feature"])


def feature_family(feature: str) -> str:
    text = str(feature)
    if text.startswith("ISARG") or "ISARG" in text or re.search(r"(^|[_|])IS[A-Za-z0-9]", text):
        return "IS/ISARG"
    for token in ["OXA", "ADC", "NDM", "IMP", "VIM", "PER", "TEM", "CARB", "GES", "KPC"]:
        if token in text:
            return token
    for token in ["armA", "AAC", "APH", "ANT", "aad", "SAT", "cat", "sul", "tet", "mph", "msr", "flo", "dfr", "qnr", "ade"]:
        if token in text:
            return token
    return "other"


def mechanism_note(family: str, feature: str) -> str:
    if family == "OXA":
        return "OXA beta-lactamase subtype cluster; carbapenem relevance depends on subtype/context and may be lineage-confounded."
    if family == "ADC":
        return "ADC beta-lactamase/background marker; subtype-level coefficients should not be interpreted as protective or causal alone."
    if family == "IS/ISARG":
        return "Insertion-sequence/ARG context marker; plausible mobile-element signal but high proxy risk outside curated mechanisms."
    if family in {"AAC", "APH", "ANT", "aad", "armA", "SAT"}:
        return "Aminoglycoside-resistance/background marker; likely co-resistance or mobile-element proxy for IPM unless mechanistically justified."
    if family in {"sul", "tet", "cat", "mph", "msr", "dfr", "qnr", "flo"}:
        return "Non-carbapenem resistance marker; likely co-resistance or lineage/source proxy for IPM."
    if family == "ade":
        return "Efflux/regulatory background marker; needs curated interpretation before use as an IPM mechanism."
    return "Uncurated feature; requires manual mechanism and proxy-risk review."


def proxy_risk(family: str, contrast: str, coefficient: float | None) -> str:
    contrast_class = CONTRAST_CLASS.get(contrast, "review")
    if contrast_class == "beneficial_transition":
        return "beneficial_signal_review"
    if "FP" in contrast and family in {"OXA", "IS/ISARG", "AAC", "APH", "ANT", "aad", "sul", "tet", "cat", "mph", "msr", "dfr", "ade"}:
        return "high"
    if "FN" in contrast and family in {"ADC", "AAC", "APH", "ANT", "aad", "cat", "tet", "armA"}:
        return "moderate"
    if coefficient is not None and coefficient < 0 and "FN" in contrast:
        return "moderate"
    return "review"


def assign_transitions(overlap: pd.DataFrame) -> pd.DataFrame:
    out = overlap.copy()
    for transition, col_a, val_a, col_b, val_b in TRANSITIONS:
        if col_a not in out.columns or col_b not in out.columns:
            out[transition] = False
            continue
        out[transition] = out[col_a].eq(val_a) & out[col_b].eq(val_b)
    rows = []
    for transition, *_ in TRANSITIONS:
        group = out[out[transition]].copy()
        rows.append(
            {
                "transition": transition,
                "n": int(len(group)),
                "R": int(group["phenotype"].eq("R").sum()) if "phenotype" in group.columns else pd.NA,
                "S": int(group["phenotype"].eq("S").sum()) if "phenotype" in group.columns else pd.NA,
                "top_bioprojects": ";".join(group["bioproject"].value_counts().head(5).index.astype(str))
                if "bioproject" in group.columns and not group.empty
                else "",
                "top_download_sources": ";".join(group["download_source"].value_counts().head(5).index.astype(str))
                if "download_source" in group.columns and not group.empty
                else "",
            }
        )
    return out, pd.DataFrame(rows)


def enrichment_for_groups(
    numeric: pd.DataFrame,
    columns: list[str],
    sample_ids_a: list[str],
    sample_ids_b: list[str],
    min_error_present: int,
) -> pd.DataFrame:
    if not sample_ids_a or not sample_ids_b:
        return pd.DataFrame()
    values_a = numeric.loc[sample_ids_a]
    values_b = numeric.loc[sample_ids_b]
    total_a = len(values_a)
    total_b = len(values_b)
    present_a = values_a.sum(axis=0)
    present_b = values_b.sum(axis=0)
    prev_a = present_a / total_a
    prev_b = present_b / total_b
    delta = prev_a - prev_b
    odds_ratio = (
        ((present_a + 0.5) / (total_a - present_a + 0.5))
        / ((present_b + 0.5) / (total_b - present_b + 0.5))
    )
    table = pd.DataFrame(
        {
            "feature": columns,
            "focus_present": present_a.values,
            "focus_total": total_a,
            "reference_present": present_b.values,
            "reference_total": total_b,
            "focus_prevalence": prev_a.values,
            "reference_prevalence": prev_b.values,
            "prevalence_delta": delta.values,
            "odds_ratio_haldane": odds_ratio.values,
        }
    )
    table = table[(table["focus_present"] >= min_error_present) & (table["prevalence_delta"] > 0)].copy()
    return table.sort_values(
        ["prevalence_delta", "focus_present", "odds_ratio_haldane", "feature"],
        ascending=[False, False, False, True],
    )


def transition_enrichment(
    overlap: pd.DataFrame,
    feature_specs: list[tuple[str, Path]],
    top_n: int,
    min_focus_present: int,
) -> pd.DataFrame:
    rows = []
    sample_ids = overlap["strain_id"].astype(str)
    transition_ids = {
        transition: overlap.loc[overlap[transition], "strain_id"].astype(str).tolist()
        for transition, *_ in TRANSITIONS
    }
    for matrix_name, path in feature_specs:
        numeric, columns = load_feature_matrix(path, sample_ids)
        for contrast, focus_transition, reference_transition in CONTRASTS:
            table = enrichment_for_groups(
                numeric,
                columns,
                transition_ids[focus_transition],
                transition_ids[reference_transition],
                min_focus_present,
            )
            if table.empty:
                continue
            table = table.head(top_n)
            for row in table.itertuples(index=False):
                rows.append(
                    {
                        "feature_matrix": matrix_name,
                        "contrast": contrast,
                        "focus_transition": focus_transition,
                        "reference_transition": reference_transition,
                        **row._asdict(),
                    }
                )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        ["feature_matrix", "contrast", "prevalence_delta", "focus_present"],
        ascending=[True, True, False, False],
    )


def build_proxy_candidates(enrichment: pd.DataFrame, coefficients: pd.DataFrame, model_id: str) -> pd.DataFrame:
    if enrichment.empty:
        return pd.DataFrame()
    out = enrichment.copy()
    out["contrast_class"] = out["contrast"].map(CONTRAST_CLASS).fillna("review")
    out["feature_family"] = out["feature"].map(feature_family)
    if not coefficients.empty:
        coef = coefficients[coefficients["model_id"] == model_id][["feature", "coefficient"]].copy()
        out = out.merge(coef, on="feature", how="left")
    else:
        out["coefficient"] = pd.NA
    out["mechanism_note"] = [
        mechanism_note(family, feature)
        for family, feature in zip(out["feature_family"], out["feature"], strict=True)
    ]
    out["proxy_risk"] = [
        proxy_risk(family, contrast, coefficient if pd.notna(coefficient) else None)
        for family, contrast, coefficient in zip(
            out["feature_family"],
            out["contrast"],
            out["coefficient"],
            strict=True,
        )
    ]
    out["recommended_next_action"] = out["proxy_risk"].map(
        {
            "high": "include in ST2 proxy review and remove-proxy sensitivity analysis",
            "moderate": "review mechanism and include in sensitivity analysis if coefficient direction supports error mode",
            "beneficial_signal_review": "do not remove by default; review as an ISARG benefit/rescue signal",
            "review": "manual review only",
        }
    )
    sort_order = {"high": 0, "moderate": 1, "review": 2, "beneficial_signal_review": 3}
    out["_risk_order"] = out["proxy_risk"].map(sort_order).fillna(99)
    out = out.sort_values(
        ["_risk_order", "contrast", "prevalence_delta", "focus_present"],
        ascending=[True, True, False, False],
    ).drop(columns="_risk_order")
    return out


def markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 20) -> str:
    if df.empty:
        return "No rows."
    display = df[columns].head(max_rows).copy()
    for column in display.columns:
        if pd.api.types.is_numeric_dtype(display[column]):
            if column.endswith("_present") or column.endswith("_total") or column in {"n", "R", "S"}:
                display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{int(value)}")
            else:
                display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:.4f}")
        else:
            display[column] = display[column].fillna("").astype(str)
    header = "| " + " | ".join(display.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = [
        "| " + " | ".join(str(value).replace("\n", " ") for value in row) + " |"
        for row in display.itertuples(index=False, name=None)
    ]
    return "\n".join([header, separator, *rows])


def write_report(
    outdir: Path,
    transition_summary: pd.DataFrame,
    enrichment: pd.DataFrame,
    candidates: pd.DataFrame,
) -> None:
    lines = [
        "# ST2 Proxy Feature Summary",
        "",
        "Generated from existing diagnostics and feature matrices only. No model was retrained.",
        "",
        "## Transition Counts",
        "",
        markdown_table(transition_summary, ["transition", "n", "R", "S", "top_bioprojects", "top_download_sources"], 20),
        "",
        "## Top Transition-Specific Enrichment",
        "",
    ]
    if enrichment.empty:
        lines.append("No transition-specific enrichment rows were generated.")
    else:
        focus = enrichment.sort_values(["contrast", "prevalence_delta"], ascending=[True, False])
        lines.append(
            markdown_table(
                focus,
                [
                    "feature_matrix",
                    "contrast",
                    "feature",
                    "focus_present",
                    "focus_total",
                    "reference_present",
                    "reference_total",
                    "prevalence_delta",
                    "odds_ratio_haldane",
                ],
                40,
            )
        )
    lines.extend(["", "## Candidate Proxy Features", ""])
    if candidates.empty:
        lines.append("No candidate proxy features were generated.")
    else:
        harmful = candidates[candidates["contrast_class"].isin(["residual_error", "introduced_error"])].copy()
        beneficial = candidates[candidates["contrast_class"] == "beneficial_transition"].copy()
        lines.append(
            markdown_table(
                harmful,
                [
                    "feature_matrix",
                    "contrast",
                    "contrast_class",
                    "feature_family",
                    "feature",
                    "focus_present",
                    "focus_total",
                    "reference_present",
                    "reference_total",
                    "prevalence_delta",
                    "coefficient",
                    "proxy_risk",
                    "recommended_next_action",
                ],
                50,
            )
        )
        lines.extend(["", "## Beneficial Transition Signals", ""])
        lines.append(
            markdown_table(
                beneficial,
                [
                    "feature_matrix",
                    "contrast",
                    "contrast_class",
                    "feature_family",
                    "feature",
                    "focus_present",
                    "focus_total",
                    "reference_present",
                    "reference_total",
                    "prevalence_delta",
                    "coefficient",
                    "recommended_next_action",
                ],
                30,
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation Guardrails",
            "",
            "- Enrichment is not causality and is not proof that the feature directly drives the model score.",
            "- High-risk rows should seed curated feature review and remove-proxy sensitivity analysis.",
            "- Beneficial transition signals explain errors corrected by the enhanced model and should not be removed by default.",
            "- Do not remove broad OXA/ADC families wholesale; collapse and curate mechanism-aware feature groups first.",
        ]
    )
    (outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--diagnostic-dir",
        default="output/ipm_minimal/analysis/leave_mlst2_st2_diagnostics_v2_2026-05-09",
    )
    parser.add_argument(
        "--outdir",
        default="output/ipm_minimal/analysis/st2_proxy_features_2026-05-09",
    )
    parser.add_argument("--feature-matrix", action="append", required=True, type=parse_named_path)
    parser.add_argument("--coefficient", action="append", default=[], type=parse_named_path)
    parser.add_argument("--candidate-coefficient-model", default="ARG+ISARG_aggregated")
    parser.add_argument("--top-features", type=int, default=50)
    parser.add_argument("--min-focus-present", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    diagnostic_dir = Path(args.diagnostic_dir)
    outdir = Path(args.outdir)
    overlap_path = diagnostic_dir / "error_overlap_by_sample.tsv"
    if not overlap_path.exists():
        raise FileNotFoundError(f"Missing diagnostic overlap table: {overlap_path}")

    overlap = read_tsv(overlap_path)
    overlap, transition_summary = assign_transitions(overlap)
    enrichment = transition_enrichment(overlap, args.feature_matrix, args.top_features, args.min_focus_present)
    coefficients = load_coefficients(args.coefficient)
    candidates = build_proxy_candidates(enrichment, coefficients, args.candidate_coefficient_model)

    outdir.mkdir(parents=True, exist_ok=True)
    write_tsv(transition_summary, outdir / "transition_summary.tsv")
    write_tsv(enrichment, outdir / "transition_feature_enrichment.tsv")
    write_tsv(candidates, outdir / "st2_proxy_feature_candidates.tsv")
    write_report(outdir, transition_summary, enrichment, candidates)

    print(transition_summary.to_string(index=False))
    print(f"Transition-specific enrichment rows: {len(enrichment)}")
    print(f"Proxy candidate rows: {len(candidates)}")
    print(f"Output: {outdir}")


if __name__ == "__main__":
    main()
