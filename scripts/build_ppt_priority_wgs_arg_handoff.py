#!/usr/bin/env python3
"""Map PPT priority organism/drug/gene rows to available WGS ARG weights.

The source table is the "重点物种、药物耐药率、基因和传播机制" table in
the supplied Markdown file.  At present this repository
has a finalized WGS handoff only for A. baumannii public IPM, so most table rows
are marked as pending_model rather than assigned a numeric weight.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


GENE_TOKEN_RE = re.compile(r"`([^`]+)`")


def read_ppt_priority_table(markdown_path: Path) -> pd.DataFrame:
    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    start = None
    for idx, line in enumerate(lines):
        if line.strip() == "### 重点物种、药物耐药率、基因和传播机制":
            start = idx
            break
    if start is None:
        raise ValueError("Cannot find priority table heading in PPT markdown")

    table_lines: list[str] = []
    for line in lines[start + 1 :]:
        if line.startswith("### ") and table_lines:
            break
        if line.strip().startswith("|"):
            table_lines.append(line.strip())
        elif table_lines and line.strip() == "":
            break
    if len(table_lines) < 3:
        raise ValueError("Priority table not found or too short")

    header = [part.strip() for part in table_lines[0].strip("|").split("|")]
    rows: list[dict[str, str]] = []
    for line in table_lines[2:]:
        parts = [part.strip() for part in line.strip("|").split("|")]
        if len(parts) != len(header):
            continue
        rows.append(dict(zip(header, parts)))
    return pd.DataFrame(rows)


def split_drug(rate_text: str) -> tuple[str, str]:
    if "：" in rate_text:
        drug, rate = rate_text.split("：", 1)
    elif ":" in rate_text:
        drug, rate = rate_text.split(":", 1)
    else:
        drug, rate = rate_text, ""
    return drug.strip(), rate.strip()


def extract_gene_rows(row: pd.Series) -> list[dict[str, str]]:
    genes = GENE_TOKEN_RE.findall(row["耐药株中各基因的分离率"])
    if not genes:
        genes = [row["耐药株中各基因的分离率"]]
    drug, resistance_rate = split_drug(row["关键药物耐药率"])
    out = []
    for gene in genes:
        out.append(
            {
                "ppt_species": row["物种"],
                "ppt_drug_class": drug,
                "ppt_resistance_rate": resistance_rate,
                "ppt_gene": gene,
                "ppt_gene_context": row["耐药株中各基因的分离率"],
                "ppt_transmission_mechanism": row["传播机制"],
            }
        )
    return out


def normalize_gene_for_match(gene: str) -> str:
    gene = gene.strip()
    aliases = {
        "OprD2": "OprD",
        "mecA": "mecA",
        "mcr": "mcr",
    }
    return aliases.get(gene, gene)


def available_abaumannii_ipm_match(gene: str, handoff: pd.DataFrame) -> pd.DataFrame:
    gene = normalize_gene_for_match(gene)
    if gene == "OXA-23":
        return handoff[handoff["gene_set"].fillna("").str.contains("OXA-23", regex=False)]
    if gene == "OXA-24":
        return handoff[handoff["gene_set"].fillna("").str.contains("OXA-24", regex=False)]
    if gene == "NDM":
        return handoff[handoff["mechanism_family"].fillna("").str.contains("NDM", regex=False)]
    if gene == "IMP":
        return handoff[handoff["mechanism_family"].fillna("").str.contains("IMP", regex=False)]
    if gene == "VIM":
        return handoff[handoff["mechanism_family"].fillna("").str.contains("VIM", regex=False)]
    return handoff.iloc[0:0]


def build_mapping(priority: pd.DataFrame, handoff: pd.DataFrame) -> pd.DataFrame:
    expanded: list[dict[str, str]] = []
    for _, row in priority.iterrows():
        expanded.extend(extract_gene_rows(row))
    out_rows: list[dict[str, object]] = []
    for row in expanded:
        species = row["ppt_species"]
        drug = row["ppt_drug_class"]
        gene = row["ppt_gene"]
        is_current_model = species == "鲍曼不动杆菌" and "碳青霉烯" in drug
        matches = available_abaumannii_ipm_match(gene, handoff) if is_current_model else handoff.iloc[0:0]

        if len(matches) > 0:
            for match in matches.itertuples(index=False):
                out = dict(row)
                out.update(
                    {
                        "wgs_model_status": "available_abaumannii_ipm_proxy",
                        "wgs_model_scope": "A. baumannii public IPM/imipenem; carbapenem proxy only, not carbapenem composite",
                        "wgs_feature_group_id": match.feature_group_id,
                        "wgs_representative_gene": match.representative_gene,
                        "wgs_gene_set": match.gene_set,
                        "wgs_mechanism_family": match.mechanism_family,
                        "wgs_direction": match.direction,
                        "wgs_max_abs_coefficient": match.max_abs_coefficient,
                        "wgs_sum_coefficient": match.sum_coefficient,
                        "wgs_prevalence_R": match.prevalence_R,
                        "wgs_prevalence_S": match.prevalence_S,
                        "wgs_st2_proxy_risk": match.st2_proxy_risk,
                        "wgs_robust_after_st2_check": match.robust_after_st2_check,
                        "wgs_mechanism_level": match.mechanism_level,
                        "mngs_priority": mngs_priority(match.st2_proxy_risk, match.mechanism_level, gene),
                        "handoff_note": note_for_match(gene, match),
                    }
                )
                out_rows.append(out)
        else:
            out = dict(row)
            if is_current_model:
                status = "not_selected_or_not_detected_in_current_abaumannii_ipm_model"
                scope = "A. baumannii public IPM/imipenem checked"
                note = missing_gene_note(gene)
            else:
                status = "pending_wgs_model_for_this_species_drug"
                scope = "No finalized local WGS handoff for this PPT species/drug row"
                note = "Priority gene from PPT table; needs species/drug-specific WGS model before assigning weight."
            out.update(
                {
                    "wgs_model_status": status,
                    "wgs_model_scope": scope,
                    "wgs_feature_group_id": "",
                    "wgs_representative_gene": "",
                    "wgs_gene_set": "",
                    "wgs_mechanism_family": "",
                    "wgs_direction": "",
                    "wgs_max_abs_coefficient": "",
                    "wgs_sum_coefficient": "",
                    "wgs_prevalence_R": "",
                    "wgs_prevalence_S": "",
                    "wgs_st2_proxy_risk": "",
                    "wgs_robust_after_st2_check": "",
                    "wgs_mechanism_level": "",
                    "mngs_priority": "pending",
                    "handoff_note": note,
                }
            )
            out_rows.append(out)
    return pd.DataFrame(out_rows)


def mngs_priority(st2_proxy_risk: str, mechanism_level: str, gene: str) -> str:
    if mechanism_level == "high_direct_carbapenemase" and st2_proxy_risk == "low":
        return "priority_direct_ARG_target"
    if mechanism_level == "high_direct_carbapenemase":
        return "direct_ARG_target_with_proxy_risk_caution"
    if gene in {"ADC", "ade", "mecA", "vanA", "mcr"}:
        return "mechanism_specific_model_needed"
    return "context_or_pending"


def note_for_match(gene: str, match: object) -> str:
    if gene in {"OXA-23", "OXA-24"}:
        return "Matches robust A. baumannii IPM OXA pattern group; use as mNGS direct ARG target with subtype-specific read evidence."
    if gene == "NDM":
        return "NDM is present as an IPM R-associated carbapenemase group but high ST2/proxy-risk and low prevalence; report with caution."
    return "Matched current A. baumannii IPM handoff row; review mechanism and proxy-risk columns before reporting."


def missing_gene_note(gene: str) -> str:
    if gene == "IMP":
        return "IMP exists in ARG reference/presence at very low frequency but was not selected as a nonzero IPM pattern-group handoff signal."
    if gene == "VIM":
        return "No VIM feature column or nonzero IPM handoff signal was found in the current local A. baumannii IPM outputs."
    return "No current A. baumannii IPM handoff weight found for this PPT gene."


def write_markdown(mapped: pd.DataFrame, path: Path) -> None:
    available = mapped[mapped["wgs_model_status"] == "available_abaumannii_ipm_proxy"].copy()
    lines = [
        "# PPT Priority Table to WGS ARG Weight Handoff",
        "",
        "Source: the supplied Markdown file, table `重点物种、药物耐药率、基因和传播机制`.",
        "",
        "Current local WGS coverage: finalized A. baumannii public IPM/imipenem ARG-only pattern-group handoff plus ST2 robustness.",
        "",
        "## Available WGS Weights",
        "",
        "| species | drug | PPT gene | WGS group | representative | coefficient | R prev | S prev | ST2 risk | mNGS priority |",
        "| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |",
    ]
    for row in available.itertuples(index=False):
        lines.append(
            f"| {row.ppt_species} | {row.ppt_drug_class} | {row.ppt_gene} | {row.wgs_feature_group_id} | "
            f"{row.wgs_representative_gene} | {float(row.wgs_max_abs_coefficient):.6g} | "
            f"{float(row.wgs_prevalence_R):.4f} | {float(row.wgs_prevalence_S):.4f} | "
            f"{row.wgs_st2_proxy_risk} | {row.mngs_priority} |"
        )
    lines.extend(
        [
            "",
            "## Boundary",
            "",
            "- This handoff does not invent weights for PPT rows without a local WGS model.",
            "- A. baumannii carbapenem rows are currently mapped through the completed public IPM/imipenem model only.",
            "- IPM is a carbapenem proxy, not a formal all-carbapenem composite.",
            "- OXA-23/OXA-24 are priority direct mNGS ARG targets; NDM is direct but high proxy-risk/low-prevalence in this cohort.",
            "- IMP/VIM from the PPT A. baumannii row are not currently nonzero handoff targets in the local IPM model.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ppt-md", required=True, help="Local Markdown file containing the priority table.")
    parser.add_argument("--abaumannii-ipm-handoff", default="output/abaumannii_ipm_full_public_jcm/handoff/abaumannii_ipm_arg_weight_handoff_v1.st2_annotated.tsv")
    parser.add_argument("--out", default="output/abaumannii_ipm_full_public_jcm/handoff/ppt_priority_wgs_arg_weight_handoff.tsv")
    parser.add_argument("--markdown-out", default="output/abaumannii_ipm_full_public_jcm/handoff/ppt_priority_wgs_arg_weight_handoff.md")
    args = parser.parse_args()

    priority = read_ppt_priority_table(Path(args.ppt_md))
    handoff = pd.read_csv(args.abaumannii_ipm_handoff, sep="\t", dtype=str)
    mapped = build_mapping(priority, handoff)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    mapped.to_csv(out, sep="\t", index=False)
    write_markdown(mapped, Path(args.markdown_out))
    print(f"Wrote {out}")
    print(f"Wrote {args.markdown_out}")
    print(f"Rows: {len(mapped)}")
    print(mapped["wgs_model_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
