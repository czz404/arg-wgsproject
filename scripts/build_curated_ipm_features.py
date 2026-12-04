#!/usr/bin/env python3
"""Build a curated/collapsed IPM feature matrix from ARG+ISARG features.

This script is feature engineering only.  It does not train a model, choose a
threshold, or inspect prediction outcomes.

The default output is a model-ready replacement matrix plus an audit matrix:

  - raw high-collinearity ARG/ISARG columns that match curated rules are
    collapsed into mechanism-aware 0/1 groups;
  - broad/near-constant curated groups remain audit-only by default;
  - unmatched passthrough columns are filtered for near-constant prevalence and
    raw OXA/ADC subtype clouds;
  - v5-v8 exploratory policies can additionally send broad or unstable raw
    passthrough signals to audit-only output;
  - v7/v8 can use a passthrough evidence table built from v2-v5 outputs so raw
    passthrough decisions are driven by observed model stability and ST2 risk.
    These policies are retained for audit/reproducibility; v5-v8 validation
    showed that hard passthrough filtering should not be the next mainline model;
  - a manifest records every source column that contributed to each curated
    feature so the rule set remains auditable.

The resulting matrix can be passed directly to ``train_drug_logistic.py`` and
the existing holdout scripts.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from wgs_project_paths import IPM_OUTPUT_DIR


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
KNOWN_LABEL_COLUMNS = ["model_label", "imipenem", "ceftazidime", "cefepime", "ciprofloxacin"]
DEFAULT_AUDIT_ONLY_CURATED_FEATURES = {
    # Broad all-sample/background flags from v1.  Keep them in the audit tables,
    # but do not feed them to the default model-ready matrix.
    "curated|ARG|adeL",
    "curated|ARG|ade_efflux_pump_any",
    "curated|ARG|OXA-23-like",
    "curated|ARG|OXA-51-like",
    "curated|ARG|ADC-family-any",
    "curated|ARG|ADC-15_16_17_18_19_20_21_22_23",
    "curated|ARG|ADC-200-plus",
    "curated|ISARG|any_IS_near_OXA-23-like",
    "curated|ISARG|any_IS_near_OXA-51-like",
    "curated|ISARG|any_IS_near_OXA-58-like",
    "curated|ISARG|ADC_with_carbapenemase_activity_context",
    "curated|ISARG|ADC_without_carbapenemase_activity_context",
    "curated|ISARG|ADC_pending_carbapenemase_activity_context",
    "curated|background|ISVsa3_APH_upstream",
    "curated|background|ISVsa3_MFS_downstream",
    "curated|background|MFS_ISARG_context_any",
    "curated|background|RND_ISARG_context_any",
    # v4: these features are useful audit signals for MDR / clone / mobile
    # element context, but they are not direct imipenem resistance mechanisms.
    # In v3 they improved resistant recall at the cost of a large ST2 FP/ME
    # rebound, so keep them out of the default model-ready matrix.
    "curated|ARG|APH-3-any",
    "curated|ARG|APH-6-any",
    "curated|background|ISVsa3_APH_context",
    "curated|background|ISVsa3_MFS_context",
    "curated|rescue|armA",
    "curated|rescue|16S_methyltransferase_any",
    "curated|rescue|mphE_msrE",
    "curated|rescue|sul_any",
    "curated|rescue|qacE_any",
    "curated|rescue|CAT_catB_any",
    "curated|background|ISEc28_ISEc29_rescue_context",
    "curated|rescue|ISEc28_ISEc29_specific_coresistance",
    "curated|rescue|ISAba24_MPH_MSR_context",
    "curated|rescue|ISARG_APH_context_any",
}


@dataclass(frozen=True)
class CuratedRule:
    curated_feature: str
    block: str
    source_type: str
    include: tuple[str, ...]
    description: str
    interpretation: str
    exclude: tuple[str, ...] = ()


@dataclass(frozen=True)
class PassthroughFilterRule:
    reason: str
    include: tuple[str, ...]
    description: str
    source_types: tuple[str, ...] = ("ARG", "ISARGFAM")
    exclude: tuple[str, ...] = ()


def boundary_token(token: str) -> str:
    return rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])"


OXA23_LIKE = (
    "OXA-23",
    "OXA-27",
    "OXA-49",
    "OXA-73",
    "OXA-102",
    "OXA-103",
    "OXA-105",
    "OXA-133",
    "OXA-134",
    "OXA-146",
    "OXA-165",
    "OXA-166",
    "OXA-167",
    "OXA-168",
    "OXA-169",
    "OXA-170",
    "OXA-171",
    "OXA-225",
    "OXA-231",
    "OXA-233",
    "OXA-234",
    "OXA-239",
    "OXA-366",
    "OXA-398",
    "OXA-422",
    "OXA-423",
    "OXA-435",
    "OXA-440",
    "OXA-481",
    "OXA-482",
    "OXA-483",
    "OXA-565",
    "OXA-657",
    "OXA-806",
    "OXA-807",
    "OXA-808",
    "OXA-809",
    "OXA-810",
    "OXA-812",
    "OXA-818",
    "OXA-966",
    "OXA-967",
    "OXA-968",
    "OXA-969",
    "OXA-1241",
)
OXA24_40_LIKE = ("OXA-24", "OXA-40", "OXA-72", "OXA-160", "OXA-207")
OXA51_LIKE = (
    "OXA-51",
    "OXA-64",
    "OXA-65",
    "OXA-66",
    "OXA-68",
    "OXA-69",
    "OXA-70",
    "OXA-71",
    "OXA-75",
    "OXA-76",
    "OXA-77",
    "OXA-78",
    "OXA-79",
    "OXA-80",
    "OXA-82",
    "OXA-83",
    "OXA-84",
    "OXA-86",
    "OXA-87",
    "OXA-88",
    "OXA-89",
    "OXA-90",
    "OXA-91",
    "OXA-92",
    "OXA-93",
    "OXA-94",
    "OXA-95",
    "OXA-96",
    "OXA-97",
    "OXA-98",
    "OXA-99",
    "OXA-100",
    "OXA-101",
    "OXA-106",
    "OXA-107",
    "OXA-108",
    "OXA-109",
    "OXA-110",
    "OXA-111",
    "OXA-112",
    "OXA-113",
    "OXA-115",
    "OXA-116",
    "OXA-122",
    "OXA-123",
    "OXA-124",
    "OXA-125",
    "OXA-126",
    "OXA-127",
    "OXA-139",
    "OXA-512",
    "OXA-516",
)
OXA58_LIKE = ("OXA-58",)
OXA143_LIKE = ("OXA-143",)
OXA235_LIKE = ("OXA-235", "OXA-236", "OXA-237")


def any_token_regex(tokens: Iterable[str]) -> str:
    return "|".join(boundary_token(token) for token in tokens)


CURATED_RULES = [
    CuratedRule(
        curated_feature="curated|ARG|OXA-23-like",
        block="ARG_OXA",
        source_type="ARG",
        include=(any_token_regex(OXA23_LIKE),),
        description="Raw ARG subtype columns collapsed to OXA-23-like.",
        interpretation="carbapenemase mechanism group",
    ),
    CuratedRule(
        curated_feature="curated|ARG|OXA-24_40-like",
        block="ARG_OXA",
        source_type="ARG",
        include=(any_token_regex(OXA24_40_LIKE),),
        description="Raw ARG subtype columns collapsed to OXA-24/40-like.",
        interpretation="carbapenemase mechanism group",
    ),
    CuratedRule(
        curated_feature="curated|ARG|OXA-51-like",
        block="ARG_OXA",
        source_type="ARG",
        include=(any_token_regex(OXA51_LIKE),),
        description="Raw ARG subtype columns collapsed to OXA-51-like.",
        interpretation="intrinsic/chromosomal OXA background and possible carbapenem mechanism context",
    ),
    CuratedRule(
        curated_feature="curated|ARG|OXA-58-like",
        block="ARG_OXA",
        source_type="ARG",
        include=(any_token_regex(OXA58_LIKE),),
        description="Raw ARG subtype columns collapsed to OXA-58-like.",
        interpretation="carbapenemase mechanism group",
    ),
    CuratedRule(
        curated_feature="curated|ARG|OXA-143-like",
        block="ARG_OXA",
        source_type="ARG",
        include=(any_token_regex(OXA143_LIKE),),
        description="Raw ARG subtype columns collapsed to OXA-143-like.",
        interpretation="acquired carbapenemase mechanism group",
    ),
    CuratedRule(
        curated_feature="curated|ARG|OXA-235-like",
        block="ARG_OXA",
        source_type="ARG",
        include=(any_token_regex(OXA235_LIKE),),
        description="Raw ARG subtype columns collapsed to OXA-235-like.",
        interpretation="acquired carbapenemase mechanism group",
    ),
    CuratedRule(
        curated_feature="curated|ARG|ADC-family-any",
        block="ARG_ADC",
        source_type="ARG",
        include=(r"(?<![A-Za-z0-9])ADC-\d+(?![A-Za-z0-9])",),
        description="Raw ADC subtype columns collapsed to ADC family presence.",
        interpretation="Acinetobacter-derived cephalosporinase family background",
    ),
    CuratedRule(
        curated_feature="curated|ARG|ADC-15_16_17_18_19_20_21_22_23",
        block="ARG_ADC",
        source_type="ARG",
        include=(any_token_regex([f"ADC-{number}" for number in range(15, 24)]),),
        description="ADC-15 through ADC-23 subtype cluster.",
        interpretation="ADC subtype-background cluster retained as a coarse group",
    ),
    CuratedRule(
        curated_feature="curated|ARG|ADC-200-plus",
        block="ARG_ADC",
        source_type="ARG",
        include=(r"(?<![A-Za-z0-9])ADC-(?:2\d\d|3\d\d|4\d\d|5\d\d)(?![A-Za-z0-9])",),
        description="High-numbered ADC subtype cluster.",
        interpretation="ADC subtype-background cluster retained as a coarse group",
    ),
    CuratedRule(
        curated_feature="curated|ARG|APH-3-any",
        block="ARG_BACKGROUND",
        source_type="ARG",
        include=(r"APH_3|APH\(3",),
        description="Raw APH(3') subtype/background columns collapsed.",
        interpretation="co-resistance/background signal; not a direct carbapenem mechanism",
    ),
    CuratedRule(
        curated_feature="curated|ARG|APH-6-any",
        block="ARG_BACKGROUND",
        source_type="ARG",
        include=(r"APH_6|APH\(6",),
        description="Raw APH(6) subtype/background columns collapsed.",
        interpretation="co-resistance/background signal; not a direct carbapenem mechanism",
    ),
    CuratedRule(
        curated_feature="curated|rescue|NDM-any",
        block="RESCUE_CARBAPENEMASE",
        source_type="ARG",
        include=(r"(?<![A-Za-z0-9])NDM-\d+[A-Za-z]?(?![A-Za-z0-9])|(?<![A-Za-z0-9])NDM(?![A-Za-z0-9])",),
        description="Raw NDM subtype columns collapsed.",
        interpretation="targeted resistant-recall rescue feature; non-OXA carbapenemase",
    ),
    CuratedRule(
        curated_feature="curated|rescue|IMP-any",
        block="RESCUE_CARBAPENEMASE",
        source_type="ARG",
        include=(r"(?<![A-Za-z0-9])IMP-\d+[A-Za-z]?(?![A-Za-z0-9])|(?<![A-Za-z0-9])IMP(?![A-Za-z0-9])",),
        description="Raw IMP subtype columns collapsed.",
        interpretation="targeted resistant-recall rescue feature; non-OXA carbapenemase",
    ),
    CuratedRule(
        curated_feature="curated|rescue|GES-carbapenemase-context",
        block="RESCUE_CARBAPENEMASE",
        source_type="ARG",
        include=(r"(?<![A-Za-z0-9])GES-\d+[A-Za-z]?(?![A-Za-z0-9])|(?<![A-Za-z0-9])GES(?![A-Za-z0-9])",),
        description="Raw GES subtype columns collapsed.",
        interpretation="targeted beta-lactamase rescue feature; inspect coefficients before mechanism claims",
    ),
    CuratedRule(
        curated_feature="curated|rescue|PER_VEB_beta_lactamase",
        block="RESCUE_BETA_LACTAMASE",
        source_type="ARG",
        include=(r"(?<![A-Za-z0-9])(?:PER|VEB)-\d+[A-Za-z]?(?![A-Za-z0-9])|(?<![A-Za-z0-9])(?:PER|VEB)(?![A-Za-z0-9])",),
        description="PER/VEB beta-lactamase columns collapsed.",
        interpretation="targeted resistant-recall rescue/background feature",
    ),
    CuratedRule(
        curated_feature="curated|rescue|armA",
        block="RESCUE_AMINOGLYCOSIDE_CONTEXT",
        source_type="ARG",
        include=(boundary_token("armA"),),
        description="armA 16S methyltransferase feature.",
        interpretation="aminoglycoside co-resistance context; audit-only by default for imipenem",
    ),
    CuratedRule(
        curated_feature="curated|rescue|16S_methyltransferase_any",
        block="RESCUE_AMINOGLYCOSIDE_CONTEXT",
        source_type="ARG",
        include=(r"16S_rRNA_methyltransferase|(?<![A-Za-z0-9])(?:armA|rmt[A-H]|npmA)(?![A-Za-z0-9])",),
        description="16S rRNA methyltransferase family context.",
        interpretation="aminoglycoside co-resistance context; audit-only by default for imipenem",
    ),
    CuratedRule(
        curated_feature="curated|rescue|mphE_msrE",
        block="RESCUE_CORESISTANCE_CONTEXT",
        source_type="ARG",
        include=(r"(?<![A-Za-z0-9])(?:mphE|msrE)(?![A-Za-z0-9])",),
        description="mphE/msrE co-resistance context.",
        interpretation="macrolide co-resistance/integron context; audit-only by default for imipenem",
    ),
    CuratedRule(
        curated_feature="curated|rescue|sul_any",
        block="RESCUE_CORESISTANCE_CONTEXT",
        source_type="ARG",
        include=(r"(?<![A-Za-z0-9])sul\d*(?![A-Za-z0-9])|sulfonamide",),
        description="sulfonamide resistance context.",
        interpretation="sulfonamide/integron co-resistance context; audit-only by default for imipenem",
    ),
    CuratedRule(
        curated_feature="curated|rescue|qacE_any",
        block="RESCUE_CORESISTANCE_CONTEXT",
        source_type="ARG",
        include=(r"(?<![A-Za-z0-9])qacE(?:delta1)?(?![A-Za-z0-9])",),
        description="qacE/qacEdelta1 context.",
        interpretation="class 1 integron/disinfectant co-resistance context; audit-only by default for imipenem",
    ),
    CuratedRule(
        curated_feature="curated|rescue|CAT_catB_any",
        block="RESCUE_CORESISTANCE_CONTEXT",
        source_type="ARG",
        include=(r"chloramphenicol_acetyltransferase_CAT|(?<![A-Za-z0-9])catB\d*(?![A-Za-z0-9])",),
        description="CAT/catB chloramphenicol acetyltransferase context.",
        interpretation="chloramphenicol co-resistance context; audit-only by default for imipenem",
    ),
    CuratedRule(
        curated_feature="curated|ARG|adeN",
        block="ARG_EFFLUX",
        source_type="ARG",
        include=(boundary_token("adeN"),),
        description="adeN efflux-regulatory feature.",
        interpretation="efflux-regulatory background flag",
    ),
    CuratedRule(
        curated_feature="curated|ARG|adeRS",
        block="ARG_EFFLUX",
        source_type="ARG",
        include=(r"(?<![A-Za-z0-9])adeR(?![A-Za-z0-9])|(?<![A-Za-z0-9])adeS(?![A-Za-z0-9])",),
        description="adeR/adeS efflux-regulatory features.",
        interpretation="efflux-regulatory background flag",
    ),
    CuratedRule(
        curated_feature="curated|ARG|adeL",
        block="ARG_EFFLUX",
        source_type="ARG",
        include=(boundary_token("adeL"),),
        description="adeL efflux-regulatory feature.",
        interpretation="efflux-regulatory background flag",
    ),
    CuratedRule(
        curated_feature="curated|ARG|ade_efflux_pump_any",
        block="ARG_EFFLUX",
        source_type="ARG",
        include=(r"(?<![A-Za-z0-9])(?:adeA|adeB|adeC|adeF|adeG|adeH|adeI|adeJ|adeK|abeM|abeS)(?![A-Za-z0-9])",),
        description="ade/abe efflux pump structural features.",
        interpretation="efflux-background flag",
    ),
    CuratedRule(
        curated_feature="curated|ISARG|ISAba1_upstream_OXA-23-like",
        block="ISARG_MECHANISM",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|ISAba1_[^|]*\|.*OXA-23-like.*\|within_\d+bp\|upstream$",),
        description="ISAba1 upstream of OXA-23-like family.",
        interpretation="carbapenem mechanism candidate",
    ),
    CuratedRule(
        curated_feature="curated|ISARG|ISAba1_downstream_OXA-23-like",
        block="ISARG_MECHANISM",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|ISAba1_[^|]*\|.*OXA-23-like.*\|within_\d+bp\|downstream$",),
        description="ISAba1 downstream of OXA-23-like family.",
        interpretation="orientation/context control for ISAba1-OXA-23-like",
    ),
    CuratedRule(
        curated_feature="curated|ISARG|ISAba1_upstream_ADC",
        block="ISARG_MECHANISM",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|ISAba1_[^|]*\|.*(?:ADC_beta-lactamase|ampC-type_beta-lactamase).*\|within_\d+bp\|upstream$",),
        description="ISAba1 upstream of ADC/ampC beta-lactamase family.",
        interpretation="beta-lactamase regulation candidate",
    ),
    CuratedRule(
        curated_feature="curated|ISARG|ISAba1_downstream_ADC",
        block="ISARG_MECHANISM",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|ISAba1_[^|]*\|.*(?:ADC_beta-lactamase|ampC-type_beta-lactamase).*\|within_\d+bp\|downstream$",),
        description="ISAba1 downstream of ADC/ampC beta-lactamase family.",
        interpretation="orientation/context control for ISAba1-ADC",
    ),
    CuratedRule(
        curated_feature="curated|ISARG|ISAba1_upstream_OXA-51-like",
        block="ISARG_MECHANISM",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|ISAba1_[^|]*\|.*OXA-51-like.*\|within_\d+bp\|upstream$",),
        description="ISAba1 upstream of OXA-51-like family.",
        interpretation="carbapenem mechanism candidate",
    ),
    CuratedRule(
        curated_feature="curated|ISARG|any_IS_near_OXA-23-like",
        block="ISARG_MECHANISM",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|[^|]+\|.*OXA-23-like.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="Any IS family near OXA-23-like family.",
        interpretation="mobile element context for OXA-23-like",
    ),
    CuratedRule(
        curated_feature="curated|ISARG|any_IS_near_OXA-51-like",
        block="ISARG_MECHANISM",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|[^|]+\|.*OXA-51-like.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="Any IS family near OXA-51-like family.",
        interpretation="mobile element context for OXA-51-like",
    ),
    CuratedRule(
        curated_feature="curated|ISARG|any_IS_near_OXA-58-like",
        block="ISARG_MECHANISM",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|[^|]+\|.*OXA-58-like.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="Any IS family near OXA-58-like family.",
        interpretation="mobile element context for OXA-58-like",
    ),
    CuratedRule(
        curated_feature="curated|ISARG|ADC_with_carbapenemase_activity_context",
        block="ISARG_ADC",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|[^|]+\|.*ADC_beta-lactamase_with_carbapenemase_activity.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="IS near ADC family annotated with carbapenemase activity.",
        interpretation="ADC mechanism/context group",
    ),
    CuratedRule(
        curated_feature="curated|ISARG|ADC_without_carbapenemase_activity_context",
        block="ISARG_ADC",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|[^|]+\|.*ADC_beta-lactamase_without_carbapenemase_activity.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="IS near ADC family annotated without carbapenemase activity.",
        interpretation="ADC background/context group",
    ),
    CuratedRule(
        curated_feature="curated|ISARG|ADC_pending_carbapenemase_activity_context",
        block="ISARG_ADC",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|[^|]+\|.*ADC_beta-lactamases_pending_classification_for_carbapenemase_activity.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="IS near ADC family pending carbapenemase classification.",
        interpretation="ADC background/context group",
    ),
    CuratedRule(
        curated_feature="curated|background|ISVsa3_APH_context",
        block="BACKGROUND_PROXY",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|ISVsa3_[^|]*\|.*arg_family_APH.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="ISVsa3 near APH family in either orientation.",
        interpretation="ST2-enriched background/proxy flag",
    ),
    CuratedRule(
        curated_feature="curated|background|ISVsa3_APH_upstream",
        block="BACKGROUND_PROXY",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|ISVsa3_[^|]*\|.*arg_family_APH.*\|within_\d+bp\|upstream$",),
        description="ISVsa3 upstream of APH family.",
        interpretation="high-risk ST2 residual FP proxy flag",
    ),
    CuratedRule(
        curated_feature="curated|background|ISVsa3_MFS_context",
        block="BACKGROUND_PROXY",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|ISVsa3_[^|]*\|.*major_facilitator_superfamily_MFS.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="ISVsa3 near MFS efflux family in either orientation.",
        interpretation="ST2-enriched background/proxy flag",
    ),
    CuratedRule(
        curated_feature="curated|background|ISVsa3_MFS_downstream",
        block="BACKGROUND_PROXY",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|ISVsa3_[^|]*\|.*major_facilitator_superfamily_MFS.*\|within_\d+bp\|downstream$",),
        description="ISVsa3 downstream of MFS efflux family.",
        interpretation="high-risk ST2 residual FP proxy flag",
    ),
    CuratedRule(
        curated_feature="curated|background|MFS_ISARG_context_any",
        block="BACKGROUND_PROXY",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|[^|]+\|.*major_facilitator_superfamily_MFS.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="Any IS near MFS efflux family.",
        interpretation="mobile/background efflux context",
    ),
    CuratedRule(
        curated_feature="curated|background|RND_ISARG_context_any",
        block="BACKGROUND_PROXY",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|[^|]+\|.*resistance-nodulation-cell_division_RND_antibiotic_efflux_pump.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="Any IS near RND efflux family.",
        interpretation="mobile/background efflux context",
    ),
    CuratedRule(
        curated_feature="curated|background|ISEc28_ISEc29_rescue_context",
        block="BACKGROUND_RESCUE",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|ISEc2[89]_[^|]*\|.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="ISEc28/ISEc29 contexts enriched among ARG-only FN rescued by ISARG.",
        interpretation="beneficial-transition background flag; do not remove by default",
    ),
    CuratedRule(
        curated_feature="curated|rescue|ISEc28_ISEc29_specific_coresistance",
        block="RESCUE_ISARG_CONTEXT",
        source_type="ISARGFAM",
        include=(
            r"^ISARGFAM\|ISEc2[89]_[^|]*\|.*(?:16S_rRNA_methyltransferase|ANT_3|chloramphenicol_acetyltransferase_CAT|macrolide_phosphotransferase_MPH|major_facilitator_superfamily_MFS|msr-type_ABC-F|sulfonamide_resistant_sul).*\|within_\d+bp\|(?:upstream|downstream)$",
        ),
        description="ISEc28/ISEc29 specific co-resistance contexts seen in rescue transitions.",
        interpretation="mobile co-resistance context; audit-only by default for imipenem",
    ),
    CuratedRule(
        curated_feature="curated|rescue|ISAba24_MPH_MSR_context",
        block="RESCUE_ISARG_CONTEXT",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|ISAba24_[^|]*\|.*(?:macrolide_phosphotransferase_MPH|msr-type_ABC-F).*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="ISAba24 near MPH/MSR-family context.",
        interpretation="mobile macrolide co-resistance context; audit-only by default for imipenem",
    ),
    CuratedRule(
        curated_feature="curated|rescue|ISARG_APH_context_any",
        block="RESCUE_ISARG_CONTEXT",
        source_type="ISARGFAM",
        include=(r"^ISARGFAM\|[^|]+\|.*arg_family_APH.*\|within_\d+bp\|(?:upstream|downstream)$",),
        description="Any IS near APH family context.",
        interpretation="broad mobile aminoglycoside co-resistance context; audit-only by default for imipenem",
    ),
]


MECHANISM_FIRST_PASSTHROUGH_FILTERS = [
    PassthroughFilterRule(
        reason="mechanism_first_sulfonamide_coresistance",
        include=(r"(?<![A-Za-z0-9])sul\d*(?![A-Za-z0-9])|sulfonamide",),
        description="Sulfonamide/integron co-resistance context.",
    ),
    PassthroughFilterRule(
        reason="mechanism_first_qacE_integron_coresistance",
        include=(r"(?<![A-Za-z0-9])qacE(?:delta1)?(?![A-Za-z0-9])",),
        description="qacE/qacEdelta1 disinfectant/class-1-integron context.",
    ),
    PassthroughFilterRule(
        reason="mechanism_first_macrolide_coresistance",
        include=(
            r"(?<![A-Za-z0-9])(?:mphE|msrE)(?![A-Za-z0-9])|macrolide|macrolide_phosphotransferase_MPH|msr-type_ABC-F",
        ),
        description="Macrolide co-resistance context.",
    ),
    PassthroughFilterRule(
        reason="mechanism_first_aminoglycoside_modifying_enzyme",
        include=(
            r"(?<![A-Za-z0-9])(?:APH|AAC|ANT)(?:[_(-]|\b)|arg_family_(?:APH|AAC|ANT)|aminoglycoside",
        ),
        description="Aminoglycoside modifying enzyme or aminoglycoside co-resistance context.",
    ),
    PassthroughFilterRule(
        reason="mechanism_first_16s_methyltransferase",
        include=(
            r"16S_rRNA_methyltransferase|(?<![A-Za-z0-9])(?:armA|rmt[A-H]|npmA)(?![A-Za-z0-9])",
        ),
        description="16S methyltransferase aminoglycoside co-resistance context.",
    ),
    PassthroughFilterRule(
        reason="mechanism_first_chloramphenicol_coresistance",
        include=(
            r"chloramphenicol|chloramphenicol_acetyltransferase_CAT|(?<![A-Za-z0-9])(?:CAT|catB\d*|floR|cmlA)(?![A-Za-z0-9])",
        ),
        description="Chloramphenicol co-resistance context.",
    ),
    PassthroughFilterRule(
        reason="mechanism_first_tetracycline_coresistance",
        include=(r"(?<![A-Za-z0-9])tet[A-Z0-9]*(?![A-Za-z0-9])|tetracycline",),
        description="Tetracycline co-resistance context.",
    ),
    PassthroughFilterRule(
        reason="mechanism_first_trimethoprim_coresistance",
        include=(r"(?<![A-Za-z0-9])dfr[A-Z0-9]*(?![A-Za-z0-9])|trimethoprim",),
        description="Trimethoprim/dfr co-resistance context.",
    ),
]

CORESISTANCE_PASSTHROUGH_FAMILIES = {
    "sulfonamide": (
        r"(?<![A-Za-z0-9])sul\d*(?![A-Za-z0-9])|sulfonamide",
        "sulfonamide/integron co-resistance context",
    ),
    "qac_integron": (
        r"(?<![A-Za-z0-9])qacE(?:delta1)?(?![A-Za-z0-9])",
        "qacE/qacEdelta1 disinfectant/class-1-integron context",
    ),
    "macrolide": (
        r"(?<![A-Za-z0-9])(?:mphE|msrE)(?![A-Za-z0-9])|macrolide|macrolide_phosphotransferase_MPH|msr-type_ABC-F",
        "macrolide co-resistance context",
    ),
    "aminoglycoside": (
        r"(?<![A-Za-z0-9])(?:APH|AAC|ANT)[_(-]?[A-Za-z0-9]*(?![A-Za-z0-9])|arg_family_(?:APH|AAC|ANT)|"
        r"aminoglycoside|(?<![A-Za-z0-9])aad[A-Z0-9]*(?![A-Za-z0-9])|(?<![A-Za-z0-9])aadT(?![A-Za-z0-9])",
        "aminoglycoside modifying enzyme / aminoglycoside co-resistance context",
    ),
    "16s_methyltransferase": (
        r"16S_rRNA_methyltransferase|(?<![A-Za-z0-9])(?:armA|rmt[A-H]|npmA)(?![A-Za-z0-9])",
        "16S methyltransferase aminoglycoside co-resistance context",
    ),
    "chloramphenicol": (
        r"chloramphenicol|chloramphenicol_acetyltransferase_CAT|"
        r"(?<![A-Za-z0-9])(?:CAT|cat[A-Z]?\d*|floR|cmlA\d*|pp-flo)(?![A-Za-z0-9])",
        "chloramphenicol co-resistance context",
    ),
    "tetracycline": (
        r"(?<![A-Za-z0-9])tet[A-Z0-9]*(?![A-Za-z0-9])|tetracycline",
        "tetracycline co-resistance context",
    ),
    "trimethoprim": (
        r"(?<![A-Za-z0-9])dfr[A-Z0-9]*(?![A-Za-z0-9])|trimethoprim",
        "trimethoprim/dfr co-resistance context",
    ),
}

V6_AUDIT_ONLY_CURATED_FEATURES = DEFAULT_AUDIT_ONLY_CURATED_FEATURES | {
    "curated|ARG|APH-3-any",
    "curated|ARG|APH-6-any",
    "curated|background|ISVsa3_APH_context",
    "curated|background|ISVsa3_MFS_context",
    "curated|background|ISEc28_ISEc29_rescue_context",
}


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in FIXED_COLUMNS]


def numeric_feature_frame(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if not columns:
        return pd.DataFrame(index=df.index)
    return df[columns].apply(pd.to_numeric, errors="coerce").fillna(0).astype("int8")


def source_type_for_feature(feature: str) -> str:
    if feature.startswith("ISARGFAM|"):
        return "ISARGFAM"
    if feature.startswith("ISARG|"):
        return "ISARG"
    if feature.startswith("IS|"):
        return "IS"
    return "ARG"


def is_raw_oxa_feature(feature: str) -> bool:
    return source_type_for_feature(feature) == "ARG" and bool(
        re.search(r"(?<![A-Za-z0-9])OXA-\d+(?![A-Za-z0-9])", feature, re.IGNORECASE)
    )


def is_raw_adc_feature(feature: str) -> bool:
    return source_type_for_feature(feature) == "ARG" and bool(
        re.search(r"(?<![A-Za-z0-9])ADC-\d+(?![A-Za-z0-9])", feature, re.IGNORECASE)
    )


def is_explicit_carbapenemase_passthrough(feature: str) -> bool:
    text = str(feature)
    return bool(
        re.search(
            r"(?<![A-Za-z0-9])(?:NDM|IMP|VIM|KPC|GES)-?\d*[A-Za-z]?(?![A-Za-z0-9])|BRP_MBL|metallo",
            text,
            re.IGNORECASE,
        )
        or re.search(r"(?<![A-Za-z0-9])OXA-\d+(?![A-Za-z0-9])", text, re.IGNORECASE)
    )


def is_specific_beta_lactam_recall_context(feature: str) -> bool:
    text = str(feature)
    return bool(
        re.search(r"(?<![A-Za-z0-9])(?:PER|VEB)-?\d*[A-Za-z]?(?![A-Za-z0-9])", text, re.IGNORECASE)
    )


def compile_passthrough_filters(
    rules: Iterable[PassthroughFilterRule],
) -> list[tuple[PassthroughFilterRule, list[re.Pattern[str]], list[re.Pattern[str]]]]:
    compiled = []
    for rule in rules:
        include = [re.compile(pattern, re.IGNORECASE) for pattern in rule.include]
        exclude = [re.compile(pattern, re.IGNORECASE) for pattern in rule.exclude]
        compiled.append((rule, include, exclude))
    return compiled


def load_passthrough_evidence(path: str | None) -> pd.DataFrame:
    if not path:
        return pd.DataFrame()
    evidence_path = Path(path)
    if not evidence_path.exists():
        raise FileNotFoundError(f"Passthrough evidence table not found: {evidence_path}")
    table = read_tsv(evidence_path)
    required = {"feature", "recommendation", "mechanism_class", "policy_family"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{evidence_path} is missing required columns: {', '.join(sorted(missing))}")
    return table.drop_duplicates("feature", keep="first")


def v7_reason_from_evidence(row: pd.Series) -> str:
    recommendation = str(row.get("recommendation", ""))
    mechanism_class = str(row.get("mechanism_class", ""))
    policy_family = str(row.get("policy_family", ""))
    feature = str(row.get("feature", ""))

    if recommendation.startswith("audit_only"):
        return f"v7_evidence_{recommendation}"
    if recommendation in {"inspect_background_context", "inspect_recall_signal", "inspect_beta_lactam_context"}:
        return f"v7_evidence_{recommendation}_audit_only"
    if recommendation == "interaction_only_recall_context":
        return "v7_evidence_interaction_only_recall_context"
    if mechanism_class == "co_resistance":
        return f"v7_evidence_{policy_family}_coresistance_audit_only"
    if recommendation == "keep_beta_lactam_context":
        if policy_family == "carbapenemase":
            if is_explicit_carbapenemase_passthrough(feature):
                return ""
            return "v7_evidence_broad_carbapenemase_context_audit_only"
        if policy_family == "beta_lactamase":
            if is_specific_beta_lactam_recall_context(feature):
                return ""
            return "v7_evidence_broad_beta_lactamase_context_audit_only"
    return "v7_evidence_uncertain_passthrough_audit_only"


def evidence_float(row: pd.Series, column: str, default: float = 0.0) -> float:
    try:
        return float(row.get(column, default) or default)
    except (TypeError, ValueError):
        return default


def v8_is_stable_recall_raw(row: pd.Series) -> bool:
    feature = str(row.get("feature", ""))
    recommendation = str(row.get("recommendation", ""))
    mechanism_class = str(row.get("mechanism_class", ""))
    policy_family = str(row.get("policy_family", ""))
    positive_support = evidence_float(row, "positive_support_count")
    negative_support = evidence_float(row, "negative_support_count")
    sign_flip = evidence_float(row, "sign_flip")
    r_delta = evidence_float(row, "r_minus_s_prevalence")
    st2_delta = evidence_float(row, "st2_fp_vs_tn_prevalence_delta")
    samples_present = evidence_float(row, "samples_present")
    mlst2_prevalence = evidence_float(row, "mlst2_prevalence")

    if is_explicit_carbapenemase_passthrough(feature):
        return True
    if samples_present >= 450 or mlst2_prevalence >= 0.35:
        return False
    if positive_support < 2 or negative_support > 0 or sign_flip:
        return False
    if r_delta <= 0 or st2_delta > 0.15:
        return False
    if recommendation == "interaction_only_recall_context":
        return True
    if recommendation == "keep_beta_lactam_context" and mechanism_class == "beta_lactam_or_carbapenem":
        return policy_family == "beta_lactamase" and (
            is_specific_beta_lactam_recall_context(feature)
            or re.search(r"^ISARGFAM\|[^|]+\|arg_family_(?:OXA|TEM|SHV)_beta-lactamase\|", feature, re.IGNORECASE)
        )
    if recommendation == "audit_only_uncurated":
        # These are not accepted on mechanism grounds even if they looked predictive in older models.
        return False
    return False


def v8_reason_from_evidence(row: pd.Series) -> str:
    recommendation = str(row.get("recommendation", ""))
    mechanism_class = str(row.get("mechanism_class", ""))
    policy_family = str(row.get("policy_family", ""))
    feature = str(row.get("feature", ""))

    if v8_is_stable_recall_raw(row):
        return ""
    if recommendation == "interaction_only_recall_context":
        return "v8_evidence_interaction_only_recall_context_not_stable_raw"
    if recommendation.startswith("audit_only"):
        return f"v8_evidence_{recommendation}"
    if recommendation in {"inspect_background_context", "inspect_recall_signal", "inspect_beta_lactam_context"}:
        return f"v8_evidence_{recommendation}_audit_only"
    if mechanism_class == "co_resistance":
        return f"v8_evidence_{policy_family}_coresistance_audit_only"
    if recommendation == "keep_beta_lactam_context":
        if policy_family == "carbapenemase":
            if is_explicit_carbapenemase_passthrough(feature):
                return ""
            return "v8_evidence_broad_carbapenemase_context_audit_only"
        if policy_family == "beta_lactamase":
            return "v8_evidence_broad_beta_lactamase_context_audit_only"
    return "v8_evidence_uncertain_passthrough_audit_only"


def passthrough_policy_manifest(
    passthrough_candidates: list[str],
    policy: str,
    passthrough_evidence: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows = []
    if policy not in {"mechanism_first", "evidence_gated", "evidence_table_v7", "evidence_balanced_v8"}:
        return pd.DataFrame(columns=["feature", "source_type", "policy", "reason", "description"])

    if policy in {"evidence_table_v7", "evidence_balanced_v8"}:
        if passthrough_evidence is None or passthrough_evidence.empty:
            raise ValueError(f"--passthrough-evidence is required when --passthrough-policy {policy}")
        evidence = passthrough_evidence.set_index("feature", drop=False)
        for feature in passthrough_candidates:
            source_type = source_type_for_feature(feature)
            if feature not in evidence.index:
                rows.append(
                    {
                        "feature": feature,
                        "source_type": source_type,
                        "policy": policy,
                        "reason": f"{policy}_missing_from_passthrough_evidence_audit_only",
                        "description": "Feature was not present in passthrough_evidence.tsv; excluded from model-ready passthrough.",
                    }
                )
                continue
            row = evidence.loc[feature]
            reason = v7_reason_from_evidence(row) if policy == "evidence_table_v7" else v8_reason_from_evidence(row)
            if not reason:
                continue
            recommendation = str(row.get("recommendation", ""))
            mechanism_class = str(row.get("mechanism_class", ""))
            policy_family = str(row.get("policy_family", ""))
            rows.append(
                {
                    "feature": feature,
                    "source_type": source_type,
                    "policy": policy,
                    "reason": reason,
                    "description": (
                        f"{policy} evidence-table policy; "
                        f"recommendation={recommendation}; mechanism_class={mechanism_class}; policy_family={policy_family}"
                    ),
                }
            )
        if not rows:
            return pd.DataFrame(columns=["feature", "source_type", "policy", "reason", "description"])
        return pd.DataFrame(rows)

    if policy == "mechanism_first":
        compiled = compile_passthrough_filters(MECHANISM_FIRST_PASSTHROUGH_FILTERS)
    else:
        compiled = compile_passthrough_filters(
            [
                PassthroughFilterRule(
                    reason=f"evidence_gated_standalone_{family}_audit_only",
                    include=(pattern,),
                    description=f"Standalone {description}; retained only as collapsed/gated context in v6.",
                )
                for family, (pattern, description) in CORESISTANCE_PASSTHROUGH_FAMILIES.items()
            ]
        )
    for feature in passthrough_candidates:
        source_type = source_type_for_feature(feature)
        for rule, include, exclude in compiled:
            if source_type not in rule.source_types:
                continue
            if not rule_matches(feature, include, exclude):
                continue
            rows.append(
                {
                    "feature": feature,
                    "source_type": source_type,
                    "policy": policy,
                    "reason": rule.reason,
                    "description": rule.description,
                }
            )
    if not rows:
        return pd.DataFrame(columns=["feature", "source_type", "policy", "reason", "description"])
    return pd.DataFrame(rows)


def collapsed_family_matrix(
    source_values: pd.DataFrame,
    candidate_features: list[str],
    family_patterns: dict[str, tuple[str, str]],
    prefix: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data: dict[str, pd.Series] = {}
    rows = []
    for family, (pattern, description) in family_patterns.items():
        regex = re.compile(pattern, re.IGNORECASE)
        columns = [feature for feature in candidate_features if feature in source_values.columns and regex.search(feature)]
        if not columns:
            continue
        feature_name = f"{prefix}|{family}"
        data[feature_name] = (source_values[columns].sum(axis=1) > 0).astype("int8")
        for column in columns:
            rows.append(
                {
                    "curated_feature": feature_name,
                    "source_feature": column,
                    "block": "V6_COLLAPSED_CORESISTANCE",
                    "source_type": source_type_for_feature(column),
                    "description": description,
                    "interpretation": "collapsed co-resistance context; standalone raw columns audit-only in evidence-gated policy",
                }
            )
    return pd.DataFrame(data, index=source_values.index), pd.DataFrame(rows)


def v6_mechanism_anchor_matrix(curated_all: pd.DataFrame) -> pd.DataFrame:
    def any_present(columns: list[str]) -> pd.Series:
        available = [column for column in columns if column in curated_all.columns]
        if not available:
            return pd.Series(0, index=curated_all.index, dtype="int8")
        return (curated_all[available].sum(axis=1) > 0).astype("int8")

    data = {
        "curated|v6|mechanism|acquired_OXA_carbapenemase_any": any_present(
            [
                "curated|ARG|OXA-24_40-like",
                "curated|ARG|OXA-58-like",
                "curated|ARG|OXA-143-like",
                "curated|ARG|OXA-235-like",
            ]
        ),
        "curated|v6|mechanism|MBL_or_GES_any": any_present(
            [
                "curated|rescue|NDM-any",
                "curated|rescue|IMP-any",
                "curated|rescue|GES-carbapenemase-context",
            ]
        ),
        "curated|v6|mechanism|ISAba1_OXA_context_any": any_present(
            [
                "curated|ISARG|ISAba1_upstream_OXA-23-like",
                "curated|ISARG|ISAba1_downstream_OXA-23-like",
                "curated|ISARG|ISAba1_upstream_OXA-51-like",
            ]
        ),
        "curated|v6|mechanism|ISAba1_ADC_context_any": any_present(
            [
                "curated|ISARG|ISAba1_upstream_ADC",
                "curated|ISARG|ISAba1_downstream_ADC",
            ]
        ),
        "curated|v6|mechanism|beta_lactamase_rescue_any": any_present(
            [
                "curated|rescue|GES-carbapenemase-context",
                "curated|rescue|PER_VEB_beta_lactamase",
            ]
        ),
    }
    data["curated|v6|mechanism|direct_carbapenem_context_any"] = (
        data["curated|v6|mechanism|acquired_OXA_carbapenemase_any"]
        + data["curated|v6|mechanism|MBL_or_GES_any"]
        + data["curated|v6|mechanism|ISAba1_OXA_context_any"]
    ).gt(0).astype("int8")
    data["curated|v6|mechanism|beta_lactam_or_carbapenem_context_any"] = (
        data["curated|v6|mechanism|direct_carbapenem_context_any"]
        + data["curated|v6|mechanism|ISAba1_ADC_context_any"]
        + data["curated|v6|mechanism|beta_lactamase_rescue_any"]
    ).gt(0).astype("int8")
    return pd.DataFrame(data, index=curated_all.index)


def v6_interaction_matrix(
    coresistance: pd.DataFrame,
    anchors: pd.DataFrame,
) -> pd.DataFrame:
    if coresistance.empty or anchors.empty:
        return pd.DataFrame(index=anchors.index if not anchors.empty else coresistance.index)
    direct_anchor = anchors["curated|v6|mechanism|direct_carbapenem_context_any"]
    broad_anchor = anchors["curated|v6|mechanism|beta_lactam_or_carbapenem_context_any"]
    data: dict[str, pd.Series] = {}
    any_coresistance = (coresistance.sum(axis=1) > 0).astype("int8")
    data["curated|v6|interaction|coresistance_any_x_direct_carbapenem_context"] = (
        any_coresistance & direct_anchor
    ).astype("int8")
    data["curated|v6|interaction|coresistance_any_x_beta_lactam_context"] = (
        any_coresistance & broad_anchor
    ).astype("int8")
    for column in coresistance.columns:
        family = column.rsplit("|", 1)[-1]
        data[f"curated|v6|interaction|{family}_x_direct_carbapenem_context"] = (
            coresistance[column] & direct_anchor
        ).astype("int8")
    return pd.DataFrame(data, index=coresistance.index)


def evidence_family_matrix(
    source_values: pd.DataFrame,
    passthrough_evidence: pd.DataFrame,
    candidate_features: list[str],
    prefix: str,
    recommendations: set[str],
    mechanism_classes: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if passthrough_evidence.empty:
        return pd.DataFrame(index=source_values.index), pd.DataFrame()
    evidence = passthrough_evidence[
        passthrough_evidence["feature"].isin(candidate_features)
        & passthrough_evidence["recommendation"].isin(recommendations)
    ].copy()
    if mechanism_classes is not None:
        evidence = evidence[evidence["mechanism_class"].isin(mechanism_classes)].copy()
    if evidence.empty:
        return pd.DataFrame(index=source_values.index), pd.DataFrame()

    data: dict[str, pd.Series] = {}
    rows = []
    for (mechanism_class, family), group in evidence.groupby(["mechanism_class", "policy_family"], dropna=False):
        columns = [feature for feature in group["feature"].tolist() if feature in source_values.columns]
        if not columns:
            continue
        feature_name = f"{prefix}|{mechanism_class}|{family}"
        data[feature_name] = (source_values[columns].sum(axis=1) > 0).astype("int8")
        for _, row in group.iterrows():
            rows.append(
                {
                    "curated_feature": feature_name,
                    "source_feature": row["feature"],
                    "block": "V7_EVIDENCE_COLLAPSED_CONTEXT",
                    "source_type": source_type_for_feature(str(row["feature"])),
                    "description": (
                        "Collapsed evidence-table context; "
                        f"recommendation={row['recommendation']}; mechanism_class={mechanism_class}; policy_family={family}"
                    ),
                    "interpretation": "v7 evidence-table recall/context feature; raw standalone source column is audit-only unless explicitly retained",
                }
            )
    return pd.DataFrame(data, index=source_values.index), pd.DataFrame(rows)


def selected_feature_context_matrix(
    source_values: pd.DataFrame,
    passthrough_evidence: pd.DataFrame,
    candidate_features: list[str],
    prefix: str,
    selector,
    context_name: str,
    description: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if passthrough_evidence.empty:
        return pd.DataFrame(index=source_values.index), pd.DataFrame()
    evidence = passthrough_evidence[passthrough_evidence["feature"].isin(candidate_features)].copy()
    selected = [feature for feature in evidence["feature"].tolist() if selector(str(feature))]
    selected = [feature for feature in selected if feature in source_values.columns]
    if not selected:
        return pd.DataFrame(index=source_values.index), pd.DataFrame()

    feature_name = f"{prefix}|{context_name}"
    data = {feature_name: (source_values[selected].sum(axis=1) > 0).astype("int8")}
    rows = [
        {
            "curated_feature": feature_name,
            "source_feature": feature,
            "block": "V7_EVIDENCE_COLLAPSED_CONTEXT",
            "source_type": source_type_for_feature(feature),
            "description": description,
            "interpretation": "v7 collapsed recall/background context; raw standalone source column is audit-only",
        }
        for feature in selected
    ]
    return pd.DataFrame(data, index=source_values.index), pd.DataFrame(rows)


def v7_interaction_matrix(
    v7_contexts: pd.DataFrame,
    anchors: pd.DataFrame,
    output_prefix: str = "curated|v7|interaction",
) -> pd.DataFrame:
    if v7_contexts.empty or anchors.empty:
        return pd.DataFrame(index=anchors.index if not anchors.empty else v7_contexts.index)
    direct_anchor = anchors["curated|v6|mechanism|direct_carbapenem_context_any"]
    broad_anchor = anchors["curated|v6|mechanism|beta_lactam_or_carbapenem_context_any"]
    data: dict[str, pd.Series] = {}
    any_context = (v7_contexts.sum(axis=1) > 0).astype("int8")
    data[f"{output_prefix}|evidence_context_any_x_direct_carbapenem_context"] = (
        any_context & direct_anchor
    ).astype("int8")
    data[f"{output_prefix}|evidence_context_any_x_beta_lactam_context"] = (
        any_context & broad_anchor
    ).astype("int8")
    for column in v7_contexts.columns:
        family = column.replace("curated|v7|context|", "").replace("curated|v8|context|", "").replace("|", "_")
        data[f"{output_prefix}|{family}_x_direct_carbapenem_context"] = (
            v7_contexts[column] & direct_anchor
        ).astype("int8")
    return pd.DataFrame(data, index=v7_contexts.index)


def v8_context_model_ready_features(v8_contexts: pd.DataFrame) -> list[str]:
    # v8 keeps broad collapsed contexts in the audit matrix and uses only their
    # mechanism-gated interactions as model-ready features. Standalone contexts
    # were too coarse in v7 and dominated the model as lineage/background proxies.
    return []


def compile_rules(rules: Iterable[CuratedRule]) -> list[tuple[CuratedRule, list[re.Pattern[str]], list[re.Pattern[str]]]]:
    compiled = []
    for rule in rules:
        include = [re.compile(pattern, re.IGNORECASE) for pattern in rule.include]
        exclude = [re.compile(pattern, re.IGNORECASE) for pattern in rule.exclude]
        compiled.append((rule, include, exclude))
    return compiled


def rule_matches(feature: str, include: list[re.Pattern[str]], exclude: list[re.Pattern[str]]) -> bool:
    return any(pattern.search(feature) for pattern in include) and not any(
        pattern.search(feature) for pattern in exclude
    )


def build_assignments(feature_list: list[str], rules: list[CuratedRule]) -> pd.DataFrame:
    compiled = compile_rules(rules)
    rows = []
    for feature in feature_list:
        for rule, include, exclude in compiled:
            if source_type_for_feature(feature) != rule.source_type:
                continue
            if not rule_matches(feature, include, exclude):
                continue
            rows.append(
                {
                    "curated_feature": rule.curated_feature,
                    "source_feature": feature,
                    "block": rule.block,
                    "source_type": rule.source_type,
                    "description": rule.description,
                    "interpretation": rule.interpretation,
                }
            )
    return pd.DataFrame(rows)


def curated_matrix(
    source_values: pd.DataFrame,
    assignments: pd.DataFrame,
    keep_empty_curated: bool,
) -> pd.DataFrame:
    data: dict[str, pd.Series] = {}
    for rule in CURATED_RULES:
        assigned = assignments[assignments["curated_feature"] == rule.curated_feature]
        if assigned.empty:
            if keep_empty_curated:
                data[rule.curated_feature] = pd.Series(0, index=source_values.index, dtype="int8")
            continue
        columns = [column for column in assigned["source_feature"].tolist() if column in source_values.columns]
        if not columns:
            if keep_empty_curated:
                data[rule.curated_feature] = pd.Series(0, index=source_values.index, dtype="int8")
            continue
        collapsed = (source_values[columns].sum(axis=1) > 0).astype("int8")
        if keep_empty_curated or int(collapsed.sum()) > 0:
            data[rule.curated_feature] = collapsed
    return pd.DataFrame(data, index=source_values.index)


def feature_sums(features: pd.DataFrame) -> pd.Series:
    if features.empty:
        return pd.Series(dtype="int64")
    return features.sum(axis=0)


def near_constant_features(
    features: pd.DataFrame,
    min_positive: int,
    max_prevalence: float,
) -> set[str]:
    if features.empty:
        return set()
    n_samples = len(features)
    sums = feature_sums(features)
    return set(sums[(sums < min_positive) | (sums > max_prevalence * n_samples)].index)


def add_feature_flags(
    feature_summary: pd.DataFrame,
    model_ready_features: set[str],
    audit_only_curated: set[str],
    dropped_passthrough: set[str],
    near_constant: set[str],
    dropped_raw_oxa: set[str],
    dropped_raw_adc: set[str],
    passthrough_policy_reasons: dict[str, str],
) -> pd.DataFrame:
    if feature_summary.empty:
        return feature_summary
    summary = feature_summary.copy()
    summary["model_ready"] = summary["feature"].isin(model_ready_features).astype(int)
    summary["audit_only_curated"] = summary["feature"].isin(audit_only_curated).astype(int)
    summary["dropped_passthrough"] = summary["feature"].isin(dropped_passthrough).astype(int)
    summary["near_constant_filtered"] = summary["feature"].isin(near_constant).astype(int)
    summary["raw_oxa_passthrough_filtered"] = summary["feature"].isin(dropped_raw_oxa).astype(int)
    summary["raw_adc_passthrough_filtered"] = summary["feature"].isin(dropped_raw_adc).astype(int)
    summary["passthrough_policy_filtered"] = summary["feature"].isin(passthrough_policy_reasons).astype(int)
    reasons = []
    for row in summary.itertuples(index=False):
        row_reasons = []
        if getattr(row, "audit_only_curated"):
            row_reasons.append("audit_only_curated")
        if str(row.feature).startswith("curated|v6|coresistance|"):
            row_reasons.append("v6_collapsed_coresistance_audit_context")
        if str(row.feature).startswith("curated|v7|context|"):
            row_reasons.append("v7_collapsed_evidence_context")
        if str(row.feature).startswith("curated|v8|context|"):
            row_reasons.append("v8_collapsed_evidence_context_audit_only")
        if getattr(row, "near_constant_filtered"):
            row_reasons.append("near_constant")
        if getattr(row, "raw_oxa_passthrough_filtered"):
            row_reasons.append("raw_oxa_passthrough")
        if getattr(row, "raw_adc_passthrough_filtered"):
            row_reasons.append("raw_adc_passthrough")
        if getattr(row, "passthrough_policy_filtered"):
            row_reasons.extend(passthrough_policy_reasons.get(row.feature, "").split(";"))
        if getattr(row, "dropped_passthrough") and not row_reasons:
            row_reasons.append("passthrough_filtered")
        reasons.append(";".join(row_reasons))
    summary["drop_reason"] = reasons
    return summary


def resolve_label_column(requested: str, df: pd.DataFrame) -> str | None:
    if requested != "auto":
        return requested if requested in df.columns and df[requested].isin(["R", "S"]).any() else None
    for column in KNOWN_LABEL_COLUMNS:
        if column in df.columns and df[column].isin(["R", "S"]).any():
            return column
    return None


def summary_table(
    output_features: pd.DataFrame,
    assignments: pd.DataFrame,
    source_values: pd.DataFrame,
    label_column: str | None,
    source_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    assignment_counts = (
        assignments.groupby("curated_feature")["source_feature"].nunique().to_dict()
        if not assignments.empty
        else {}
    )
    assignment_blocks = (
        assignments.groupby("curated_feature")["block"].first().to_dict() if not assignments.empty else {}
    )
    assignment_interpretations = (
        assignments.groupby("curated_feature")["interpretation"].first().to_dict()
        if not assignments.empty
        else {}
    )
    for feature in output_features.columns:
        present = output_features[feature] > 0
        row = {
            "feature": feature,
            "source": "curated" if feature.startswith("curated|") else "passthrough",
            "block": assignment_blocks.get(feature, ""),
            "source_feature_count": int(assignment_counts.get(feature, 1 if feature in source_values.columns else 0)),
            "samples_present": int(present.sum()),
            "interpretation": assignment_interpretations.get(feature, ""),
        }
        if label_column and label_column in source_df.columns:
            row["R_present"] = int(((source_df[label_column] == "R") & present).sum())
            row["S_present"] = int(((source_df[label_column] == "S") & present).sum())
        if "mlst" in source_df.columns:
            row["MLST2_present"] = int(((source_df["mlst"].astype(str) == "2") & present).sum())
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    summary = pd.DataFrame(rows)
    sort_columns = ["source", "block", "samples_present", "feature"]
    summary = summary.sort_values(sort_columns, ascending=[True, True, False, True])
    return summary


def matrix_summary(
    matrix: pd.DataFrame,
    metadata_columns: list[str],
    original_features: list[str],
    curated_all: pd.DataFrame,
    curated_model_ready: list[str],
    gated_model_ready: list[str],
    passthrough_candidates: list[str],
    passthrough_model_ready: list[str],
    dropped_near_constant: set[str],
    dropped_raw_oxa: set[str],
    dropped_raw_adc: set[str],
    dropped_passthrough_policy: set[str],
    audit_only_curated: set[str],
    assignments: pd.DataFrame,
    mode: str,
    passthrough_policy: str,
) -> pd.DataFrame:
    covered = set(assignments["source_feature"]) if not assignments.empty else set()
    rows = [
        {"metric": "samples", "value": len(matrix)},
        {"metric": "metadata_columns", "value": len(metadata_columns)},
        {"metric": "original_feature_columns", "value": len(original_features)},
        {"metric": "covered_source_feature_columns", "value": len(covered)},
        {"metric": "curated_feature_columns_all", "value": len(curated_all.columns)},
        {"metric": "audit_only_curated_feature_columns", "value": len(audit_only_curated)},
        {"metric": "model_ready_curated_feature_columns", "value": len(curated_model_ready)},
        {"metric": "model_ready_gated_feature_columns", "value": len(gated_model_ready)},
        {"metric": "passthrough_candidate_columns", "value": len(passthrough_candidates)},
        {"metric": "model_ready_passthrough_feature_columns", "value": len(passthrough_model_ready)},
        {"metric": "dropped_near_constant_columns", "value": len(dropped_near_constant)},
        {"metric": "dropped_raw_oxa_passthrough_columns", "value": len(dropped_raw_oxa)},
        {"metric": "dropped_raw_adc_passthrough_columns", "value": len(dropped_raw_adc)},
        {"metric": "dropped_passthrough_policy_columns", "value": len(dropped_passthrough_policy)},
        # Backward-compatible name used by v5-v8 result summaries.
        {"metric": "dropped_mechanism_first_passthrough_columns", "value": len(dropped_passthrough_policy)},
        {
            "metric": "output_feature_columns",
            "value": len(curated_model_ready) + len(gated_model_ready) + len(passthrough_model_ready),
        },
        {"metric": "mode", "value": mode},
        {"metric": "passthrough_policy", "value": passthrough_policy},
    ]
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "No rows."
    display = df.head(max_rows).copy()
    for column in display.columns:
        if pd.api.types.is_numeric_dtype(display[column]):
            display[column] = display[column].map(lambda value: "" if pd.isna(value) else f"{value:g}")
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
    args: argparse.Namespace,
    output_matrix: Path,
    audit_matrix: Path,
    summary: pd.DataFrame,
    feature_summary: pd.DataFrame,
    manifest: pd.DataFrame,
    label_column: str | None,
) -> None:
    curated_rows = feature_summary[feature_summary["source"] == "curated"].copy()
    curated_rows = curated_rows.sort_values(["samples_present", "feature"], ascending=[False, True])
    model_ready_rows = feature_summary[feature_summary["model_ready"] == 1].copy()
    model_ready_rows = model_ready_rows.sort_values(["source", "block", "samples_present", "feature"])
    dropped_rows = feature_summary[
        (feature_summary["model_ready"] == 0) & (feature_summary["drop_reason"].fillna("") != "")
    ].copy()
    dropped_rows = dropped_rows.sort_values(["drop_reason", "samples_present", "feature"], ascending=[True, False, True])
    lines = [
        "# Curated IPM Feature Matrix",
        "",
        "Generated by collapsing selected ARG+ISARG columns into mechanism-aware groups. No model was trained.",
        "",
        "## Inputs",
        "",
        f"- Feature matrix: `{args.feature_matrix}`",
        f"- Model-ready output matrix: `{output_matrix}`",
        f"- Audit output matrix: `{audit_matrix}`",
        f"- Mode: `{args.mode}`",
        f"- Passthrough policy: `{args.passthrough_policy}`",
        f"- Label column used for summaries: `{label_column or 'none'}`",
        f"- Min positive samples: `{args.min_positive_samples}`",
        f"- Max model-ready prevalence: `{args.max_model_ready_prevalence}`",
        f"- Drop raw OXA passthrough: `{args.drop_raw_oxa_passthrough}`",
        f"- Drop raw ADC passthrough: `{args.drop_raw_adc_passthrough}`",
        "",
        "## Matrix Summary",
        "",
        markdown_table(summary),
        "",
        "## Model-Ready Features",
        "",
        markdown_table(
            model_ready_rows[
                [
                    column
                    for column in [
                        "feature",
                        "source",
                        "block",
                        "source_feature_count",
                        "samples_present",
                        "R_present",
                        "S_present",
                        "MLST2_present",
                        "interpretation",
                    ]
                    if column in model_ready_rows.columns
                ]
            ],
            max_rows=80,
        ),
        "",
        "## Top Curated Features",
        "",
        markdown_table(
            curated_rows[
                [
                    column
                    for column in [
                        "feature",
                        "block",
                        "source_feature_count",
                        "samples_present",
                        "R_present",
                        "S_present",
                        "MLST2_present",
                        "interpretation",
                    ]
                    if column in curated_rows.columns
                ]
            ],
            max_rows=40,
        ),
        "",
        "## Top Dropped / Audit-Only Features",
        "",
        markdown_table(
            dropped_rows[
                [
                    column
                    for column in [
                        "feature",
                        "source",
                        "block",
                        "samples_present",
                        "drop_reason",
                        "interpretation",
                    ]
                    if column in dropped_rows.columns
                ]
            ],
            max_rows=80,
        ),
        "",
        "## Guardrails",
        "",
        "- This is a curated feature-engineering matrix, not a new validated model.",
        "- Use the model-ready matrix for training. The audit matrix is for inspection only.",
        "- Covered source columns are collapsed, not interpreted as causal mechanisms.",
        "- Broad near-constant OXA/ADC/efflux columns are audit-only or filtered by default.",
        "- High-risk ST2 proxy contexts are retained as coarse flags rather than blindly removed.",
        "- Evaluate with random OOF, ST2/leave-MLST2, PRJNA384060/PRJNA545079 BioProject holdouts, and grouped-CV only if promising.",
        "",
        "## Manifest",
        "",
        f"- Curated manifest rows: `{len(manifest)}`",
        "- Full manifest TSV records source_feature -> curated_feature assignments.",
        f"- Passthrough filter manifest: `{outdir / 'passthrough_filter_manifest.tsv'}`",
    ]
    (outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--feature-matrix",
        default=str(IPM_OUTPUT_DIR / "features/ipm_reduced_arg_plus_is_arg_pair_aggregated_is_argfamily_presence.tsv"),
        help="ARG+ISARG_aggregated presence matrix.",
    )
    parser.add_argument(
        "--outdir",
        default=str(IPM_OUTPUT_DIR / "analysis/curated_ipm_features_2026-05-09_v4"),
    )
    parser.add_argument(
        "--output-name",
        default="ipm_curated_arg_plus_isarg_model_ready_presence.tsv",
    )
    parser.add_argument(
        "--audit-output-name",
        default="ipm_curated_arg_plus_isarg_audit_presence.tsv",
        help="Audit matrix containing all curated columns plus passthrough candidates before model-ready filtering.",
    )
    parser.add_argument(
        "--mode",
        choices=["replace-covered", "curated-only", "append-curated"],
        default="replace-covered",
        help=(
            "replace-covered collapses matched source columns and keeps unmatched columns; "
            "curated-only emits only curated columns; append-curated keeps all original columns plus curated columns."
        ),
    )
    parser.add_argument(
        "--keep-empty-curated",
        action="store_true",
        help="Keep curated columns even when no matching source feature is present in the input.",
    )
    parser.add_argument(
        "--min-positive-samples",
        type=int,
        default=3,
        help="Minimum positive samples required for a model-ready feature.",
    )
    parser.add_argument(
        "--max-model-ready-prevalence",
        type=float,
        default=0.95,
        help="Maximum allowed positive prevalence for a model-ready feature.",
    )
    parser.add_argument(
        "--drop-raw-oxa-passthrough",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop unmatched raw OXA subtype columns from model-ready passthrough features.",
    )
    parser.add_argument(
        "--drop-raw-adc-passthrough",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop unmatched raw ADC subtype columns from model-ready passthrough features.",
    )
    parser.add_argument(
        "--passthrough-policy",
        choices=["legacy", "mechanism_first", "evidence_gated", "evidence_table_v7", "evidence_balanced_v8"],
        default="legacy",
        help=(
            "legacy preserves the v2-v4 passthrough behavior. mechanism_first additionally "
            "filters raw co-resistance passthrough features such as sul/qac/mph-msr/APH/AAC/ANT/"
            "16S methyltransferase/CAT/floR/tet/dfr and matching broad ISARGFAM contexts. "
            "evidence_gated sends standalone co-resistance passthrough to audit-only and adds "
            "collapsed/gated co-resistance context features for v6. evidence_table_v7 uses "
            "passthrough_evidence.tsv recommendations to audit-only unstable/background raw passthrough "
            "and keep only explicit carbapenemase or narrow beta-lactam recall contexts as raw passthrough. "
            "evidence_balanced_v8 restores stable low-ST2-risk recall raw features while retaining broad "
            "collapsed contexts for audit/interaction only."
        ),
    )
    parser.add_argument(
        "--passthrough-evidence",
        default="",
        help="passthrough_evidence.tsv generated from v2-v5 outputs; required for evidence_table_v7/evidence_balanced_v8.",
    )
    parser.add_argument(
        "--include-audit-only-curated",
        action="append",
        default=[],
        metavar="FEATURE",
        help="Move a default audit-only curated feature into the model-ready matrix. Repeatable.",
    )
    parser.add_argument(
        "--audit-only-curated",
        action="append",
        default=[],
        metavar="FEATURE",
        help="Force an additional curated feature to audit-only. Repeatable.",
    )
    parser.add_argument(
        "--label-column",
        default="auto",
        help="Optional R/S label column for summaries. auto checks model_label and drug label columns.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    feature_matrix_path = Path(args.feature_matrix)
    outdir = Path(args.outdir)
    output_matrix_path = outdir / args.output_name
    audit_matrix_path = outdir / args.audit_output_name
    if args.min_positive_samples < 1:
        raise ValueError("--min-positive-samples must be >= 1")
    if args.max_model_ready_prevalence <= 0 or args.max_model_ready_prevalence > 1:
        raise ValueError("--max-model-ready-prevalence must be in (0, 1]")
    passthrough_evidence = load_passthrough_evidence(args.passthrough_evidence)
    if args.passthrough_policy in {"evidence_table_v7", "evidence_balanced_v8"} and passthrough_evidence.empty:
        raise ValueError(f"--passthrough-evidence is required when --passthrough-policy {args.passthrough_policy}")

    matrix = read_tsv(feature_matrix_path)
    if "strain_id" not in matrix.columns:
        raise ValueError(f"{feature_matrix_path} is missing strain_id")

    metadata_columns = [column for column in matrix.columns if column in FIXED_COLUMNS]
    original_features = feature_columns(matrix)
    source_values = numeric_feature_frame(matrix, original_features)

    manifest = build_assignments(original_features, CURATED_RULES)
    curated_all = curated_matrix(source_values, manifest, args.keep_empty_curated)
    covered_features = set(manifest["source_feature"]) if not manifest.empty else set()

    if args.mode == "curated-only":
        passthrough_candidates: list[str] = []
    elif args.mode == "append-curated":
        passthrough_candidates = original_features
    else:
        passthrough_candidates = [feature for feature in original_features if feature not in covered_features]

    audit_only_curated = set(DEFAULT_AUDIT_ONLY_CURATED_FEATURES)
    if args.passthrough_policy in {"evidence_gated", "evidence_table_v7", "evidence_balanced_v8"}:
        audit_only_curated = set(V6_AUDIT_ONLY_CURATED_FEATURES)
    audit_only_curated.update(args.audit_only_curated)
    audit_only_curated.difference_update(args.include_audit_only_curated)

    curated_near_constant = near_constant_features(
        curated_all,
        min_positive=args.min_positive_samples,
        max_prevalence=args.max_model_ready_prevalence,
    )
    passthrough_near_constant = near_constant_features(
        source_values[passthrough_candidates],
        min_positive=args.min_positive_samples,
        max_prevalence=args.max_model_ready_prevalence,
    )
    dropped_raw_oxa = {
        feature
        for feature in passthrough_candidates
        if args.drop_raw_oxa_passthrough and is_raw_oxa_feature(feature)
    }
    dropped_raw_adc = {
        feature
        for feature in passthrough_candidates
        if args.drop_raw_adc_passthrough and is_raw_adc_feature(feature)
    }
    passthrough_filter_manifest = passthrough_policy_manifest(
        passthrough_candidates,
        args.passthrough_policy,
        passthrough_evidence=passthrough_evidence,
    )
    dropped_passthrough_policy = set(passthrough_filter_manifest["feature"]) if not passthrough_filter_manifest.empty else set()
    passthrough_policy_reasons = (
        passthrough_filter_manifest.groupby("feature")["reason"].agg(lambda values: ";".join(sorted(set(values)))).to_dict()
        if not passthrough_filter_manifest.empty
        else {}
    )
    v6_collapsed_coresistance = pd.DataFrame(index=matrix.index)
    v6_collapsed_manifest = pd.DataFrame()
    v6_anchors = pd.DataFrame(index=matrix.index)
    v6_interactions = pd.DataFrame(index=matrix.index)
    v7_contexts = pd.DataFrame(index=matrix.index)
    v7_context_manifest = pd.DataFrame()
    v7_interactions = pd.DataFrame(index=matrix.index)
    if args.passthrough_policy == "evidence_gated":
        v6_collapsed_coresistance, v6_collapsed_manifest = collapsed_family_matrix(
            source_values,
            passthrough_candidates,
            CORESISTANCE_PASSTHROUGH_FAMILIES,
            "curated|v6|coresistance",
        )
        v6_anchors = v6_mechanism_anchor_matrix(curated_all)
        v6_interactions = v6_interaction_matrix(v6_collapsed_coresistance, v6_anchors)
        if not v6_collapsed_manifest.empty:
            manifest = pd.concat([manifest, v6_collapsed_manifest], ignore_index=True)
    elif args.passthrough_policy in {"evidence_table_v7", "evidence_balanced_v8"}:
        v6_anchors = v6_mechanism_anchor_matrix(curated_all)
        v7_coresistance_contexts, v7_coresistance_context_manifest = evidence_family_matrix(
            source_values,
            passthrough_evidence,
            passthrough_candidates,
            "curated|v7|context" if args.passthrough_policy == "evidence_table_v7" else "curated|v8|context",
            recommendations={"interaction_only_recall_context"},
            mechanism_classes={"co_resistance"},
        )
        v7_beta_lactam_contexts, v7_beta_lactam_context_manifest = selected_feature_context_matrix(
            source_values,
            passthrough_evidence,
            passthrough_candidates,
            "curated|v7|context" if args.passthrough_policy == "evidence_table_v7" else "curated|v8|context",
            selector=lambda feature: bool(
                re.search(r"^ISARGFAM\|[^|]+\|arg_family_(?:TEM|SHV)_beta-lactamase\|", feature, re.IGNORECASE)
            ),
            context_name="beta_lactamase_ISARGFAM_TEM_SHV",
            description="Collapsed TEM/SHV beta-lactamase mobile-context recall feature from passthrough evidence.",
        )
        v7_contexts = pd.concat(
            [
                v7_coresistance_contexts.reset_index(drop=True),
                v7_beta_lactam_contexts.reset_index(drop=True),
            ],
            axis=1,
        )
        v7_context_manifest = pd.concat(
            [v7_coresistance_context_manifest, v7_beta_lactam_context_manifest],
            ignore_index=True,
        )
        interaction_prefix = (
            "curated|v7|interaction"
            if args.passthrough_policy == "evidence_table_v7"
            else "curated|v8|interaction"
        )
        v7_interactions = v7_interaction_matrix(v7_contexts, v6_anchors, output_prefix=interaction_prefix)
        if not v7_context_manifest.empty:
            manifest = pd.concat([manifest, v7_context_manifest], ignore_index=True)

    curated_model_ready = [
        feature
        for feature in curated_all.columns
        if feature not in audit_only_curated and feature not in curated_near_constant
    ]
    dropped_passthrough = passthrough_near_constant | dropped_raw_oxa | dropped_raw_adc | dropped_passthrough_policy
    passthrough_model_ready = [
        feature
        for feature in passthrough_candidates
        if feature not in dropped_passthrough
    ]
    v6_curated_features = pd.concat(
        [
            v6_anchors.reset_index(drop=True),
            v6_interactions.reset_index(drop=True),
            v7_contexts.reset_index(drop=True),
            v7_interactions.reset_index(drop=True),
        ],
        axis=1,
    )
    v6_near_constant = near_constant_features(
        v6_curated_features,
        min_positive=args.min_positive_samples,
        max_prevalence=args.max_model_ready_prevalence,
    )
    if args.passthrough_policy == "evidence_balanced_v8":
        v6_model_ready = [
            feature
            for feature in v6_curated_features.columns
            if feature not in v6_near_constant and not feature.startswith("curated|v8|context|")
        ]
    else:
        v6_model_ready = [feature for feature in v6_curated_features.columns if feature not in v6_near_constant]

    output_features = pd.concat(
        [
            curated_all[curated_model_ready].reset_index(drop=True),
            v6_curated_features[v6_model_ready].reset_index(drop=True),
            source_values[passthrough_model_ready].reset_index(drop=True),
        ],
        axis=1,
    )
    audit_features = pd.concat(
        [
            curated_all.reset_index(drop=True),
            v6_collapsed_coresistance.reset_index(drop=True),
            v6_curated_features.reset_index(drop=True),
            source_values[passthrough_candidates].reset_index(drop=True),
        ],
        axis=1,
    )
    if output_features.columns.duplicated().any():
        duplicated = output_features.columns[output_features.columns.duplicated()].tolist()
        raise ValueError(f"Output feature names are duplicated; first duplicate: {duplicated[0]}")
    if audit_features.columns.duplicated().any():
        duplicated = audit_features.columns[audit_features.columns.duplicated()].tolist()
        raise ValueError(f"Audit feature names are duplicated; first duplicate: {duplicated[0]}")

    output = pd.concat([matrix[metadata_columns].reset_index(drop=True), output_features], axis=1)
    write_tsv(output, output_matrix_path)
    audit_output = pd.concat([matrix[metadata_columns].reset_index(drop=True), audit_features], axis=1)
    write_tsv(audit_output, audit_matrix_path)

    label_column = resolve_label_column(args.label_column, matrix)
    feature_summary = summary_table(audit_features, manifest, source_values, label_column, matrix)
    model_ready_feature_set = set(output_features.columns)
    feature_summary = add_feature_flags(
        feature_summary,
        model_ready_features=model_ready_feature_set,
        audit_only_curated=audit_only_curated,
        dropped_passthrough=dropped_passthrough,
        near_constant=curated_near_constant | passthrough_near_constant | v6_near_constant,
        dropped_raw_oxa=dropped_raw_oxa,
        dropped_raw_adc=dropped_raw_adc,
        passthrough_policy_reasons=passthrough_policy_reasons,
    )
    summary = matrix_summary(
        matrix,
        metadata_columns,
        original_features,
        curated_all,
        curated_model_ready,
        v6_model_ready,
        passthrough_candidates,
        passthrough_model_ready,
        dropped_near_constant=curated_near_constant | passthrough_near_constant | v6_near_constant,
        dropped_raw_oxa=dropped_raw_oxa,
        dropped_raw_adc=dropped_raw_adc,
        dropped_passthrough_policy=dropped_passthrough_policy,
        audit_only_curated=audit_only_curated & set(curated_all.columns),
        assignments=manifest,
        mode=args.mode,
        passthrough_policy=args.passthrough_policy,
    )

    write_tsv(manifest, outdir / "curated_feature_manifest.tsv")
    write_tsv(passthrough_filter_manifest, outdir / "passthrough_filter_manifest.tsv")
    write_tsv(feature_summary, outdir / "curated_feature_summary.tsv")
    write_tsv(summary, outdir / "curated_matrix_summary.tsv")
    write_report(outdir, args, output_matrix_path, audit_matrix_path, summary, feature_summary, manifest, label_column)

    print(f"Input samples: {len(matrix)}")
    print(f"Original feature columns: {len(original_features)}")
    print(f"Covered source feature columns: {len(covered_features)}")
    print(f"Curated feature columns all: {len(curated_all.columns)}")
    print(f"Model-ready curated feature columns: {len(curated_model_ready)}")
    print(f"V6 model-ready gated feature columns: {len(v6_model_ready)}")
    print(f"Passthrough candidate columns: {len(passthrough_candidates)}")
    print(f"Model-ready passthrough feature columns: {len(passthrough_model_ready)}")
    print(f"Dropped near-constant columns: {len(curated_near_constant | passthrough_near_constant)}")
    print(f"Dropped raw OXA passthrough columns: {len(dropped_raw_oxa)}")
    print(f"Dropped raw ADC passthrough columns: {len(dropped_raw_adc)}")
    print(f"Dropped mechanism-first passthrough columns: {len(dropped_passthrough_policy)}")
    print(f"Model-ready output matrix: {output_matrix_path}")
    print(f"Audit output matrix: {audit_matrix_path}")
    print(f"Manifest: {outdir / 'curated_feature_manifest.tsv'}")
    print(f"Passthrough filter manifest: {outdir / 'passthrough_filter_manifest.tsv'}")
    print(f"Report: {outdir / 'report.md'}")


if __name__ == "__main__":
    main()
