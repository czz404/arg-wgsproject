#!/usr/bin/env python3
"""Regenerate handoff README/dictionary and ppt_prevalence_supplement for the
three completed tasks. Run this on the server after syncing scripts/.

Usage:
    python3 scripts/regen_three_task_handoffs.py
"""

import subprocess
import sys

from wgs_project_paths import OUTPUT_DIR as OUT, REPO_DIR as REPO

PY   = sys.executable

TASKS = [
    dict(
        task_id    = "abaumannii_ipm_full_public_jcm",
        species    = "Acinetobacter baumannii",
        drug       = "imipenem",
        drug_scope = "imipenem_carbapenem_single_drug",
        drug_scope_note = (
            "public JCM imipenem/IPM R/S cohort; "
            "IPM single-drug label, not all-carbapenem composite"
        ),
        label_column   = "model_label",
        priority_genes = "OXA-23;OXA-24;OXA-40;OXA-58;NDM;IMP;VIM",
        supplement_priority_genes = "OXA-23;OXA-24;VIM;IMP;NDM",
    ),
    dict(
        task_id    = "ecloacae_complex_carbapenem_public",
        species    = "Enterobacter cloacae complex",
        drug       = "imipenem",
        drug_scope = "carbapenem",
        drug_scope_note = (
            "paper-derived ECC imipenem R/S cohort; "
            "dominated after QC by E. hormaechei-like genomes; "
            "IPM single-drug label, not IPM/MEM composite"
        ),
        label_column   = "model_label",
        priority_genes = "KPC;NDM;OXA-48;IMP;VIM;IMI;NmcA",
        supplement_priority_genes = "KPC;NDM",
    ),
    dict(
        task_id    = "saureus_methicillin_public",
        species    = "Staphylococcus aureus",
        drug       = "methicillin/MRSA",
        drug_scope = "methicillin",
        drug_scope_note = (
            "S. aureus methicillin/MRSA handoff using cefoxitin R/S as phenotype proxy; "
            "mecA/mecC are primary direct markers; "
            "methicillin and oxacillin are audit fields only, not a composite label. "
            "BV-BRC metadata-derived MLST is used for clone/ST audit, not as a composite label."
        ),
        label_column   = "model_label",
        priority_genes = "mecA;mecC;SCCmec",
        supplement_priority_genes = "mecA;mecC",
    ),
]


def run(cmd, label):
    print(f"\n>>> {label}")
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        print(f"FAILED (exit {result.returncode}): {label}", file=sys.stderr)
        sys.exit(result.returncode)


for t in TASKS:
    tid     = t["task_id"]
    outdir  = OUT / tid
    handoff = outdir / "handoff"
    models  = outdir / "models" / "logistic_arg_only"
    feat    = outdir / "features" / "arg_presence.tsv"
    mech    = handoff / f"{tid}_arg_mechanism_group_handoff.tsv"

    # Step 1: rebuild README + dictionary (reads existing model outputs, no BLAST)
    run([
        PY, str(REPO / "scripts" / "build_species_drug_arg_handoff.py"),
        "--coefficients-annotated", str(models / "coefficients_annotated.tsv"),
        "--presence-tsv",           str(feat),
        "--metrics",                str(models / "metrics.tsv"),
        "--threshold-metrics",      str(models / "metrics_by_threshold_strategy.tsv"),
        "--outdir",                 str(handoff),
        "--task-id",                tid,
        "--species",                t["species"],
        "--drug",                   t["drug"],
        "--drug-scope",             t["drug_scope"],
        "--drug-scope-note",        t["drug_scope_note"],
        "--label-column",           t["label_column"],
        "--priority-genes",         t["priority_genes"],
    ], f"handoff rebuild: {tid}")

    # Step 2: model-independent prevalence supplement (PPT target genes + all groups)
    run([
        PY, str(REPO / "scripts" / "build_ppt_gene_prevalence_supplement.py"),
        "--presence-tsv",           str(feat),
        "--out",                    str(handoff / "ppt_prevalence_supplement.tsv"),
        "--task-id",                tid,
        "--species",                t["species"],
        "--drug",                   t["drug_scope"],
        "--label-column",           t["label_column"],
        "--priority-genes",         t["supplement_priority_genes"],
        "--model-mechanism-handoff", str(mech),
    ], f"ppt supplement: {tid}")

print("\nAll done.")
