# WGS Project

This repository contains the WGS-side workflow for the mNGS-AST project.

## Current Goal

The WGS group should provide the mNGS group with a reproducible, interpretable
ARG / mechanism weight information package learned from isolate WGS assemblies
and AST labels.

This is not a final clinical mNGS-AST model. The WGS output is a prioritized
evidence package:

```text
1. ARG feature, pattern-group, or mechanism-group list
2. L1 logistic coefficients, direction, and absolute weight
3. R/S prevalence, PPV-style support summaries, and sample counts
4. ST2 / MLST / source robustness or proxy-risk annotation where available
5. biological interpretation: direct mechanism, evidence layer, MDR background, lineage/source proxy
6. mNGS transfer note: direct read-level target, needs species attribution/subtype resolution/linkage validation, or not suitable for reporting
7. coverage-gated S call and no-call boundaries for mNGS transfer
```

High-weight features are prioritization signals for mNGS transfer. They are not
automatic causal proof.

## Repository scope

This snapshot contains analysis code, task configurations, environment files and
historical summaries for three public isolate cohorts. The assemblies, source
supplements, reference databases and run outputs must be obtained separately.
The figures below are recorded results from the original project.

Shared data, output and temporary directories default to this checkout.
Set `WGS_ROOT` to an absolute working directory for separate storage.
Supply optional presentation-derived inputs locally with `--ppt-md`.

## Interpreting the evaluation

The default test split samples within phenotype and MLST strata. A sequence
type can occur in both sets. Use the separately reported leave-ST2 or
MLST-grouped results to assess performance on held-out lineages.
`scripts/make_group_holdout_split.py` constructs an explicit holdout by
sequence type or source. The trainer expects unique sample IDs and the same
cohort in its feature and split tables. Inner model CV and outer threshold CV
accept separate grouping columns.

Prediction requires the saved model's feature columns and binary measurements.
Incomplete or invalid samples receive `no_call` and a reason. Use
`--sparse-zero` only with a verified feature dictionary where omitted columns
mean measured absence. A matrix with no matching features always receives
no-calls.

The BLAST runner publishes a result after successful completion and verifies
its checksum, input assembly and database files before reuse. Legacy files
without a completion record require one fresh run. `--skip-blast` verifies
the existing results against the inputs.

## Current Status

Current mainline status:

```text
completed template: abaumannii_ipm_full_public_jcm
species: Acinetobacter baumannii
drug label: imipenem / IPM
primary handoff: ARG mechanism-group scoring-ready handoff plus legacy ST2 robustness/evidence layers

completed paper-derived follow-up: ecloacae_complex_carbapenem_public
species: Enterobacter cloacae complex
drug label: imipenem
status: metadata/download/QC and ARG mechanism-group scoring-ready handoff completed

completed paper-derived follow-up: saureus_methicillin_public
species: Staphylococcus aureus
drug scope: methicillin / MRSA
primary model drug: cefoxitin as phenotype proxy
status: metadata/download/QC/ARG mechanism-group scoring-ready handoff completed
```

Important wording:

```text
Correct:
  A. baumannii public IPM cohort ARG-only weight analysis is complete as a first pass.

Incorrect:
  We have obtained all A. baumannii carbapenem ARG weights.
```

IPM/imipenem is one carbapenem drug. It is a useful starting proxy for the
A. baumannii carbapenem-resistance direction, but it is not meropenem,
doripenem, ertapenem, or a formally defined carbapenem composite label.

Current result summary:

```text
Ab IPM:
JCM public IPM R/S records: 1601
deduplicated records: 1574
assembly found and passed basic QC: 1511
missing assembly: 63 BV-BRC empty records
modeling labels: R=785, S=726
sources: BV-BRC=1252, NCBI=259
ARG-only nonzero features: 174
random test: n=305, AUC=0.973, balanced accuracy=0.931, ME=0.061, VME=0.076
leave-ST2 ARG-only test: n=718, AUC=0.886, balanced accuracy=0.727, ME=0.471, VME=0.075
ST2 robustness: 16/30 ARG pattern groups low proxy risk, 14/30 high or unstable
refined IS-ARG features: 3614, pair-hit rows: 197427
ARG+refined-ISARG random test: AUC=0.973, balanced accuracy=0.928, ME=0.054, VME=0.089
ARG+refined-ISARG leave-ST2 test: AUC=0.863, balanced accuracy=0.765, ME=0.366, VME=0.104

ECC IPM:
selected rows: 646
assembly found and passed basic QC: 530
pass-QC labels: R=132, S=398
dominant pass-QC ANI species: Enterobacter hormaechei-like genomes, 441/530
test metrics with me_constrained threshold: AUC=0.910, balanced accuracy=0.890, ME=0.110, VME=0.111

S. aureus cefoxitin/MRSA:
selected rows: 1149
deduplicated records: 1149
original labels: R=898, S=251
download_source: BV-BRC=1144, NCBI=5
assembly found and passed basic QC: 1040
pass-QC labels: R=813, S=227
pass-QC MLST unique: 90, Unknown=8/1040
random test with me_constrained threshold: AUC=0.996, balanced accuracy=0.987, ME=0.020, VME=0.006
MLST-grouped stress test with me_constrained threshold: AUC=0.995, balanced accuracy=0.964, ME=0.060, VME=0.012
primary MEC row: mecA representative, prevalence_R=0.998, prevalence_S=0.022, ppv_R=0.994
MEC by MLST audit: R_without_MEC=2, S_with_MEC=5
```

Current scoring-ready handoff tables:

```text
output/abaumannii_ipm_full_public_jcm/handoff/abaumannii_ipm_full_public_jcm_arg_mechanism_group_handoff.tsv
output/ecloacae_complex_carbapenem_public/handoff/ecloacae_complex_carbapenem_public_arg_mechanism_group_handoff.tsv
output/saureus_methicillin_public/handoff/saureus_methicillin_public_arg_mechanism_group_handoff.tsv
```

### Handoff table fields

Each row summarizes one resistance mechanism for a species and drug. The first
two fields give the number of isolates that carry the mechanism and the fraction
of those isolates classified as resistant by susceptibility testing.

| TSV column | Meaning |
| --- | --- |
| support_total_present | Number of resistant or susceptible isolates carrying at least one feature in the mechanism group. |
| ppv_R | Fraction of those isolates classified as resistant in this WGS cohort. |
| feature_resolution_demand | Level of detail needed to interpret a detection, such as gene family or subtype. |
| species_attribution_required | Whether the detected sequence must be assigned to the target species. |
| possible_cross_species_plasmid | Flags mechanisms for which plasmid carriage can make the host species ambiguous. |
| minimum_target_genome_coverage_for_S_call | Minimum target-genome coverage needed to report susceptibility from mNGS. This WGS study leaves the threshold undetermined. |
| mngs_call_rule | Guidance on when evidence supports a resistance or susceptibility call and when to withhold a call. |
| handoff_layer | Role of the row in scoring, such as primary evidence or supporting context. |

The coverage field contains the literal value not_estimated_from_this_WGS_run.
Setting a numeric threshold for a susceptibility call requires validation on
mNGS samples.

Prevalence and predictive values describe the selected public WGS cohort.
Interpreting these values in another population requires independent evaluation.

Each task also has a model-independent prevalence supplement covering every PPT
target mechanism including those absent from the cohort:

```text
output/abaumannii_ipm_full_public_jcm/handoff/ppt_prevalence_supplement.tsv
output/ecloacae_complex_carbapenem_public/handoff/ppt_prevalence_supplement.tsv
output/saureus_methicillin_public/handoff/ppt_prevalence_supplement.tsv
```

To regenerate all three handoffs + supplements after a script update, run on
the server:

```bash
python3 scripts/regen_three_task_handoffs.py
```

Interpretation:

```text
Use ARG-only pattern groups as the primary mNGS handoff surface.
Use refined IS-ARG as an evidence layer for linkage/junction/upstream support.
Do not promote ARG+refined-ISARG as the primary predictive model in this round:
it does not improve random-test AUC/BA and worsens VME; leave-ST2 AUC also drops.
For ECC, describe the result as an Enterobacter cloacae complex x imipenem
public paper-derived cohort dominated after QC by E. hormaechei-like genomes,
not as a pan-ECC all-carbapenem clinical composite.
For S. aureus, describe the result as a methicillin/MRSA mecA/MEC handoff using
cefoxitin R/S as phenotype proxy, not as a cefoxitin/methicillin/oxacillin
composite or all-beta-lactam model. Random split metrics are likely optimistic
because labels are strongly coupled with MLST.
```

## Expected output files

Important current outputs:

```text
output/abaumannii_ipm_full_public_jcm/ipm_split.tsv
output/abaumannii_ipm_full_public_jcm/ipm_arg_presence.tsv
output/abaumannii_ipm_full_public_jcm/test_errors_arg_only.tsv
output/abaumannii_ipm_full_public_jcm/models/logistic_ipm_arg_only/metrics.tsv
output/abaumannii_ipm_full_public_jcm/models/logistic_ipm_arg_only/coefficients.tsv
output/abaumannii_ipm_full_public_jcm/models/logistic_ipm_arg_only/feature_weight_handoff_arg_only.tsv
output/abaumannii_ipm_full_public_jcm/models/logistic_ipm_arg_only/feature_weight_handoff_arg_only_pattern_groups.tsv
output/abaumannii_ipm_full_public_jcm/models/logistic_ipm_arg_only/feature_weight_family_direction_counts.tsv
output/abaumannii_ipm_full_public_jcm/handoff/abaumannii_ipm_full_public_jcm_arg_mechanism_group_handoff.tsv
output/abaumannii_ipm_full_public_jcm/handoff/abaumannii_ipm_arg_weight_handoff_v1.st2_annotated.tsv
output/abaumannii_ipm_full_public_jcm/handoff/st2_robustness_summary.tsv
output/abaumannii_ipm_full_public_jcm/handoff/model_metrics_summary.tsv
output/abaumannii_ipm_full_public_jcm/handoff/refined_isarg_model_comparison_2026-05-22.md
output/abaumannii_ipm_full_public_jcm/features/ipm_refined_isarg_summary.tsv
output/abaumannii_ipm_full_public_jcm/features/ipm_refined_is_arg_pair_hits.tsv
output/abaumannii_ipm_full_public_jcm/models/logistic_ipm_arg_only_leave_st2/metrics.tsv
output/abaumannii_ipm_full_public_jcm/models/logistic_ipm_arg_plus_refined_isarg/metrics.tsv
output/abaumannii_ipm_full_public_jcm/models/logistic_ipm_arg_plus_refined_isarg_leave_st2/metrics.tsv
output/ecloacae_complex_carbapenem_public/handoff/ecloacae_complex_carbapenem_public_arg_mechanism_group_handoff.tsv
output/saureus_methicillin_public/qc_basic.tsv
output/saureus_methicillin_public/qc_basic.bvbrc_mlst.tsv
output/saureus_methicillin_public/features/arg_presence.tsv
output/saureus_methicillin_public/models/logistic_arg_only/metrics.tsv
output/saureus_methicillin_public/models/logistic_arg_only/metrics_by_threshold_strategy.tsv
output/saureus_methicillin_public/handoff/saureus_methicillin_public_arg_mechanism_group_handoff.tsv
output/saureus_methicillin_public/handoff/saureus_methicillin_public_arg_weight_handoff.tsv
output/saureus_methicillin_public/handoff/saureus_methicillin_public_mec_by_mlst_audit.tsv
output/saureus_methicillin_public_mlst_grouped/models/logistic_arg_only/metrics.tsv
```

The pattern-group table is preferred for mNGS-facing interpretation because
many CARD reference-level features are highly homologous and have identical
presence/absence patterns.

## Core Scripts

Download / QC:

```text
configs/mainline_bacteria_download_tasks.json
scripts/run_mainline_download_task.py
scripts/build_mainline_bacteria_task_manifest.py
scripts/download_ncbi_assemblies.py
scripts/download_bvbrc_assemblies.sh
scripts/qc_assemblies_basic.py
```

ARG model:

```text
scripts/run_arg_blast.py
scripts/blast_to_presence_matrix.py
scripts/split_drug_by_mlst.py
scripts/train_drug_logistic.py
scripts/train_ipm_logistic.py
```

IS / IS-ARG historical code:

```text
scripts/build_is_arg_features.py
scripts/run_drug_is_arg_v2.py
```

Current handoff / robustness / refined IS-ARG code:

```text
scripts/run_species_drug_arg_handoff_pipeline.py
scripts/build_species_drug_arg_handoff.py
scripts/build_mngs_arg_weight_handoff.py
scripts/make_leave_mlst_split.py
scripts/annotate_st2_proxy_risk.py
scripts/build_refined_is_arg_features.py
```

The old IS-ARG feature logic is useful as a historical starting point, but the
biological interpretation is too coarse if it only uses same-contig 5 kb
proximity. The refined script is strand-aware and emits upstream/downstream,
distance, orientation, and known promoter candidate features.

## Download Mainline

The current download mainline is config-driven:

```bash
python scripts/run_mainline_download_task.py --list
```

Do not rerun completed A. baumannii, ECC, or S. aureus downloads by default.
`saureus_methicillin_public` has already completed download/QC and handoff.

Current BV-BRC assembly download defaults to FTP/FTPS:

```text
ftps://ftp.bv-brc.org/genomes/<genome_id>/<genome_id>.fna
```

The downloader uses `wget` first and `curl` as fallback. BV-BRC CLI is only an optional fallback via `BVBRC_DOWNLOAD_METHOD=cli`.
