# Antibiotic susceptibility prediction from isolate genomes

This project pairs bacterial whole-genome sequences (WGS) with antimicrobial susceptibility test (AST) results. For each species and drug, it estimates how the presence of an antibiotic resistance gene (ARG) relates to the measured phenotype. The output tables report model coefficients alongside isolate counts and identify signals that vary by sequence type or data source.

## Cohorts and results

The original analysis covered three public cohorts. R and S denote resistant and susceptible AST results. The repository contains the code and historical summaries. Assemblies, paper supplements, reference databases and per-isolate predictions are separate inputs or run products.

| Organism | Drug used for the label | Isolates after QC (R / S) | Cohort detail |
| --- | --- | ---: | --- |
| Acinetobacter baumannii | Imipenem | 1,511 (785 / 726) | 1,601 records, 1,574 after deduplication. Assemblies were available for 1,252 isolates from BV-BRC and 259 from NCBI. |
| Enterobacter cloacae complex | Imipenem | 530 (132 / 398) | Of 646 selected records, 530 passed QC. Genome-based classification placed 441 of these near E. hormaechei. |
| Staphylococcus aureus | Cefoxitin, as a proxy for methicillin resistance | 1,040 (813 / 227) | Of 1,149 selected isolates, 1,040 passed QC. They represented 90 known sequence types, with another 8 isolates untyped. |

The largest change across test designs occurred in A. baumannii. In the ARG-only model, 6.1% of susceptible isolates were called resistant in the random test. That figure reached 47.1% when sequence type 2 (ST2) was held out. The corresponding errors among resistant isolates were 7.6% and 7.5%. The two tests used different isolates.

| Organism and test | AUROC | Balanced accuracy | False resistance (ME) | False susceptibility (VME) |
| --- | ---: | ---: | ---: | ---: |
| A. baumannii, random (305 isolates) | 0.973 | 0.931 | 6.1% | 7.6% |
| A. baumannii, ST2 held out (718 isolates) | 0.886 | 0.727 | 47.1% | 7.5% |
| E. cloacae complex, test set | 0.910 | 0.890 | 11.0% | 11.1% |
| S. aureus, random | 0.996 | 0.987 | 2.0% | 0.6% |
| S. aureus, grouped by sequence type | 0.995 | 0.964 | 6.0% | 1.2% |

ME uses AST-susceptible isolates as its denominator. VME uses AST-resistant isolates. The default random split samples within strata defined by phenotype and multilocus sequence type (MLST). A sequence type can therefore appear in both training and test sets.

The A. baumannii model retained 174 ARG features. Adding insertion-sequence context gave AUROCs of 0.973 on the random test and 0.863 on the ST2 holdout. On the holdout, false resistance fell from 47.1% to 36.6% while false susceptibility rose from 7.5% to 10.4%. The mechanism tables therefore retain the ARG-only fit as the primary analysis and record sequence context separately.

## Reading the outputs

Each cohort has a mechanism table at `output/<task>/handoff/<task>_arg_mechanism_group_handoff.tsv`. The task IDs are `abaumannii_ipm_full_public_jcm`, `ecloacae_complex_carbapenem_public` and `saureus_methicillin_public`. Closely related database entries can share an identical presence pattern. Grouping these entries lets the reader see how many isolates support an association. A companion table, `ppt_prevalence_supplement.tsv`, includes the prespecified mechanisms with zero observations.

## Handoff table fields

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
| minimum_target_genome_coverage_for_S_call | Minimum target-genome coverage needed to report susceptibility from mNGS. The value records whether a threshold was estimated. |
| mngs_call_rule | Guidance on when evidence supports a resistance or susceptibility call and when to withhold a call. |
| handoff_layer | Role of the row in scoring, such as primary evidence or supporting context. |

The coverage field contains the literal value not_estimated_from_this_WGS_run.
Setting a numeric threshold for a susceptibility call requires validation on
mNGS samples.

## Running the analysis

The Python environment is defined in `environment.yml`. The optional R analysis uses `environment-r.yml`. From the repository root, list the configured cohorts with the following command.

```sh
python scripts/run_mainline_download_task.py --list
```

Task definitions are in `configs/mainline_bacteria_download_tasks.json`. Data, temporary files and outputs default to the checkout. Set `WGS_ROOT` to an absolute path to use separate storage. The BV-BRC downloader uses FTP/FTPS by default and supports its CLI through `BVBRC_DOWNLOAD_METHOD=cli`.

| Step | Entry point or file |
| --- | --- |
| Prepare and check a cohort | scripts/run_mainline_download_task.py |
| Analyse QC-passing isolates and write the mechanism tables | scripts/run_species_drug_arg_handoff_pipeline.py |
| Construct a test set with an entire sequence type or source held out | scripts/make_group_holdout_split.py |
| Fit the Python model or score a new presence matrix | scripts/train_drug_logistic.py, scripts/predict_drug_logistic_model.py |
| Regenerate the tables for all three cohorts from existing outputs | scripts/regen_three_task_handoffs.py |

The trainer matches unique isolate IDs across the feature matrix and split table. The inner folds used for model fitting and the outer folds used to select the decision threshold accept separate grouping columns. Fixed-model prediction records a reason for each no-call. The `--sparse-zero` option applies to matrices whose feature dictionary defines omitted columns as measured absences. A matrix with no matching features receives no-calls for all isolates.

The BLAST runner records checksums for the inputs and completed results. The `--skip-blast` option verifies those records before reuse. Older results without a completion record require one fresh run. Local presentation-derived inputs can be supplied with `--ppt-md`.
