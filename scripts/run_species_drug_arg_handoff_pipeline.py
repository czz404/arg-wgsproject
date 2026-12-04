#!/usr/bin/env python3
"""Run the generic species-drug ARG handoff pipeline after download/QC.

Input contract:

- ``qc_basic.tsv`` with ``strain_id``, ``assembly_path``, ``pass_basic_qc``,
  ``model_label`` or another R/S label column, and preferably ``mlst``.
- CARD ARG BLAST database already built on the server.
- CARD ``aro_index.tsv`` and ARG reference manifest from the same CARD build.

This script intentionally starts after metadata/download/QC.  Cohort selection
remains species-specific and should be reviewed before this modeling stage.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from wgs_project_paths import DEFAULT_ARG_DB_PREFIX, DEFAULT_ARG_MANIFEST, DEFAULT_CARD_ARO_INDEX, DEFAULT_CARD_SOURCE_FASTA


REPO_DIR = Path(__file__).resolve().parents[1]


def run(cmd: list[str], dry_run: bool, log_path: Path | None = None) -> None:
    rendered = shlex.join(cmd)
    print(f"$ {rendered}", flush=True)
    if dry_run:
        return
    if log_path is None:
        subprocess.run(cmd, cwd=str(REPO_DIR), check=True)
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"$ {rendered}\n")
        log.flush()
        subprocess.run(cmd, cwd=str(REPO_DIR), check=True, stdout=log, stderr=subprocess.STDOUT)


def blast_database_exists(prefix: Path) -> bool:
    """Check for common nucleotide BLAST database sidecar files."""
    suffix_groups = [(".nhr", ".nin", ".nsq"), (".ndb", ".ntf", ".nto")]
    return any(all((prefix.parent / f"{prefix.name}{suffix}").exists() for suffix in group) for group in suffix_groups)


def arg_reference_build_command() -> str:
    command = [
        "python3",
        "scripts/build_arg_reference.py",
        "--source-fasta",
        str(DEFAULT_CARD_SOURCE_FASTA),
        "--out-fasta",
        str(DEFAULT_ARG_DB_PREFIX.with_suffix(".fa")),
        "--manifest",
        str(DEFAULT_ARG_MANIFEST),
        "--makeblastdb-prefix",
        str(DEFAULT_ARG_DB_PREFIX),
    ]
    return shlex.join(command)


def preflight(args: argparse.Namespace, group_column: str) -> None:
    issues: list[str] = []

    qc_tsv = Path(args.qc_tsv)
    if not qc_tsv.exists():
        issues.append(f"QC TSV does not exist: {qc_tsv}")

    outdir = Path(args.outdir)
    if not outdir.parent.exists():
        issues.append(f"Output parent directory does not exist: {outdir.parent}")

    arg_manifest = Path(args.arg_manifest)
    if not arg_manifest.exists():
        issues.append(f"ARG manifest does not exist: {arg_manifest}")

    aro_index = Path(args.aro_index)
    if not aro_index.exists():
        issues.append(f"CARD aro_index.tsv does not exist: {aro_index}")

    blast_db = Path(args.blast_db)
    if not blast_database_exists(blast_db):
        issues.append(
            "ARG BLAST database sidecar files do not exist for prefix: "
            f"{blast_db}\n"
            "Build the task-independent CARD ARG reference first, for example:\n"
            f"  {arg_reference_build_command()}"
        )

    if args.label_column.strip() == "":
        issues.append("--label-column must not be empty")

    if group_column and group_column == args.label_column:
        issues.append("--group-column should not be the same as --label-column")

    if issues:
        joined = "\n\n".join(f"- {issue}" for issue in issues)
        raise SystemExit(f"Preflight failed before running the ARG handoff pipeline:\n{joined}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--species", required=True)
    parser.add_argument("--drug", required=True)
    parser.add_argument("--drug-scope", required=True)
    parser.add_argument("--drug-scope-note", required=True)
    parser.add_argument("--priority-genes", default="")
    parser.add_argument("--qc-tsv", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--blast-db", required=True)
    parser.add_argument("--arg-manifest", required=True)
    parser.add_argument("--aro-index", required=True)
    parser.add_argument("--label-column", default="model_label")
    parser.add_argument(
        "--group-column",
        default="mlst",
        help="Group column for inner CV, usually mlst. Use none/NA/empty to disable grouped CV.",
    )
    parser.add_argument("--threshold-group-column", help="Optional grouping column for outer threshold-selection folds.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--min-identity", type=float, default=90.0)
    parser.add_argument("--min-subject-coverage", type=float, default=60.0)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument(
        "--threshold-strategy",
        default="me_constrained",
        choices=["vme_first", "balanced", "me_constrained", "max_balanced_accuracy"],
        help=(
            "OOF threshold selection strategy. me_constrained is the safer default for "
            "handoff drafts because it avoids the very low-threshold/high-ME behavior "
            "seen when only VME is prioritized."
        ),
    )
    parser.add_argument("--threshold-vme-max", type=float, default=0.05)
    parser.add_argument("--threshold-balanced-vme-max", type=float, default=0.10)
    parser.add_argument("--threshold-me-max", type=float, default=0.10)
    parser.add_argument("--skip-blast", action="store_true")
    parser.add_argument("--overwrite-blast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    features_dir = outdir / "features"
    models_dir = outdir / "models" / "logistic_arg_only"
    handoff_dir = outdir / "handoff"
    blast_dir = outdir / "blast_arg"
    logs_dir = outdir / "logs"
    split_tsv = outdir / "drug_split.tsv"
    presence_tsv = features_dir / "arg_presence.tsv"
    coefficients_annotated = models_dir / "coefficients_annotated.tsv"

    if not args.dry_run:
        for path in [features_dir, models_dir, handoff_dir, blast_dir, logs_dir]:
            path.mkdir(parents=True, exist_ok=True)

    group_column = "" if str(args.group_column).strip().lower() in {"", "none", "na", "null"} else args.group_column
    preflight(args, group_column)

    run_info = {
        "task_id": args.task_id,
        "species": args.species,
        "drug": args.drug,
        "drug_scope": args.drug_scope,
        "drug_scope_note": args.drug_scope_note,
        "priority_genes": args.priority_genes,
        "qc_tsv": args.qc_tsv,
        "outdir": str(outdir),
        "blast_db": args.blast_db,
        "arg_manifest": args.arg_manifest,
        "aro_index": args.aro_index,
        "label_column": args.label_column,
        "group_column": group_column,
        "threshold_group_column": args.threshold_group_column,
        "test_split_strategy": "within_phenotype_and_mlst",
        "threshold_strategy": args.threshold_strategy,
        "threshold_vme_max": args.threshold_vme_max,
        "threshold_balanced_vme_max": args.threshold_balanced_vme_max,
        "threshold_me_max": args.threshold_me_max,
    }
    if not args.dry_run:
        (outdir / "species_drug_arg_handoff_run_info.json").write_text(
            json.dumps(run_info, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    run(
        [
            sys.executable,
            "scripts/split_drug_by_mlst.py",
            "--qc-tsv",
            args.qc_tsv,
            "--out",
            str(split_tsv),
            "--label-column",
            args.label_column,
            "--seed",
            str(args.seed),
            "--test-ratio",
            str(args.test_ratio),
        ],
        args.dry_run,
        logs_dir / "01_split.log",
    )

    blast_cmd = [
        sys.executable,
        "scripts/run_arg_blast.py",
        "--input-tsv",
        str(split_tsv),
        "--blast-db",
        args.blast_db,
        "--outdir",
        str(blast_dir),
        "--threads",
        str(args.threads),
    ]
    if args.overwrite_blast:
        blast_cmd.append("--overwrite")
    if args.skip_blast:
        blast_cmd.append("--reuse-only")
    run(blast_cmd, args.dry_run, logs_dir / "02_arg_blast.log")

    run(
        [
            sys.executable,
            "scripts/blast_to_presence_matrix.py",
            "--metadata",
            str(split_tsv),
            "--blast-dir",
            str(blast_dir),
            "--out",
            str(presence_tsv),
            "--label-column",
            args.label_column,
            "--min-identity",
            str(args.min_identity),
            "--min-subject-coverage",
            str(args.min_subject_coverage),
        ],
        args.dry_run,
        logs_dir / "03_presence_matrix.log",
    )

    train_cmd = [
            sys.executable,
            "scripts/train_drug_logistic.py",
            "--presence-tsv",
            str(presence_tsv),
            "--split-tsv",
            str(split_tsv),
            "--outdir",
            str(models_dir),
            "--label-column",
            args.label_column,
            "--seed",
            str(args.seed),
            "--cv-folds",
            str(args.cv_folds),
            "--select-threshold-oof",
            "--threshold-strategy",
            args.threshold_strategy,
            "--threshold-vme-max",
            str(args.threshold_vme_max),
            "--threshold-balanced-vme-max",
            str(args.threshold_balanced_vme_max),
            "--threshold-me-max",
            str(args.threshold_me_max),
        ]
    if group_column:
        train_cmd.extend(["--group-column", group_column])
    if args.threshold_group_column:
        train_cmd.extend(["--threshold-group-column", args.threshold_group_column])
    run(
        train_cmd,
        args.dry_run,
        logs_dir / "04_train.log",
    )

    run(
        [
            sys.executable,
            "scripts/annotate_arg_coefficients.py",
            "--coefficients",
            str(models_dir / "coefficients.tsv"),
            "--presence-tsv",
            str(presence_tsv),
            "--label-column",
            args.label_column,
            "--manifest",
            args.arg_manifest,
            "--aro-index",
            args.aro_index,
            "--out",
            str(coefficients_annotated),
            "--family-summary-out",
            str(models_dir / "family_summary.tsv"),
            "--error-samples",
            str(models_dir / "error_samples.tsv"),
            "--error-feature-out",
            str(models_dir / "error_sample_top_features.tsv"),
        ],
        args.dry_run,
        logs_dir / "05_annotate_coefficients.log",
    )

    run(
        [
            sys.executable,
            "scripts/build_species_drug_arg_handoff.py",
            "--coefficients-annotated",
            str(coefficients_annotated),
            "--presence-tsv",
            str(presence_tsv),
            "--metrics",
            str(models_dir / "metrics.tsv"),
            "--threshold-metrics",
            str(models_dir / "metrics_by_threshold_strategy.tsv"),
            "--outdir",
            str(handoff_dir),
            "--task-id",
            args.task_id,
            "--species",
            args.species,
            "--drug",
            args.drug,
            "--drug-scope",
            args.drug_scope,
            "--drug-scope-note",
            args.drug_scope_note,
            "--label-column",
            args.label_column,
            "--priority-genes",
            args.priority_genes,
        ],
        args.dry_run,
        logs_dir / "06_build_handoff.log",
    )

    print(f"Done: {args.task_id}")
    print(f"Split: {split_tsv}")
    print(f"Presence matrix: {presence_tsv}")
    print(f"Model dir: {models_dir}")
    print(f"Handoff dir: {handoff_dir}")


if __name__ == "__main__":
    main()
