#!/usr/bin/env python3
"""Run configured WGS mainline download/QC tasks.

This is the common entrypoint for the bacterial mainline task config.  New
species should be added to configs/mainline_bacteria_download_tasks.json once a
metadata source can produce the standard selected_drug/download-list contract.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from wgs_project_paths import REPO_DIR, SERVER_ROOT

DEFAULT_CONFIG = REPO_DIR / "configs" / "mainline_bacteria_download_tasks.json"


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        config = json.load(fh)
    if "tasks" not in config or not isinstance(config["tasks"], list):
        raise ValueError(f"Config has no task list: {path}")
    return config


def task_lookup(tasks: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for task in tasks:
        for key in ("task_id", "execution_task_id"):
            value = str(task.get(key, "")).strip()
            if value:
                lookup[value] = task
    return lookup


def render(value: str, task: dict[str, Any]) -> str:
    context = {
        "wgs_root": str(SERVER_ROOT),
        "task_id": task.get("task_id", ""),
        "execution_task_id": task.get("execution_task_id", ""),
        "species_latin": task.get("species_latin", ""),
        "drug_scope": task.get("drug_scope", ""),
        "model_drug": task.get("model_drug", ""),
    }
    return value.format(**context)


def resolve_path(value: str | None, task: dict[str, Any]) -> Path | None:
    if not value:
        return None
    rendered = render(value, task)
    if rendered.startswith("repo://"):
        return REPO_DIR / rendered.removeprefix("repo://")
    path = Path(rendered)
    if path.is_absolute():
        return path
    return REPO_DIR / path


def path_config(task: dict[str, Any], key: str, default: str) -> Path:
    paths = task.get("paths", {})
    return resolve_path(paths.get(key, default), task) or resolve_path(default, task)  # type: ignore[return-value]


def file_has_rows(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    return any(line.strip() for line in path.read_text(encoding="utf-8").splitlines())


def run(cmd: list[str], dry_run: bool) -> None:
    print(f"$ {shlex.join(cmd)}", flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=str(REPO_DIR), check=True)


def copy_metadata_file(src: Path, dst: Path, force: bool, dry_run: bool) -> None:
    if dst.exists() and not force:
        print(f"Keeping existing metadata file: {dst}", flush=True)
        return
    if not src.exists():
        raise FileNotFoundError(f"Metadata source file does not exist: {src}")
    print(f"Copy metadata: {src} -> {dst}", flush=True)
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def prepare_metadata(task: dict[str, Any], outdir: Path, args: argparse.Namespace) -> None:
    if args.skip_prepare:
        print("Skipping prepare step", flush=True)
        return

    metadata = task.get("metadata", {})
    metadata_type = metadata.get("type", "todo")
    summary_path = outdir / "summary.json"
    metadata_tsv = path_config(task, "metadata_tsv", "{wgs_root}/output/{execution_task_id}/selected_drug.dedup.tsv")
    ncbi_list = path_config(task, "ncbi_accessions", "{wgs_root}/output/{execution_task_id}/ncbi_accessions.unique.txt")
    bvbrc_list = path_config(task, "bvbrc_genome_ids", "{wgs_root}/output/{execution_task_id}/bvbrc_genome_ids.unique.txt")

    if metadata_type == "jcm_supplement_drug_cohort":
        if summary_path.exists() and metadata_tsv.exists() and not args.force_prepare:
            print(f"Prepare outputs already exist; use --force-prepare to rebuild: {outdir}", flush=True)
            return
        source_path = resolve_path(metadata.get("source_path"), task)
        if source_path is None:
            raise ValueError(f"Missing metadata.source_path for {task['task_id']}")
        cmd = [
            sys.executable,
            "scripts/prepare_drug_cohort.py",
            "--xlsx",
            str(source_path),
            "--drug",
            str(metadata.get("drug", task.get("model_drug", ""))),
            "--target-size",
            str(metadata.get("target_size", 500)),
            "--outdir",
            str(outdir),
        ]
        run(cmd, args.dry_run)
        return

    if metadata_type == "saureus_spectrum_table_s1":
        download_summary_path = outdir / "download_input_summary.json"
        if download_summary_path.exists() and metadata_tsv.exists() and not args.force_prepare:
            print(f"Prepare outputs already exist; use --force-prepare to rebuild: {outdir}", flush=True)
            return
        source_path = resolve_path(metadata.get("source_path"), task)
        if source_path is None:
            raise ValueError(f"Missing metadata.source_path for {task['task_id']}")
        primary_drug = str(metadata.get("primary_drug", task.get("model_drug", "cefoxitin")))
        manual_tsv = outdir / "selected_drug.manual.tsv"
        audit_dir = outdir / "metadata_audit"
        run(
            [
                sys.executable,
                "scripts/build_saureus_methicillin_manual_metadata_from_paper.py",
                "--xlsx",
                str(source_path),
                "--primary-drug",
                primary_drug,
                "--out-tsv",
                str(manual_tsv),
                "--audit-dir",
                str(audit_dir),
                "--task-id",
                str(task.get("execution_task_id") or task.get("task_id")),
                "--species",
                str(task.get("species_latin", "")),
                "--species-latin",
                str(task.get("species_latin", "")),
                "--drug-scope",
                str(task.get("drug_scope", "")),
            ],
            args.dry_run,
        )
        run(
            [
                sys.executable,
                "scripts/audit_manual_metadata_for_download.py",
                "--input-tsv",
                str(manual_tsv),
                "--expected-species-latin",
                str(task.get("species_latin", "")),
                "--min-label-count",
                str(metadata.get("min_label_count", 100)),
            ],
            args.dry_run,
        )
        run(
            [
                sys.executable,
                "scripts/prepare_manual_download_task_inputs.py",
                "--input-tsv",
                str(manual_tsv),
                "--outdir",
                str(outdir),
                "--task-id",
                str(task.get("execution_task_id") or task.get("task_id")),
                "--species",
                str(task.get("species_latin", "")),
                "--species-latin",
                str(task.get("species_latin", "")),
                "--drug-scope",
                str(task.get("drug_scope", "")),
                "--model-drug",
                primary_drug,
                "--min-label-count",
                str(metadata.get("min_label_count", 100)),
                "--require-species",
            ],
            args.dry_run,
        )
        return

    if metadata_type == "prepared_download_lists":
        source_dir = resolve_path(metadata.get("source_dir", ""), task)
        if source_dir is None:
            raise ValueError(f"Missing metadata.source_dir for {task['task_id']}")
        copy_metadata_file(source_dir / metadata.get("metadata_tsv", "selected_drug.dedup.tsv"), metadata_tsv, args.force_prepare, args.dry_run)
        copy_metadata_file(source_dir / metadata.get("ncbi_accessions", "ncbi_accessions.unique.txt"), ncbi_list, args.force_prepare, args.dry_run)
        copy_metadata_file(source_dir / metadata.get("bvbrc_genome_ids", "bvbrc_genome_ids.unique.txt"), bvbrc_list, args.force_prepare, args.dry_run)
        return

    raise ValueError(
        f"Task {task['task_id']} is not runnable: metadata.type={metadata_type}. "
        "Add a metadata source first."
    )


def write_run_info(task: dict[str, Any], outdir: Path, datadir: Path, config_path: Path, dry_run: bool) -> None:
    path = outdir / "mainline_runner.run_info.md"
    lines = [
        "# Mainline Runner Info",
        "",
        f"task_id: {task.get('task_id', '')}",
        f"execution_task_id: {task.get('execution_task_id', '')}",
        f"species: {task.get('species_zh', '')} / {task.get('species_latin', '')}",
        f"drug_scope: {task.get('drug_scope', '')}",
        f"model_drug: {task.get('model_drug', '')}",
        f"feature_mode: {task.get('feature_mode', '')}",
        f"config: {config_path}",
        f"repo: {REPO_DIR}",
        f"output_dir: {outdir}",
        f"data_dir: {datadir}",
        f"ncbi_api_key_present: {'yes' if os.environ.get('NCBI_API_KEY') else 'no'}",
        f"ncbi_email_present: {'yes' if os.environ.get('NCBI_EMAIL') else 'no'}",
    ]
    print(f"Write run info: {path}", flush=True)
    if not dry_run:
        outdir.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ncbi(task: dict[str, Any], config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.skip_ncbi:
        print("Skipping NCBI download", flush=True)
        return
    ncbi_list = path_config(task, "ncbi_accessions", "{wgs_root}/output/{execution_task_id}/ncbi_accessions.unique.txt")
    ncbi_dir = path_config(task, "ncbi_dir", "{wgs_root}/data/{execution_task_id}/assemblies/ncbi")
    if not file_has_rows(ncbi_list):
        print(f"No NCBI accession list with rows; skipping: {ncbi_list}", flush=True)
        return
    params = dict(config.get("defaults", {}).get("ncbi", {}))
    params.update(task.get("ncbi", {}))
    cmd = [
        sys.executable,
        "scripts/download_ncbi_assemblies.py",
        "--accessions",
        str(ncbi_list),
        "--outdir",
        str(ncbi_dir),
        "--retry-attempts",
        str(params.get("retry_attempts", 12)),
        "--retry-sleep",
        str(params.get("retry_sleep", 20)),
        "--retry-backoff",
        str(params.get("retry_backoff", 1.5)),
        "--download-timeout",
        str(params.get("download_timeout", 600)),
        "--sleep-between-accessions",
        str(params.get("sleep_between_accessions", 0.34)),
    ]
    if params.get("decompress", True):
        cmd.append("--decompress")
    if params.get("continue_on_failure", True):
        cmd.append("--continue-on-failure")
    if args.no_manifest_resume:
        cmd.append("--no-manifest-resume")
    run(cmd, args.dry_run)


def run_bvbrc(task: dict[str, Any], config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.skip_bvbrc:
        print("Skipping BV-BRC download", flush=True)
        return
    bvbrc_list = path_config(task, "bvbrc_genome_ids", "{wgs_root}/output/{execution_task_id}/bvbrc_genome_ids.unique.txt")
    bvbrc_dir = path_config(task, "bvbrc_dir", "{wgs_root}/data/{execution_task_id}/assemblies/bvbrc")
    if not file_has_rows(bvbrc_list):
        print(f"No BV-BRC genome id list with rows; skipping: {bvbrc_list}", flush=True)
        return
    params = dict(config.get("defaults", {}).get("bvbrc", {}))
    params.update(task.get("bvbrc", {}))
    cmd = [
        "bash",
        "scripts/download_bvbrc_assemblies.sh",
        str(bvbrc_list),
        str(bvbrc_dir),
        str(params.get("retry_attempts", 2)),
        str(params.get("retry_sleep", 30)),
        str(params.get("sleep_between_genomes", 2)),
        str(params.get("max_consecutive_forbidden", 3)),
        str(params.get("empty_retry_attempts", 1)),
    ]
    run(cmd, args.dry_run)


def run_qc(task: dict[str, Any], config: dict[str, Any], args: argparse.Namespace) -> None:
    if args.skip_qc:
        print("Skipping QC", flush=True)
        return
    if config.get("defaults", {}).get("qc", {}).get("enabled", True) is False:
        print("QC disabled by config defaults", flush=True)
        return
    metadata_tsv = path_config(task, "metadata_tsv", "{wgs_root}/output/{execution_task_id}/selected_drug.dedup.tsv")
    ncbi_dir = path_config(task, "ncbi_dir", "{wgs_root}/data/{execution_task_id}/assemblies/ncbi")
    bvbrc_dir = path_config(task, "bvbrc_dir", "{wgs_root}/data/{execution_task_id}/assemblies/bvbrc")
    qc_out = path_config(task, "qc_out", "{wgs_root}/output/{execution_task_id}/qc_basic.tsv")
    if not metadata_tsv.exists() and not args.dry_run:
        raise FileNotFoundError(f"QC metadata does not exist: {metadata_tsv}")
    cmd = [
        sys.executable,
        "scripts/qc_assemblies_basic.py",
        "--metadata",
        str(metadata_tsv),
        "--ncbi-dir",
        str(ncbi_dir),
        "--bvbrc-dir",
        str(bvbrc_dir),
        "--out",
        str(qc_out),
    ]
    run(cmd, args.dry_run)


def run_task(task: dict[str, Any], config: dict[str, Any], args: argparse.Namespace, config_path: Path) -> None:
    if not task.get("runnable_now", False) and not args.allow_not_runnable:
        raise ValueError(f"Task is marked runnable_now=false: {task['task_id']}")
    outdir = path_config(task, "outdir", "{wgs_root}/output/{execution_task_id}")
    datadir = path_config(task, "datadir", "{wgs_root}/data/{execution_task_id}")
    if not args.dry_run:
        outdir.mkdir(parents=True, exist_ok=True)
        datadir.mkdir(parents=True, exist_ok=True)
    write_run_info(task, outdir, datadir, config_path, args.dry_run)
    prepare_metadata(task, outdir, args)
    run_ncbi(task, config, args)
    run_bvbrc(task, config, args)
    run_qc(task, config, args)
    print(f"Done: {task['task_id']} -> {outdir} / {datadir}", flush=True)


def list_tasks(tasks: list[dict[str, Any]]) -> None:
    print("task_id\texecution_task_id\trunnable_now\tspecies\tdrug_scope\tmetadata_type")
    for task in tasks:
        print(
            "\t".join(
                [
                    str(task.get("task_id", "")),
                    str(task.get("execution_task_id", "")),
                    "yes" if task.get("runnable_now", False) else "no",
                    f"{task.get('species_zh', '')} / {task.get('species_latin', '')}",
                    str(task.get("drug_scope", "")),
                    str(task.get("metadata", {}).get("type", "")),
                ]
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--task", action="append", help="Task id or execution_task_id. Can be passed more than once.")
    parser.add_argument("--all-runnable", action="store_true", help="Run every task marked runnable_now=true.")
    parser.add_argument("--list", action="store_true", help="List configured tasks and exit.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    parser.add_argument("--allow-not-runnable", action="store_true", help="Allow running tasks marked runnable_now=false.")
    parser.add_argument("--force", action="store_true", help="Alias for --force-prepare.")
    parser.add_argument("--force-prepare", action="store_true", help="Rebuild/copy metadata files even if existing outputs are present.")
    parser.add_argument("--skip-prepare", action="store_true")
    parser.add_argument("--skip-ncbi", action="store_true")
    parser.add_argument("--skip-bvbrc", action="store_true")
    parser.add_argument("--skip-qc", action="store_true")
    parser.add_argument("--no-manifest-resume", action="store_true")
    args = parser.parse_args()
    if args.force:
        args.force_prepare = True

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = REPO_DIR / config_path
    config = load_config(config_path)
    tasks = config["tasks"]

    if args.list:
        list_tasks(tasks)
        return

    selected: list[dict[str, Any]]
    if args.all_runnable:
        selected = [task for task in tasks if task.get("runnable_now", False)]
    elif args.task:
        lookup = task_lookup(tasks)
        selected = []
        for task_id in args.task:
            if task_id not in lookup:
                raise KeyError(f"Unknown task: {task_id}")
            selected.append(lookup[task_id])
    else:
        raise SystemExit("Use --task <task_id>, --all-runnable, or --list.")

    seen: set[str] = set()
    for task in selected:
        task_id = str(task["task_id"])
        if task_id in seen:
            continue
        seen.add(task_id)
        run_task(task, config, args, config_path)


if __name__ == "__main__":
    main()
