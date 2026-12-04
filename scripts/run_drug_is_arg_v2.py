#!/usr/bin/env python3
"""Run the reduced IS-ARG model workflow for one drug.

This is the compact v2 driver for the WGS-side drug workflow.  It replaces the
long manual sequence of filter/train/compare commands with one reproducible
entry point that works for legacy IPM outputs and newer drug-generic outputs.

Example:

  python3 scripts/run_drug_is_arg_v2.py --run-dir output/ipm_minimal

OOF threshold smoke / comparison:

  python3 scripts/run_drug_is_arg_v2.py \
    --run-dir output/ipm_minimal \
    --threshold-mode oof \
    --feature-set arg_only \
    --feature-set isarg_freq5 \
    --feature-set isarg_aggregated \
    --threshold-strategy me_constrained \
    --skip-holdout
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


FEATURE_SET_ORDER = [
    "arg_only",
    "arg_plus_is",
    "isarg_freq5",
    "isarg_freq10",
    "isarg_aggregated",
    "target_isarg",
]
FEATURE_SET_LABELS = {
    "arg_only": "ARG-only",
    "arg_plus_is": "ARG+IS",
    "isarg_freq5": "ARG+ISARG_freq5",
    "isarg_freq10": "ARG+ISARG_freq10",
    "isarg_aggregated": "ARG+ISARG_aggregated",
    "target_isarg": "ARG+target_ISARG",
}


@dataclass(frozen=True)
class WorkflowPaths:
    run_dir: Path
    drug_code: str
    features_dir: Path
    models_dir: Path
    analysis_dir: Path
    arg_presence: Path
    random_split: Path
    holdout_split: Path
    pair_presence: Path
    pair_hits: Path
    reduced_prefix: Path


def infer_drug_code(run_dir: Path) -> str:
    name = run_dir.name.lower()
    for token in ["ipm", "caz", "cpm", "cip"]:
        if name.startswith(token) or f"_{token}_" in name or token in name.split("_"):
            return token
    raise ValueError(
        f"Could not infer drug code from run directory {run_dir}. "
        "Pass --drug-code explicitly."
    )


def build_paths(run_dir: Path, drug_code: str) -> WorkflowPaths:
    features_dir = run_dir / "features"
    return WorkflowPaths(
        run_dir=run_dir,
        drug_code=drug_code,
        features_dir=features_dir,
        models_dir=run_dir / "models",
        analysis_dir=run_dir / "analysis",
        arg_presence=run_dir / f"{drug_code}_arg_presence.tsv",
        random_split=run_dir / f"{drug_code}_split.tsv",
        holdout_split=run_dir / f"{drug_code}_leave_mlst2_split.tsv",
        pair_presence=features_dir / f"{drug_code}_is_arg_is_arg_pair_presence.tsv",
        pair_hits=features_dir / f"{drug_code}_is_arg_pair_hits.tsv",
        reduced_prefix=features_dir / f"{drug_code}_reduced",
    )


def require_files(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(missing))


def feature_matrix_path(paths: WorkflowPaths, feature_set: str) -> Path:
    prefix = paths.reduced_prefix.name
    if feature_set == "arg_only":
        return paths.arg_presence
    if feature_set == "arg_plus_is":
        return paths.features_dir / f"{paths.drug_code}_is_arg_arg_plus_is_presence.tsv"
    if feature_set == "isarg_freq5":
        return paths.features_dir / f"{prefix}_arg_plus_is_arg_pair_freq5_presence.tsv"
    if feature_set == "isarg_freq10":
        return paths.features_dir / f"{prefix}_arg_plus_is_arg_pair_freq10_presence.tsv"
    if feature_set == "isarg_aggregated":
        return paths.features_dir / f"{prefix}_arg_plus_is_arg_pair_aggregated_is_argfamily_presence.tsv"
    if feature_set == "target_isarg":
        return paths.features_dir / f"{prefix}_arg_plus_target_is_arg_presence.tsv"
    raise ValueError(f"Unknown feature set: {feature_set}")


def threshold_suffix(threshold_mode: str, threshold_strategy: str) -> str:
    suffix = ""
    if threshold_mode == "oof":
        suffix += "_oof"
    if threshold_strategy != "vme_first":
        suffix += f"_{threshold_strategy}"
    return suffix


def model_dir(paths: WorkflowPaths, feature_set: str, split_name: str, threshold_mode: str, threshold_strategy: str) -> Path:
    suffix = {
        "arg_only": "arg_threshold",
        "arg_plus_is": "arg_plus_is",
        "isarg_freq5": "arg_plus_isarg_freq5",
        "isarg_freq10": "arg_plus_isarg_freq10",
        "isarg_aggregated": "arg_plus_isarg_aggregated",
        "target_isarg": "arg_plus_target_isarg",
    }[feature_set]
    if split_name == "leave_mlst2":
        suffix += "_leave_mlst2"
    suffix += threshold_suffix(threshold_mode, threshold_strategy)
    return paths.models_dir / f"logistic_{paths.drug_code}_{suffix}"


def run_command(command: list[str], log_path: Path, dry_run: bool) -> None:
    print("$ " + " ".join(command))
    print(f"log: {log_path}")
    if dry_run:
        return
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_fh:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="")
            log_fh.write(line)
        rc = process.wait()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, command)


def train_model(
    python: str,
    paths: WorkflowPaths,
    feature_set: str,
    split_name: str,
    split_tsv: Path,
    label_column: str,
    threshold_mode: str,
    threshold_strategy: str,
    threshold_cv_folds: int,
    threshold_vme_max: float,
    threshold_balanced_vme_max: float,
    threshold_me_max: float,
    force: bool,
    dry_run: bool,
) -> Path:
    outdir = model_dir(paths, feature_set, split_name, threshold_mode, threshold_strategy)
    metrics_path = outdir / "metrics.tsv"
    if metrics_path.exists() and not force:
        print(f"skip existing model: {outdir}")
        return outdir

    presence_tsv = feature_matrix_path(paths, feature_set)
    require_files([presence_tsv, split_tsv])
    command = [
        python,
        "scripts/train_drug_logistic.py",
        "--presence-tsv",
        str(presence_tsv),
        "--split-tsv",
        str(split_tsv),
        "--outdir",
        str(outdir),
        "--label-column",
        label_column,
        "--threshold-strategy",
        threshold_strategy,
        "--threshold-vme-max",
        str(threshold_vme_max),
        "--threshold-balanced-vme-max",
        str(threshold_balanced_vme_max),
        "--threshold-me-max",
        str(threshold_me_max),
    ]
    if threshold_mode == "oof":
        command.extend(["--select-threshold-oof", "--threshold-cv-folds", str(threshold_cv_folds)])
    else:
        command.append("--select-threshold")

    log_name = f"train_{outdir.name}.log"
    run_command(command, paths.run_dir / log_name, dry_run)
    return outdir


def compare_models(
    python: str,
    paths: WorkflowPaths,
    feature_sets: list[str],
    split_name: str,
    threshold_mode: str,
    threshold_strategy: str,
    force: bool,
    dry_run: bool,
) -> None:
    suffix = "reduced_feature_model_metrics" if split_name == "random" else "reduced_leave_mlst2_model_metrics"
    suffix += threshold_suffix(threshold_mode, threshold_strategy)
    out_path = paths.analysis_dir / f"is_arg_{suffix}.tsv"
    if out_path.exists() and not force:
        print(f"skip existing comparison: {out_path}")
        return

    command = [python, "scripts/compare_feature_model_runs.py"]
    for feature_set in feature_sets:
        outdir = model_dir(paths, feature_set, split_name, threshold_mode, threshold_strategy)
        if not (outdir / "metrics.tsv").exists() and not dry_run:
            print(f"skip missing model in comparison: {outdir}")
            continue
        command.extend(["--model", f"{FEATURE_SET_LABELS[feature_set]}={outdir}"])
    command.extend(["--out", str(out_path)])
    if command.count("--model") == 0:
        raise ValueError(f"No model directories available for comparison: {split_name}")
    run_command(command, paths.analysis_dir / f"{out_path.stem}.log", dry_run)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, help="Drug output directory, e.g. output/ipm_minimal")
    parser.add_argument("--drug-code", default="auto", help="Short drug code used in file names, e.g. ipm/caz/cpm/cip.")
    parser.add_argument("--label-column", default="auto", help="R/S label column; auto handles model_label and legacy columns.")
    parser.add_argument("--python", default=sys.executable, help="Python executable for child scripts.")
    parser.add_argument(
        "--feature-set",
        action="append",
        choices=FEATURE_SET_ORDER,
        help="Feature set to train. Repeat to restrict. Default: all.",
    )
    parser.add_argument(
        "--threshold-mode",
        choices=["train", "oof"],
        default="train",
        help="train = fitted train scores; oof = train-internal OOF scores.",
    )
    parser.add_argument("--threshold-cv-folds", type=int, default=5)
    parser.add_argument(
        "--threshold-strategy",
        choices=["vme_first", "balanced", "me_constrained", "max_balanced_accuracy"],
        default="vme_first",
    )
    parser.add_argument("--threshold-vme-max", type=float, default=0.05)
    parser.add_argument("--threshold-balanced-vme-max", type=float, default=0.10)
    parser.add_argument("--threshold-me-max", type=float, default=0.10)
    parser.add_argument("--skip-reduce", action="store_true")
    parser.add_argument("--skip-random", action="store_true")
    parser.add_argument("--skip-holdout", action="store_true")
    parser.add_argument("--skip-compare", action="store_true")
    parser.add_argument("--force", action="store_true", help="Rerun outputs even if metrics/summary files already exist.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without running them.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    drug_code = infer_drug_code(run_dir) if args.drug_code == "auto" else args.drug_code
    paths = build_paths(run_dir, drug_code)
    feature_sets = args.feature_set or FEATURE_SET_ORDER

    require_files([paths.arg_presence, paths.random_split])
    if not args.skip_reduce:
        require_files([paths.pair_presence, paths.pair_hits])
        target_summary = paths.features_dir / f"{paths.reduced_prefix.name}_target_is_arg_summary.tsv"
        if target_summary.exists() and not args.force:
            print(f"skip existing reduced features: {paths.reduced_prefix}_*.tsv")
        else:
            command = [
                args.python,
                "scripts/filter_is_arg_features.py",
                "--pair-presence-tsv",
                str(paths.pair_presence),
                "--pair-hits-tsv",
                str(paths.pair_hits),
                "--arg-presence-tsv",
                str(paths.arg_presence),
                "--out-prefix",
                str(paths.reduced_prefix),
                "--label-column",
                args.label_column,
            ]
            run_command(command, paths.run_dir / "filter_is_arg_features.log", args.dry_run)

    if not args.skip_random:
        for feature_set in feature_sets:
            train_model(
                args.python,
                paths,
                feature_set,
                "random",
                paths.random_split,
                args.label_column,
                args.threshold_mode,
                args.threshold_strategy,
                args.threshold_cv_folds,
                args.threshold_vme_max,
                args.threshold_balanced_vme_max,
                args.threshold_me_max,
                args.force,
                args.dry_run,
            )
        if not args.skip_compare:
            compare_models(
                args.python,
                paths,
                feature_sets,
                "random",
                args.threshold_mode,
                args.threshold_strategy,
                args.force,
                args.dry_run,
            )

    if not args.skip_holdout:
        if not paths.holdout_split.exists():
            print(f"skip holdout; split not found: {paths.holdout_split}")
        else:
            for feature_set in feature_sets:
                train_model(
                    args.python,
                    paths,
                    feature_set,
                    "leave_mlst2",
                    paths.holdout_split,
                    args.label_column,
                    args.threshold_mode,
                    args.threshold_strategy,
                    args.threshold_cv_folds,
                    args.threshold_vme_max,
                    args.threshold_balanced_vme_max,
                    args.threshold_me_max,
                    args.force,
                    args.dry_run,
                )
            if not args.skip_compare:
                compare_models(
                    args.python,
                    paths,
                    feature_sets,
                    "leave_mlst2",
                    args.threshold_mode,
                    args.threshold_strategy,
                    args.force,
                    args.dry_run,
                )

    print("Workflow complete.")
    print(f"Run dir: {paths.run_dir}")
    print(f"Drug code: {paths.drug_code}")
    print(f"Threshold mode: {args.threshold_mode}")
    print(f"Threshold strategy: {args.threshold_strategy}")


if __name__ == "__main__":
    main()
