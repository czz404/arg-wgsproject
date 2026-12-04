#!/usr/bin/env python3
"""Run or write commands for MLST grouped repeated-CV model training.

By default this script writes a command plan and does not train models.  Pass
``--run`` to execute the pending commands locally.  Exploratory folds are
excluded unless ``--include-exploratory`` is set.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

import pandas as pd


MODEL_SPECS = {
    "ARG-only": "ipm_arg_presence.tsv",
    "ARG+ISARG_aggregated": "features/ipm_reduced_arg_plus_is_arg_pair_aggregated_is_argfamily_presence.tsv",
}


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def model_slug(model_id: str) -> str:
    return (
        model_id.lower()
        .replace("+", "_plus_")
        .replace("-", "_")
        .replace(" ", "_")
        .replace("__", "_")
    )


def quote_command(parts: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in parts)


def build_commands(
    repo_root: Path,
    output_root: Path,
    split_summary: pd.DataFrame,
    cv_name: str,
    threshold_strategy: str,
    include_exploratory: bool,
) -> pd.DataFrame:
    rows = []
    for fold in split_summary.itertuples(index=False):
        exploratory = str(getattr(fold, "test_exploratory")).lower() == "true"
        if exploratory and not include_exploratory:
            continue
        repeat = int(getattr(fold, "repeat"))
        fold_index = int(getattr(fold, "fold"))
        split_tsv = Path(str(getattr(fold, "split_tsv")))
        if not split_tsv.is_absolute():
            split_tsv = repo_root / split_tsv
        for model_id, presence_relpath in MODEL_SPECS.items():
            outdir = (
                output_root
                / "models"
                / cv_name
                / f"repeat{repeat:02d}_fold{fold_index:02d}_{model_slug(model_id)}_{threshold_strategy}"
            )
            metrics_path = outdir / "metrics.tsv"
            command = [
                "python3",
                "scripts/train_drug_logistic.py",
                "--presence-tsv",
                str(output_root / presence_relpath),
                "--split-tsv",
                str(split_tsv),
                "--outdir",
                str(outdir),
                "--label-column",
                "imipenem",
                "--select-threshold-oof",
                "--threshold-strategy",
                threshold_strategy,
            ]
            rows.append(
                {
                    "repeat": repeat,
                    "fold": fold_index,
                    "model_id": model_id,
                    "test_n": int(getattr(fold, "test_n")),
                    "test_R": int(getattr(fold, "test_R")),
                    "test_S": int(getattr(fold, "test_S")),
                    "test_exploratory": exploratory,
                    "split_tsv": str(split_tsv),
                    "outdir": str(outdir),
                    "metrics_tsv": str(metrics_path),
                    "status": "done" if metrics_path.exists() else "pending",
                    "command": quote_command(command),
                }
            )
    return pd.DataFrame(rows)


def aggregate_existing_metrics(plan: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in plan.itertuples(index=False):
        metrics_path = Path(str(row.metrics_tsv))
        if not metrics_path.exists():
            continue
        metrics = read_tsv(metrics_path)
        test = metrics[metrics["split"] == "test"].copy()
        if test.empty:
            continue
        record = test.iloc[0].to_dict()
        record.update(
            {
                "repeat": row.repeat,
                "fold": row.fold,
                "model_id": row.model_id,
                "test_R": row.test_R,
                "test_S": row.test_S,
                "test_exploratory": row.test_exploratory,
                "metrics_tsv": str(metrics_path),
            }
        )
        rows.append(record)
    return pd.DataFrame(rows)


def write_shell_script(plan: pd.DataFrame, path: Path, repo_root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"cd {shlex.quote(str(repo_root))}",
        "",
    ]
    lines.extend(plan.loc[plan["status"] == "pending", "command"].tolist())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.chmod(0o755)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output-root", default="output/ipm_minimal")
    parser.add_argument(
        "--split-summary",
        default="output/ipm_minimal/splits/mlst_grouped_repeated_cv_seed42_5x5/summary.tsv",
    )
    parser.add_argument("--cv-name", default="mlst_grouped_repeated_cv_seed42_5x5")
    parser.add_argument(
        "--threshold-strategy",
        choices=["vme_first", "balanced", "me_constrained", "max_balanced_accuracy"],
        default="balanced",
    )
    parser.add_argument("--include-exploratory", action="store_true")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--outdir", default="output/ipm_minimal/analysis/mlst_grouped_repeated_cv_plan_2026-05-05")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    repo_root = Path(args.repo_root).resolve()
    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    split_summary_path = Path(args.split_summary)
    if not split_summary_path.is_absolute():
        split_summary_path = repo_root / split_summary_path
    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = repo_root / outdir

    summary = read_tsv(split_summary_path)
    plan = build_commands(
        repo_root=repo_root,
        output_root=output_root,
        split_summary=summary,
        cv_name=args.cv_name,
        threshold_strategy=args.threshold_strategy,
        include_exploratory=args.include_exploratory,
    )
    if not args.force:
        run_plan = plan[plan["status"] == "pending"].copy()
    else:
        run_plan = plan.copy()

    write_tsv(plan, outdir / "command_plan.tsv")
    write_shell_script(plan, outdir / "run_pending_non_exploratory.sh", repo_root)
    existing_metrics = aggregate_existing_metrics(plan)
    if not existing_metrics.empty:
        write_tsv(existing_metrics, outdir / "existing_test_metrics.tsv")

    if args.run:
        for row in run_plan.itertuples(index=False):
            print(row.command)
            subprocess.run(row.command, shell=True, cwd=repo_root, check=True)

    print(f"Plan rows: {len(plan)}")
    print(f"Pending rows: {int((plan['status'] == 'pending').sum())}")
    print(f"Exploratory included: {args.include_exploratory}")
    print(f"Wrote: {outdir / 'command_plan.tsv'}")
    print(f"Wrote: {outdir / 'run_pending_non_exploratory.sh'}")


if __name__ == "__main__":
    main()
