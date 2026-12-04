#!/usr/bin/env python3
"""Evaluate dual-cutoff reporting rules on existing prediction files.

The script reads existing prediction TSVs and applies:

``score <= S_cutoff`` -> report susceptible
``score >= R_cutoff`` -> report resistant
otherwise -> not predicted / low confidence

It does not fit models.  By default it only evaluates a grid supplied by the
user; if train/OOF predictions are provided, the same grid can be summarized on
selection data and then reported on holdouts without using holdout labels to
choose thresholds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


FOCUS_MODELS = ["ARG-only", "ARG+ISARG_aggregated"]


def parse_named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Expected name=/path/to/predictions.tsv format.")
    name, path = value.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("Name must not be empty.")
    return name, Path(path)


def parse_eval_spec(value: str) -> tuple[str, str, Path]:
    parts = value.split("=", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("Expected eval_name=model_id=/path/to/predictions.tsv format.")
    eval_name, model_id, path = (part.strip() for part in parts)
    if not eval_name or not model_id:
        raise argparse.ArgumentTypeError("Evaluation name and model id must not be empty.")
    return eval_name, model_id, Path(path)


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def write_tsv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False)


def cutoff_grid(s_values: list[float], r_values: list[float]) -> pd.DataFrame:
    rows = []
    for s_cutoff in sorted(set(s_values)):
        for r_cutoff in sorted(set(r_values)):
            if s_cutoff >= r_cutoff:
                continue
            rows.append({"S_cutoff": s_cutoff, "R_cutoff": r_cutoff})
    if not rows:
        raise ValueError("No valid dual cutoffs. Require S_cutoff < R_cutoff.")
    return pd.DataFrame(rows)


def load_predictions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing prediction file: {path}")
    table = read_tsv(path)
    required = {"strain_id", "label", "score"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    out = table.copy()
    out["label_int"] = pd.to_numeric(out["label"], errors="coerce").astype("Int64")
    out["score_float"] = pd.to_numeric(out["score"], errors="coerce")
    out = out[out["label_int"].isin([0, 1]) & out["score_float"].notna()].copy()
    out["label_int"] = out["label_int"].astype(int)
    return out


def auc_rank(labels: pd.Series, scores: pd.Series) -> float:
    positives = int((labels == 1).sum())
    negatives = int((labels == 0).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = scores.rank(method="average")
    positive_rank_sum = float(ranks[labels == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return float("nan")
    return numerator / denominator


def metric_row(
    eval_name: str,
    model_id: str,
    predictions: pd.DataFrame,
    s_cutoff: float,
    r_cutoff: float,
    exploratory_min_class: int,
) -> dict[str, object]:
    labels = predictions["label_int"]
    scores = predictions["score_float"]
    calls = pd.Series("not_predicted", index=predictions.index)
    calls[scores <= s_cutoff] = "S"
    calls[scores >= r_cutoff] = "R"
    reported = calls != "not_predicted"

    tp = int(((labels == 1) & (calls == "R")).sum())
    tn = int(((labels == 0) & (calls == "S")).sum())
    fp = int(((labels == 0) & (calls == "R")).sum())
    fn = int(((labels == 1) & (calls == "S")).sum())
    not_predicted_r = int(((labels == 1) & ~reported).sum())
    not_predicted_s = int(((labels == 0) & ~reported).sum())
    total_r = int((labels == 1).sum())
    total_s = int((labels == 0).sum())
    reported_r = int(((labels == 1) & reported).sum())
    reported_s = int(((labels == 0) & reported).sum())
    reported_n = int(reported.sum())
    total_n = int(len(predictions))
    reported_sensitivity = safe_div(tp, tp + fn)
    reported_specificity = safe_div(tn, tn + fp)
    return {
        "eval_name": eval_name,
        "model_id": model_id,
        "S_cutoff": s_cutoff,
        "R_cutoff": r_cutoff,
        "n": total_n,
        "R": total_r,
        "S": total_s,
        "exploratory": bool(total_r < exploratory_min_class or total_s < exploratory_min_class),
        "auc": auc_rank(labels, scores),
        "reported_n": reported_n,
        "reported_R": reported_r,
        "reported_S": reported_s,
        "not_predicted_n": total_n - reported_n,
        "not_predicted_R": not_predicted_r,
        "not_predicted_S": not_predicted_s,
        "reportable_rate": safe_div(reported_n, total_n),
        "not_predicted_rate": safe_div(total_n - reported_n, total_n),
        "reported_accuracy": safe_div(tp + tn, tp + tn + fp + fn),
        "reported_balanced_accuracy": (reported_sensitivity + reported_specificity) / 2,
        "reported_sensitivity": reported_sensitivity,
        "reported_specificity": reported_specificity,
        "reported_me": safe_div(fp, fp + tn),
        "reported_vme": safe_div(fn, fn + tp),
        "overall_fp": fp,
        "overall_fn": fn,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def evaluate_grid(
    eval_name: str,
    model_id: str,
    predictions: pd.DataFrame,
    grid: pd.DataFrame,
    exploratory_min_class: int,
) -> pd.DataFrame:
    rows = [
        metric_row(
            eval_name,
            model_id,
            predictions,
            float(row.S_cutoff),
            float(row.R_cutoff),
            exploratory_min_class,
        )
        for row in grid.itertuples(index=False)
    ]
    return pd.DataFrame(rows)


def choose_selection_rows(
    metrics: pd.DataFrame,
    min_reportable_rate: float,
    max_reported_me: float,
    max_reported_vme: float,
) -> pd.DataFrame:
    rows = []
    for (eval_name, model_id), group in metrics.groupby(["eval_name", "model_id"], dropna=False):
        ranked = group.copy()
        eligible = ranked[
            (ranked["reportable_rate"] >= min_reportable_rate)
            & (ranked["reported_me"] <= max_reported_me)
            & (ranked["reported_vme"] <= max_reported_vme)
        ].copy()
        if eligible.empty:
            ranked["_selection_reason"] = (
                "no cutoff met reportable_rate/ME/VME constraints; selected lowest reported VME then ME"
            )
            ranked = ranked.sort_values(
                ["reported_vme", "reported_me", "reportable_rate", "reported_balanced_accuracy"],
                ascending=[True, True, False, False],
            )
        else:
            eligible["_selection_reason"] = "met reportable_rate/ME/VME constraints"
            ranked = eligible.sort_values(
                ["reported_vme", "reported_me", "reportable_rate", "reported_balanced_accuracy"],
                ascending=[True, True, False, False],
            )
        row = ranked.iloc[0].to_dict()
        row["selection_eval_name"] = eval_name
        row["selection_model_id"] = model_id
        row["selection_reason"] = row.pop("_selection_reason")
        rows.append(row)
    return pd.DataFrame(rows)


def apply_selected_cutoffs(
    eval_predictions: dict[tuple[str, str], pd.DataFrame],
    selected: pd.DataFrame,
    exploratory_min_class: int,
) -> pd.DataFrame:
    rows = []
    for selected_row in selected.itertuples(index=False):
        model_id = str(selected_row.selection_model_id)
        for (eval_name, eval_model_id), predictions in eval_predictions.items():
            if eval_model_id != model_id:
                continue
            row = metric_row(
                eval_name,
                model_id,
                predictions,
                float(selected_row.S_cutoff),
                float(selected_row.R_cutoff),
                exploratory_min_class,
            )
            row["selection_eval_name"] = selected_row.selection_eval_name
            row["selection_reason"] = selected_row.selection_reason
            rows.append(row)
    return pd.DataFrame(rows)


def best_per_eval(metrics: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        return pd.DataFrame()
    rows = []
    for (eval_name, model_id), group in metrics.groupby(["eval_name", "model_id"], dropna=False):
        ranked = group.sort_values(
            ["reported_vme", "reported_me", "reportable_rate", "reported_balanced_accuracy"],
            ascending=[True, True, False, False],
        )
        rows.append(ranked.iloc[0].to_dict())
    return pd.DataFrame(rows)


def markdown_table(df: pd.DataFrame, columns: list[str], max_rows: int = 30) -> str:
    if df.empty:
        return "No rows."
    display = df[columns].head(max_rows).copy()
    for column in display.columns:
        if pd.api.types.is_numeric_dtype(display[column]):
            if column in {
                "n",
                "R",
                "S",
                "reported_n",
                "reported_R",
                "reported_S",
                "not_predicted_n",
                "not_predicted_R",
                "not_predicted_S",
                "overall_fp",
                "overall_fn",
                "tp",
                "tn",
                "fp",
                "fn",
            }:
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
    grid_metrics: pd.DataFrame,
    selected: pd.DataFrame,
    selected_eval_metrics: pd.DataFrame,
    best: pd.DataFrame,
) -> None:
    focus_columns = [
        "eval_name",
        "model_id",
        "S_cutoff",
        "R_cutoff",
        "n",
        "R",
        "S",
        "reportable_rate",
        "not_predicted_rate",
        "reported_me",
        "reported_vme",
        "overall_fp",
        "overall_fn",
    ]
    lines = [
        "# Dual Cutoff Strategy",
        "",
        "Generated from existing prediction files only. No model was retrained.",
        "",
        "## Best Rows Per Evaluation",
        "",
        markdown_table(best, focus_columns, 40),
        "",
        "## Selection Rows",
        "",
    ]
    if selected.empty:
        lines.append("No selection rows were generated because no selection predictions were provided.")
    else:
        selection_columns = ["selection_eval_name", "selection_model_id", *focus_columns[2:], "selection_reason"]
        lines.append(markdown_table(selected, selection_columns, 20))
    lines.extend(["", "## Selected Cutoffs Applied To Evaluations", ""])
    if selected_eval_metrics.empty:
        lines.append("No selected-cutoff evaluation table was generated.")
    else:
        selected_columns = [
            "selection_eval_name",
            "eval_name",
            "model_id",
            "S_cutoff",
            "R_cutoff",
            "reportable_rate",
            "not_predicted_rate",
            "reported_me",
            "reported_vme",
            "overall_fp",
            "overall_fn",
        ]
        lines.append(markdown_table(selected_eval_metrics, selected_columns, 60))
    lines.extend(
        [
            "",
            "## Interpretation Guardrails",
            "",
            "- Dual-cutoff rows report errors among reported calls only; not-predicted samples are explicitly counted.",
            "- Holdout labels should not be used to choose final cutoffs. Use selection/OOF rows when available.",
            "- Low VME with high not-predicted rate is not equivalent to a deployable classifier; reportable rate must be shown.",
            f"- Full grid rows: {len(grid_metrics)}.",
        ]
    )
    (outdir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", action="append", default=[], type=parse_eval_spec)
    parser.add_argument("--selection", action="append", default=[], type=parse_named_path)
    parser.add_argument("--outdir", default="output/ipm_minimal/analysis/dual_cutoff_strategy_2026-05-09")
    parser.add_argument("--s-cutoffs", nargs="+", type=float, default=[0.2, 0.3, 0.4, 0.5])
    parser.add_argument("--r-cutoffs", nargs="+", type=float, default=[0.7, 0.8, 0.9, 0.95])
    parser.add_argument("--exploratory-min-class", type=int, default=10)
    parser.add_argument("--min-reportable-rate", type=float, default=0.70)
    parser.add_argument("--max-reported-me", type=float, default=0.10)
    parser.add_argument("--max-reported-vme", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    grid = cutoff_grid(args.s_cutoffs, args.r_cutoffs)
    write_tsv(grid, outdir / "dual_cutoff_grid.tsv")

    eval_predictions: dict[tuple[str, str], pd.DataFrame] = {}
    for eval_name, model_id, path in args.eval:
        eval_predictions[(eval_name, model_id)] = load_predictions(path)

    grid_tables = [
        evaluate_grid(eval_name, model_id, predictions, grid, args.exploratory_min_class)
        for (eval_name, model_id), predictions in eval_predictions.items()
    ]
    grid_metrics = pd.concat(grid_tables, ignore_index=True) if grid_tables else pd.DataFrame()

    selection_tables = []
    for model_id, path in args.selection:
        predictions = load_predictions(path)
        selection_tables.append(evaluate_grid("selection", model_id, predictions, grid, args.exploratory_min_class))
    selection_metrics = pd.concat(selection_tables, ignore_index=True) if selection_tables else pd.DataFrame()
    selected = (
        choose_selection_rows(
            selection_metrics,
            args.min_reportable_rate,
            args.max_reported_me,
            args.max_reported_vme,
        )
        if not selection_metrics.empty
        else pd.DataFrame()
    )
    selected_eval_metrics = (
        apply_selected_cutoffs(eval_predictions, selected, args.exploratory_min_class)
        if not selected.empty and eval_predictions
        else pd.DataFrame()
    )
    best = best_per_eval(grid_metrics)

    write_tsv(grid_metrics, outdir / "dual_cutoff_eval_metrics.tsv")
    write_tsv(selection_metrics, outdir / "dual_cutoff_selection_grid.tsv")
    write_tsv(selected, outdir / "dual_cutoff_selected_from_selection.tsv")
    write_tsv(selected_eval_metrics, outdir / "dual_cutoff_selected_eval_metrics.tsv")
    write_tsv(best, outdir / "dual_cutoff_best_by_eval.tsv")
    write_report(outdir, grid_metrics, selected, selected_eval_metrics, best)

    if not best.empty:
        print(best[["eval_name", "model_id", "S_cutoff", "R_cutoff", "reportable_rate", "reported_me", "reported_vme", "overall_fp", "overall_fn"]].to_string(index=False))
    print(f"Output: {outdir}")


if __name__ == "__main__":
    main()
