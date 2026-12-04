#!/usr/bin/env python3
"""Re-score Stage 1 test predictions at alternate thresholds (no retraining).

Used after a Stage 1 run to disentangle threshold-selection effects from
ranking effects. Reads each Stage 1 model dir's ``test_predictions.tsv``
and recomputes FP/FN/ME/VME at:
- the threshold the run actually selected (already in the run),
- a user-supplied "reference" threshold (e.g., a v2 baseline threshold),
- a dual-cutoff (S=0.20, R=0.70) reportability rule.

This is a diagnostic script. It does not change any model.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable

from wgs_project_paths import IPM_OUTPUT_DIR


DEFAULT_VIEW_TO_V2_THRESHOLD: dict[str, float] = {
    "random": 0.540,
    "ST2": 0.375,
    "PRJNA384060": 0.465,
    "PRJNA545079": 0.595,
}


def load_predictions(path: Path) -> list[tuple[int, float]]:
    rows: list[tuple[int, float]] = []
    with path.open() as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows.append((int(row["label"]), float(row["score"])))
    return rows


def metrics_at(rows: Iterable[tuple[int, float]], thr: float) -> tuple[int, int, int, int, float, float]:
    fp = fn = tp = tn = 0
    for label, score in rows:
        pred = 1 if score >= thr else 0
        if label == 1 and pred == 1:
            tp += 1
        elif label == 1 and pred == 0:
            fn += 1
        elif label == 0 and pred == 1:
            fp += 1
        else:
            tn += 1
    pos = tp + fn
    neg = tn + fp
    me = fp / neg if neg else 0.0
    vme = fn / pos if pos else 0.0
    return tp, tn, fp, fn, me, vme


def dual_cutoff(rows: list[tuple[int, float]], s: float, r: float) -> tuple[float, int, int, int, int, float, float]:
    reportable = [(l, sc) for l, sc in rows if sc <= s or sc >= r]
    rep_n = len(reportable)
    n = len(rows)
    rate = rep_n / n if n else 0.0
    fp = fn = tp = tn = 0
    for label, sc in reportable:
        pred = 1 if sc >= r else 0
        if label == 1 and pred == 1:
            tp += 1
        elif label == 1 and pred == 0:
            fn += 1
        elif label == 0 and pred == 1:
            fp += 1
        else:
            tn += 1
    pos = tp + fn
    neg = tn + fp
    me = fp / neg if neg else 0.0
    vme = fn / pos if pos else 0.0
    return rate, fp, fn, tp, tn, me, vme


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-root",
        default=str(IPM_OUTPUT_DIR / "models"),
        help="Directory containing Stage 1 model subdirectories.",
    )
    parser.add_argument(
        "--view-spec",
        action="append",
        default=[],
        metavar="VIEW=SUBDIR:V2_THRESHOLD",
        help=(
            "Repeatable. Override the default mapping. Example: "
            "--view-spec random=logistic_ipm_v9_stage1_random_grouped_oof_me_constrained:0.540"
        ),
    )
    parser.add_argument("--s-cutoff", type=float, default=0.20)
    parser.add_argument("--r-cutoff", type=float, default=0.70)
    parser.add_argument(
        "--out-tsv",
        default=None,
        help="Optional TSV output path; default prints to stdout.",
    )
    args = parser.parse_args()

    if args.view_spec:
        view_map = {}
        for spec in args.view_spec:
            view, rest = spec.split("=", 1)
            subdir, thr = rest.rsplit(":", 1)
            view_map[view] = (subdir, float(thr))
    else:
        view_map = {
            "random":      ("logistic_ipm_v9_stage1_random_grouped_oof_me_constrained", DEFAULT_VIEW_TO_V2_THRESHOLD["random"]),
            "ST2":         ("logistic_ipm_v9_stage1_leave_mlst2_grouped_oof_me_constrained", DEFAULT_VIEW_TO_V2_THRESHOLD["ST2"]),
            "PRJNA384060": ("logistic_ipm_v9_stage1_leave_bioproject_PRJNA384060_grouped_oof_me_constrained", DEFAULT_VIEW_TO_V2_THRESHOLD["PRJNA384060"]),
            "PRJNA545079": ("logistic_ipm_v9_stage1_leave_bioproject_PRJNA545079_grouped_oof_me_constrained", DEFAULT_VIEW_TO_V2_THRESHOLD["PRJNA545079"]),
        }

    root = Path(args.models_root)
    out_rows: list[dict[str, object]] = []
    for view, (subdir, ref_thr) in view_map.items():
        pred_path = root / subdir / "test_predictions.tsv"
        info_path = root / subdir / "threshold_info.json"
        if not pred_path.exists():
            print(f"WARN: missing {pred_path}, skipping {view}")
            continue
        rows = load_predictions(pred_path)
        run_thr = float(json.loads(info_path.read_text())["threshold"]) if info_path.exists() else float("nan")
        tp, tn, fp, fn, me, vme = metrics_at(rows, run_thr)
        out_rows.append({"view": view, "scope": "run_threshold", "threshold": run_thr, "tp": tp, "tn": tn, "fp": fp, "fn": fn, "me": round(me, 4), "vme": round(vme, 4)})
        tp, tn, fp, fn, me, vme = metrics_at(rows, ref_thr)
        out_rows.append({"view": view, "scope": "reference_threshold", "threshold": ref_thr, "tp": tp, "tn": tn, "fp": fp, "fn": fn, "me": round(me, 4), "vme": round(vme, 4)})
        rate, fp, fn, tp, tn, me, vme = dual_cutoff(rows, args.s_cutoff, args.r_cutoff)
        out_rows.append({"view": view, "scope": f"dual_{args.s_cutoff}_{args.r_cutoff}", "threshold": f"{args.s_cutoff}/{args.r_cutoff}", "tp": tp, "tn": tn, "fp": fp, "fn": fn, "me": round(me, 4), "vme": round(vme, 4), "reportable_rate": round(rate, 4)})

    columns = ["view", "scope", "threshold", "tp", "tn", "fp", "fn", "me", "vme", "reportable_rate"]
    if args.out_tsv:
        out_path = Path(args.out_tsv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, delimiter="\t", extrasaction="ignore")
            writer.writeheader()
            for row in out_rows:
                writer.writerow(row)
        print(f"Wrote: {out_path}")
    else:
        print("\t".join(columns))
        for row in out_rows:
            print("\t".join(str(row.get(c, "")) for c in columns))


if __name__ == "__main__":
    main()
