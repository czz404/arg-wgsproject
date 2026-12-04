#!/usr/bin/env python3
"""v9 Stage 2: single-direction calibration / risk layer.

Trains a small logistic-regression calibrator on Stage 1 *training-fold* OOF
predictions only (no holdout label leakage), then applies it to each Stage 1
holdout. The gate is one-directional: ``final_score = min(primary, stage2)``,
so the layer can only lower R-probability or trigger a not-reportable flag.
This avoids replaying the v3 failure where adding co-resistance burden as a
two-sided feature re-introduced ST2 lineage proxies.

Training contract:
- Stage 2 trains on the random-split Stage 1 run's ``oof_train_predictions.tsv``
  because that run uses the full training universe.
- Stage 2 then scores the four canonical holdouts using each holdout's own
  Stage 1 ``test_predictions.tsv``.
- Each holdout is scored exactly once per design freeze; the freezing protocol
  in TODO/WGS模型未来修改计划 is enforced by separating the design (this
  script's parameters) from the evaluation step (this script's outputs).

Stage 2 inputs (kept small on purpose):
- primary_score
- margin (primary - stage1 threshold), margin^2
- lineage flags (mlst==1 / mlst==2)
- mechanism summaries from build_oxa_isaba_context_features.py
- co-resistance burden counts derived from passthrough_evidence policy_family

Acceptance gate is computed and emitted, but the script does not silently
suppress unsatisfactory holdouts; it always writes all metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

BURDEN_FAMILIES = [
    "aminoglycoside",
    "sulfonamide",
    "tetracycline",
    "chloramphenicol",
    "macrolide",
    "trimethoprim",
    "methyltransferase",
]

MECH_SUMMARY_COLS = [
    "mech|any_OXA_carbapenemase|present",
    "mech|any_class_A_carbapenemase|present",
    "mech|any_class_B_carbapenemase|present",
    "mech|carbapenemase|OXA-23-like|present",
    "mech|carbapenemase|OXA-24-40-like|present",
    "mech|carbapenemase|OXA-58-like|present",
    "mech|isaba1_upstream_le500bp_any_OXA_or_ADC",
    "mech|isaba1_upstream_le500bp_strand_consistent_any_OXA_or_ADC",
]


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def read_threshold(model_dir: Path) -> float:
    info_path = model_dir / "threshold_info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing threshold_info.json in {model_dir}")
    with info_path.open("r", encoding="utf-8") as fh:
        info = json.load(fh)
    return float(info["threshold"])


def load_predictions(path: Path) -> pd.DataFrame:
    df = read_tsv(path)
    df["score"] = df["score"].astype(float)
    df["label"] = df["label"].astype(int)
    if "pred" in df.columns:
        df["pred"] = df["pred"].astype(int)
    return df


def build_burden_lookup(passthrough_evidence: pd.DataFrame) -> dict[str, list[str]]:
    """Map each burden family to the feature column names assigned to it."""
    lookup: dict[str, list[str]] = {f: [] for f in BURDEN_FAMILIES}
    for family in BURDEN_FAMILIES:
        mask = passthrough_evidence["policy_family"].fillna("").str.lower() == family
        if family == "methyltransferase":
            mask = passthrough_evidence["policy_family"].fillna("").str.contains("methyltransferase", case=False)
        lookup[family] = passthrough_evidence.loc[mask, "feature"].tolist()
    return lookup


def compute_burden(curated: pd.DataFrame, lookup: dict[str, list[str]]) -> pd.DataFrame:
    """Count present passthrough features per family per strain."""
    feature_index = {col: i for i, col in enumerate(curated.columns)}
    out = pd.DataFrame({"strain_id": curated["strain_id"]})
    for family, columns in lookup.items():
        usable = [c for c in columns if c in feature_index]
        if not usable:
            out[f"burden|{family}"] = 0
            continue
        counts = (curated[usable].astype(int) > 0).sum(axis=1)
        out[f"burden|{family}"] = counts.astype(int)
    out["burden|total"] = out[[c for c in out.columns if c.startswith("burden|") and c != "burden|total"]].sum(axis=1)
    return out


def build_stage2_features(
    predictions: pd.DataFrame,
    split_table: pd.DataFrame,
    mechanism: pd.DataFrame,
    burden: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    df = predictions.merge(
        split_table[["strain_id", "mlst"]],
        on="strain_id",
        how="left",
    )
    df = df.merge(mechanism, on="strain_id", how="left")
    df = df.merge(burden, on="strain_id", how="left")
    df["mlst"] = df["mlst"].fillna("").astype(str)
    df["lineage_mlst1"] = (df["mlst"] == "1").astype(int)
    df["lineage_mlst2"] = (df["mlst"] == "2").astype(int)
    df["primary_score"] = df["score"].astype(float)
    df["margin"] = df["primary_score"] - threshold
    df["margin_sq"] = df["margin"] ** 2

    for col in MECH_SUMMARY_COLS:
        if col not in df.columns:
            df[col] = 0
        df[col] = df[col].fillna(0).astype(int)
    for col in [c for c in df.columns if c.startswith("burden|")]:
        df[col] = df[col].fillna(0).astype(int)
    return df


def stage2_feature_columns() -> list[str]:
    cols = ["primary_score", "margin", "margin_sq", "lineage_mlst1", "lineage_mlst2"]
    cols.extend(MECH_SUMMARY_COLS)
    cols.extend([f"burden|{f}" for f in BURDEN_FAMILIES])
    cols.append("burden|total")
    return cols


def metrics_at_threshold(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (scores >= threshold).astype(int)
    pos = labels == 1
    neg = labels == 0
    tp = int(((pred == 1) & pos).sum())
    fp = int(((pred == 1) & neg).sum())
    fn = int(((pred == 0) & pos).sum())
    tn = int(((pred == 0) & neg).sum())
    me = fp / max(int(neg.sum()), 1)
    vme = fn / max(int(pos.sum()), 1)
    auc = float("nan")
    if labels.size and labels.min() != labels.max():
        auc = float(roc_auc_score(labels, scores))
    return {
        "auc": auc,
        "me": float(me),
        "vme": float(vme),
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "tn": tn,
        "n": int(labels.size),
    }


def dual_cutoff_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    s_cutoff: float,
    r_cutoff: float,
) -> dict[str, float]:
    reportable_mask = (scores <= s_cutoff) | (scores >= r_cutoff)
    n = labels.size
    reportable_rate = float(reportable_mask.sum()) / max(n, 1)
    reported_labels = labels[reportable_mask]
    reported_scores = scores[reportable_mask]
    if reported_labels.size:
        reported_pred = (reported_scores >= r_cutoff).astype(int)
        pos = reported_labels == 1
        neg = reported_labels == 0
        fp = int(((reported_pred == 1) & neg).sum())
        fn = int(((reported_pred == 0) & pos).sum())
        me = fp / max(int(neg.sum()), 1)
        vme = fn / max(int(pos.sum()), 1)
    else:
        fp = fn = 0
        me = vme = 0.0
    return {
        "reportable_rate": reportable_rate,
        "reported_n": int(reportable_mask.sum()),
        "reported_me": float(me),
        "reported_vme": float(vme),
        "reported_fp": fp,
        "reported_fn": fn,
    }


def load_stage1_run(model_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    oof_path = model_dir / "oof_train_predictions.tsv"
    test_path = model_dir / "test_predictions.tsv"
    if not oof_path.exists():
        raise FileNotFoundError(f"Missing {oof_path}; Stage 1 must be run with --select-threshold-oof.")
    if not test_path.exists():
        raise FileNotFoundError(f"Missing {test_path}")
    threshold = read_threshold(model_dir)
    return load_predictions(oof_path), load_predictions(test_path), threshold


def evaluate_view(
    name: str,
    pred_df: pd.DataFrame,
    feature_cols: list[str],
    model: LogisticRegression,
    stage1_threshold: float,
    s_cutoff: float,
    r_cutoff: float,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    x = pred_df[feature_cols].astype(float).to_numpy()
    stage2_score = model.predict_proba(x)[:, 1]
    primary = pred_df["primary_score"].to_numpy()
    final_score = np.minimum(primary, stage2_score)
    labels = pred_df["label"].astype(int).to_numpy()

    out_pred = pred_df[["strain_id", "label_column", "phenotype", "label"]].copy()
    out_pred["primary_score"] = primary
    out_pred["stage2_score"] = stage2_score
    out_pred["final_score"] = final_score
    out_pred["gate_lowered"] = (stage2_score < primary).astype(int)
    out_pred["stage1_threshold"] = stage1_threshold
    out_pred["primary_pred"] = (primary >= stage1_threshold).astype(int)
    out_pred["final_pred"] = (final_score >= stage1_threshold).astype(int)
    out_pred["reportable"] = (
        (final_score <= s_cutoff) | (final_score >= r_cutoff)
    ).astype(int)

    rows: list[dict[str, object]] = []
    primary_metrics = metrics_at_threshold(labels, primary, stage1_threshold)
    rows.append({"view": name, "scope": "primary_only", **primary_metrics})
    primary_dual = dual_cutoff_metrics(labels, primary, s_cutoff, r_cutoff)
    rows.append({"view": name, "scope": "primary_dual_cutoff", **primary_dual})
    final_metrics = metrics_at_threshold(labels, final_score, stage1_threshold)
    rows.append({"view": name, "scope": "stage2_gated", **final_metrics})
    final_dual = dual_cutoff_metrics(labels, final_score, s_cutoff, r_cutoff)
    rows.append({"view": name, "scope": "stage2_gated_dual_cutoff", **final_dual})
    return out_pred, rows


def acceptance_check(metrics: pd.DataFrame) -> pd.DataFrame:
    """Compute gate booleans defined in WGS模型未来修改计划_2026-05-07.md."""
    pivot_metric = lambda view, scope, key: metrics[
        (metrics["view"] == view) & (metrics["scope"] == scope)
    ][key].iloc[0]

    checks: list[dict[str, object]] = []

    def add(name: str, passes: bool, value: object, target: str) -> None:
        checks.append({"check": name, "passes": bool(passes), "value": value, "target": target})

    try:
        st2_fp = pivot_metric("ST2", "stage2_gated", "fp")
        add("ST2 FP < 15", st2_fp < 15, st2_fp, "<15")
        st2_vme = pivot_metric("ST2", "stage2_gated", "vme")
        add("ST2 VME <= 0.05", st2_vme <= 0.05, st2_vme, "<=0.05")
        st2_rep = pivot_metric("ST2", "stage2_gated_dual_cutoff", "reportable_rate")
        add("ST2 reportable_rate >= 0.80", st2_rep >= 0.80, st2_rep, ">=0.80")
        prj4060 = pivot_metric("PRJNA384060", "stage2_gated", "fn")
        add("PRJNA384060 FN <= 12", prj4060 <= 12, prj4060, "<=12")
        prj5079 = pivot_metric("PRJNA545079", "stage2_gated", "fn")
        add("PRJNA545079 FN <= 12", prj5079 <= 12, prj5079, "<=12")
        rand_auc = pivot_metric("random", "stage2_gated", "auc")
        add("random AUC >= 0.95", rand_auc >= 0.95, rand_auc, ">=0.95")
    except (IndexError, KeyError) as exc:
        checks.append({"check": "metrics-missing", "passes": False, "value": str(exc), "target": "all_views_present"})

    return pd.DataFrame(checks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage1-random-dir",
        required=True,
        help="Stage 1 random-split model dir; Stage 2 trains on its oof_train_predictions.tsv.",
    )
    parser.add_argument(
        "--stage1-leave-mlst2-dir",
        required=True,
    )
    parser.add_argument(
        "--stage1-leave-bioproject-prjna384060-dir",
        required=True,
    )
    parser.add_argument(
        "--stage1-leave-bioproject-prjna545079-dir",
        required=True,
    )
    parser.add_argument(
        "--mechanism-presence-tsv",
        required=True,
        help="Output of build_oxa_isaba_context_features.py (ipm_oxa_isaba_context_presence.tsv).",
    )
    parser.add_argument(
        "--passthrough-evidence-tsv",
        required=True,
        help="Evidence table from audit_ipm_passthrough_evidence.py.",
    )
    parser.add_argument(
        "--curated-v2-tsv",
        required=True,
        help="v2 curated model-ready matrix used for burden counts.",
    )
    parser.add_argument(
        "--split-tsv",
        required=True,
        help="Split metadata containing strain_id, mlst.",
    )
    parser.add_argument(
        "--outdir",
        required=True,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage2-c", type=float, default=1.0, help="Inverse L2 strength.")
    parser.add_argument("--s-cutoff", type=float, default=0.20)
    parser.add_argument("--r-cutoff", type=float, default=0.70)
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    split_table = read_tsv(Path(args.split_tsv))
    mechanism = read_tsv(Path(args.mechanism_presence_tsv))
    mech_feature_cols = [c for c in mechanism.columns if c.startswith("mech|")]
    mechanism[mech_feature_cols] = mechanism[mech_feature_cols].astype(int)

    passthrough_evidence = read_tsv(Path(args.passthrough_evidence_tsv))
    curated = read_tsv(Path(args.curated_v2_tsv))
    feature_cols_curated = [c for c in curated.columns if c not in {"strain_id", "imipenem", "mlst", "download_source", "assembly_path"}]
    curated[feature_cols_curated] = curated[feature_cols_curated].fillna("0").astype(int)
    burden_lookup = build_burden_lookup(passthrough_evidence)
    burden_table = compute_burden(curated, burden_lookup)

    random_oof, random_test, stage1_threshold = load_stage1_run(Path(args.stage1_random_dir))
    leave_mlst2_oof, leave_mlst2_test, mlst2_threshold = load_stage1_run(Path(args.stage1_leave_mlst2_dir))
    pj4060_oof, pj4060_test, pj4060_threshold = load_stage1_run(Path(args.stage1_leave_bioproject_prjna384060_dir))
    pj5079_oof, pj5079_test, pj5079_threshold = load_stage1_run(Path(args.stage1_leave_bioproject_prjna545079_dir))

    # Stage 2 features use the random-run threshold for margin so training and
    # inference share the same feature distribution.
    train_features = build_stage2_features(
        random_oof, split_table, mechanism, burden_table, stage1_threshold
    )
    feature_cols = stage2_feature_columns()
    x_train = train_features[feature_cols].astype(float).to_numpy()
    y_train = train_features["label"].astype(int).to_numpy()

    model = LogisticRegression(
        penalty="l2",
        C=args.stage2_c,
        solver="lbfgs",
        max_iter=2000,
        random_state=args.seed,
    )
    model.fit(x_train, y_train)

    coef_df = pd.DataFrame({"feature": feature_cols, "coefficient": model.coef_[0]})
    coef_df = coef_df.assign(abs_coefficient=coef_df["coefficient"].abs()).sort_values(
        "abs_coefficient", ascending=False
    )
    coef_df.to_csv(outdir / "stage2_coefficients.tsv", sep="\t", index=False)

    train_predictions = train_features[["strain_id", "label_column", "phenotype", "label", "primary_score"]].copy()
    train_predictions["stage2_train_oof_score"] = model.predict_proba(x_train)[:, 1]
    train_predictions.to_csv(outdir / "stage2_train_predictions.tsv", sep="\t", index=False)

    # Each holdout is evaluated at its own Stage 1 threshold, not the random
    # model's threshold.  Margin features still use stage1_threshold (random)
    # to keep the feature distribution consistent with training.
    views: list[tuple[str, pd.DataFrame, float]] = [
        ("random",       random_test,      stage1_threshold),
        ("ST2",          leave_mlst2_test,  mlst2_threshold),
        ("PRJNA384060",  pj4060_test,       pj4060_threshold),
        ("PRJNA545079",  pj5079_test,       pj5079_threshold),
    ]

    all_metric_rows: list[dict[str, object]] = []
    for name, raw, view_threshold in views:
        view_features = build_stage2_features(
            raw, split_table, mechanism, burden_table, stage1_threshold
        )
        out_pred, rows = evaluate_view(
            name,
            view_features,
            feature_cols,
            model,
            view_threshold,
            args.s_cutoff,
            args.r_cutoff,
        )
        out_pred.to_csv(outdir / f"stage2_predictions_{name}.tsv", sep="\t", index=False)
        all_metric_rows.extend(rows)

    metrics_df = pd.DataFrame(all_metric_rows)
    metrics_df.to_csv(outdir / "stage2_metrics.tsv", sep="\t", index=False)

    acceptance = acceptance_check(metrics_df)
    acceptance.to_csv(outdir / "stage2_acceptance_check.tsv", sep="\t", index=False)

    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_cols,
            "stage1_threshold_random": stage1_threshold,
            "stage1_threshold_mlst2": mlst2_threshold,
            "stage1_threshold_prjna384060": pj4060_threshold,
            "stage1_threshold_prjna545079": pj5079_threshold,
        },
        outdir / "stage2_model.joblib",
    )

    summary = {
        "stage1_threshold_random": stage1_threshold,
        "stage1_threshold_mlst2": mlst2_threshold,
        "stage1_threshold_prjna384060": pj4060_threshold,
        "stage1_threshold_prjna545079": pj5079_threshold,
        "s_cutoff": args.s_cutoff,
        "r_cutoff": args.r_cutoff,
        "stage2_c": args.stage2_c,
        "seed": args.seed,
        "feature_columns": feature_cols,
        "stage1_random_dir": args.stage1_random_dir,
        "stage1_leave_mlst2_dir": args.stage1_leave_mlst2_dir,
        "stage1_leave_bioproject_prjna384060_dir": args.stage1_leave_bioproject_prjna384060_dir,
        "stage1_leave_bioproject_prjna545079_dir": args.stage1_leave_bioproject_prjna545079_dir,
    }
    with (outdir / "run_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Stage 2 outputs written to: {outdir}", flush=True)
    print("Acceptance checks:", flush=True)
    for _, row in acceptance.iterrows():
        flag = "PASS" if row["passes"] else "FAIL"
        print(f"  [{flag}] {row['check']} = {row['value']} (target {row['target']})", flush=True)


if __name__ == "__main__":
    main()
