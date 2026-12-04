#!/usr/bin/env python3
"""Train a Python L1-logistic model from an ARG/feature presence matrix.

This is the no-sudo, no-R server path for the first IPM run.  It keeps the same
input contract as the R/glmnet script: a 0/1 feature matrix plus the split TSV.
The R script can remain as a paper-aligned optional route once R is available.
The default ``--label-column auto`` supports both the original IPM-specific
tables and newer drug-generic tables with ``model_label``.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from wgs_project_paths import IPM_OUTPUT_DIR


FIXED_COLUMNS = {
    "strain_id",
    "model_drug",
    "model_label",
    "imipenem",
    "ceftazidime",
    "cefepime",
    "ciprofloxacin",
    "mlst",
    "source",
    "biosample",
    "bioproject",
    "isolation_country",
    "geographic_location",
    "assembly_found",
    "contig_count",
    "genome_length",
    "n50",
    "train_test_label",
    "phenotype",
    "download_source",
    "assembly_path",
    "pass_basic_qc",
    "split",
    "label",
}
DRUG_LABEL_COLUMNS = {
    "ipm": "imipenem",
    "imipenem": "imipenem",
    "caz": "ceftazidime",
    "ceftazidime": "ceftazidime",
    "cpm": "cefepime",
    "fep": "cefepime",
    "cefepime": "cefepime",
    "cip": "ciprofloxacin",
    "ciprofloxacin": "ciprofloxacin",
}
KNOWN_LABEL_COLUMNS = [
    "model_label",
    "imipenem",
    "ceftazidime",
    "cefepime",
    "ciprofloxacin",
]
THRESHOLD_STRATEGIES = [
    "vme_first",
    "balanced",
    "me_constrained",
    "max_balanced_accuracy",
]


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str)


def has_rs_values(df: pd.DataFrame, column: str) -> bool:
    return column in df.columns and df[column].isin(["R", "S"]).any()


def append_unique(values: list[str], value: str | None) -> None:
    if value and value not in values:
        values.append(value)


def infer_label_from_model_drug(*tables: pd.DataFrame) -> str | None:
    for table in tables:
        if "model_drug" not in table.columns:
            continue
        values = [str(value).strip().lower() for value in table["model_drug"].dropna().unique()]
        for value in values:
            if value in DRUG_LABEL_COLUMNS:
                return DRUG_LABEL_COLUMNS[value]
    return None


def infer_label_from_paths(*paths: Path) -> str | None:
    haystack = " ".join(path.name.lower() for path in paths)
    for token, column in DRUG_LABEL_COLUMNS.items():
        if token in haystack:
            return column
    return None


def resolve_label_column(
    requested_label_column: str,
    presence: pd.DataFrame,
    split_source: pd.DataFrame,
    presence_tsv: Path,
    split_tsv: Path,
) -> str:
    if requested_label_column != "auto":
        if has_rs_values(presence, requested_label_column) or has_rs_values(split_source, requested_label_column):
            return requested_label_column
        raise ValueError(
            f"Requested label column {requested_label_column!r} was not found with R/S values "
            "in the presence matrix or split TSV."
        )

    candidates: list[str] = []
    append_unique(candidates, "model_label")
    append_unique(candidates, infer_label_from_model_drug(presence, split_source))
    append_unique(candidates, infer_label_from_paths(presence_tsv, split_tsv))
    for column in KNOWN_LABEL_COLUMNS:
        append_unique(candidates, column)

    for candidate in candidates:
        if has_rs_values(presence, candidate) or has_rs_values(split_source, candidate):
            return candidate

    available = sorted(set(presence.columns) | set(split_source.columns))
    raise ValueError(
        "Could not auto-detect an R/S label column. Pass --label-column explicitly. "
        f"Checked candidates: {', '.join(candidates)}. "
        f"Available columns include: {', '.join(available[:30])}"
    )


def prepare_model_table(
    presence_tsv: Path,
    split_tsv: Path,
    label_column: str,
    group_columns: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, list[str], str]:
    presence = read_tsv(presence_tsv)
    split_source = read_tsv(split_tsv)
    resolved_label_column = resolve_label_column(
        label_column,
        presence,
        split_source,
        presence_tsv,
        split_tsv,
    )
    for path, frame in ((presence_tsv, presence), (split_tsv, split_source)):
        ids = frame["strain_id"]
        if ids.isna().any() or ids.str.strip().eq("").any():
            raise ValueError(f"Empty strain_id in {path}")
        if ids.ne(ids.str.strip()).any():
            raise ValueError(f"Whitespace around a strain_id in {path}")
        duplicates = ids[ids.duplicated()].unique()
        if len(duplicates):
            raise ValueError(f"Duplicate strain_id in {path}: {list(duplicates[:10])}")
    presence_ids = set(presence["strain_id"])
    split_ids = set(split_source["strain_id"])
    if presence_ids != split_ids:
        raise ValueError(
            f"Sample IDs differ. Only in presence ({len(presence_ids - split_ids)}): "
            f"{sorted(presence_ids - split_ids)[:10]}. Only in split ({len(split_ids - presence_ids)}): "
            f"{sorted(split_ids - presence_ids)[:10]}."
        )
    if not split_source["split"].isin(["train", "test"]).all():
        raise ValueError("Unexpected split assignment; expected train or test.")
    presence = presence.drop(columns=["split"], errors="ignore").set_index("strain_id")
    split = split_source.set_index("strain_id").loc[presence.index]
    metadata = {resolved_label_column, *group_columns}
    for column in metadata:
        if column in presence and column in split and not presence[column].equals(split[column]):
            raise ValueError(f"Conflicting metadata in presence and split TSVs: {column}")
        if column in split:
            presence[column] = split[column]
        if column not in presence:
            raise ValueError(f"Missing metadata column: {column}")
    for column in group_columns:
        if presence[column].isna().any() or presence[column].str.strip().eq("").any():
            raise ValueError(f"Missing group assignments in {column}. Supply an explicit unknown group or review the cohort.")
    merged = presence.assign(split=split["split"]).reset_index()
    merged = merged[merged[resolved_label_column].isin(["R", "S"])].copy()
    merged["label"] = (merged[resolved_label_column] == "R").astype(int)

    feature_columns = [column for column in merged.columns if column not in (FIXED_COLUMNS | metadata)]
    if not feature_columns:
        raise ValueError("No feature columns found in the presence matrix.")

    values = merged[feature_columns].apply(pd.to_numeric, errors="coerce")
    if not values.isin([0, 1]).all().all():
        raise ValueError("Feature presence values must be measured binary values (0 or 1).")
    merged[feature_columns] = values.astype(int)
    return merged, feature_columns, resolved_label_column


def l1_logistic_cv_kwargs(seed: int) -> dict[str, object]:
    """Return sklearn-version-safe kwargs for pure L1 LogisticRegressionCV.

    scikit-learn 1.8 deprecated ``penalty="l1"`` in favor of
    ``l1_ratios=(1,)``.  Older releases still need ``penalty="l1"`` for the
    liblinear solver.  Detecting the constructor default keeps the script
    runnable on both the current server environment and older conda solves.
    """
    signature = inspect.signature(LogisticRegressionCV)
    kwargs: dict[str, object] = {
        "solver": "liblinear",
        "scoring": "roc_auc",
        "class_weight": "balanced",
        "max_iter": 5000,
        "refit": True,
        "random_state": seed,
    }
    penalty_default = signature.parameters["penalty"].default
    if penalty_default == "deprecated":
        kwargs["l1_ratios"] = (1,)
        if "use_legacy_attributes" in signature.parameters:
            kwargs["use_legacy_attributes"] = True
    else:
        kwargs["penalty"] = "l1"
    return kwargs


def metric_row(
    split_name: str,
    labels: pd.Series,
    scores: pd.Series,
    threshold: float,
) -> dict[str, float | int | str]:
    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    sensitivity = recall_score(labels, predictions)
    specificity = tn / (tn + fp)
    return {
        "split": split_name,
        "threshold": threshold,
        "n": int(len(labels)),
        "positives": int(labels.sum()),
        "auc": roc_auc_score(labels, scores),
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": (sensitivity + specificity) / 2,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision_score(labels, predictions, zero_division=0),
        "f1": f1_score(labels, predictions, zero_division=0),
        "me": fp / (tn + fp),
        "vme": fn / (tp + fn),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def threshold_metric_row(
    threshold: float,
    labels: pd.Series,
    scores: pd.Series,
) -> dict[str, float | int]:
    row = metric_row("threshold_selection", labels, scores, threshold)
    return {key: value for key, value in row.items() if key != "split"}


def threshold_grid(step: float) -> list[float]:
    if step <= 0 or step > 1:
        raise ValueError("--threshold-grid-step must be in (0, 1].")
    values = []
    current = 0.0
    while current < 1.0:
        values.append(round(current, 10))
        current += step
    values.append(1.0)
    return values


def threshold_selection_table(
    labels: pd.Series,
    scores: pd.Series,
    grid_step: float,
) -> pd.DataFrame:
    return pd.DataFrame([threshold_metric_row(threshold, labels, scores) for threshold in threshold_grid(grid_step)])


def choose_threshold_from_table(
    table: pd.DataFrame,
    strategy: str,
    max_vme: float,
    balanced_max_vme: float,
    max_me: float,
) -> tuple[float, pd.DataFrame, str]:
    """Choose a threshold from training or OOF data only.

    ``vme_first`` preserves the original rule.  The other strategies are
    explicit tradeoff variants so model selection is not silently dominated by a
    single low-VME objective.
    """
    if strategy == "vme_first":
        eligible = table[table["vme"] <= max_vme].copy()
        if eligible.empty:
            ranked = table.sort_values(
                ["vme", "me", "balanced_accuracy", "accuracy", "threshold"],
                ascending=[True, True, False, False, False],
            )
            reason = f"no selection threshold reached VME <= {max_vme}; selected minimum VME"
        else:
            ranked = eligible.sort_values(
                ["me", "balanced_accuracy", "accuracy", "threshold"],
                ascending=[True, False, False, False],
            )
            reason = f"selected lowest ME among selection thresholds with VME <= {max_vme}"
    elif strategy == "balanced":
        eligible = table[table["vme"] <= balanced_max_vme].copy()
        if eligible.empty:
            ranked = table.sort_values(
                ["balanced_accuracy", "me", "vme", "accuracy", "threshold"],
                ascending=[False, True, True, False, False],
            )
            reason = (
                f"no selection threshold reached VME <= {balanced_max_vme}; "
                "selected maximum balanced accuracy"
            )
        else:
            ranked = eligible.sort_values(
                ["me", "balanced_accuracy", "accuracy", "threshold"],
                ascending=[True, False, False, False],
            )
            reason = f"selected lowest ME among selection thresholds with VME <= {balanced_max_vme}"
    elif strategy == "me_constrained":
        eligible = table[table["me"] <= max_me].copy()
        if eligible.empty:
            ranked = table.sort_values(
                ["me", "vme", "balanced_accuracy", "accuracy", "threshold"],
                ascending=[True, True, False, False, False],
            )
            reason = f"no selection threshold reached ME <= {max_me}; selected minimum ME"
        else:
            ranked = eligible.sort_values(
                ["vme", "me", "balanced_accuracy", "accuracy", "threshold"],
                ascending=[True, True, False, False, False],
            )
            reason = f"selected lowest VME among selection thresholds with ME <= {max_me}"
    elif strategy == "max_balanced_accuracy":
        ranked = table.sort_values(
            ["balanced_accuracy", "accuracy", "me", "vme", "threshold"],
            ascending=[False, False, True, True, False],
        )
        reason = "selected maximum balanced accuracy on selection thresholds"
    else:
        raise ValueError(f"Unknown threshold strategy: {strategy}")
    return float(ranked.iloc[0]["threshold"]), ranked, reason


def threshold_tradeoff_summary(
    table: pd.DataFrame,
    selected_strategy: str,
    max_vme: float,
    balanced_max_vme: float,
    max_me: float,
) -> pd.DataFrame:
    rows = []
    for strategy in THRESHOLD_STRATEGIES:
        threshold, ranked, reason = choose_threshold_from_table(
            table,
            strategy,
            max_vme,
            balanced_max_vme,
            max_me,
        )
        selected = ranked.iloc[0].to_dict()
        rows.append(
            {
                "threshold_strategy": strategy,
                "selected_for_model": strategy == selected_strategy,
                "selection_reason": reason,
                **selected,
                "threshold": threshold,
            }
        )
    return pd.DataFrame(rows)


def metrics_by_strategy(
    tradeoff_summary: pd.DataFrame,
    train_labels: pd.Series,
    train_scores: pd.Series,
    test_labels: pd.Series,
    test_scores: pd.Series,
) -> pd.DataFrame:
    rows = []
    for row in tradeoff_summary.itertuples(index=False):
        strategy = str(getattr(row, "threshold_strategy"))
        selected_for_model = bool(getattr(row, "selected_for_model"))
        threshold = float(getattr(row, "threshold"))
        for split_name, labels, scores in [
            ("train", train_labels, train_scores),
            ("test", test_labels, test_scores),
        ]:
            metric = metric_row(split_name, labels, scores, threshold)
            rows.append(
                {
                    "threshold_strategy": strategy,
                    "selected_for_model": selected_for_model,
                    **metric,
                }
            )
    return pd.DataFrame(rows)


def fit_l1_logistic_cv(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int,
    seed: int,
    groups: pd.Series | None = None,
) -> LogisticRegressionCV:
    if groups is None:
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    else:
        splitter = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        cv = list(splitter.split(x_train, y_train, groups=groups))
        for train_rows, valid_rows in cv:
            if y_train.iloc[train_rows].nunique() < 2 or y_train.iloc[valid_rows].nunique() < 2:
                raise ValueError("A grouped CV fold lacks both labels required for AUROC. Review the groups and fold count.")
    model = LogisticRegressionCV(
        Cs=10,
        cv=cv,
        **l1_logistic_cv_kwargs(seed),
    )
    model.fit(x_train, y_train)
    return model


def out_of_fold_scores(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int,
    inner_cv_folds: int,
    seed: int,
    groups: pd.Series | None = None,
    inner_groups: pd.Series | None = None,
) -> pd.Series:
    """Generate train-internal OOF scores for threshold selection only."""
    if cv_folds < 2:
        raise ValueError("--threshold-cv-folds must be at least 2.")
    min_class_count = int(y_train.value_counts().min())
    if cv_folds > min_class_count:
        raise ValueError(
            f"--threshold-cv-folds={cv_folds} exceeds the smallest training class count "
            f"({min_class_count})."
        )
    if groups is None:
        outer_iter = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed).split(x_train, y_train)
    else:
        if groups.shape[0] != x_train.shape[0]:
            raise ValueError("groups must align with x_train rows.")
        outer_iter = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=seed).split(
            x_train, y_train, groups=groups
        )
    scores = pd.Series(index=y_train.index, dtype=float)
    for fold_index, (fit_positions, score_positions) in enumerate(outer_iter, start=1):
        x_fit = x_train.iloc[fit_positions]
        y_fit = y_train.iloc[fit_positions]
        x_score = x_train.iloc[score_positions]
        fold_seed = seed + fold_index
        fold_inner_cv = min(inner_cv_folds, int(y_fit.value_counts().min()))
        fold_groups = inner_groups.iloc[fit_positions] if inner_groups is not None else None
        if fold_groups is not None:
            fold_inner_cv = min(fold_inner_cv, fold_groups.nunique())
        if y_fit.nunique() != 2 or fold_inner_cv < 2:
            raise ValueError("OOF training fold has insufficient labels or groups for inner CV.")
        fold_model = fit_l1_logistic_cv(x_fit, y_fit, fold_inner_cv, fold_seed, groups=fold_groups)
        scores.iloc[score_positions] = fold_model.predict_proba(x_score)[:, 1]
    if scores.isna().any():
        raise RuntimeError("OOF scoring failed to fill all training samples.")
    return scores


def prediction_table(
    rows: pd.DataFrame,
    label_column: str,
    labels: pd.Series,
    scores: pd.Series,
    threshold: float,
) -> pd.DataFrame:
    rows = rows.reset_index(drop=True)
    labels = labels.reset_index(drop=True)
    scores = scores.reset_index(drop=True)
    return pd.DataFrame(
        {
            "strain_id": rows["strain_id"],
            "label_column": label_column,
            "phenotype": rows[label_column],
            "label": labels,
            "score": scores,
            "threshold": threshold,
            "pred": (scores >= threshold).astype(int),
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--presence-tsv",
        default=str(IPM_OUTPUT_DIR / "ipm_arg_presence.tsv"),
        help="ARG/feature presence matrix produced by blast_to_presence_matrix.py.",
    )
    parser.add_argument(
        "--split-tsv",
        default=str(IPM_OUTPUT_DIR / "ipm_split.tsv"),
        help="Split metadata produced by split_ipm_by_mlst.py.",
    )
    parser.add_argument(
        "--outdir",
        default=str(IPM_OUTPUT_DIR / "models" / "logistic_ipm"),
        help="Directory for metrics, coefficients, predictions, and the model object.",
    )
    parser.add_argument(
        "--label-column",
        default="auto",
        help=(
            "Column containing R/S labels. Use auto for drug-generic model_label "
            "or legacy drug columns such as imipenem."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold used unless --select-threshold is enabled.",
    )
    parser.add_argument(
        "--select-threshold",
        action="store_true",
        help="Select the decision threshold from training predictions only.",
    )
    parser.add_argument(
        "--select-threshold-oof",
        action="store_true",
        help="Select the decision threshold from train-internal out-of-fold scores.",
    )
    parser.add_argument(
        "--threshold-cv-folds",
        type=int,
        default=5,
        help="Outer train-internal folds used by --select-threshold-oof.",
    )
    parser.add_argument(
        "--threshold-vme-max",
        type=float,
        default=0.05,
        help="Selection-data VME ceiling used by --threshold-strategy vme_first.",
    )
    parser.add_argument(
        "--threshold-balanced-vme-max",
        type=float,
        default=0.10,
        help="Selection-data VME ceiling used by --threshold-strategy balanced.",
    )
    parser.add_argument(
        "--threshold-me-max",
        type=float,
        default=0.10,
        help="Selection-data ME ceiling used by --threshold-strategy me_constrained.",
    )
    parser.add_argument(
        "--threshold-strategy",
        choices=THRESHOLD_STRATEGIES,
        default="vme_first",
        help=(
            "Threshold strategy for --select-threshold or --select-threshold-oof. "
            "vme_first preserves the original VME<=threshold-vme-max rule."
        ),
    )
    parser.add_argument(
        "--threshold-grid-step",
        type=float,
        default=0.005,
        help="Grid step for threshold search when --select-threshold is enabled.",
    )
    parser.add_argument(
        "--group-column",
        default=None,
        help=(
            "Optional column to use as CV groups (e.g., mlst). When set, the "
            "inner LogisticRegressionCV (lambda selection) uses StratifiedGroupKFold "
            "so no group leaks across folds. The outer threshold OOF defaults to "
            "StratifiedKFold; pass --threshold-group-column to group that step too."
        ),
    )
    parser.add_argument(
        "--threshold-group-column",
        default=None,
        help=(
            "Optional column to use as groups for the OOF threshold-selection split. "
            "Independent of --group-column. When unset, the threshold OOF uses "
            "StratifiedKFold even if --group-column is set. Set this only when the "
            "deployment target is genuinely held-out groups (e.g., leave-MLST-out)."
        ),
    )
    args = parser.parse_args()

    table, feature_columns, resolved_label_column = prepare_model_table(
        Path(args.presence_tsv),
        Path(args.split_tsv),
        args.label_column,
        tuple(c for c in (args.group_column, args.threshold_group_column) if c),
    )
    train = table[table["split"] == "train"].reset_index(drop=True)
    test = table[table["split"] == "test"].reset_index(drop=True)
    if train.empty or test.empty:
        raise ValueError("Both train and test splits must contain samples.")
    if train["label"].nunique() != 2 or test["label"].nunique() != 2:
        raise ValueError("Both train and test splits must contain R and S labels.")

    x_train = train[feature_columns]
    y_train = train["label"]
    x_test = test[feature_columns]
    y_test = test["label"]

    train_groups: pd.Series | None = None
    threshold_groups: pd.Series | None = None
    if args.group_column:
        if args.group_column not in train.columns:
            raise ValueError(f"--group-column {args.group_column!r} not found in split table columns.")
        train_groups = train[args.group_column].astype(str).reset_index(drop=True)
        cv_group_count = train_groups.nunique()
        if cv_group_count < args.cv_folds:
            raise ValueError(
                f"--cv-folds={args.cv_folds} exceeds unique group count ({cv_group_count}) for {args.group_column}."
            )
    if args.threshold_group_column:
        if args.threshold_group_column not in train.columns:
            raise ValueError(
                f"--threshold-group-column {args.threshold_group_column!r} not found in split table columns."
            )
        threshold_groups = train[args.threshold_group_column].astype(str).reset_index(drop=True)
        thr_group_count = threshold_groups.nunique()
        if thr_group_count < args.threshold_cv_folds:
            raise ValueError(
                f"--threshold-cv-folds={args.threshold_cv_folds} exceeds unique group count "
                f"({thr_group_count}) for {args.threshold_group_column}."
            )

    if args.select_threshold and args.select_threshold_oof:
        raise ValueError("Use only one of --select-threshold or --select-threshold-oof.")

    model = fit_l1_logistic_cv(x_train, y_train, args.cv_folds, args.seed, groups=train_groups)

    train_scores = pd.Series(model.predict_proba(x_train)[:, 1], index=train.index)
    test_scores = pd.Series(model.predict_proba(x_test)[:, 1], index=test.index)

    threshold_table = pd.DataFrame()
    oof_threshold_table = pd.DataFrame()
    threshold_tradeoff = pd.DataFrame()
    threshold_strategy_metrics = pd.DataFrame()
    oof_train_scores = pd.Series(dtype=float)
    threshold_reason = "fixed threshold"
    selection_data = "fixed threshold"
    selected_threshold = args.threshold
    if args.select_threshold_oof:
        oof_train_scores = out_of_fold_scores(
            x_train,
            y_train,
            args.threshold_cv_folds,
            args.cv_folds,
            args.seed,
            groups=threshold_groups,
            inner_groups=train_groups,
        )
        oof_threshold_table = threshold_selection_table(y_train, oof_train_scores, args.threshold_grid_step)
        selected_threshold, _, threshold_reason = choose_threshold_from_table(
            oof_threshold_table,
            args.threshold_strategy,
            args.threshold_vme_max,
            args.threshold_balanced_vme_max,
            args.threshold_me_max,
        )
        threshold_tradeoff = threshold_tradeoff_summary(
            oof_threshold_table,
            args.threshold_strategy,
            args.threshold_vme_max,
            args.threshold_balanced_vme_max,
            args.threshold_me_max,
        )
        selection_data = "train out-of-fold predictions only"
    elif args.select_threshold:
        threshold_table = threshold_selection_table(y_train, train_scores, args.threshold_grid_step)
        selected_threshold, _, threshold_reason = choose_threshold_from_table(
            threshold_table,
            args.threshold_strategy,
            args.threshold_vme_max,
            args.threshold_balanced_vme_max,
            args.threshold_me_max,
        )
        threshold_tradeoff = threshold_tradeoff_summary(
            threshold_table,
            args.threshold_strategy,
            args.threshold_vme_max,
            args.threshold_balanced_vme_max,
            args.threshold_me_max,
        )
        selection_data = "train fitted predictions only"

    if args.select_threshold or args.select_threshold_oof:
        threshold_strategy_metrics = metrics_by_strategy(
            threshold_tradeoff,
            y_train,
            train_scores,
            y_test,
            test_scores,
        )

    metrics = pd.DataFrame(
        [
            metric_row("train", y_train, train_scores, selected_threshold),
            metric_row("test", y_test, test_scores, selected_threshold),
        ]
    )
    metrics["threshold_strategy"] = args.threshold_strategy
    metrics["threshold_selection_mode"] = (
        "oof" if args.select_threshold_oof else "train_fitted" if args.select_threshold else "fixed"
    )
    coefficients = pd.DataFrame(
        {
            "feature": feature_columns,
            "coefficient": model.coef_[0],
        }
    )
    coefficients = coefficients[coefficients["coefficient"] != 0].copy()
    coefficients["abs_coefficient"] = coefficients["coefficient"].abs()
    coefficients = coefficients.sort_values("abs_coefficient", ascending=False)

    train_predictions = prediction_table(train, resolved_label_column, y_train, train_scores, selected_threshold)
    test_predictions = prediction_table(test, resolved_label_column, y_test, test_scores, selected_threshold)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(outdir / "metrics.tsv", sep="\t", index=False)
    coefficients.to_csv(outdir / "coefficients.tsv", sep="\t", index=False)
    train_predictions.to_csv(outdir / "train_predictions.tsv", sep="\t", index=False)
    test_predictions.to_csv(outdir / "test_predictions.tsv", sep="\t", index=False)
    if args.select_threshold:
        threshold_table.to_csv(outdir / "threshold_selection.tsv", sep="\t", index=False)
    if args.select_threshold_oof:
        oof_train_predictions = prediction_table(
            train,
            resolved_label_column,
            y_train,
            oof_train_scores,
            selected_threshold,
        )
        oof_train_predictions.to_csv(outdir / "oof_train_predictions.tsv", sep="\t", index=False)
        oof_threshold_table.to_csv(outdir / "threshold_selection_oof.tsv", sep="\t", index=False)
    if args.select_threshold or args.select_threshold_oof:
        threshold_tradeoff.to_csv(outdir / "threshold_tradeoff_summary.tsv", sep="\t", index=False)
        threshold_strategy_metrics.to_csv(outdir / "metrics_by_threshold_strategy.tsv", sep="\t", index=False)
    with (outdir / "threshold_info.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "threshold": selected_threshold,
                "selection_enabled": args.select_threshold or args.select_threshold_oof,
                "selection_mode": "oof" if args.select_threshold_oof else "train_fitted" if args.select_threshold else "fixed",
                "threshold_strategy": args.threshold_strategy,
                "selection_reason": threshold_reason,
                "threshold_vme_max": args.threshold_vme_max,
                "threshold_balanced_vme_max": args.threshold_balanced_vme_max,
                "threshold_me_max": args.threshold_me_max,
                "threshold_grid_step": args.threshold_grid_step,
                "selection_data": selection_data,
                "threshold_cv_folds": args.threshold_cv_folds if args.select_threshold_oof else "",
                "requested_label_column": args.label_column,
                "resolved_label_column": resolved_label_column,
                "group_column": args.group_column or "",
                "threshold_group_column": args.threshold_group_column or "",
            },
            fh,
            indent=2,
        )
    joblib.dump(
        {"model": model, "feature_columns": feature_columns},
        outdir / "logistic_l1_model.joblib",
    )

    print(f"Train rows: {len(train)}")
    print(f"Test rows: {len(test)}")
    print(f"Features: {len(feature_columns)}")
    print(f"Label column: {resolved_label_column}")
    if args.label_column != resolved_label_column:
        print(f"Requested label column: {args.label_column}")
    print(f"Threshold: {selected_threshold}")
    print(f"Threshold strategy: {args.threshold_strategy}")
    print(f"Threshold selection: {threshold_reason}")
    print(f"Threshold selection data: {selection_data}")
    print(f"Non-zero coefficients: {len(coefficients)}")
    print(f"Outputs written to: {outdir}")


if __name__ == "__main__":
    main()
