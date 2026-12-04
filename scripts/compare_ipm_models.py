#!/usr/bin/env python3
"""Compare local IPM model outputs downloaded from the WGS server.

This is a read-only analysis helper for the 2026-05-03 model-comparison bundle.
It does not re-run BLAST or modeling.  The script reads the downloaded server
outputs, creates normalized comparison tables, and writes a concise Markdown
report with model-performance, sparsity, coefficient-overlap, and error-pattern
checks.
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import pandas as pd


MODEL_SPECS = [
    {
        "model_id": "python_subtype",
        "display_name": "Python subtype L1 logistic",
        "model_dir": "logistic_ipm",
        "metrics_filter": None,
        "coefficient_file": "coefficients.tsv",
        "prediction_filter": None,
        "feature_level": "subtype",
    },
    {
        "model_id": "python_family",
        "display_name": "Python family L1 logistic",
        "model_dir": "logistic_ipm_family",
        "metrics_filter": None,
        "coefficient_file": "coefficients.tsv",
        "prediction_filter": None,
        "feature_level": "family",
    },
    {
        "model_id": "glmnet_lambda_min",
        "display_name": "R glmnet subtype lambda.min",
        "model_dir": "glmnet_ipm",
        "metrics_filter": "lambda.min",
        "coefficient_file": "coefficients_lambda.min.tsv",
        "prediction_filter": "lambda.min",
        "feature_level": "subtype",
    },
    {
        "model_id": "glmnet_lambda_1se",
        "display_name": "R glmnet subtype lambda.1se",
        "model_dir": "glmnet_ipm",
        "metrics_filter": "lambda.1se",
        "coefficient_file": "coefficients_lambda.1se.tsv",
        "prediction_filter": "lambda.1se",
        "feature_level": "subtype",
    },
]

FIXED_PRESENCE_COLUMNS = {
    "strain_id",
    "model_drug",
    "model_label",
    "imipenem",
    "ceftazidime",
    "cefepime",
    "ciprofloxacin",
    "mlst",
    "download_source",
    "assembly_path",
}
CARD_COLUMNS = [
    "ARO Accession",
    "ARO Name",
    "Model Name",
    "AMR Gene Family",
    "Drug Class",
    "Resistance Mechanism",
    "CARD Short Name",
]


def read_tsv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required file does not exist: {path}")
    return pd.read_csv(path, sep="\t", dtype=str)


def unique_preserve_order(values: list[str]) -> list[str]:
    seen = set()
    out = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df.copy()
    for column in columns:
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce")
    return out


def feature_columns(presence: pd.DataFrame) -> list[str]:
    return [column for column in presence.columns if column not in FIXED_PRESENCE_COLUMNS]


def exact_hypergeom_tail(
    population_size: int,
    success_population: int,
    draws: int,
    observed_success: int,
) -> float:
    """Return P[X >= observed_success] for X ~ Hypergeom(N, K, n)."""
    if any(value < 0 for value in [population_size, success_population, draws, observed_success]):
        return float("nan")
    if success_population > population_size or draws > population_size:
        return float("nan")
    denom = math.comb(population_size, draws)
    upper = min(success_population, draws)
    lower = max(0, draws - (population_size - success_population), observed_success)
    return sum(
        math.comb(success_population, k) * math.comb(population_size - success_population, draws - k)
        for k in range(lower, upper + 1)
    ) / denom


def binomial_two_sided(n_success_a: int, n_success_b: int) -> float:
    """Exact two-sided sign-test p-value for paired discordant outcomes."""
    n = n_success_a + n_success_b
    if n == 0:
        return 1.0
    observed = min(n_success_a, n_success_b)
    tail = sum(math.comb(n, k) for k in range(0, observed + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def read_metrics(run_dir: Path) -> pd.DataFrame:
    rows = []
    for spec in MODEL_SPECS:
        metrics = read_tsv(run_dir / "models" / spec["model_dir"] / "metrics.tsv")
        if spec["metrics_filter"] is not None:
            metrics = metrics[metrics["model_selection"] == spec["metrics_filter"]].copy()
        test_row = metrics[metrics["split"] == "test"].copy()
        if len(test_row) != 1:
            raise ValueError(f"Expected one test metric row for {spec['model_id']}")
        row = test_row.iloc[0].to_dict()
        row["model_id"] = spec["model_id"]
        row["display_name"] = spec["display_name"]
        row["feature_level"] = spec["feature_level"]
        rows.append(row)

    out = numeric(
        pd.DataFrame(rows),
        [
            "n",
            "positives",
            "auc",
            "accuracy",
            "sensitivity",
            "specificity",
            "precision",
            "f1",
            "me",
            "vme",
            "tp",
            "tn",
            "fp",
            "fn",
        ],
    )
    ordered = [
        "model_id",
        "display_name",
        "feature_level",
        "n",
        "positives",
        "auc",
        "accuracy",
        "sensitivity",
        "specificity",
        "precision",
        "f1",
        "me",
        "vme",
        "tp",
        "tn",
        "fp",
        "fn",
    ]
    return out[ordered]


def read_predictions(run_dir: Path) -> dict[str, pd.DataFrame]:
    predictions = {}
    for spec in MODEL_SPECS:
        pred = read_tsv(run_dir / "models" / spec["model_dir"] / "test_predictions.tsv")
        if spec["prediction_filter"] is not None:
            pred = pred[pred["model_selection"] == spec["prediction_filter"]].copy()
        pred = numeric(pred, ["label", "score", "pred"])
        pred["model_id"] = spec["model_id"]
        pred["display_name"] = spec["display_name"]
        predictions[spec["model_id"]] = pred[["model_id", "display_name", "strain_id", "label", "score", "pred"]]
    return predictions


def read_coefficients(run_dir: Path) -> dict[str, pd.DataFrame]:
    coeffs = {}
    for spec in MODEL_SPECS:
        coeff = read_tsv(run_dir / "models" / spec["model_dir"] / spec["coefficient_file"])
        coeff = numeric(coeff, ["coefficient", "abs_coefficient"])
        coeff["model_id"] = spec["model_id"]
        coeff["display_name"] = spec["display_name"]
        coeff["feature_level"] = spec["feature_level"]
        coeffs[spec["model_id"]] = coeff
    return coeffs


def build_subtype_annotation(root: Path, run_dir: Path, presence: pd.DataFrame) -> pd.DataFrame:
    annotated_path = run_dir / "models/logistic_ipm/coefficients_annotated.tsv"
    if annotated_path.exists():
        columns = [
            "feature",
            "original_id",
            "original_header",
            "aro_accession",
            "ARO Name",
            "Model Name",
            "AMR Gene Family",
            "Drug Class",
            "Resistance Mechanism",
            "CARD Short Name",
            "mechanism_flag",
        ]
        return read_tsv(annotated_path)[columns].drop_duplicates("feature")

    manifest = read_tsv(root / "data/reference_sources/arg/card/2026-05-02/arg_db/arg_reference_manifest.tsv")
    manifest = manifest.rename(columns={"new_id": "feature"}).copy()
    manifest["aro_accession"] = manifest["original_id"].str.extract(r"ARO[:_](\d+)", expand=False)
    manifest["aro_accession"] = manifest["aro_accession"].map(lambda value: f"ARO:{value}" if pd.notna(value) else "")
    aro = read_tsv(root / "data/reference_sources/arg/card/2026-05-02/raw/aro_index.tsv")
    card = aro[CARD_COLUMNS].fillna("").groupby("ARO Accession", as_index=False).agg(
        lambda values: "; ".join(sorted({str(value) for value in values if str(value)}))
    )
    card = card.rename(columns={"ARO Accession": "aro_accession"})
    out = manifest.merge(card, on="aro_accession", how="left")
    return out.drop_duplicates("feature")


def prevalence_for_features(presence: pd.DataFrame, features: list[str], label_column: str) -> pd.DataFrame:
    present = [feature for feature in features if feature in presence.columns]
    if not present:
        return pd.DataFrame(columns=["feature"])
    values = presence.copy()
    values[present] = values[present].astype(int)
    rows = []
    for feature in present:
        row = {"feature": feature}
        for label in ["R", "S"]:
            mask = values[label_column] == label
            total = int(mask.sum())
            count = int(values.loc[mask, feature].sum())
            row[f"{label}_present"] = count
            row[f"{label}_total"] = total
            row[f"{label}_prevalence"] = count / total if total else float("nan")
        row["prevalence_diff_R_minus_S"] = row["R_prevalence"] - row["S_prevalence"]
        rows.append(row)
    return pd.DataFrame(rows)


def top_coefficients_comparison(
    root: Path,
    run_dir: Path,
    coeffs: dict[str, pd.DataFrame],
    top_n: int,
    label_column: str,
    presence_name: str,
    family_summary_name: str,
) -> pd.DataFrame:
    presence = read_tsv(run_dir / presence_name)
    subtype_annotation = build_subtype_annotation(root, run_dir, presence)
    family_map = read_tsv(run_dir / family_summary_name)
    family_map = family_map.rename(
        columns={
            "aggregate_feature": "feature",
            "group_value": "AMR Gene Family",
            "source_feature_count": "family_source_feature_count",
            "overall_present": "family_overall_present",
        }
    )

    rows = []
    for model_id, coeff in coeffs.items():
        top = coeff.sort_values("abs_coefficient", ascending=False).head(top_n).copy()
        if model_id == "python_family":
            top = top.merge(
                family_map[["feature", "AMR Gene Family", "family_source_feature_count", "family_overall_present"]],
                on="feature",
                how="left",
            )
        else:
            top = top.merge(subtype_annotation, on="feature", how="left")
            prev = prevalence_for_features(presence, list(top["feature"]), label_column)
            top = top.merge(prev, on="feature", how="left")
        top["rank"] = range(1, len(top) + 1)
        top["direction"] = top["coefficient"].map(lambda value: "R-associated" if value > 0 else "S-associated")
        rows.append(top)
    out = pd.concat(rows, ignore_index=True, sort=False)
    columns = [
        "model_id",
        "display_name",
        "feature_level",
        "rank",
        "feature",
        "coefficient",
        "abs_coefficient",
        "direction",
        "R_present",
        "R_total",
        "R_prevalence",
        "S_present",
        "S_total",
        "S_prevalence",
        "prevalence_diff_R_minus_S",
        "ARO Name",
        "CARD Short Name",
        "AMR Gene Family",
        "Drug Class",
        "Resistance Mechanism",
        "mechanism_flag",
        "family_source_feature_count",
        "family_overall_present",
        "original_header",
    ]
    for column in columns:
        if column not in out.columns:
            out[column] = ""
    return out[columns]


def coefficient_overlap(coeffs: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    subtype_ids = ["python_subtype", "glmnet_lambda_min", "glmnet_lambda_1se"]
    rows = []
    feature_union = sorted(set().union(*(set(coeffs[mid]["feature"]) for mid in subtype_ids)))
    matrix = pd.DataFrame({"feature": feature_union})
    for model_id in subtype_ids:
        signed = coeffs[model_id][["feature", "coefficient"]].copy()
        signed = signed.rename(columns={"coefficient": f"{model_id}_coefficient"})
        matrix = matrix.merge(signed, on="feature", how="left")

    for a, b in itertools.combinations(subtype_ids, 2):
        set_a = set(coeffs[a]["feature"])
        set_b = set(coeffs[b]["feature"])
        overlap = sorted(set_a & set_b)
        if overlap:
            signed = matrix[matrix["feature"].isin(overlap)].copy()
            concordant = int(
                (
                    signed[f"{a}_coefficient"].map(lambda value: 1 if value > 0 else -1)
                    == signed[f"{b}_coefficient"].map(lambda value: 1 if value > 0 else -1)
                ).sum()
            )
        else:
            concordant = 0
        rows.append(
            {
                "model_a": a,
                "model_b": b,
                "features_a": len(set_a),
                "features_b": len(set_b),
                "overlap": len(overlap),
                "union": len(set_a | set_b),
                "jaccard": len(overlap) / len(set_a | set_b) if (set_a | set_b) else float("nan"),
                "signed_concordant_overlap": concordant,
                "signed_concordance_rate": concordant / len(overlap) if overlap else float("nan"),
            }
        )
    return pd.DataFrame(rows), matrix


def prediction_error_tables(
    run_dir: Path,
    predictions: dict[str, pd.DataFrame],
    split_name: str,
    label_column: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    split = read_tsv(run_dir / split_name)
    metadata_columns = [
        "strain_id",
        "model_drug",
        "model_label",
        label_column,
        "imipenem",
        "ceftazidime",
        "cefepime",
        "ciprofloxacin",
        "mlst",
        "download_source",
        "bioproject",
        "biosample",
        "isolation_country",
        "geographic_location",
        "contig_count",
        "genome_length",
        "n50",
        "split",
    ]
    metadata_columns = unique_preserve_order(metadata_columns)
    metadata = split[[column for column in metadata_columns if column in split.columns]].copy()

    all_errors = []
    correctness = []
    for model_id, pred in predictions.items():
        merged = pred.merge(metadata, on="strain_id", how="left")
        merged["correct"] = merged["label"] == merged["pred"]
        merged["error_type"] = ""
        merged.loc[(merged["label"] == 0) & (merged["pred"] == 1), "error_type"] = "FP"
        merged.loc[(merged["label"] == 1) & (merged["pred"] == 0), "error_type"] = "FN"
        all_errors.append(merged[~merged["correct"]].copy())
        correctness.append(merged[["strain_id", "label", "score", "pred", "correct"]].rename(
            columns={
                "score": f"{model_id}_score",
                "pred": f"{model_id}_pred",
                "correct": f"{model_id}_correct",
            }
        ))

    error_table = pd.concat(all_errors, ignore_index=True, sort=False)
    merged_correctness = correctness[0]
    for table in correctness[1:]:
        merged_correctness = merged_correctness.merge(
            table.drop(columns=["label"]),
            on="strain_id",
            how="inner",
        )
    return error_table, merged_correctness


def paired_model_comparison(correctness: pd.DataFrame) -> pd.DataFrame:
    rows = []
    model_ids = [spec["model_id"] for spec in MODEL_SPECS]
    for a, b in itertools.combinations(model_ids, 2):
        a_correct = correctness[f"{a}_correct"].astype(bool)
        b_correct = correctness[f"{b}_correct"].astype(bool)
        a_only = int((a_correct & ~b_correct).sum())
        b_only = int((~a_correct & b_correct).sum())
        both_correct = int((a_correct & b_correct).sum())
        both_wrong = int((~a_correct & ~b_correct).sum())
        rows.append(
            {
                "model_a": a,
                "model_b": b,
                "a_correct_b_wrong": a_only,
                "a_wrong_b_correct": b_only,
                "both_correct": both_correct,
                "both_wrong": both_wrong,
                "exact_sign_test_p_two_sided": binomial_two_sided(a_only, b_only),
            }
        )
    return pd.DataFrame(rows)


def error_enrichment(
    error_table: pd.DataFrame,
    predictions: dict[str, pd.DataFrame],
    run_dir: Path,
    split_name: str,
    label_column: str,
) -> pd.DataFrame:
    split = read_tsv(run_dir / split_name)
    test_meta = split[split["split"] == "test"].copy()
    rows = []
    for model_id, pred in predictions.items():
        pred_meta = pred.merge(test_meta[["strain_id", "mlst", "download_source", label_column]], on="strain_id")
        model_errors = error_table[error_table["model_id"] == model_id].copy()
        for variable in ["mlst", "download_source"]:
            if model_errors.empty:
                continue
            counts = model_errors[variable].value_counts(dropna=False)
            for value, observed in counts.items():
                population_size = len(pred_meta)
                success_population = int((pred_meta[variable] == value).sum())
                draws = len(model_errors)
                p_value = exact_hypergeom_tail(population_size, success_population, draws, int(observed))
                rows.append(
                    {
                        "model_id": model_id,
                        "error_subset": "all_errors",
                        "variable": variable,
                        "value": value,
                        "observed_errors_with_value": int(observed),
                        "total_errors": int(draws),
                        "test_samples_with_value": success_population,
                        "test_samples": population_size,
                        "hypergeom_p_ge_observed": p_value,
                    }
                )

        fp = model_errors[model_errors["error_type"] == "FP"].copy()
        if not fp.empty:
            s_meta = pred_meta[pred_meta[label_column] == "S"].copy()
            for variable in ["mlst", "download_source"]:
                counts = fp[variable].value_counts(dropna=False)
                for value, observed in counts.items():
                    p_value = exact_hypergeom_tail(
                        len(s_meta),
                        int((s_meta[variable] == value).sum()),
                        len(fp),
                        int(observed),
                    )
                    rows.append(
                        {
                            "model_id": model_id,
                            "error_subset": "FP_only_among_true_S",
                            "variable": variable,
                            "value": value,
                            "observed_errors_with_value": int(observed),
                            "total_errors": int(len(fp)),
                            "test_samples_with_value": int((s_meta[variable] == value).sum()),
                            "test_samples": int(len(s_meta)),
                            "hypergeom_p_ge_observed": p_value,
                        }
                    )

        fn = model_errors[model_errors["error_type"] == "FN"].copy()
        if not fn.empty:
            r_meta = pred_meta[pred_meta[label_column] == "R"].copy()
            for variable in ["mlst", "download_source"]:
                counts = fn[variable].value_counts(dropna=False)
                for value, observed in counts.items():
                    p_value = exact_hypergeom_tail(
                        len(r_meta),
                        int((r_meta[variable] == value).sum()),
                        len(fn),
                        int(observed),
                    )
                    rows.append(
                        {
                            "model_id": model_id,
                            "error_subset": "FN_only_among_true_R",
                            "variable": variable,
                            "value": value,
                            "observed_errors_with_value": int(observed),
                            "total_errors": int(len(fn)),
                            "test_samples_with_value": int((r_meta[variable] == value).sum()),
                            "test_samples": int(len(r_meta)),
                            "hypergeom_p_ge_observed": p_value,
                        }
                    )

    return pd.DataFrame(rows).sort_values("hypergeom_p_ge_observed")


def top_feature_mechanism_summary(top: pd.DataFrame) -> pd.DataFrame:
    subset = top[(top["model_id"] == "python_subtype") & (top["rank"] <= 50)].copy()
    if subset.empty:
        return pd.DataFrame()
    subset["direction"] = subset["coefficient"].map(lambda value: "positive" if value > 0 else "negative")
    rows = []
    for column in ["mechanism_flag", "AMR Gene Family", "Drug Class"]:
        values = subset[column].fillna("").replace("", "unannotated")
        for value, group in subset.assign(_value=values).groupby(["_value", "direction"]):
            rows.append(
                {
                    "summary_field": column,
                    "value": value[0],
                    "direction": value[1],
                    "top50_count": len(group),
                    "max_abs_coefficient": group["abs_coefficient"].max(),
                }
            )
    return pd.DataFrame(rows).sort_values(["summary_field", "top50_count"], ascending=[True, False])


def fmt(value: object, digits: int = 4) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def markdown_table(df: pd.DataFrame, float_digits: int = 4) -> str:
    """Render a small DataFrame as a GitHub-flavored Markdown table without deps."""
    if df.empty:
        return "_No rows._"
    rows = []
    columns = list(df.columns)
    rows.append("| " + " | ".join(columns) + " |")
    rows.append("| " + " | ".join(["---"] * len(columns)) + " |")
    for _, row in df.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.{float_digits}f}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def write_report(
    outdir: Path,
    metrics: pd.DataFrame,
    overlap_summary: pd.DataFrame,
    error_table: pd.DataFrame,
    enrichment: pd.DataFrame,
    paired: pd.DataFrame,
    top: pd.DataFrame,
    report_title: str,
    input_label: str,
    label_column: str,
) -> None:
    py = metrics[metrics["model_id"] == "python_subtype"].iloc[0]
    fam = metrics[metrics["model_id"] == "python_family"].iloc[0]
    glmin = metrics[metrics["model_id"] == "glmnet_lambda_min"].iloc[0]
    glm1se = metrics[metrics["model_id"] == "glmnet_lambda_1se"].iloc[0]

    top_py = top[top["model_id"] == "python_subtype"].head(12)
    top_lines = []
    for _, row in top_py.iterrows():
        name = row.get("CARD Short Name") or row.get("ARO Name") or row["feature"]
        prev = ""
        if pd.notna(row.get("R_prevalence")) and pd.notna(row.get("S_prevalence")):
            prev = (
                f", R {int(row['R_present'])}/{int(row['R_total'])} "
                f"vs S {int(row['S_present'])}/{int(row['S_total'])}"
            )
        top_lines.append(
            f"- `{name}` `{row['coefficient']:.3f}` ({row.get('direction', '')}{prev}; {row.get('AMR Gene Family', '')})"
        )

    py_errors = error_table[error_table["model_id"] == "python_subtype"].copy()
    py_enrich = enrichment[enrichment["model_id"] == "python_subtype"].head(8)
    pair_py_fam = paired[(paired["model_a"] == "python_subtype") & (paired["model_b"] == "python_family")]
    pair_py_glm = paired[(paired["model_a"] == "python_subtype") & (paired["model_b"] == "glmnet_lambda_min")]
    test_n = int(py["n"])
    py_error_count = len(py_errors)
    py_fp_count = int((py_errors["error_type"] == "FP").sum()) if not py_errors.empty else 0
    py_fn_count = int((py_errors["error_type"] == "FN").sum()) if not py_errors.empty else 0
    py_review_lines: list[str] = []
    if py_error_count:
        for variable in ["mlst", "download_source"]:
            if variable in py_errors.columns:
                counts = py_errors[variable].fillna("NA").astype(str).value_counts()
                top_value = counts.index[0]
                top_count = int(counts.iloc[0])
                py_review_lines.append(f"{top_count}/{py_error_count} 个错误样本的 {variable}={top_value}")
        if not py_enrich.empty:
            row = py_enrich.iloc[0]
            py_review_lines.append(
                f"最小富集 p 值来自 {row['error_subset']} / {row['variable']}={row['value']} "
                f"(p={row['hypergeom_p_ge_observed']:.4f})"
            )
    py_review_sentence = (
        "Python subtype 当前没有测试集错误。"
        if not py_review_lines
        else "Python subtype 的主要审查信号是：" + "；".join(py_review_lines) + "。"
    )

    report = [
        f"# {report_title}",
        "",
        "输入：",
        "",
        f"`{input_label}`",
        "",
        "## 核心判断",
        "",
        (
            "Python subtype-level L1 logistic 仍是当前最强 baseline。"
            f"测试集 AUC {py['auc']:.4f}，accuracy {py['accuracy']:.4f}，"
            f"sensitivity {py['sensitivity']:.4f}，specificity {py['specificity']:.4f}，"
            f"ME {py['me']:.4f}，VME {py['vme']:.4f}。它的主要问题不是区分度，"
            f"而是解释稳定性：{int(py['nonzero_coefficients'])} 个非零 subtype feature "
            "说明模型正在利用大量相关 ARG、克隆型和背景信号。"
        ),
        "",
        (
            "family-level 模型显著更稀疏，只有 "
            f"{int(fam['nonzero_coefficients'])} 个非零特征，但牺牲了耐药召回："
            f"测试集 VME 从 {py['vme']:.4f} 升到 {fam['vme']:.4f}。R/glmnet "
            f"lambda.min 也更稀疏，{int(glmin['nonzero_coefficients'])} 个非零特征，"
            f"AUC 接近 Python subtype "
            f"({glmin['auc']:.4f})，但 0.5 阈值下 VME 为 {glmin['vme']:.4f}。"
            f"lambda.1se 进一步稀疏到 {int(glm1se['nonzero_coefficients'])} 个非零特征，"
            f"但 VME 为 {glm1se['vme']:.4f}。"
        ),
        "",
        "## 测试集指标",
        "",
        metrics[
            [
                "model_id",
                "auc",
                "accuracy",
                "sensitivity",
                "specificity",
                "me",
                "vme",
                "tp",
                "tn",
                "fp",
                "fn",
                "nonzero_coefficients",
            ]
        ].pipe(markdown_table),
        "",
        "## 配对比较",
        "",
        (
            f"四组模型用的是同一批 {test_n} 个测试样本，所以不能只看独立指标差值，"
            "还要看同一样本上的 paired error pattern。精确符号检验结果写入 "
            "`paired_model_correctness.tsv`。"
        ),
        "",
    ]
    if not pair_py_fam.empty:
        row = pair_py_fam.iloc[0]
        report.append(
            f"- Python subtype 在 {row['a_correct_b_wrong']} 个 family 判错的样本上判对；"
            f"family 只在 {row['a_wrong_b_correct']} 个 subtype 判错的样本上判对"
            f"（two-sided exact p={row['exact_sign_test_p_two_sided']:.4f}）。"
        )
    if not pair_py_glm.empty:
        row = pair_py_glm.iloc[0]
        report.append(
            f"- Python subtype 在 {row['a_correct_b_wrong']} 个 glmnet lambda.min 判错的样本上判对；"
            f"glmnet lambda.min 在 {row['a_wrong_b_correct']} 个 subtype 判错的样本上判对"
            f"（two-sided exact p={row['exact_sign_test_p_two_sided']:.4f}）。"
        )
    report.extend(
        [
            "",
            "## subtype 系数重叠",
            "",
            markdown_table(overlap_summary),
            "",
            (
                "三个 subtype 模型共享足够多的生物学主题，说明它们捕获的是相近的大方向信号"
                "（OXA/NDM/ADC 加上背景 ARG）。但 feature-level overlap 不高，原因是 CARD "
                "subtype 矩阵高度共线，许多近似 ARG subtype 会互相替代。因此不能把单个 "
                "subtype 系数过度解释成稳定因果 marker。"
            ),
            "",
            "## Python subtype top coefficients",
            "",
            *top_lines,
            "",
            "机制解释：",
            "",
            "- 正向 OXA/NDM/IMP 和部分 beta-lactamase 信号，在 beta-lactam/carbapenem 药物方向上需要结合具体药物机制解释。",
            "- `armA`、AAC/APH、`mphE`、sul/tet 和 efflux 特征更应先视为克隆型、移动元件或背景 proxy，除非有结构或表型特异证据进一步验证。",
            "- 负向 ADC/OXA-51-like/其他 beta-lactamase subtype 系数不应解释成“保护机制”；它们更可能标记敏感 lineage 或 A. baumannii complex 背景差异。",
            "",
            "## 错误样本模式",
            "",
            f"Python subtype 测试集共有 {py_error_count} 个错误："
            f"{py_fp_count} 个 FP，{py_fn_count} 个 FN。",
            "",
        ]
    )
    if not py_errors.empty:
        report.append(
            markdown_table(
                py_errors[
                    [
                        "strain_id",
                        "error_type",
                        "label",
                        "score",
                        "pred",
                        label_column,
                        "mlst",
                        "download_source",
                        "contig_count",
                        "n50",
                    ]
                ]
            )
        )
    report.extend(
        [
            "",
            "Python subtype 错误富集检查：",
            "",
        ]
    )
    if not py_enrich.empty:
        report.append(
            markdown_table(
                py_enrich[
                    [
                        "model_id",
                        "error_subset",
                        "variable",
                        "value",
                        "observed_errors_with_value",
                        "total_errors",
                        "test_samples_with_value",
                        "test_samples",
                        "hypergeom_p_ge_observed",
                    ]
                ],
                float_digits=4,
            )
        )
    report.extend(
        [
            "",
            py_review_sentence
            + " 这本身不能证明数据泄漏，因为高频 MLST 和下载来源在测试集中本来就可能不均衡；"
            "但在声明模型具有可泛化生物学解释前，必须优先审查这些错误模式。",
            "",
            "## 结论边界",
            "",
            "本次分析支持一个有限结论：",
            "",
            (
                "CARD ARG presence-only WGS baseline 可以作为当前候选队列上的药物模型基线，"
                "但这不是完整论文复现。当前结果还缺少论文式 curated ARG reference、"
                "ARG SNP/indel、IS elements、IS-ARG pairs、论文级 QC、clone-aware validation "
                "和 mNGS read-depth 阈值优化。"
            ),
            "",
            "后续模型增强已转向 IS/IS-ARG 特征，而不是继续做另一个宽泛 ARG-only refit。"
            "本地 mBio 笔记和已解析论文明确支持优先测试 `ISAba1-blaOXA-23`、"
            "`ISAba1-blaOXA-169` 和 `ISAba1-blaADC` 这类 interaction。",
            "",
            "## 输出文件",
            "",
            "- `model_metrics_comparison.tsv`",
            "- `nonzero_feature_counts.tsv`",
            "- `top_coefficients_comparison.tsv`",
            "- `coefficient_overlap_summary.tsv`",
            "- `coefficient_overlap_matrix.tsv`",
            "- `error_samples_comparison.tsv`",
            "- `error_enrichment.tsv`",
            "- `paired_model_correctness.tsv`",
            "- `python_subtype_top50_mechanism_summary.tsv`",
        ]
    )
    (outdir / "analysis_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="data/server_analysis/ipm_model_compare_2026-05-03",
        help="Unpacked server-analysis bundle root.",
    )
    parser.add_argument(
        "--run-relative",
        default="output/ipm_minimal",
        help="Run directory relative to --root, e.g. output/caz_minimal.",
    )
    parser.add_argument(
        "--outdir",
        default="output/analysis/ipm_model_compare_2026-05-03",
        help="Analysis output directory.",
    )
    parser.add_argument("--label-column", default="imipenem")
    parser.add_argument("--split-name", default="ipm_split.tsv")
    parser.add_argument("--presence-name", default="ipm_arg_presence.tsv")
    parser.add_argument("--family-summary-name", default="ipm_arg_family_summary.tsv")
    parser.add_argument("--report-title", default="IPM 模型对照分析")
    parser.add_argument("--top-n", type=int, default=50)
    args = parser.parse_args()

    root = Path(args.root)
    run_dir = root / args.run_relative
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    metrics = read_metrics(run_dir)
    coeffs = read_coefficients(run_dir)
    nonzero_rows = []
    for spec in MODEL_SPECS:
        nonzero_rows.append(
            {
                "model_id": spec["model_id"],
                "display_name": spec["display_name"],
                "feature_level": spec["feature_level"],
                "nonzero_coefficients": len(coeffs[spec["model_id"]]),
            }
        )
    nonzero = pd.DataFrame(nonzero_rows)
    metrics = metrics.merge(nonzero[["model_id", "nonzero_coefficients"]], on="model_id", how="left")

    predictions = read_predictions(run_dir)
    top = top_coefficients_comparison(
        root,
        run_dir,
        coeffs,
        args.top_n,
        args.label_column,
        args.presence_name,
        args.family_summary_name,
    )
    overlap_summary, overlap_matrix = coefficient_overlap(coeffs)
    error_table, correctness = prediction_error_tables(run_dir, predictions, args.split_name, args.label_column)
    paired = paired_model_comparison(correctness)
    enrichment = error_enrichment(error_table, predictions, run_dir, args.split_name, args.label_column)
    mechanism_summary = top_feature_mechanism_summary(top)

    metrics.to_csv(outdir / "model_metrics_comparison.tsv", sep="\t", index=False)
    nonzero.to_csv(outdir / "nonzero_feature_counts.tsv", sep="\t", index=False)
    top.to_csv(outdir / "top_coefficients_comparison.tsv", sep="\t", index=False)
    overlap_summary.to_csv(outdir / "coefficient_overlap_summary.tsv", sep="\t", index=False)
    overlap_matrix.to_csv(outdir / "coefficient_overlap_matrix.tsv", sep="\t", index=False)
    error_table.to_csv(outdir / "error_samples_comparison.tsv", sep="\t", index=False)
    enrichment.to_csv(outdir / "error_enrichment.tsv", sep="\t", index=False)
    paired.to_csv(outdir / "paired_model_correctness.tsv", sep="\t", index=False)
    mechanism_summary.to_csv(outdir / "python_subtype_top50_mechanism_summary.tsv", sep="\t", index=False)
    write_report(
        outdir,
        metrics,
        overlap_summary,
        error_table,
        enrichment,
        paired,
        top,
        args.report_title,
        str(run_dir),
        args.label_column,
    )

    print(f"Metrics rows: {len(metrics)}")
    print(f"Error rows: {len(error_table)}")
    print(f"Output directory: {outdir}")


if __name__ == "__main__":
    main()
