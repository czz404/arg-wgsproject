#!/usr/bin/env python3
"""Build a standard bacterial mainline task manifest from the PPT table.

The manifest keeps only the bacterial species / drug scopes that fit the
current ARG / IS-ARG mainline without requiring extra feature families such as
QRDR SNPs, porin-loss models, or fungal workflows.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


COMMON_RUNNER = "scripts/run_mainline_download_task.py"


INCLUDED_TASKS = [
    {
        "task_id": "abaumannii_carbapenem_public",
        "execution_task_id": "abaumannii_ipm_full_public_jcm",
        "species_zh": "鲍曼不动杆菌",
        "species_latin": "Acinetobacter baumannii",
        "drug_scope": "carbapenem",
        "mechanism_summary": "OXA-23 / OXA-24 / IMP / VIM / NDM; IS context relevant",
        "feature_mode": "arg_plus_isarg",
        "why_kept": "Current mainline already supports A. baumannii; mechanism is compatible with ARG + IS-ARG style features.",
        "runnable_now": "yes",
        "runner": COMMON_RUNNER,
        "metadata_source": "paper/jcm.01805-22-s0002.xlsx",
        "notes": "Use imipenem as the first concrete starter task; meropenem can be added later if a clean public AST source is prepared.",
    },
    {
        "task_id": "kpneumoniae_3gc_public",
        "execution_task_id": "",
        "species_zh": "肺炎克雷伯菌",
        "species_latin": "Klebsiella pneumoniae",
        "drug_scope": "third_generation_cephalosporin",
        "mechanism_summary": "CTX-M / TEM / SHV",
        "feature_mode": "arg_only",
        "why_kept": "Classic ESBL-mediated phenotype, compatible with current presence/absence mainline.",
        "runnable_now": "no",
        "runner": COMMON_RUNNER,
        "metadata_source": "",
        "notes": "Keep as a separate task from carbapenem to preserve label clarity.",
    },
    {
        "task_id": "kpneumoniae_carbapenem_public",
        "execution_task_id": "",
        "species_zh": "肺炎克雷伯菌",
        "species_latin": "Klebsiella pneumoniae",
        "drug_scope": "carbapenem",
        "mechanism_summary": "KPC / NDM / OXA-48 / IMP / VIM",
        "feature_mode": "arg_only",
        "why_kept": "Dominated by plasmid-mediated carbapenemase ARGs; no new feature family is needed for a first-pass mainline.",
        "runnable_now": "no",
        "runner": COMMON_RUNNER,
        "metadata_source": "",
        "notes": "If polymyxin is added later, treat it as a separate task because the mechanism is mixed.",
    },
    {
        "task_id": "ecoli_3gc_public",
        "execution_task_id": "",
        "species_zh": "大肠埃希菌",
        "species_latin": "Escherichia coli",
        "drug_scope": "third_generation_cephalosporin",
        "mechanism_summary": "CTX-M / TEM / SHV",
        "feature_mode": "arg_only",
        "why_kept": "Classic ESBL/3GC task that fits the current ARG-only mainline.",
        "runnable_now": "no",
        "runner": COMMON_RUNNER,
        "metadata_source": "",
        "notes": "Exclude fluoroquinolone from the mainline task list because QRDR SNP features would be required.",
    },
    {
        "task_id": "ecoli_carbapenem_public",
        "execution_task_id": "",
        "species_zh": "大肠埃希菌",
        "species_latin": "Escherichia coli",
        "drug_scope": "carbapenem",
        "mechanism_summary": "NDM / KPC / IMP / VIM / OXA-48",
        "feature_mode": "arg_only",
        "why_kept": "Carbapenemase-driven phenotype is still ARG-compatible in the current mainline.",
        "runnable_now": "no",
        "runner": COMMON_RUNNER,
        "metadata_source": "",
        "notes": "Exclude fluoroquinolone and polymyxin from this standard list for now.",
    },
    {
        "task_id": "saureus_methicillin_public",
        "execution_task_id": "saureus_methicillin_public",
        "species_zh": "金黄色葡萄球菌",
        "species_latin": "Staphylococcus aureus",
        "drug_scope": "cefoxitin under methicillin/MRSA scope",
        "mechanism_summary": "mecA / mecC / SCCmec",
        "feature_mode": "arg_only",
        "why_kept": "Single dominant marker task; mecA-style models are the cleanest fit for the current mainline.",
        "runnable_now": "download_qc_current",
        "runner": COMMON_RUNNER,
        "metadata_source": "paper/Machine learning-selected minimal features drive high-accuracy rule-based antibiotic susceptibility predictions for Staphylococcus aureus via metagenomic sequencing/spectrum.00556-25-s0002.xlsx",
        "notes": "Current active paper-derived WGS assembly download/QC task. Primary model label is cefoxitin R/S; methicillin and oxacillin are retained only for audit/concordance, not merged into a composite label.",
    },
    {
        "task_id": "sepidermidis_methicillin_public",
        "execution_task_id": "",
        "species_zh": "表皮葡萄球菌",
        "species_latin": "Staphylococcus epidermidis",
        "drug_scope": "methicillin",
        "mechanism_summary": "mecA / SCCmec",
        "feature_mode": "arg_only",
        "why_kept": "Same simple mecA-style pattern as S. aureus, with no extra feature family required.",
        "runnable_now": "no",
        "runner": COMMON_RUNNER,
        "metadata_source": "",
        "notes": "Keep separate from S. aureus because label prevalence and epidemiology differ.",
    },
    {
        "task_id": "efaecium_vancomycin_public",
        "execution_task_id": "",
        "species_zh": "屎肠球菌",
        "species_latin": "Enterococcus faecium",
        "drug_scope": "vancomycin",
        "mechanism_summary": "vanA / vanB",
        "feature_mode": "arg_only",
        "why_kept": "Canonical vancomycin-resistance task with a dominant ARG mechanism.",
        "runnable_now": "no",
        "runner": COMMON_RUNNER,
        "metadata_source": "",
        "notes": "Treat as a standalone task, not merged with E. faecalis.",
    },
    {
        "task_id": "efaecalis_vancomycin_public",
        "execution_task_id": "",
        "species_zh": "粪肠球菌",
        "species_latin": "Enterococcus faecalis",
        "drug_scope": "vancomycin",
        "mechanism_summary": "vanA / vanB",
        "feature_mode": "arg_only",
        "why_kept": "Canonical vancomycin-resistance task with a dominant ARG mechanism.",
        "runnable_now": "no",
        "runner": COMMON_RUNNER,
        "metadata_source": "",
        "notes": "Keep separate from E. faecium because the species boundaries and prevalence differ.",
    },
]


EXCLUDED_ITEMS = [
    {
        "species_zh": "铜绿假单胞菌",
        "species_latin": "Pseudomonas aeruginosa",
        "drug_scope": "carbapenem",
        "reason": "Needs porin-loss / efflux context; ARG-only mainline is not enough.",
    },
    {
        "species_zh": "大肠埃希菌",
        "species_latin": "Escherichia coli",
        "drug_scope": "fluoroquinolone",
        "reason": "Requires QRDR SNP / mutation features such as gyrA / parC.",
    },
    {
        "species_zh": "大肠埃希菌",
        "species_latin": "Escherichia coli",
        "drug_scope": "polymyxin",
        "reason": "Mechanism is mixed; chromosomal background would need extra curation beyond the ARG-only mainline.",
    },
    {
        "species_zh": "肺炎克雷伯菌",
        "species_latin": "Klebsiella pneumoniae",
        "drug_scope": "polymyxin",
        "reason": "Mechanism is mixed; keep out of the standard mainline list for now.",
    },
    {
        "species_zh": "阴沟肠杆菌复合群",
        "species_latin": "Enterobacter cloacae complex",
        "drug_scope": "carbapenem",
        "reason": "Species-complex taxonomy and AmpC / porin background need extra curation.",
    },
    {
        "species_zh": "流感嗜血杆菌",
        "species_latin": "Haemophilus influenzae",
        "drug_scope": "penicillin",
        "reason": "PBP mutation-heavy task; not a clean ARG-only mainline fit.",
    },
    {
        "species_zh": "肺炎链球菌",
        "species_latin": "Streptococcus pneumoniae",
        "drug_scope": "macrolide",
        "reason": "Mutation / target-site features are important; not a clean current fit.",
    },
    {
        "species_zh": "曲霉",
        "species_latin": "Aspergillus spp.",
        "drug_scope": "azole",
        "reason": "Fungal workflow is different from the bacterial mainline.",
    },
    {
        "species_zh": "念珠菌",
        "species_latin": "Candida spp.",
        "drug_scope": "azole",
        "reason": "Fungal workflow is different from the bacterial mainline.",
    },
]


def write_tsv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"No rows to write for {path}")
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, included: list[dict[str, str]], excluded: list[dict[str, str]]) -> None:
    lines: list[str] = []
    lines.extend(
        [
            "# WGS 主线细菌标准任务清单",
            "",
            "更新日期：2026-06-04",
            "",
            "这份清单只保留当前主线能直接跑的细菌任务：即可以用当前 ARG / IS-ARG 主线完成，不需要额外补 QRDR SNP、porin-loss、efflux、或真菌专用流程的任务。",
            "",
            "## 入选原则",
            "",
            "```text",
            "1. 物种和药物机制要能落到当前主线的特征类型里。",
            "2. 优先保留 ARG-only 或 ARG+IS-ARG 即可解释的任务。",
            "3. 排除需要 mutation-heavy、species-complex 或 fungal-specific 额外流程的任务。",
            "4. 保留 species-drug 粒度，避免把不同机制硬合并。",
            "```",
            "",
            "## 标准任务清单",
            "",
            "| task_id | execution_task_id | 物种 | 药物范围 | feature_mode | runnable_now | runner |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in included:
        lines.append(
            f"| `{row['task_id']}` | `{row['execution_task_id']}` | {row['species_zh']} / *{row['species_latin']}* | {row['drug_scope']} | `{row['feature_mode']}` | `{row['runnable_now']}` | `{row['runner']}` |"
        )

    lines.extend(
        [
            "",
            "## 排除项",
            "",
            "| 物种 | 药物范围 | 为什么排除 |",
            "| --- | --- | --- |",
        ]
    )
    for row in excluded:
        lines.append(
            f"| {row['species_zh']} / *{row['species_latin']}* | {row['drug_scope']} | {row['reason']} |"
        )

    lines.extend(
        [
            "",
            "## 使用方式",
            "",
            "1. 先把每个 task_id 对应的 metadata / accession / genome id 准备出来。",
            "2. 统一入口是 `scripts/run_mainline_download_task.py`，任务定义放在 `configs/mainline_bacteria_download_tasks.json`。",
            "3. 可直接运行的任务以 `configs/mainline_bacteria_download_tasks.json` 中的 `runnable_now=true` 为准；当前下载/QC 任务是 `saureus_methicillin_public`。",
            "4. 其它任务先补 metadata 来源，再把 `metadata.type` 切到可下载状态后接入同一入口。",
        ]
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--md",
        default=None,
    )
    parser.add_argument(
        "--tsv",
        default=None,
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    md_path = Path(args.md) if args.md else repo_root / "doc" / "project" / "WGS主线细菌标准任务清单_2026-05-19.md"
    tsv_path = Path(args.tsv) if args.tsv else repo_root / "doc" / "project" / "WGS主线细菌标准任务清单_2026-05-19.tsv"

    write_tsv(tsv_path, INCLUDED_TASKS)
    write_markdown(md_path, INCLUDED_TASKS, EXCLUDED_ITEMS)

    print(f"Wrote {md_path}")
    print(f"Wrote {tsv_path}")
    print(f"Included tasks: {len(INCLUDED_TASKS)}")
    print(f"Excluded items: {len(EXCLUDED_ITEMS)}")


if __name__ == "__main__":
    main()
