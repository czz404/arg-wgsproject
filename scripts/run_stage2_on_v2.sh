#!/usr/bin/env bash
# Run v9 Stage 2 single-direction calibration on the existing v2 Stage 1 outputs.
# Uses WGS_ROOT for run data. Usage:
#   bash scripts/run_stage2_on_v2.sh
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${WGS_ROOT:-$REPO}"
OUTBASE="$ROOT"/output/ipm_minimal/models
FEATURES="$ROOT"/output/ipm_minimal/features
ANALYSIS="$ROOT"/output/ipm_minimal/analysis
SPLIT="$ROOT"/output/ipm_minimal/ipm_split.tsv

OUTDIR="$OUTBASE/stage2_on_v2_2026-05-10b"
mkdir -p "$OUTDIR"

cd "$REPO"
python scripts/train_stage2_calibration.py \
  --stage1-random-dir                       "$OUTBASE/logistic_ipm_curated_v2_random_oof_me_constrained" \
  --stage1-leave-mlst2-dir                  "$OUTBASE/logistic_ipm_curated_v2_leave_mlst2_oof_me_constrained" \
  --stage1-leave-bioproject-prjna384060-dir "$OUTBASE/logistic_ipm_curated_v2_leave_bioproject_PRJNA384060_oof_me_constrained" \
  --stage1-leave-bioproject-prjna545079-dir "$OUTBASE/logistic_ipm_curated_v2_leave_bioproject_PRJNA545079_oof_me_constrained" \
  --mechanism-presence-tsv   "$FEATURES/ipm_oxa_isaba_context_presence.tsv" \
  --passthrough-evidence-tsv "$ANALYSIS/ipm_passthrough_evidence_2026-05-09_v8/passthrough_evidence.tsv" \
  --curated-v2-tsv           "$ANALYSIS/curated_ipm_features_2026-05-09_v2/ipm_curated_arg_plus_isarg_model_ready_presence.tsv" \
  --split-tsv                "$SPLIT" \
  --outdir                   "$OUTDIR" \
  --seed 42 \
  --stage2-c 1.0 \
  --s-cutoff 0.20 \
  --r-cutoff 0.70 \
  2>&1 | tee "$OUTDIR/stage2.log"
