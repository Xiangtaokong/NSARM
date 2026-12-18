#!/usr/bin/env bash
# NSARM post-processing only (use when inference outputs already exist).
# Produces the two released variants from the raw two-branch inference outputs.

set -e

# ============= MODIFY THESE =============
INFER=results/inference          # contains no_adjust/ and adjust_last_sum/
META=data/test/path_caption      # one {dataset}.jsonl per dataset (LQ paths)
FINAL=results/final
VARIANT=both                     # A | F | both
# ========================================

python3 tools/postproc.py \
    --infer_dir ${INFER} \
    --meta_dir  ${META} \
    --out_dir   ${FINAL} \
    --variant   ${VARIANT}

echo ""
echo "Done. Results:"
echo "  ${FINAL}/NSARM_A_fused_refine/   <- with refinement"
echo "  ${FINAL}/NSARM_F_no_refine/      <- without refinement"
