#!/usr/bin/env bash
# Full NSARM pipeline: inference → post-processing → results
# Paper Table 1: NSARM-A (with refinement) and NSARM-F (without refinement)

set -e

# ============= MODIFY THESE =============
CKPT=checkpoints/NSARM_final.pth
VAE=weights/infinity_vae_d56_f8_14_patchify.pth
T5=weights/T5
META=data/test/path_caption    # one {dataset}.jsonl per dataset
OUTDIR=results
# ========================================

INFER=${OUTDIR}/inference
FINAL=${OUTDIR}/final

echo "===== Step 1: Inference (no_adjust + adjust_last_sum) ====="
python3 tools/infer_both.py \
    --ckpt  ${CKPT} \
    --meta  ${META} \
    --out   ${INFER} \
    --vae   ${VAE} \
    --t5    ${T5}

echo "===== Step 2: Color-fix + wavelet post-processing ====="
# Reads from ${INFER}, reads LQ paths from ${META}, writes to ${FINAL}
python3 tools/postproc.py \
    --infer_dir ${INFER} \
    --meta_dir  ${META} \
    --out_dir   ${FINAL} \
    --variant   both

echo ""
echo "Done. Results:"
echo "  ${FINAL}/NSARM_A_fused_refine/   <- paper 'ours (with refinement)'"
echo "  ${FINAL}/NSARM_F_no_refine/      <- paper 'ours (without refinement)'"
