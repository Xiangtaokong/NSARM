#!/usr/bin/env bash
# NSARM inference only (no post-processing).
# Generates the two raw branches from the single released checkpoint:
#   no_adjust/        - backbone only (no refiner)
#   adjust_last_sum/  - with refiner
# Run scripts/postprocess.sh afterwards to obtain the two released variants.

set -e

# ============= MODIFY THESE =============
CKPT=checkpoints/NSARM_final.pth
VAE=weights/infinity_vae_d56_f8_14_patchify.pth
T5=weights/T5
META=data/test/path_caption      # one {dataset}.jsonl per dataset
OUT=results/inference
GPU=0
# ========================================

CUDA_VISIBLE_DEVICES=${GPU} python3 tools/infer_both.py \
    --ckpt ${CKPT} \
    --meta ${META} \
    --out  ${OUT} \
    --vae  ${VAE} \
    --t5   ${T5} \
    --ats  adjust_last_sum,no_adjust

echo ""
echo "Inference done. Raw outputs:"
echo "  ${OUT}/adjust_last_sum/   (with refiner)"
echo "  ${OUT}/no_adjust/         (backbone only)"
