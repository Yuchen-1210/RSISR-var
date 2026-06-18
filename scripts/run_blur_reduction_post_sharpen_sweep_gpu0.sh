#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES=0

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
OUT=results/codebook_expansion/blur_reduction_20260618/13_post_sharpen_sweep
C2=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/VQVAE_codebook_5120_loveda_residual_frest_scale_matched.pth
C2_CENTERS=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt
STAGE12=results/codebook_expansion/blur_reduction_20260618/12_c2_tailblock_lora_teacher_mid_earlysave_r4/stage1-last.pth

mkdir -p "$OUT"

echo "[run] deterministic post-sharpen sweep on GPU0 -> $OUT"

CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_vqvae_post_sharpen_sweep.py \
  --output_dir "$OUT" \
  --kmeans_centers "$C2_CENTERS" \
  --model "C2_expanded_only|plain|$C2|5120" \
  --model "12_teacher_mid_last|stage1|$STAGE12|5120" \
  --sharpen none \
  --sharpen unsharp:0.25:9 \
  --sharpen unsharp:0.5:9 \
  --sharpen unsharp:0.75:9 \
  --batch_size 8 \
  --device cuda:0

echo "[run] post-sharpen sweep done"
