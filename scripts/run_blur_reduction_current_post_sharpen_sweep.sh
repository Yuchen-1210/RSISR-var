#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
OUT=results/codebook_expansion/blur_reduction_20260618/16_active_blur_diagnosis_20260619/post_sharpen_current_models

C2=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/VQVAE_codebook_5120_loveda_residual_frest_scale_matched.pth
CODEBOOK_ONLY=results/codebook_expansion/blur_reduction_20260618/10_c2_codebook_only_hfstrong_long/codebook-only-last.pth
DECODER_31=results/codebook_expansion/blur_reduction_20260618/31_c2_tail2block_lora_continuous_preserve_hf_r4_long/stage1-last.pth
DECODER_32=results/codebook_expansion/blur_reduction_20260618/32_c2_tail2block_lora_continuous_preserve_gt_hf_r4/stage1-step-0003000.pth

mkdir -p "$OUT"

echo "[run] current model post-sharpen sweep -> $OUT"
echo "[run] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

"$PYTHON" scripts/evaluate_vqvae_post_sharpen_sweep.py \
  --output_dir "$OUT" \
  --model "C2_expanded_only|plain|$C2|5120" \
  --model "10_codebook_only|plain|$CODEBOOK_ONLY|5120" \
  --model "31_decoder_lora|stage1|$DECODER_31|5120" \
  --model "32_gt_hf_step3000|stage1|$DECODER_32|5120" \
  --sharpen none \
  --sharpen unsharp:0.25:9 \
  --sharpen unsharp:0.5:9 \
  --sharpen unsharp:0.75:9 \
  --sharpen unsharp:1.0:9 \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/run.log"

echo "[run] done"
