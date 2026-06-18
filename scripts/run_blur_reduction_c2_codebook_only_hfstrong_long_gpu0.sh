#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES=0

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
OUT=results/codebook_expansion/blur_reduction_20260618/10_c2_codebook_only_hfstrong_long
C2_VAE=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/VQVAE_codebook_5120_loveda_residual_frest_scale_matched.pth

mkdir -p "$OUT"

echo "[run] C2 codebook-only high-frequency long training -> $OUT"

"$PYTHON" scripts/train_vqvae_codebook_only.py \
  --vae_ckpt "$C2_VAE" \
  --output_dir "$OUT" \
  --batch_size 4 \
  --epochs 10 \
  --lr 5e-6 \
  --mse_weight 0.0 \
  --l1_weight 0.5 \
  --sobel_weight 2.0 \
  --laplacian_weight 1.0 \
  --highpass_weight 2.0 \
  --highpass_kernel_size 9 \
  --perceptual_weight 0.0 \
  --perceptual_type none \
  --vq_weight 0.25 \
  --log_every 20 \
  --preview_every 250 \
  --save_every 500 \
  --device cuda:0

echo "[run] training finished; running reconstruction and code usage evaluation"
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_vqvae_recon_usage.py \
  --model_kind plain \
  --ckpt "$OUT/codebook-only-last.pth" \
  --plain_vocab_size 5120 \
  --output_json "$OUT/eval_recon_usage.json" \
  --code_usage_csv "$OUT/code_usage.csv" \
  --preview "$OUT/eval_preview.png" \
  --batch_size 8 \
  --device cuda:0

echo "[run] running high-frequency evaluation"
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_vqvae_highfreq.py \
  --model_kind plain \
  --model "C2_codebook_only_hfstrong_long|$OUT/codebook-only-last.pth|5120" \
  --output_dir "$OUT/highfreq_eval" \
  --batch_size 8 \
  --device cuda:0

echo "[run] done"
