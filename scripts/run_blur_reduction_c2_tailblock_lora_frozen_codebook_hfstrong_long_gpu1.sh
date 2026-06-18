#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES=1
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
OUT=results/codebook_expansion/blur_reduction_20260618/11_c2_tailblock_lora_frozen_codebook_hfstrong_long_r4
C2_CENTERS=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt

mkdir -p "$OUT"

echo "[run] C2 up.4.block.2+conv_out LoRA, frozen codebook, 10 epochs high-frequency-heavy loss on physical GPU1 -> $OUT"

"$PYTHON" scripts/train_vqvae_codebook_decoder_lora.py \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT" \
  --multi_gpu none \
  --device cuda:0 \
  --batch_size 4 \
  --epochs 10 \
  --lr 5e-6 \
  --freeze_codebook \
  --lora_rank 4 \
  --lora_alpha 4 \
  --lora_target_include up.4.block.2,conv_out \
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
  --save_every 500

echo "[run] training finished; running reconstruction and code usage evaluation"
"$PYTHON" scripts/evaluate_vqvae_recon_usage.py \
  --model_kind stage1 \
  --ckpt "$OUT/stage1-last.pth" \
  --kmeans_centers "$C2_CENTERS" \
  --output_json "$OUT/eval_recon_usage.json" \
  --code_usage_csv "$OUT/code_usage.csv" \
  --preview "$OUT/eval_preview.png" \
  --batch_size 8 \
  --device cuda:0

echo "[run] running high-frequency evaluation"
"$PYTHON" scripts/evaluate_vqvae_highfreq.py \
  --model_kind stage1 \
  --model "C2_tailblock_lora_frozen_codebook_hfstrong_long_r4|$OUT/stage1-last.pth|5120" \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT/highfreq_eval" \
  --batch_size 8 \
  --device cuda:0

echo "[run] done"
