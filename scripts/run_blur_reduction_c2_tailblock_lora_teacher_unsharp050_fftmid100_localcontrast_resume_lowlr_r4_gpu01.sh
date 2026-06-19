#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES=0,1
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
OUT=results/codebook_expansion/blur_reduction_20260618/24_c2_tailblock_lora_teacher_unsharp050_fftmid100_localcontrast_resume_lowlr_r4
RESUME=results/codebook_expansion/blur_reduction_20260618/23_c2_tailblock_lora_teacher_unsharp050_fftmid100_localcontrast_r4/stage1-last.pth
C2_CENTERS=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt

mkdir -p "$OUT"

echo "[run] resume C2 tail-block decoder LoRA from 23, lr=1e-6, +5 epochs -> $OUT"

"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train_vqvae_codebook_decoder_lora.py \
  --kmeans_centers "$C2_CENTERS" \
  --resume_stage1_ckpt "$RESUME" \
  --output_dir "$OUT" \
  --multi_gpu ddp \
  --batch_size 2 \
  --epochs 5 \
  --lr 1e-6 \
  --freeze_codebook \
  --lora_rank 4 \
  --lora_alpha 4 \
  --lora_target_include up.4.block.2.conv1,up.4.block.2.conv2,conv_out \
  --mse_weight 0.0 \
  --l1_weight 1.0 \
  --sobel_weight 1.0 \
  --laplacian_weight 0.5 \
  --highpass_weight 1.0 \
  --highpass_kernel_size 9 \
  --local_contrast_weight 1.0 \
  --local_contrast_kernel_size 9 \
  --fft_highfreq_weight 1.0 \
  --fft_highfreq_min_radius 0.35 \
  --teacher_sobel_weight 0.25 \
  --teacher_laplacian_weight 0.25 \
  --teacher_highpass_weight 0.5 \
  --teacher_unsharp_strength 0.50 \
  --teacher_unsharp_kernel_size 9 \
  --perceptual_weight 0.0 \
  --perceptual_type none \
  --vq_weight 0.25 \
  --log_every 20 \
  --preview_every 250 \
  --save_every 500 \
  --keep_checkpoints_every 500 \
  2>&1 | tee "$OUT/train.log"

echo "[run] training finished; running reconstruction and code usage evaluation"
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_vqvae_recon_usage.py \
  --model_kind stage1 \
  --ckpt "$OUT/stage1-last.pth" \
  --kmeans_centers "$C2_CENTERS" \
  --output_json "$OUT/eval_recon_usage.json" \
  --code_usage_csv "$OUT/code_usage.csv" \
  --preview "$OUT/eval_preview.png" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_recon_usage.log"

echo "[run] running high-frequency evaluation"
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_vqvae_highfreq.py \
  --model_kind stage1 \
  --model "C2_tailblock_lora_teacher_unsharp050_fftmid100_localcontrast_resume_lowlr_r4|$OUT/stage1-last.pth|5120" \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT/highfreq_eval" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_highfreq.log"

echo "[run] done"
