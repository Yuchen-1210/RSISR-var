#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
ROOT=results/codebook_expansion/blur_reduction_20260618
OUT="$ROOT/48_c2_alldecoder_lora_spike_diagnostic_from46_step10600"
C2_CENTERS=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt
RESUME="$ROOT/46_c2_alldecoder_lora_hf_lowpass_guard_from36_r4/stage1-step-0010600.pth"

mkdir -p "$OUT"

echo "[run] 48 diagnostic: resume 46 step10600 and stop at first total_loss spike > 2.0 -> $OUT"
echo "[run] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

"$PYTHON" scripts/train_vqvae_codebook_decoder_lora.py \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT" \
  --resume_stage1_ckpt "$RESUME" \
  --resume_allow_lora_target_mismatch \
  --multi_gpu data_parallel \
  --data_parallel_device_ids 0_1 \
  --device cuda:0 \
  --batch_size 4 \
  --epochs 1 \
  --max_steps 10800 \
  --lr 1e-7 \
  --freeze_codebook \
  --lora_rank 4 \
  --lora_alpha 4 \
  --mse_weight 0.0 \
  --l1_weight 0.15 \
  --sobel_weight 0.50 \
  --laplacian_weight 0.75 \
  --highpass_weight 2.00 \
  --highpass_kernel_size 9 \
  --local_contrast_weight 2.50 \
  --local_contrast_kernel_size 9 \
  --fft_highfreq_weight 2.50 \
  --fft_highfreq_min_radius 0.35 \
  --edge_highpass_weight 0.0 \
  --edge_highpass_gain 4.0 \
  --edge_highpass_max_weight 8.0 \
  --teacher_source expanded_quantized \
  --teacher_recon_weight 0.0 \
  --teacher_lowpass_weight 0.75 \
  --teacher_lowpass_kernel_size 15 \
  --teacher_sobel_weight 0.25 \
  --teacher_laplacian_weight 0.25 \
  --teacher_highpass_weight 0.75 \
  --teacher_unsharp_strength 0.50 \
  --teacher_unsharp_kernel_size 9 \
  --continuous_preserve_teacher_source base_continuous_quant_conv_post \
  --continuous_preserve_l1_weight 1.00 \
  --continuous_preserve_sobel_weight 0.50 \
  --continuous_preserve_highpass_weight 1.00 \
  --perceptual_weight 0.0 \
  --perceptual_type none \
  --vq_weight 0.0 \
  --amp none \
  --grad_clip 0.5 \
  --log_every 20 \
  --preview_every 100 \
  --save_every 100 \
  --keep_checkpoints_every 100 \
  --loss_spike_threshold 2.0 \
  --loss_spike_action error \
  --loss_spike_save_images \
  2>&1 | tee "$OUT/train_spike_diagnostic.log"
