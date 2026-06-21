#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
ROOT=results/codebook_expansion/blur_reduction_20260618
OUT="$ROOT/70_c2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu"
C2_CENTERS=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt

mkdir -p "$OUT"

echo "[run] 70: fresh C2; train new code rows with recon-grad; all-decoder LoRA rank16; residual-delta guarded loss -> $OUT"
echo "[run] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

"$PYTHON" scripts/train_vqvae_codebook_decoder_lora.py \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT" \
  --multi_gpu none \
  --device cuda:0 \
  --batch_size 4 \
  --epochs 3 \
  --max_new_steps 1200 \
  --lr 2e-7 \
  --codebook_lr 2e-6 \
  --lora_lr 2e-7 \
  --codebook_recon_grad \
  --lora_parts decoder \
  --lora_rank 16 \
  --lora_alpha 16 \
  --mse_weight 0.0 \
  --l1_weight 0.20 \
  --sobel_weight 0.25 \
  --laplacian_weight 0.25 \
  --highpass_weight 0.50 \
  --highpass_kernel_size 9 \
  --local_contrast_weight 0.50 \
  --local_contrast_kernel_size 9 \
  --fft_highfreq_weight 0.50 \
  --fft_highfreq_min_radius 0.35 \
  --edge_highpass_weight 0.0 \
  --teacher_source expanded_quantized \
  --teacher_recon_weight 0.0 \
  --teacher_lowpass_weight 1.00 \
  --teacher_lowpass_kernel_size 15 \
  --teacher_sobel_weight 0.0 \
  --teacher_laplacian_weight 0.0 \
  --teacher_highpass_weight 0.0 \
  --teacher_unsharp_strength 0.0 \
  --teacher_unsharp_kernel_size 9 \
  --delta_teacher_source expanded_quantized \
  --delta_l1_weight 0.50 \
  --delta_sobel_weight 0.50 \
  --delta_laplacian_weight 0.50 \
  --delta_highpass_weight 1.00 \
  --delta_highpass_kernel_size 9 \
  --delta_local_contrast_weight 0.75 \
  --delta_local_contrast_kernel_size 9 \
  --delta_fft_highfreq_weight 0.75 \
  --delta_fft_highfreq_min_radius 0.35 \
  --delta_magnitude_weight 0.02 \
  --continuous_preserve_teacher_source base_continuous_quant_conv_post \
  --continuous_preserve_l1_weight 1.00 \
  --continuous_preserve_sobel_weight 0.25 \
  --continuous_preserve_highpass_weight 0.50 \
  --perceptual_weight 0.0 \
  --perceptual_type none \
  --vq_weight 0.05 \
  --amp none \
  --grad_clip 0.5 \
  --loss_spike_threshold 2.0 \
  --loss_spike_action error \
  --loss_spike_save_images \
  --log_every 10 \
  --preview_every 100 \
  --save_every 300 \
  --keep_checkpoints_every 300 \
  2>&1 | tee "$OUT/train_single_gpu.log"

echo "[run] training finished; running reconstruction and code usage evaluation"
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "$PYTHON" scripts/evaluate_vqvae_recon_usage.py \
  --model_kind stage1 \
  --ckpt "$OUT/stage1-last.pth" \
  --kmeans_centers "$C2_CENTERS" \
  --output_json "$OUT/eval_recon_usage.json" \
  --code_usage_csv "$OUT/code_usage.csv" \
  --preview "$OUT/eval_preview.png" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_recon_usage.log"

echo "[run] running high-frequency evaluation for last checkpoint"
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "$PYTHON" scripts/evaluate_vqvae_highfreq.py \
  --model_kind stage1 \
  --model "C2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu|$OUT/stage1-last.pth|5120" \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT/highfreq_eval" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_highfreq.log"

for STEP in 300 600 900 1200; do
  CKPT="$OUT/stage1-step-$(printf '%07d' "$STEP").pth"
  if [[ -f "$CKPT" ]]; then
    echo "[run] running high-frequency checkpoint evaluation: step=$STEP"
    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "$PYTHON" scripts/evaluate_vqvae_highfreq.py \
      --model_kind stage1 \
      --model "C2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu_step${STEP}|$CKPT|5120" \
      --kmeans_centers "$C2_CENTERS" \
      --output_dir "$OUT/checkpoint_eval_step${STEP}_highfreq" \
      --batch_size 8 \
      --device cuda:0 \
      2>&1 | tee "$OUT/eval_highfreq_step${STEP}.log"
  fi
done

echo "[run] running stage1 continuous reconstruction evaluation"
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "$PYTHON" scripts/evaluate_vqvae_continuous_recon.py \
  --model_kind stage1 \
  --path_type quant_conv_post \
  --stage1_ckpt "$OUT/stage1-last.pth" \
  --kmeans_centers "$C2_CENTERS" \
  --output_json "$OUT/continuous_stage1_quant_conv_post.json" \
  --preview "$OUT/continuous_stage1_quant_conv_post.png" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_continuous_stage1.log"

echo "[run] refreshing current blur-goal comparison"
"$PYTHON" scripts/build_current_blur_goal_report.py \
  2>&1 | tee "$OUT/build_current_blur_goal_report.log"

echo "[run] done"
