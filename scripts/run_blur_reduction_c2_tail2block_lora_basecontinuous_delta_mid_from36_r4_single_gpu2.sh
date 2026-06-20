#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
ROOT=results/codebook_expansion/blur_reduction_20260618
OUT="$ROOT/52_c2_tail2block_lora_basecontinuous_delta_mid_from36_r4_single_gpu"
C2_CENTERS=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt
RESUME="$ROOT/36_c2_tail2block_lora_hf_lowpass_guard_from34_r4/stage1-last.pth"

mkdir -p "$OUT"

echo "[run] 52: resume 36; frozen codebook; tail-2 decoder LoRA; medium base-continuous residual delta; single GPU -> $OUT"
echo "[run] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

"$PYTHON" scripts/train_vqvae_codebook_decoder_lora.py \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT" \
  --resume_stage1_ckpt "$RESUME" \
  --multi_gpu none \
  --device cuda:0 \
  --batch_size 4 \
  --epochs 2 \
  --max_steps 10800 \
  --lr 1e-7 \
  --freeze_codebook \
  --lora_rank 4 \
  --lora_alpha 4 \
  --lora_target_include 'up.4.block.1,up.4.block.2,conv_out' \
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
  --delta_teacher_source base_continuous_quant_conv_post \
  --delta_l1_weight 0.0 \
  --delta_sobel_weight 0.0 \
  --delta_laplacian_weight 0.0 \
  --delta_highpass_weight 0.15 \
  --delta_highpass_kernel_size 9 \
  --delta_local_contrast_weight 0.25 \
  --delta_local_contrast_kernel_size 9 \
  --delta_fft_highfreq_weight 0.25 \
  --delta_fft_highfreq_min_radius 0.35 \
  --delta_magnitude_weight 0.05 \
  --continuous_preserve_teacher_source base_continuous_quant_conv_post \
  --continuous_preserve_l1_weight 1.00 \
  --continuous_preserve_sobel_weight 0.50 \
  --continuous_preserve_highpass_weight 1.00 \
  --perceptual_weight 0.0 \
  --perceptual_type none \
  --vq_weight 0.0 \
  --amp none \
  --grad_clip 0.1 \
  --loss_spike_threshold 2.0 \
  --loss_spike_action error \
  --loss_spike_save_images \
  --log_every 10 \
  --preview_every 50 \
  --save_every 50 \
  --keep_checkpoints_every 50 \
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
  --model "C2_tail2block_lora_basecontinuous_delta_mid_from36_r4_single_gpu|$OUT/stage1-last.pth|5120" \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT/highfreq_eval" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_highfreq.log"

for STEP in 10600 10700 10800; do
  CKPT="$OUT/stage1-step-$(printf '%07d' "$STEP").pth"
  if [[ -f "$CKPT" ]]; then
    echo "[run] running high-frequency checkpoint evaluation: step=$STEP"
    CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "$PYTHON" scripts/evaluate_vqvae_highfreq.py \
      --model_kind stage1 \
      --model "C2_tail2block_lora_basecontinuous_delta_mid_from36_r4_single_gpu_step${STEP}|$CKPT|5120" \
      --kmeans_centers "$C2_CENTERS" \
      --output_dir "$OUT/checkpoint_eval_step${STEP}_highfreq" \
      --batch_size 8 \
      --device cuda:0 \
      2>&1 | tee "$OUT/eval_highfreq_step${STEP}.log"
  fi
done

echo "[run] running base continuous reconstruction evaluation"
CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" "$PYTHON" scripts/evaluate_vqvae_continuous_recon.py \
  --model_kind base \
  --path_type quant_conv_post \
  --output_json "$OUT/continuous_base_quant_conv_post.json" \
  --preview "$OUT/continuous_base_quant_conv_post.png" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_continuous_base.log"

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
