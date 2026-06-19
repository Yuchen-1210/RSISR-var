#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
OUT=results/codebook_expansion/blur_reduction_20260618/33_c2_tail2block_lora_delta_residual_hf_r4
C2_CENTERS=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt
LORA_TARGETS=up.4.block.1.conv1,up.4.block.1.conv2,up.4.block.2.conv1,up.4.block.2.conv2,conv_out

mkdir -p "$OUT"

echo "[run] C2 frozen-codebook decoder tail-2-block LoRA, residual high-frequency delta target -> $OUT"
echo "[run] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

"$PYTHON" scripts/train_vqvae_codebook_decoder_lora.py \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT" \
  --batch_size 4 \
  --epochs 10 \
  --max_steps 3000 \
  --lr 1e-6 \
  --freeze_codebook \
  --lora_rank 4 \
  --lora_alpha 4 \
  --lora_target_include "$LORA_TARGETS" \
  --mse_weight 0.0 \
  --l1_weight 0.1 \
  --sobel_weight 0.0 \
  --laplacian_weight 0.0 \
  --highpass_weight 0.0 \
  --local_contrast_weight 0.0 \
  --fft_highfreq_weight 0.0 \
  --teacher_source expanded_quantized \
  --teacher_recon_weight 0.0 \
  --teacher_lowpass_weight 0.5 \
  --teacher_lowpass_kernel_size 15 \
  --teacher_sobel_weight 0.0 \
  --teacher_laplacian_weight 0.0 \
  --teacher_highpass_weight 0.0 \
  --delta_teacher_source expanded_quantized \
  --delta_l1_weight 0.0 \
  --delta_sobel_weight 0.0 \
  --delta_laplacian_weight 0.0 \
  --delta_highpass_weight 0.0 \
  --delta_local_contrast_weight 2.0 \
  --delta_local_contrast_kernel_size 9 \
  --delta_fft_highfreq_weight 2.0 \
  --delta_fft_highfreq_min_radius 0.35 \
  --delta_magnitude_weight 0.05 \
  --continuous_preserve_teacher_source base_continuous_quant_conv_post \
  --continuous_preserve_l1_weight 0.5 \
  --continuous_preserve_sobel_weight 0.25 \
  --continuous_preserve_highpass_weight 0.5 \
  --perceptual_weight 0.0 \
  --perceptual_type none \
  --vq_weight 0.25 \
  --log_every 20 \
  --preview_every 500 \
  --save_every 500 \
  --keep_checkpoints_every 500 \
  2>&1 | tee "$OUT/train.log"

echo "[run] training finished; running reconstruction and code usage evaluation"
"$PYTHON" scripts/evaluate_vqvae_recon_usage.py \
  --model_kind stage1 \
  --ckpt "$OUT/stage1-last.pth" \
  --kmeans_centers "$C2_CENTERS" \
  --output_json "$OUT/eval_recon_usage.json" \
  --code_usage_csv "$OUT/code_usage.csv" \
  --preview "$OUT/eval_preview.png" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_recon_usage.log"

echo "[run] running final high-frequency evaluation"
"$PYTHON" scripts/evaluate_vqvae_highfreq.py \
  --model_kind stage1 \
  --model "C2_tail2block_lora_delta_residual_hf_r4|$OUT/stage1-last.pth|5120" \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT/highfreq_eval" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_highfreq.log"

for STEP in 1000 1500 2000 2500 3000; do
  CKPT="$OUT/stage1-step-$(printf '%07d' "$STEP").pth"
  if [[ -f "$CKPT" ]]; then
    echo "[run] running high-frequency checkpoint evaluation: step=$STEP"
    "$PYTHON" scripts/evaluate_vqvae_highfreq.py \
      --model_kind stage1 \
      --model "C2_tail2block_lora_delta_residual_hf_r4_step${STEP}|$CKPT|5120" \
      --kmeans_centers "$C2_CENTERS" \
      --output_dir "$OUT/checkpoint_eval_step${STEP}_highfreq" \
      --batch_size 8 \
      --device cuda:0 \
      2>&1 | tee "$OUT/eval_highfreq_step${STEP}.log"
  fi
done

echo "[run] running base continuous reconstruction evaluation"
"$PYTHON" scripts/evaluate_vqvae_continuous_recon.py \
  --model_kind base \
  --path_type quant_conv_post \
  --output_json "$OUT/continuous_base_quant_conv_post.json" \
  --preview "$OUT/continuous_base_quant_conv_post.png" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_continuous_base.log"

echo "[run] running stage1 continuous reconstruction evaluation"
"$PYTHON" scripts/evaluate_vqvae_continuous_recon.py \
  --model_kind stage1 \
  --path_type quant_conv_post \
  --stage1_ckpt "$OUT/stage1-last.pth" \
  --kmeans_centers "$C2_CENTERS" \
  --output_json "$OUT/continuous_stage1_quant_conv_post.json" \
  --preview "$OUT/continuous_stage1_quant_conv_post.png" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_continuous_stage1.log"

"$PYTHON" scripts/analyze_blur_reduction_training_trends.py \
  2>&1 | tee "$OUT/analyze_blur_reduction_training_trends.log"

echo "[run] done"
