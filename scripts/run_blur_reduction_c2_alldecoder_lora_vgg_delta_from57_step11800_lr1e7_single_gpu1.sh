#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
ROOT=results/codebook_expansion/blur_reduction_20260618
OUT="$ROOT/64_c2_alldecoder_lora_vgg_delta_from57_step11800_lr1e7_single_gpu"
C2_CENTERS=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt
RESUME="$ROOT/57_c2_alldecoder_lora_from55_step11500_lr1e7_single_gpu/stage1-last.pth"

mkdir -p "$OUT"

echo "[run] 64: resume 57 step11800; frozen encoder/codebook; all-decoder LoRA; VGG + delta-detail; lr=1e-7 -> $OUT"
echo "[run] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

"$PYTHON" scripts/train_vqvae_codebook_decoder_lora.py \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT" \
  --resume_stage1_ckpt "$RESUME" \
  --multi_gpu none \
  --device cuda:0 \
  --batch_size 4 \
  --epochs 2 \
  --max_new_steps 300 \
  --lr 1e-7 \
  --freeze_codebook \
  --lora_parts decoder \
  --lora_rank 4 \
  --lora_alpha 4 \
  --mse_weight 0.0 \
  --l1_weight 0.12 \
  --sobel_weight 0.45 \
  --laplacian_weight 0.60 \
  --highpass_weight 1.50 \
  --highpass_kernel_size 9 \
  --local_contrast_weight 1.75 \
  --local_contrast_kernel_size 9 \
  --fft_highfreq_weight 1.75 \
  --fft_highfreq_min_radius 0.35 \
  --edge_highpass_weight 0.0 \
  --teacher_source expanded_quantized \
  --teacher_recon_weight 0.0 \
  --teacher_lowpass_weight 1.00 \
  --teacher_lowpass_kernel_size 15 \
  --teacher_sobel_weight 0.20 \
  --teacher_laplacian_weight 0.20 \
  --teacher_highpass_weight 0.60 \
  --teacher_unsharp_strength 0.35 \
  --teacher_unsharp_kernel_size 9 \
  --continuous_preserve_teacher_source base_continuous_quant_conv_post \
  --continuous_preserve_l1_weight 1.25 \
  --continuous_preserve_sobel_weight 0.60 \
  --continuous_preserve_highpass_weight 1.25 \
  --delta_teacher_source expanded_quantized \
  --delta_l1_weight 0.05 \
  --delta_sobel_weight 0.20 \
  --delta_laplacian_weight 0.25 \
  --delta_highpass_weight 0.75 \
  --delta_highpass_kernel_size 9 \
  --delta_local_contrast_weight 0.75 \
  --delta_local_contrast_kernel_size 9 \
  --delta_fft_highfreq_weight 0.75 \
  --delta_fft_highfreq_min_radius 0.35 \
  --delta_magnitude_weight 0.02 \
  --perceptual_weight 0.02 \
  --perceptual_type vgg16 \
  --perceptual_layers 3_8 \
  --perceptual_layer_weights 1_1 \
  --perceptual_resize 224 \
  --vq_weight 0.0 \
  --amp none \
  --grad_clip 0.5 \
  --loss_spike_threshold 2.0 \
  --loss_spike_action error \
  --loss_spike_save_images \
  --log_every 10 \
  --preview_every 50 \
  --save_every 100 \
  --keep_checkpoints_every 100 \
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
  --model "C2_alldecoder_lora_vgg_delta_from57_step11800_lr1e7_single_gpu|$OUT/stage1-last.pth|5120" \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT/highfreq_eval" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_highfreq.log"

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
