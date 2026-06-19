#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
ROOT=results/codebook_expansion/blur_reduction_20260618
OUT="$ROOT/37_c2_tail2block_lora_target_unsharp030_hf_from34_r4"
C2_CENTERS=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt
RESUME=results/codebook_expansion/blur_reduction_20260618/34_c2_tail2block_lora_continuous_preserve_hf_lowlr_resume/stage1-last.pth
LORA_TARGETS=up.4.block.1.conv1,up.4.block.1.conv2,up.4.block.2.conv1,up.4.block.2.conv2,conv_out

mkdir -p "$OUT"

echo "[run] 37: resume 34; frozen codebook; tail-2-block decoder LoRA; target-unsharp GT high-frequency objective -> $OUT"
echo "[run] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 scripts/train_vqvae_codebook_decoder_lora.py \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT" \
  --resume_stage1_ckpt "$RESUME" \
  --multi_gpu ddp \
  --batch_size 2 \
  --epochs 3 \
  --lr 5e-7 \
  --freeze_codebook \
  --lora_rank 4 \
  --lora_alpha 4 \
  --lora_target_include "$LORA_TARGETS" \
  --mse_weight 0.0 \
  --l1_weight 0.10 \
  --sobel_weight 0.75 \
  --laplacian_weight 1.0 \
  --highpass_weight 2.5 \
  --highpass_kernel_size 9 \
  --local_contrast_weight 2.0 \
  --local_contrast_kernel_size 9 \
  --fft_highfreq_weight 2.0 \
  --fft_highfreq_min_radius 0.35 \
  --edge_highpass_weight 1.5 \
  --edge_highpass_gain 4.0 \
  --edge_highpass_max_weight 8.0 \
  --target_unsharp_strength 0.30 \
  --target_unsharp_kernel_size 9 \
  --teacher_source expanded_quantized \
  --teacher_lowpass_weight 1.0 \
  --teacher_lowpass_kernel_size 15 \
  --teacher_sobel_weight 0.10 \
  --teacher_laplacian_weight 0.10 \
  --teacher_highpass_weight 0.25 \
  --teacher_unsharp_strength 0.25 \
  --teacher_unsharp_kernel_size 9 \
  --continuous_preserve_teacher_source base_continuous_quant_conv_post \
  --continuous_preserve_l1_weight 1.5 \
  --continuous_preserve_sobel_weight 0.75 \
  --continuous_preserve_highpass_weight 1.5 \
  --perceptual_weight 0.0 \
  --perceptual_type none \
  --vq_weight 0.0 \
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
  --model "C2_tail2block_lora_target_unsharp030_hf_from34_r4|$OUT/stage1-last.pth|5120" \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$OUT/highfreq_eval" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_highfreq.log"

echo "[run] running base continuous reconstruction evaluation"
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_vqvae_continuous_recon.py \
  --model_kind base \
  --path_type quant_conv_post \
  --output_json "$OUT/continuous_base_quant_conv_post.json" \
  --preview "$OUT/continuous_base_quant_conv_post.png" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_continuous_base.log"

echo "[run] running stage1 continuous reconstruction evaluation"
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_vqvae_continuous_recon.py \
  --model_kind stage1 \
  --path_type quant_conv_post \
  --stage1_ckpt "$OUT/stage1-last.pth" \
  --kmeans_centers "$C2_CENTERS" \
  --output_json "$OUT/continuous_stage1_quant_conv_post.json" \
  --preview "$OUT/continuous_stage1_quant_conv_post.png" \
  --batch_size 8 \
  --device cuda:0 \
  2>&1 | tee "$OUT/eval_continuous_stage1.log"

echo "[run] refreshing training trend analysis"
CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/analyze_blur_reduction_training_trends.py \
  2>&1 | tee "$OUT/analyze_blur_reduction_training_trends.log"

echo "[run] done"
