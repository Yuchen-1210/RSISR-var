#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

OUT_DIR="results/codebook_expansion/c2_decoder_lora_l1_sobel_vgg_fixedpreview"
C2_CENTERS="results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt"
PY_BIN="${PY_BIN:-/home/ych/miniconda3/envs/varsr/bin/python}"

mkdir -p "${OUT_DIR}"

export CUDA_VISIBLE_DEVICES=0,1
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

echo "[run] starting C2 Decoder LoRA training on physical GPU0,1"
"${PY_BIN}" -m torch.distributed.run --nproc_per_node=2 --master_port=29621 \
  scripts/train_vqvae_codebook_decoder_lora.py \
  --multi_gpu ddp \
  --kmeans_centers "${C2_CENTERS}" \
  --output_dir "${OUT_DIR}" \
  --batch_size 4 \
  --epochs 3 \
  --lr 3e-5 \
  --log_every 20 \
  --preview_every 250 \
  --save_every 500

echo "[run] training finished; running reconstruction and code usage evaluation"
export CUDA_VISIBLE_DEVICES=0
"${PY_BIN}" scripts/evaluate_vqvae_recon_usage.py \
  --model_kind stage1 \
  --ckpt "${OUT_DIR}/stage1-last.pth" \
  --kmeans_centers "${C2_CENTERS}" \
  --output_json "${OUT_DIR}/eval_recon_usage.json" \
  --code_usage_csv "${OUT_DIR}/code_usage.csv" \
  --preview "${OUT_DIR}/eval_preview.png" \
  --batch_size 8 \
  --device cuda:0

echo "[run] done"
