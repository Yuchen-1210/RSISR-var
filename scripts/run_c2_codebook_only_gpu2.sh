#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

OUT_DIR="results/codebook_expansion/c2_codebook_only_l1_sobel_vgg"
mkdir -p "${OUT_DIR}"

export CUDA_VISIBLE_DEVICES=2

PY_BIN="${PY_BIN:-/home/ych/miniconda3/envs/varsr/bin/python}"

echo "[run] starting C2 codebook-only training on physical GPU2"
"${PY_BIN}" scripts/train_vqvae_codebook_only.py \
  --output_dir "${OUT_DIR}" \
  --batch_size 4 \
  --epochs 3 \
  --lr 1e-5 \
  --log_every 20 \
  --preview_every 250 \
  --save_every 500

echo "[run] training finished; running reconstruction and code usage evaluation"
"${PY_BIN}" scripts/evaluate_vqvae_recon_usage.py \
  --model_kind plain \
  --ckpt "${OUT_DIR}/codebook-only-last.pth" \
  --plain_vocab_size 5120 \
  --old_vocab_size 4096 \
  --output_json "${OUT_DIR}/eval_recon_usage.json" \
  --code_usage_csv "${OUT_DIR}/code_usage.csv" \
  --preview "${OUT_DIR}/eval_preview.png" \
  --batch_size 8 \
  --device cuda:0

echo "[run] running high-frequency evaluation"
"${PY_BIN}" scripts/evaluate_vqvae_highfreq.py \
  --output_dir "${OUT_DIR}/highfreq_eval" \
  --model "C2_codebook_only|${OUT_DIR}/codebook-only-last.pth|5120" \
  --batch_size 8 \
  --device cuda:0

echo "[run] done"
