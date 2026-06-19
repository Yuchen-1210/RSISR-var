#!/usr/bin/env bash
set -euo pipefail

cd /mnt/sata1/ssd2/yc/code/VARSR

export CUDA_VISIBLE_DEVICES=0

PYTHON=/home/ych/miniconda3/envs/varsr/bin/python
OUT=results/codebook_expansion/blur_reduction_20260618/27_c2_tail2block_lora_teacher_unsharp050_fftmid100_localcontrast_r4
SWEEP="$OUT/checkpoint_sweep"
C2_CENTERS=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt
C2_REF=results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_highfreq_analysis/highfreq_summary.csv

mkdir -p "$SWEEP/highfreq_all"

echo "[run] evaluating 27 checkpoint sweep on GPU0 -> $SWEEP"

MODEL_ARGS=()
for ckpt in "$OUT"/stage1-step-*.pth "$OUT"/stage1-last.pth; do
  name=$(basename "$ckpt" .pth)
  label=${name/stage1-/}
  label=${label//-/_}
  MODEL_ARGS+=(--model "27_${label}|$ckpt|5120")
done

CUDA_VISIBLE_DEVICES=0 "$PYTHON" scripts/evaluate_vqvae_highfreq.py \
  --model_kind stage1 \
  --kmeans_centers "$C2_CENTERS" \
  --output_dir "$SWEEP/highfreq_all" \
  --batch_size 8 \
  --device cuda:0 \
  "${MODEL_ARGS[@]}"

"$PYTHON" - <<'PY'
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path("results/codebook_expansion/blur_reduction_20260618/27_c2_tail2block_lora_teacher_unsharp050_fftmid100_localcontrast_r4")
sweep = out / "checkpoint_sweep"
highfreq_csv = sweep / "highfreq_all" / "highfreq_summary.csv"
c2_ref_csv = Path("results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_highfreq_analysis/highfreq_summary.csv")


def parse_step(model: str) -> int:
    if "step_000" in model:
        return int(model.rsplit("_", 1)[-1])
    return 3150


rows = []
with highfreq_csv.open(newline="") as handle:
    for row in csv.DictReader(handle):
        row["step"] = parse_step(row["model"])
        rows.append(row)

c2_ref = None
if c2_ref_csv.exists():
    with c2_ref_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("model") == "C2_residual_frest_scale_matched":
                c2_ref = row
                break

fieldnames = [
    "model",
    "step",
    "psnr",
    "ssim",
    "mae",
    "fft_high_freq_retention",
    "grad_ratio_recon_over_orig",
    "lap_var_ratio_recon_over_orig",
    "preview",
    "ckpt",
]
summary_rows = []
if c2_ref:
    summary_rows.append(
        {
            "model": "C2_expanded_only_reference",
            "step": 0,
            "psnr": c2_ref["psnr"],
            "ssim": c2_ref["ssim"],
            "mae": c2_ref["mae"],
            "fft_high_freq_retention": c2_ref["fft_high_freq_retention"],
            "grad_ratio_recon_over_orig": c2_ref["grad_ratio_recon_over_orig"],
            "lap_var_ratio_recon_over_orig": c2_ref["lap_var_ratio_recon_over_orig"],
            "preview": c2_ref["preview"],
            "ckpt": c2_ref.get("ckpt", ""),
        }
    )
for row in sorted(rows, key=lambda item: int(item["step"])):
    summary_rows.append({key: row.get(key, "") for key in fieldnames})

summary_csv = sweep / "checkpoint_sweep_summary.csv"
with summary_csv.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(summary_rows)

with (sweep / "checkpoint_sweep_summary.json").open("w") as handle:
    json.dump(summary_rows, handle, indent=2)

plot_rows = [
    {
        "model": row["model"],
        "step": int(row["step"]),
        "psnr": float(row["psnr"]),
        "ssim": float(row["ssim"]),
        "mae": float(row["mae"]),
        "fft": float(row["fft_high_freq_retention"]),
        "grad": float(row["grad_ratio_recon_over_orig"]),
        "lap": float(row["lap_var_ratio_recon_over_orig"]),
    }
    for row in summary_rows
]
plot_rows = sorted(plot_rows, key=lambda item: item["step"])
steps = [row["step"] for row in plot_rows]
step_labels = [
    "C2" if row["model"] == "C2_expanded_only_reference" else ("last" if row["model"] == "27_last" else str(row["step"]))
    for row in plot_rows
]

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=180)
axes[0].plot(steps, [row["psnr"] for row in plot_rows], marker="o", color="#345995", label="PSNR")
axes[0].plot(steps, [row["ssim"] * 40.0 for row in plot_rows], marker="o", color="#6c8f3d", label="SSIM x40")
axes[0].set_title("PSNR / SSIM vs LoRA step")
axes[0].legend(fontsize=8)
axes[1].plot(steps, [row["fft"] for row in plot_rows], marker="o", color="#b84a4a", label="FFT high")
axes[1].plot(steps, [row["grad"] for row in plot_rows], marker="o", color="#58a06a", label="Gradient")
axes[1].plot(steps, [row["lap"] for row in plot_rows], marker="o", color="#8c6bb1", label="Laplacian")
axes[1].set_title("High-frequency retention vs LoRA step")
axes[1].legend(fontsize=8)
axes[2].scatter([row["fft"] for row in plot_rows], [row["psnr"] for row in plot_rows], color="#d98b2b")
for row in plot_rows:
    label = "C2" if row["model"] == "C2_expanded_only_reference" else ("last" if row["model"] == "27_last" else str(row["step"]))
    axes[2].annotate(label, (row["fft"], row["psnr"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
axes[2].set_xlabel("FFT high-frequency retention")
axes[2].set_ylabel("PSNR")
axes[2].set_title("PSNR / high-frequency tradeoff")
for ax in axes:
    ax.grid(True, linewidth=0.35, color="#dddddd")
    if ax is not axes[2]:
        ax.set_xticks(steps)
        ax.set_xticklabels(step_labels, rotation=35, ha="right", fontsize=7)
fig.tight_layout()
tradeoff_png = sweep / "fig_checkpoint_sweep_tradeoff.png"
fig.savefig(tradeoff_png)
plt.close(fig)

candidate_rows = [row for row in summary_rows if row["model"] != "C2_expanded_only_reference"]
best_psnr = max(candidate_rows, key=lambda row: float(row["psnr"]))
best_ssim = max(candidate_rows, key=lambda row: float(row["ssim"]))
best_fft = max(candidate_rows, key=lambda row: float(row["fft_high_freq_retention"]))
best_grad = max(candidate_rows, key=lambda row: float(row["grad_ratio_recon_over_orig"]))
best_lap = max(candidate_rows, key=lambda row: float(row["lap_var_ratio_recon_over_orig"]))
c2_ref_summary = summary_rows[0] if summary_rows and summary_rows[0]["model"] == "C2_expanded_only_reference" else None
first_lora = candidate_rows[0]
last_lora = candidate_rows[-1]

readme = sweep / "README_checkpoint_sweep.md"
readme.write_text(
    "# 27 号 decoder LoRA 中间 checkpoint 评估\n\n"
    "这个目录评估 `27_c2_tail2block_lora_teacher_unsharp050_fftmid100_localcontrast_r4` 每 500 step 保存的权重，目的是判断 tail-2-block LoRA 是否存在更好的早停点。\n\n"
    "## 文件\n\n"
    "```text\n"
    "checkpoint_sweep_summary.csv\n"
    "checkpoint_sweep_summary.json\n"
    "highfreq_all/highfreq_summary.csv\n"
    "highfreq_all/fig_highfreq_metric_bars.png\n"
    "highfreq_all/fig_fft_energy_spectrum.png\n"
    "fig_checkpoint_sweep_tradeoff.png\n"
    "highfreq_all/preview_*.png\n"
    "```\n\n"
    "## 最佳单项\n\n"
    f"- PSNR 最高：{best_psnr['model']}，PSNR={float(best_psnr['psnr']):.4f}，FFT={float(best_psnr['fft_high_freq_retention']):.4f}，Grad={float(best_psnr['grad_ratio_recon_over_orig']):.4f}。\n"
    f"- SSIM 最高：{best_ssim['model']}，SSIM={float(best_ssim['ssim']):.4f}，FFT={float(best_ssim['fft_high_freq_retention']):.4f}，Grad={float(best_ssim['grad_ratio_recon_over_orig']):.4f}。\n"
    f"- FFT 高频最高：{best_fft['model']}，PSNR={float(best_fft['psnr']):.4f}，FFT={float(best_fft['fft_high_freq_retention']):.4f}，Grad={float(best_fft['grad_ratio_recon_over_orig']):.4f}。\n"
    f"- 梯度保留最高：{best_grad['model']}，PSNR={float(best_grad['psnr']):.4f}，FFT={float(best_grad['fft_high_freq_retention']):.4f}，Grad={float(best_grad['grad_ratio_recon_over_orig']):.4f}。\n"
    f"- Lap 方差最高：{best_lap['model']}，PSNR={float(best_lap['psnr']):.4f}，FFT={float(best_lap['fft_high_freq_retention']):.4f}，Lap={float(best_lap['lap_var_ratio_recon_over_orig']):.4f}。\n\n"
    "## 主要结论\n\n"
    f"- C2 expanded-only 参考：PSNR={float(c2_ref_summary['psnr']):.4f}，SSIM={float(c2_ref_summary['ssim']):.4f}，FFT/Grad/Lap={float(c2_ref_summary['fft_high_freq_retention']):.4f}/{float(c2_ref_summary['grad_ratio_recon_over_orig']):.4f}/{float(c2_ref_summary['lap_var_ratio_recon_over_orig']):.4f}。\n"
    f"- 最早的 `{first_lora['model']}`：PSNR={float(first_lora['psnr']):.4f}，SSIM={float(first_lora['ssim']):.4f}，FFT/Grad/Lap={float(first_lora['fft_high_freq_retention']):.4f}/{float(first_lora['grad_ratio_recon_over_orig']):.4f}/{float(first_lora['lap_var_ratio_recon_over_orig']):.4f}。\n"
    f"- 最终的 `{last_lora['model']}`：PSNR={float(last_lora['psnr']):.4f}，SSIM={float(last_lora['ssim']):.4f}，FFT/Grad/Lap={float(last_lora['fft_high_freq_retention']):.4f}/{float(last_lora['grad_ratio_recon_over_orig']):.4f}/{float(last_lora['lap_var_ratio_recon_over_orig']):.4f}。\n\n"
    "如果最佳点仍出现在 last 或 3000 step，说明 early stopping 不能解释当前模糊；如果中间点更好，后续应围绕该步数做短训或降低学习率。\n"
)
print(json.dumps({"summary_csv": str(summary_csv), "readme": str(readme), "rows": summary_rows}, indent=2))
PY

echo "[run] 27 checkpoint sweep done"
