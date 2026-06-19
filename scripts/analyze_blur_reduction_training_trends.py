#!/usr/bin/env python3
"""Summarize blur-reduction training logs and evaluation metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOSS_TERMS = [
    ("mse_loss", "mse_weight"),
    ("l1_loss", "l1_weight"),
    ("sobel_loss", "sobel_weight"),
    ("perceptual_loss", "perceptual_weight"),
    ("laplacian_loss", "laplacian_weight"),
    ("highpass_loss", "highpass_weight"),
    ("local_contrast_loss", "local_contrast_weight"),
    ("fft_highfreq_loss", "fft_highfreq_weight"),
    ("edge_highpass_loss", "edge_highpass_weight"),
    ("teacher_recon_loss", "teacher_recon_weight"),
    ("teacher_lowpass_loss", "teacher_lowpass_weight"),
    ("teacher_sobel_loss", "teacher_sobel_weight"),
    ("teacher_laplacian_loss", "teacher_laplacian_weight"),
    ("teacher_highpass_loss", "teacher_highpass_weight"),
    ("continuous_preserve_l1_loss", "continuous_preserve_l1_weight"),
    ("continuous_preserve_sobel_loss", "continuous_preserve_sobel_weight"),
    ("continuous_preserve_highpass_loss", "continuous_preserve_highpass_weight"),
    ("delta_l1_loss", "delta_l1_weight"),
    ("delta_sobel_loss", "delta_sobel_weight"),
    ("delta_laplacian_loss", "delta_laplacian_weight"),
    ("delta_highpass_loss", "delta_highpass_weight"),
    ("delta_local_contrast_loss", "delta_local_contrast_weight"),
    ("delta_fft_highfreq_loss", "delta_fft_highfreq_weight"),
    ("delta_magnitude_loss", "delta_magnitude_weight"),
    ("vq_loss", "vq_weight"),
]


EXPERIMENTS = [
    {
        "id": "10_codebook_only",
        "label": "10 C2 codebook-only, high-frequency strong loss, 10 epochs",
        "kind": "codebook_only",
        "dir": "10_c2_codebook_only_hfstrong_long",
        "setup": "codebook_only_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "14_decoder_lora",
        "label": "14 C2 decoder tail LoRA, unsharp teacher 0.25, rank 4",
        "kind": "decoder_lora",
        "dir": "14_c2_tailblock_lora_teacher_unsharp025_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
        "checkpoint_sweep": "checkpoint_sweep/checkpoint_sweep_summary.csv",
    },
    {
        "id": "16_decoder_lora_resume_lowlr",
        "label": "16 C2 decoder tail LoRA, resume from 14, lr 1e-6, rank 4",
        "kind": "decoder_lora_resume",
        "dir": "16_c2_tailblock_lora_teacher_unsharp025_resume_lowlr_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "17_decoder_lora_unsharp050",
        "label": "17 C2 decoder tail LoRA, unsharp teacher 0.50, rank 4",
        "kind": "decoder_lora",
        "dir": "17_c2_tailblock_lora_teacher_unsharp050_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "18_decoder_lora_edgehp",
        "label": "18 C2 decoder tail LoRA, unsharp teacher 0.50 plus edge high-pass, rank 4",
        "kind": "decoder_lora",
        "dir": "18_c2_tailblock_lora_teacher_unsharp050_edgehp_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "19_decoder_lora_freqsplit",
        "label": "19 C2 decoder tail LoRA, GT high-frequency plus C2 teacher low-frequency, rank 4",
        "kind": "decoder_lora",
        "dir": "19_c2_tailblock_lora_freqsplit_gtHF_teacherLF_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "20_decoder_lora_fftamp",
        "label": "20 C2 decoder tail LoRA, sharpened teacher plus FFT high-frequency amplitude, rank 4",
        "kind": "decoder_lora",
        "dir": "20_c2_tailblock_lora_teacher_unsharp050_fftamp_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "21_decoder_lora_fftamp_strong",
        "label": "21 C2 decoder tail LoRA, sharpened teacher plus stronger FFT high-frequency amplitude, rank 4",
        "kind": "decoder_lora",
        "dir": "21_c2_tailblock_lora_teacher_unsharp050_fftamp100_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "22_decoder_lora_fftmid_strong",
        "label": "22 C2 decoder tail LoRA, sharpened teacher plus stronger mid-high FFT amplitude, rank 4",
        "kind": "decoder_lora",
        "dir": "22_c2_tailblock_lora_teacher_unsharp050_fftmid100_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "23_decoder_lora_localcontrast",
        "label": "23 C2 decoder tail LoRA, mid-high FFT plus local contrast, rank 4",
        "kind": "decoder_lora",
        "dir": "23_c2_tailblock_lora_teacher_unsharp050_fftmid100_localcontrast_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "24_decoder_lora_localcontrast_resume_lowlr",
        "label": "24 C2 decoder tail LoRA, resume from 23, lr 1e-6, rank 4",
        "kind": "decoder_lora_resume",
        "dir": "24_c2_tailblock_lora_teacher_unsharp050_fftmid100_localcontrast_resume_lowlr_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "25_decoder_lora_localcontrast_r8",
        "label": "25 C2 decoder tail LoRA, mid-high FFT plus local contrast, rank 8",
        "kind": "decoder_lora",
        "dir": "25_c2_tailblock_lora_teacher_unsharp050_fftmid100_localcontrast_r8",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "26_newcode_decoder_lora_localcontrast_r4",
        "label": "26 C2 new-code plus decoder tail LoRA, mid-high FFT plus local contrast, rank 4",
        "kind": "newcode_decoder_lora",
        "dir": "26_c2_newcode_tailblock_lora_teacher_unsharp050_fftmid100_localcontrast_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "27_tail2block_decoder_lora_localcontrast_r4",
        "label": "27 C2 decoder tail-2-block LoRA, mid-high FFT plus local contrast, rank 4",
        "kind": "decoder_lora_target_position",
        "dir": "27_c2_tail2block_lora_teacher_unsharp050_fftmid100_localcontrast_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "28_decoder_lora_basecontinuous_teacher_hf",
        "label": "28 C2 decoder tail LoRA, base continuous teacher with image and high-frequency losses, rank 4",
        "kind": "decoder_lora_teacher_source",
        "dir": "28_c2_tailblock_lora_basecontinuous_teacher_hf_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "29_decoder_lora_basecontinuous_teacher_hfonly",
        "label": "29 C2 decoder tail LoRA, base continuous teacher high-frequency-only losses, rank 4",
        "kind": "decoder_lora_teacher_source",
        "dir": "29_c2_tailblock_lora_basecontinuous_teacher_hfonly_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "30_decoder_lora_continuous_preserve",
        "label": "30 C2 decoder tail LoRA with base continuous-path preserve, rank 4",
        "kind": "decoder_lora_continuous_preserve",
        "dir": "30_c2_tailblock_lora_continuous_preserve_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "31_tail2block_decoder_lora_continuous_preserve_hf",
        "label": "31 C2 decoder tail-2-block LoRA with expanded-quantized HF teacher and base continuous-path preserve, rank 4",
        "kind": "decoder_lora_continuous_preserve",
        "dir": "31_c2_tail2block_lora_continuous_preserve_hf_r4_long",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "32_tail2block_decoder_lora_continuous_preserve_gt_hf",
        "label": "32 C2 decoder tail-2-block LoRA with GT high-frequency losses and base continuous-path preserve, rank 4, early-stopped at step 3000",
        "kind": "decoder_lora_continuous_preserve",
        "dir": "32_c2_tail2block_lora_continuous_preserve_gt_hf_r4",
        "setup": "stage1_setup.json",
        "eval": "checkpoint_eval_step3000_highfreq/highfreq_summary.csv",
    },
    {
        "id": "33_tail2block_decoder_lora_delta_residual_hf",
        "label": "33 C2 decoder tail-2-block LoRA with expanded-only residual FFT/local-contrast target and base continuous-path preserve, rank 4",
        "kind": "decoder_lora_delta_residual",
        "dir": "33_c2_tail2block_lora_delta_residual_hf_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "34_tail2block_decoder_lora_continuous_preserve_hf_lowlr_resume",
        "label": "34 C2 decoder tail-2-block LoRA resumed from 31, low-lr stronger HF target and stronger continuous-path preserve, rank 4",
        "kind": "decoder_lora_continuous_preserve_resume",
        "dir": "34_c2_tail2block_lora_continuous_preserve_hf_lowlr_resume",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "35_tail2block_decoder_lora_mild_unsharp_teacher_balance",
        "label": "35 C2 decoder tail-2-block LoRA resumed from 31, mild unsharp teacher and stronger continuous-path preserve, rank 4",
        "kind": "decoder_lora_continuous_preserve_resume",
        "dir": "35_c2_tail2block_lora_mild_unsharp_teacher_balance_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "36_tail2block_decoder_lora_hf_lowpass_guard_from34",
        "label": "36 C2 decoder tail-2-block LoRA resumed from 34, stronger HF target with low-pass teacher guard, rank 4",
        "kind": "decoder_lora_continuous_preserve_resume",
        "dir": "36_c2_tail2block_lora_hf_lowpass_guard_from34_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
    {
        "id": "37_tail2block_decoder_lora_target_unsharp_hf_from34",
        "label": "37 C2 decoder tail-2-block LoRA resumed from 34, target-unsharp GT HF objective, rank 4",
        "kind": "decoder_lora_target_unsharp_resume",
        "dir": "37_c2_tail2block_lora_target_unsharp030_hf_from34_r4",
        "setup": "stage1_setup.json",
        "eval": "highfreq_eval/highfreq_summary.csv",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("results/codebook_expansion/blur_reduction_20260618"),
        help="Blur-reduction result root.",
    )
    parser.add_argument(
        "--c2_ref",
        type=Path,
        default=Path(
            "results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/"
            "C2_highfreq_analysis/highfreq_summary.csv"
        ),
        help="ABCC2 high-frequency comparison CSV.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/codebook_expansion/blur_reduction_20260618/15_training_trend_analysis"),
    )
    parser.add_argument("--window_rows", type=int, default=25)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, float | int | str]]:
    rows = []
    with path.open() as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Cannot parse JSONL at {path}:{line_no}") from exc
    if not rows:
        raise ValueError(f"No rows found in {path}")
    return rows


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_setup(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def loss_config(setup: dict) -> dict[str, float]:
    config = setup.get("loss_config", {})
    return {key: float(config.get(key, 0.0)) for _term, key in LOSS_TERMS}


def numeric_mean(rows: list[dict], key: str) -> float:
    values = [float(row[key]) for row in rows if key in row and row[key] is not None]
    if not values:
        return 0.0
    return mean(values)


def weighted_terms(rows: list[dict], weights: dict[str, float]) -> dict[str, float]:
    terms = {}
    for loss_key, weight_key in LOSS_TERMS:
        raw = numeric_mean(rows, loss_key)
        weight = weights.get(weight_key, 0.0)
        terms[f"{loss_key}_raw"] = raw
        terms[f"{loss_key}_weighted"] = raw * weight
    terms["weighted_total_reconstructed"] = sum(terms[f"{loss_key}_weighted"] for loss_key, _ in LOSS_TERMS)
    terms["reconstruction_weighted"] = (
        terms["mse_loss_weighted"]
        + terms["l1_loss_weighted"]
        + terms["sobel_loss_weighted"]
        + terms["perceptual_loss_weighted"]
        + terms["laplacian_loss_weighted"]
        + terms["highpass_loss_weighted"]
        + terms["local_contrast_loss_weighted"]
        + terms["fft_highfreq_loss_weighted"]
        + terms["edge_highpass_loss_weighted"]
        + terms["teacher_recon_loss_weighted"]
        + terms["teacher_lowpass_loss_weighted"]
        + terms["teacher_sobel_loss_weighted"]
        + terms["teacher_laplacian_loss_weighted"]
        + terms["teacher_highpass_loss_weighted"]
        + terms["continuous_preserve_l1_loss_weighted"]
        + terms["continuous_preserve_sobel_loss_weighted"]
        + terms["continuous_preserve_highpass_loss_weighted"]
        + terms["delta_l1_loss_weighted"]
        + terms["delta_sobel_loss_weighted"]
        + terms["delta_laplacian_loss_weighted"]
        + terms["delta_highpass_loss_weighted"]
        + terms["delta_local_contrast_loss_weighted"]
        + terms["delta_fft_highfreq_loss_weighted"]
        + terms["delta_magnitude_loss_weighted"]
    )
    total = terms["weighted_total_reconstructed"]
    terms["vq_weighted_share"] = terms["vq_loss_weighted"] / total if total > 0 else 0.0
    return terms


def window_name(index: int, total: int, window_rows: int) -> str:
    if index == 0:
        return f"first_{window_rows}_logs"
    if index == total - 1:
        return f"last_{window_rows}_logs"
    return f"window_{index}"


def make_windows(rows: list[dict], window_rows: int) -> list[list[dict]]:
    if len(rows) <= window_rows:
        return [rows]
    return [rows[:window_rows], rows[-window_rows:]]


def summarize_loss(experiment: dict, root: Path, window_rows: int) -> tuple[list[dict], list[dict], list[dict]]:
    exp_dir = root / experiment["dir"]
    rows = read_jsonl(exp_dir / "loss_log.jsonl")
    setup = load_setup(exp_dir / experiment["setup"])
    weights = loss_config(setup)
    trainable = setup.get("trainable_parameters") or setup.get("setup_report", {}).get("trainable_parameters", [])
    windows = make_windows(rows, window_rows)

    summary_rows = []
    term_rows = []
    rolling_rows = []

    for i, window in enumerate(windows):
        terms = weighted_terms(window, weights)
        total_weighted = terms["weighted_total_reconstructed"]
        summary = {
            "experiment": experiment["id"],
            "label": experiment["label"],
            "kind": experiment["kind"],
            "window": window_name(i, len(windows), min(window_rows, len(window))),
            "start_step": int(window[0]["step"]),
            "end_step": int(window[-1]["step"]),
            "num_logs": len(window),
            "total_loss_mean": numeric_mean(window, "total_loss"),
            "weighted_total_reconstructed": total_weighted,
            "reconstruction_weighted": terms["reconstruction_weighted"],
            "vq_loss_weighted": terms["vq_loss_weighted"],
            "vq_weighted_share": terms["vq_weighted_share"],
            "l1_loss_mean": numeric_mean(window, "l1_loss"),
            "sobel_loss_mean": numeric_mean(window, "sobel_loss"),
            "laplacian_loss_mean": numeric_mean(window, "laplacian_loss"),
            "highpass_loss_mean": numeric_mean(window, "highpass_loss"),
            "fft_highfreq_loss_mean": numeric_mean(window, "fft_highfreq_loss"),
            "edge_highpass_loss_mean": numeric_mean(window, "edge_highpass_loss"),
            "teacher_lowpass_loss_mean": numeric_mean(window, "teacher_lowpass_loss"),
            "delta_local_contrast_loss_mean": numeric_mean(window, "delta_local_contrast_loss"),
            "delta_fft_highfreq_loss_mean": numeric_mean(window, "delta_fft_highfreq_loss"),
            "delta_magnitude_loss_mean": numeric_mean(window, "delta_magnitude_loss"),
            "vq_loss_mean": numeric_mean(window, "vq_loss"),
            "new_hit_rate_mean": numeric_mean(window, "new_hit_rate") if "new_hit_rate" in window[0] else "",
            "active_new_codes_mean": numeric_mean(window, "active_new_codes") if "active_new_codes" in window[0] else "",
            "trainable_parameters": ";".join(trainable),
        }
        summary_rows.append(summary)

        for loss_key, weight_key in LOSS_TERMS:
            raw = terms[f"{loss_key}_raw"]
            weighted = terms[f"{loss_key}_weighted"]
            term_rows.append(
                {
                    "experiment": experiment["id"],
                    "window": summary["window"],
                    "term": loss_key,
                    "weight_key": weight_key,
                    "weight": weights.get(weight_key, 0.0),
                    "raw_mean": raw,
                    "weighted_mean": weighted,
                    "share_of_weighted_total": weighted / total_weighted if total_weighted > 0 else 0.0,
                }
            )

    for start in range(0, len(rows), window_rows):
        chunk = rows[start : start + window_rows]
        if not chunk:
            continue
        terms = weighted_terms(chunk, weights)
        rolling_rows.append(
            {
                "experiment": experiment["id"],
                "start_step": int(chunk[0]["step"]),
                "end_step": int(chunk[-1]["step"]),
                "total_loss_mean": numeric_mean(chunk, "total_loss"),
                "reconstruction_weighted": terms["reconstruction_weighted"],
                "vq_loss_weighted": terms["vq_loss_weighted"],
                "vq_weighted_share": terms["vq_weighted_share"],
                "new_hit_rate_mean": numeric_mean(chunk, "new_hit_rate") if "new_hit_rate" in chunk[0] else "",
            }
        )

    return summary_rows, term_rows, rolling_rows


def collect_eval_rows(root: Path, c2_ref: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    if c2_ref.exists():
        for row in read_csv_rows(c2_ref):
            if row.get("model") in {"base_4096", "C2_residual_frest_scale_matched"}:
                row = dict(row)
                row["source"] = "C2_reference"
                rows.append(row)
    for experiment in EXPERIMENTS:
        path = root / experiment["dir"] / experiment["eval"]
        if path.exists():
            for row in read_csv_rows(path):
                row = dict(row)
                row["source"] = experiment["id"]
                rows.append(row)
    sweep = root / "14_c2_tailblock_lora_teacher_unsharp025_r4/checkpoint_sweep/checkpoint_sweep_summary.csv"
    if sweep.exists():
        for row in read_csv_rows(sweep):
            row = dict(row)
            row["source"] = "14_checkpoint_sweep"
            rows.append(row)
    return rows


def plot_loss(output_dir: Path, rolling_rows: list[dict]) -> None:
    by_exp: dict[str, list[dict]] = {}
    for row in rolling_rows:
        by_exp.setdefault(str(row["experiment"]), []).append(row)

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.0), dpi=180)
    colors = {
        "10_codebook_only": "#386cb0",
        "14_decoder_lora": "#bf5b17",
        "16_decoder_lora_resume_lowlr": "#7fc97f",
        "17_decoder_lora_unsharp050": "#984ea3",
        "18_decoder_lora_edgehp": "#e41a1c",
        "19_decoder_lora_freqsplit": "#4daf4a",
        "20_decoder_lora_fftamp": "#ff7f00",
        "21_decoder_lora_fftamp_strong": "#a65628",
        "22_decoder_lora_fftmid_strong": "#f781bf",
        "23_decoder_lora_localcontrast": "#999999",
        "24_decoder_lora_localcontrast_resume_lowlr": "#66c2a5",
        "25_decoder_lora_localcontrast_r8": "#e7298a",
        "26_newcode_decoder_lora_localcontrast_r4": "#1b9e77",
        "27_tail2block_decoder_lora_localcontrast_r4": "#7570b3",
        "28_decoder_lora_basecontinuous_teacher_hf": "#d95f02",
        "29_decoder_lora_basecontinuous_teacher_hfonly": "#1f78b4",
        "30_decoder_lora_continuous_preserve": "#b15928",
        "31_tail2block_decoder_lora_continuous_preserve_hf": "#6a3d9a",
        "32_tail2block_decoder_lora_continuous_preserve_gt_hf": "#fb9a99",
        "33_tail2block_decoder_lora_delta_residual_hf": "#a6cee3",
        "34_tail2block_decoder_lora_continuous_preserve_hf_lowlr_resume": "#b2df8a",
        "35_tail2block_decoder_lora_mild_unsharp_teacher_balance": "#cab2d6",
        "36_tail2block_decoder_lora_hf_lowpass_guard_from34": "#ff7f00",
        "37_tail2block_decoder_lora_target_unsharp_hf_from34": "#1f1f1f",
    }
    for exp_id, rows in by_exp.items():
        rows = sorted(rows, key=lambda item: int(item["end_step"]))
        x = [int(row["end_step"]) for row in rows]
        axes[0].plot(x, [float(row["total_loss_mean"]) for row in rows], marker="o", label=exp_id, color=colors.get(exp_id))
        axes[1].plot(
            x,
            [float(row["reconstruction_weighted"]) for row in rows],
            marker="o",
            label=exp_id,
            color=colors.get(exp_id),
        )
        axes[2].plot(
            x,
            [float(row["vq_loss_weighted"]) for row in rows],
            marker="o",
            label=exp_id,
            color=colors.get(exp_id),
        )
    axes[0].set_title("Total loss, window mean")
    axes[1].set_title("Weighted reconstruction terms")
    axes[2].set_title("Weighted VQ term")
    for ax in axes:
        ax.set_xlabel("Step")
        ax.grid(True, color="#dddddd", linewidth=0.35)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_loss_trends_windowed.png")
    plt.close(fig)


def pct_change(first: float, last: float) -> float:
    if first == 0:
        return 0.0
    return (last - first) / abs(first) * 100.0


def find_eval(rows: list[dict], model: str) -> dict | None:
    for row in rows:
        if row.get("model") == model:
            return row
    return None


def write_readme(output_dir: Path, loss_summary: list[dict], eval_rows: list[dict]) -> None:
    by_exp: dict[str, list[dict]] = {}
    for row in loss_summary:
        by_exp.setdefault(str(row["experiment"]), []).append(row)

    lines = [
        "# 训练趋势与 decoder LoRA 结论",
        "",
        "这个目录汇总 codebook-only、第 14 组 decoder LoRA、第 16 组低学习率续训、第 17 组更强锐化 teacher、第 18 组边缘加权 high-pass、第 19 组频率分离目标、第 20 组 FFT 高频幅值约束、第 21 组更强 FFT 高频幅值约束、第 22 组中高频 FFT 幅值约束、第 23 组局部对比度约束、第 24 组低学习率续训、第 25 组 rank=8、第 26 组新增 code + decoder tail LoRA 耦合训练、第 27 组 tail-2-block target-position 诊断、第 28/29 组 base continuous teacher 诊断、第 30/31 组 continuous-path preserve 诊断、第 32 组 GT 高频强化诊断、第 33 组 residual 目标、第 34 组低学习率高频续训、第 35 组温和锐化 teacher 平衡诊断、第 36 组低频保护高频续训，以及第 37 组 target-unsharp GT 高频目标的走势和最终指标。",
        "",
        "## 核心结论",
        "",
    ]

    for exp_id, rows in by_exp.items():
        rows = sorted(rows, key=lambda item: int(item["start_step"]))
        first = rows[0]
        last = rows[-1]
        lines.extend(
            [
                f"### {exp_id}",
                "",
                f"- 首窗口 step {first['start_step']}-{first['end_step']}：total={float(first['total_loss_mean']):.6f}，"
                f"recon_weighted={float(first['reconstruction_weighted']):.6f}，"
                f"vq_weighted={float(first['vq_loss_weighted']):.6f}，"
                f"vq_share={float(first['vq_weighted_share']):.2%}。",
                f"- 末窗口 step {last['start_step']}-{last['end_step']}：total={float(last['total_loss_mean']):.6f}，"
                f"recon_weighted={float(last['reconstruction_weighted']):.6f}，"
                f"vq_weighted={float(last['vq_loss_weighted']):.6f}，"
                f"vq_share={float(last['vq_weighted_share']):.2%}。",
                f"- total loss 窗口均值变化：{pct_change(float(first['total_loss_mean']), float(last['total_loss_mean'])):.2f}%。",
                "",
            ]
        )
        if exp_id == "10_codebook_only":
            lines.extend(
                [
                    "解释：codebook-only 不是只训 VQ loss。它的重建项会通过选中的 code 向量反传，但 encoder/decoder 不动；因此它能调 token 向量，却不能让 decoder 学会新的解码规则。",
                    "",
                ]
            )
        if exp_id == "14_decoder_lora":
            lines.extend(
                [
                    "解释：第 14 组冻结 codebook，只训练 decoder 最尾部 3 个卷积相关的 LoRA 参数。loss 里记录了 VQ 项，但新增 token 本身没有被这组实验更新。",
                    "",
                ]
            )
        if exp_id == "16_decoder_lora_resume_lowlr":
            lines.extend(
                [
                    "解释：第 16 组严格从第 14 组 `stage1-last.pth` 续训，仍然只训练同一组 decoder 尾部 LoRA；codebook、encoder、quant_conv、post_quant_conv 都保持冻结。它用于判断第 14 组是否只是训练轮数不够。",
                    "",
                ]
            )
        if exp_id == "17_decoder_lora_unsharp050":
            lines.extend(
                [
                    "解释：第 17 组从同一个 C2 起点重新训练，不是从第 14 组续训。它保持相同 LoRA target 和冻结范围，只把 teacher reconstruction 的 unsharp 强度从 0.25 提到 0.50，用来判断更强锐化 teacher 是否能进一步拉高高频。",
                    "",
                ]
            )
        if exp_id == "18_decoder_lora_edgehp":
            lines.extend(
                [
                    "解释：第 18 组从同一个 C2 起点重新训练，保持第 17 组的 LoRA target、冻结范围和 unsharp=0.50 teacher，同时加入边缘加权 high-pass loss。它用于判断把高频损失集中到 GT 边缘/纹理区域是否能进一步去模糊。",
                    "",
                ]
            )
        if exp_id == "19_decoder_lora_freqsplit":
            lines.extend(
                [
                    "解释：第 19 组从同一个 C2 起点重新训练，保持冻结 codebook 和 decoder 尾部 LoRA target，但把目标拆成低频贴 C2 expanded-only teacher、高频贴 GT。它用于判断能否避免像素项把 decoder 推向低通平滑。",
                    "",
                ]
            )
        if exp_id == "20_decoder_lora_fftamp":
            lines.extend(
                [
                    "解释：第 20 组从同一个 C2 起点重新训练，保持第 17 组的冻结范围、LoRA target 和 sharpened teacher，额外加入 FFT 高频幅值约束。它用于判断直接约束频域高频能量是否能比空间 high-pass 更有效地减少模糊。",
                    "",
                ]
            )
        if exp_id == "21_decoder_lora_fftamp_strong":
            lines.extend(
                [
                    "解释：第 21 组从同一个 C2 起点重新训练，保持第 20 组的冻结范围、LoRA target 和 sharpened teacher，只把 FFT 高频幅值权重从 0.25 提到 1.0。它用于判断第 20 组的小幅提升是否只是 FFT 约束太弱。",
                    "",
                ]
            )
        if exp_id == "22_decoder_lora_fftmid_strong":
            lines.extend(
                [
                    "解释：第 22 组从同一个 C2 起点重新训练，保持第 21 组的冻结范围、LoRA target、sharpened teacher 和 FFT 权重 1.0，只把 FFT 约束半径从 0.5 放宽到 0.35。它用于判断肉眼模糊是否主要来自中高频结构丢失，而不是只来自最高频能量不足。",
                    "",
                ]
            )
        if exp_id == "23_decoder_lora_localcontrast":
            lines.extend(
                [
                    "解释：第 23 组从同一个 C2 起点重新训练，保持第 22 组的冻结范围、LoRA target、sharpened teacher 和中高频 FFT 约束，同时加入局部对比度 loss。它用于判断模糊感是否来自局部纹理对比度被压低，而不仅是频谱能量不足。",
                    "",
                ]
            )
        if exp_id == "24_decoder_lora_localcontrast_resume_lowlr":
            lines.extend(
                [
                    "解释：第 24 组严格从第 23 组 `stage1-last.pth` 续训，学习率降到 1e-6，仍然只训练相同 decoder 尾部 LoRA，codebook、encoder、quant_conv、post_quant_conv 都冻结。它用于回答“同一套 decoder LoRA 多训几轮能不能消除模糊”。",
                    "",
                ]
            )
        if exp_id == "25_decoder_lora_localcontrast_r8":
            lines.extend(
                [
                    "解释：第 25 组从同一个 C2 起点重新训练，保持第 23 组的 loss、teacher、冻结范围和 LoRA target，只把 LoRA rank/alpha 从 4/4 提到 8/8。它用于回答“同一 decoder 尾部 LoRA 的容量是不是主要瓶颈”。",
                    "",
                ]
            )
        if exp_id == "26_newcode_decoder_lora_localcontrast_r4":
            lines.extend(
                [
                    "解释：第 26 组从同一个 C2 起点重新训练，保持第 23 组的 loss、teacher 和 LoRA target，但不加 `--freeze_codebook`，因此新增 1024 个 code 行和 decoder tail LoRA 一起可训练；旧 4096 行仍由 mask/hook 和 step 后 restore 保持不漂移。它用于回答“decoder 是否必须和新增 code 一起适配”。",
                    "",
                ]
            )
        if exp_id == "27_tail2block_decoder_lora_localcontrast_r4":
            lines.extend(
                [
                    "解释：第 27 组从同一个 C2 起点重新训练，保持第 23 组的 loss、teacher、rank 和冻结 codebook 设置，但把 LoRA target 从最后一个 `up.4.block.2` 扩到最后两个 high-resolution block：`up.4.block.1` + `up.4.block.2` + `conv_out`。它用于判断去模糊瓶颈是否只是 decoder 适配位置太窄。",
                    "",
                ]
            )
        if exp_id == "28_decoder_lora_basecontinuous_teacher_hf":
            lines.extend(
                [
                    "解释：第 28 组从同一个 C2 起点重新训练，冻结全部 codebook，只训练 decoder tail-block LoRA；teacher 不再使用 C2 expanded quantized reconstruction，而是使用 base VQ-VAE 的连续路径 `encoder -> quant_conv -> post_quant_conv -> decoder`。它用于判断“预训练连续重建细节”能否作为 decoder LoRA 的 teacher。",
                    "",
                ]
            )
        if exp_id == "29_decoder_lora_basecontinuous_teacher_hfonly":
            lines.extend(
                [
                    "解释：第 29 组保持第 28 组的 base continuous teacher 和 LoRA target，但去掉整图 teacher reconstruction loss，并把目标改为高频项为主。它用于判断第 28 组变平滑是否主要来自整图 teacher/L1 约束。",
                    "",
                ]
            )
        if exp_id == "30_decoder_lora_continuous_preserve":
            lines.extend(
                [
                    "解释：第 30 组从同一个 C2 起点重新训练，冻结全部 codebook，只训练 decoder tail-block LoRA；它不再把 base continuous reconstruction 当作普通 teacher 目标，而是额外加入 continuous preserve loss，约束 LoRA 后的连续路径仍贴近 base 连续重建。它用于判断 decoder LoRA 变差是否来自连续路径被带偏。",
                    "",
                ]
            )
        if exp_id == "31_tail2block_decoder_lora_continuous_preserve_hf":
            lines.extend(
                [
                    "解释：第 31 组从同一个 C2 起点重新训练，冻结全部 codebook，target 扩到最后两个 high-resolution block + conv_out。普通 teacher 仍用 C2 expanded quantized reconstruction 的锐化/高频目标，同时 continuous preserve teacher 独立使用 base continuous `quant_conv -> post_quant_conv` 路径。它用于判断能否同时保留第 24/27 组的高频指标，并避免早期 stage1 破坏连续路径。",
                    "",
                ]
            )
        if exp_id == "32_tail2block_decoder_lora_continuous_preserve_gt_hf":
            lines.extend(
                [
                    "解释：第 32 组从同一个 C2 起点重新训练，冻结全部 codebook，target 与第 31 组相同，但关闭 expanded quantized teacher，降低 L1 权重并直接强化 GT Sobel/Laplacian/high-pass/local-contrast/mid-high FFT，同时保留 base continuous preserve。它用于判断第 31 组偏软是否被 C2 teacher 锚住，还是量化路径本身已经限制了可恢复高频。",
                    "",
                ]
            )
        if exp_id == "33_tail2block_decoder_lora_delta_residual_hf":
            lines.extend(
                [
                    "解释：第 33 组从同一个 C2 起点重新训练，冻结全部 codebook，target 仍是最后两个 high-resolution block + conv_out。它不再把 C2 expanded-only 输出当整图 teacher，而是把它当基线图，显式比较 `recon - C2_baseline` 与 `GT - C2_baseline` 的 residual local-contrast / residual FFT 高频幅值，同时用 teacher low-pass 和 base continuous preserve 限制 LoRA 不要重写低频和连续路径。它用于验证 decoder LoRA 是否更适合只补 C2 量化路径缺失的高频残差。",
                    "",
                ]
            )
        if exp_id == "34_tail2block_decoder_lora_continuous_preserve_hf_lowlr_resume":
            lines.extend(
                [
                    "解释：第 34 组严格从第 31 组 `stage1-last.pth` 续训，继续冻结全部 codebook，只训练最后两个 high-resolution block + conv_out 的 LoRA。它降低学习率并加强 high-frequency/local-contrast/FFT 与 continuous preserve，用于验证第 31 组是否还能沿“更锐但像素代价更高”的方向推进。",
                    "",
                ]
            )
        if exp_id == "35_tail2block_decoder_lora_mild_unsharp_teacher_balance":
            lines.extend(
                [
                    "解释：第 35 组严格从第 31 组 `stage1-last.pth` 续训，继续冻结全部 codebook，只训练同一组 decoder LoRA。它把 teacher unsharp 从 0.50 降到 0.25，并增强 continuous preserve，用于判断温和锐化 teacher 是否能改善第 34 组的像素-高频 tradeoff。",
                    "",
                ]
            )
        if exp_id == "36_tail2block_decoder_lora_hf_lowpass_guard_from34":
            lines.extend(
                [
                    "解释：第 36 组严格从第 34 组 `stage1-last.pth` 续训，继续冻结全部 codebook，只训练同一组 decoder LoRA。它沿第 34 组继续强化 high-frequency/local-contrast/FFT，但额外加入 expanded quantized teacher 的 low-pass 约束，用于判断能否在继续提高清晰度统计时减少低频/色彩漂移。",
                    "",
                    "结论：第 36 组相比第 34 组只极小幅提高 FFT/Grad/Lap，PSNR/SSIM/MAE 基本持平；low-pass guard 没有明显改善第 34 组的 tradeoff，因此它更像第 34 组的等价延伸，不是新的主起点。",
                    "",
                ]
            )
        if exp_id == "37_tail2block_decoder_lora_target_unsharp_hf_from34":
            lines.extend(
                [
                    "解释：第 37 组严格从第 34 组 `stage1-last.pth` 续训，继续冻结全部 codebook，只训练同一组 decoder LoRA。它新增 `target_unsharp_strength=0.30`，让主 L1/Sobel/Laplacian/high-pass/local-contrast/FFT/edge-highpass 目标对齐轻微锐化后的 GT，同时用 expanded quantized teacher 的 low-pass 项和 base continuous preserve 限制低频与连续路径漂移。",
                    "",
                    "注意：第 37 组把 `vq_weight` 设为 0。因为冻结 codebook 且只训练 decoder LoRA 时，VQ loss 对可训练参数没有梯度；继续把它计入 total loss 会误导训练走势判断。",
                    "",
                ]
            )

    key_models = [
        "C2_residual_frest_scale_matched",
        "C2_codebook_only_hfstrong_long",
        "C2_tailblock_lora_teacher_unsharp025_r4",
        "C2_tailblock_lora_teacher_unsharp025_resume_lowlr_r4",
        "C2_tailblock_lora_teacher_unsharp050_r4",
        "C2_tailblock_lora_teacher_unsharp050_edgehp_r4",
        "C2_tailblock_lora_freqsplit_gtHF_teacherLF_r4",
        "C2_tailblock_lora_teacher_unsharp050_fftamp_r4",
        "C2_tailblock_lora_teacher_unsharp050_fftamp100_r4",
        "C2_tailblock_lora_teacher_unsharp050_fftmid100_r4",
        "C2_tailblock_lora_teacher_unsharp050_fftmid100_localcontrast_r4",
        "C2_tailblock_lora_teacher_unsharp050_fftmid100_localcontrast_resume_lowlr_r4",
        "C2_tailblock_lora_teacher_unsharp050_fftmid100_localcontrast_r8",
        "C2_newcode_tailblock_lora_teacher_unsharp050_fftmid100_localcontrast_r4",
        "C2_tail2block_lora_teacher_unsharp050_fftmid100_localcontrast_r4",
        "C2_tailblock_lora_basecontinuous_teacher_hf_r4",
        "C2_tailblock_lora_basecontinuous_teacher_hfonly_r4",
        "C2_tailblock_lora_continuous_preserve_r4",
        "C2_tail2block_lora_continuous_preserve_hf_r4_long",
        "C2_tail2block_lora_continuous_preserve_gt_hf_r4_step3000",
        "C2_tail2block_lora_delta_residual_hf_r4",
        "C2_tail2block_lora_continuous_preserve_hf_lowlr_resume",
        "C2_tail2block_lora_mild_unsharp_teacher_balance_r4",
        "C2_tail2block_lora_hf_lowpass_guard_from34_r4",
        "C2_tail2block_lora_target_unsharp030_hf_from34_r4",
        "14_last",
    ]
    lines.extend(["## 最终指标位置", ""])
    for model in key_models:
        row = find_eval(eval_rows, model)
        if not row:
            continue
        lines.append(
            f"- `{model}`：PSNR={float(row['psnr']):.4f}，SSIM={float(row['ssim']):.4f}，"
            f"MAE={float(row['mae']):.5f}，FFT/Grad/Lap="
            f"{float(row['fft_high_freq_retention']):.4f}/"
            f"{float(row['grad_ratio_recon_over_orig']):.4f}/"
            f"{float(row['lap_var_ratio_recon_over_orig']):.4f}，preview=`{row.get('preview', '')}`。"
        )

    lines.extend(
        [
            "",
            "## 对下一步 decoder LoRA 的判断",
            "",
            "- 第 14 组 checkpoint sweep 从 500 step 到 last 基本持续改善，没有明显早停拐点。",
            "- 第 16 组从第 14 组继续低学习率训练后，PSNR/SSIM/MAE 继续小幅改善，但 FFT/Grad 高频略低于第 14 组；这说明继续训主要优化像素/结构指标，没有进一步消除肉眼模糊。",
            "- 第 17 组把 sharpened teacher 从 0.25 提到 0.50 后，FFT/Grad/Lap 比第 14 组略高，PSNR/SSIM 也没有回退；它是 20/21/22 之前的重要高频折中基线，但提升幅度仍然很小。",
            "- 第 18 组加入 edge-weighted high-pass 后，PSNR/SSIM 小幅接近第 16 组，但 FFT/Grad/Lap 低于第 17 组，也低于 C2 expanded-only；它没有通过去模糊诊断，不建议作为后续主起点。",
            "- 第 19 组用于验证频率分离训练目标：低频由 C2 teacher 稳住，高频直接向 GT 学习。最终 PSNR/MAE 优于第 17 组，但 FFT/Grad/Lap 明显低于第 17 组和 C2 expanded-only，说明它仍然把 decoder 推向更平滑的解，不建议作为后续主起点。",
            "- 第 20 组用于验证 FFT 高频幅值 loss：保持第 17 组冻结范围和 LoRA target，只额外约束高频频谱幅值。最终 FFT/Grad/Lap 小幅高于第 17 组，但 PSNR/SSIM 没有提升；它是第 21 组之前的高频基线，不是彻底解决肉眼模糊的最终方案。",
            "- 第 21 组用于验证更强 FFT 高频幅值 loss：保持第 20 组设置，只把 FFT 高频幅值权重从 0.25 提高到 1.0。最终 FFT/Grad/Lap 继续高于第 20 组，但 PSNR/SSIM/MAE 略降；它是第 22 组之前的强 FFT 基线。",
            "- 第 22 组用于验证更宽的中高频 FFT 约束：保持第 21 组设置，只把 FFT 半径从 0.5 放宽到 0.35。最终 FFT/Grad/Lap 继续小幅高于第 21 组，但 PSNR/SSIM/MAE 继续略降；它是当前 Decoder LoRA 高频指标最高的版本，但仍然只是小幅 tradeoff。",
            "- 第 23 组用于验证局部对比度 loss：保持第 22 组设置，同时约束 GT 与重建图的局部亮度标准差。它回答的是模糊感是否来自局部纹理对比度被压低。",
            "- 第 24 组用于验证“同一套第 23 组继续低学习率训练是否足够”。最终 FFT/Grad/Lap 继续上升，但 PSNR/MAE 变差，固定预览图仍然偏软；所以同一尾部 LoRA 继续堆 epoch 不能视为消除模糊。",
            "- 第 25 组用于验证“同一套 decoder 尾部 LoRA target 是否只是 rank 太小”。rank 从 4 提到 8 后，PSNR/MAE 只比第 24 组微幅好，FFT/Grad/Lap 反而略低，固定预览图没有明显变清晰；所以主要瓶颈不只是 tail-block LoRA rank。",
            "- 第 26 组用于验证“新增 code 和 decoder tail LoRA 一起训练是否能解决 decoder 不认识新 code 的问题”。它的 PSNR/SSIM/MAE 是 23-26 中最好的一档，但 FFT/Grad/Lap 明显低于 23/24/25，也低于 C2 expanded-only；所以在当前 loss 下，耦合训练更偏向像素平滑解，而不是去模糊。",
            "- 第 27 组用于验证“第 23 组 LoRA target 是否太窄”。它把 target 扩到最后两个 high-resolution block 后，PSNR/MAE 比第 24 组略好，但 FFT/Grad/Lap 略低，固定图仍然偏软；所以简单扩大 high-resolution target 也不是质变方向。",
            "- 第 28 组把 teacher 换成 base 连续重建路径，并混入整图 teacher/L1 与高频项。它的 PSNR/SSIM 较好，但 FFT/Grad/Lap 低于 C2 expanded-only 和第 23/24/27 组，说明连续 teacher 混合整图约束后仍会把 decoder 推向平滑。",
            "- 第 29 组去掉第 28 组的整图 teacher reconstruction，改成 base continuous teacher 高频项为主。它比第 28 组高频略高，但仍远低于第 23/24/27 组；所以问题不只是整图 teacher 项，单纯 decoder tail LoRA 很难把量化路径恢复到 base continuous 的肉眼清晰度。",
            "- 第 30 组第一次加入 continuous preserve。它证明可以让 decoder LoRA 不再破坏连续路径，但量化路径的高频指标基本回到 C2 expanded-only 附近，没有解决肉眼偏软。",
            "- 第 31 组把第 27 组的高频/local-contrast 目标与第 30 组的 continuous preserve 合并，并把 target 放到最后两个 high-resolution block。它保住了 base continuous 路径，同时 FFT/Grad/Lap 接近第 24/27 组；但预览图仍然偏软，所以它是当前最干净的 decoder LoRA 诊断结果，不是最终视觉解决方案。",
            "- 第 32 组去掉第 31 组的 expanded quantized 高频 teacher，直接强化 GT 高频项，同时继续保留 continuous preserve。step1500/2500/3000 的 FFT 高频保持率都约 0.30，低于第 31 组的 0.3582，也低于第 24/27 组；所以第 31 组偏软不是单纯被 C2 teacher 锚住，直接强化 GT 高频项反而回到 C2 expanded-only 附近。",
            "- 第 33 组把训练目标改成显式 residual 高频补偿，但最终 FFT/Grad/Lap 低于第 31 组，也低于 C2 expanded-only；所以当前 residual 目标没有有效补回高频。",
            "- 第 34 组从第 31 组继续低学习率训练，并加强 high-frequency/local-contrast/FFT。它让 FFT/Grad/Lap 持续升高到当前 decoder LoRA 最高，但 PSNR/MAE 同步变差；它证明可以推高清晰度统计，但存在明显像素代价。",
            "- 第 35 组从第 31 组继续训练，但改成温和 unsharp teacher 和更强 continuous preserve。它的 PSNR/MAE 比第 34 组稳，也略好于第 31 组，但 FFT/Grad/Lap 低于第 31 组；所以第 35 组不是更好的去模糊方向，更像是退回像素保守解。",
            "- 第 36 组从第 34 组继续训练，增加 low-pass teacher guard 后继续推高频。最终 FFT/Grad/Lap 只比第 34 组极小幅提高，PSNR/SSIM/MAE 基本持平；它不是明显优于第 34 组的新起点，更像第 34 组的等价延伸。",
            "- 第 37 组用于验证“当前训练目标本身是否过于低通”。它从第 34 组继续训练，但把主 GT 目标改成轻微 unsharp 后的 GT，并把 VQ loss 从 total loss 中移除；如果它能提升肉眼锐度且连续路径不崩，说明后续应沿 target shaping 继续，而不是单纯延长 34/36。",
            "- codebook-only 的 PSNR/MAE 略好，但 FFT/Grad/Lap 高频保留明显低于第 14 组；这解释了为什么它可能看起来更糊。",
            "- 继续 decoder LoRA 仍然可以做，但不应只靠延长同一组 tail LoRA、只加大 rank、直接放开新增 code 一起训，或简单扩大最后两个 high-resolution block；下一步需要更换目标形式，例如只学习显式高频残差/锐化旁路，或者先做 checkpoint sweep 找是否存在更早的视觉折中点。",
            "",
            "## 文件",
            "",
            "```text",
            "loss_window_summary.csv",
            "weighted_loss_terms.csv",
            "loss_rolling_windows.csv",
            "eval_key_metrics.csv",
            "fig_loss_trends_windowed.png",
            "```",
            "",
        ]
    )

    (output_dir / "README_训练趋势与LoRA结论.md").write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    loss_summary: list[dict] = []
    term_rows: list[dict] = []
    rolling_rows: list[dict] = []
    for experiment in EXPERIMENTS:
        loss_log = args.root / experiment["dir"] / "loss_log.jsonl"
        setup_path = args.root / experiment["dir"] / experiment["setup"]
        if not loss_log.exists() or not setup_path.exists():
            continue
        summary, terms, rolling = summarize_loss(experiment, args.root, args.window_rows)
        loss_summary.extend(summary)
        term_rows.extend(terms)
        rolling_rows.extend(rolling)

    write_csv(
        args.output_dir / "loss_window_summary.csv",
        loss_summary,
        [
            "experiment",
            "label",
            "kind",
            "window",
            "start_step",
            "end_step",
            "num_logs",
            "total_loss_mean",
            "weighted_total_reconstructed",
            "reconstruction_weighted",
            "vq_loss_weighted",
            "vq_weighted_share",
            "l1_loss_mean",
            "sobel_loss_mean",
            "laplacian_loss_mean",
            "highpass_loss_mean",
            "fft_highfreq_loss_mean",
            "edge_highpass_loss_mean",
            "teacher_lowpass_loss_mean",
            "delta_local_contrast_loss_mean",
            "delta_fft_highfreq_loss_mean",
            "delta_magnitude_loss_mean",
            "vq_loss_mean",
            "new_hit_rate_mean",
            "active_new_codes_mean",
            "trainable_parameters",
        ],
    )
    write_csv(
        args.output_dir / "weighted_loss_terms.csv",
        term_rows,
        [
            "experiment",
            "window",
            "term",
            "weight_key",
            "weight",
            "raw_mean",
            "weighted_mean",
            "share_of_weighted_total",
        ],
    )
    write_csv(
        args.output_dir / "loss_rolling_windows.csv",
        rolling_rows,
        [
            "experiment",
            "start_step",
            "end_step",
            "total_loss_mean",
            "reconstruction_weighted",
            "vq_loss_weighted",
            "vq_weighted_share",
            "new_hit_rate_mean",
        ],
    )

    eval_rows = collect_eval_rows(args.root, args.c2_ref)
    write_csv(
        args.output_dir / "eval_key_metrics.csv",
        eval_rows,
        [
            "source",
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
        ],
    )
    plot_loss(args.output_dir, rolling_rows)
    write_readme(args.output_dir, loss_summary, eval_rows)

    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "loss_summary": str(args.output_dir / "loss_window_summary.csv"),
                "eval_metrics": str(args.output_dir / "eval_key_metrics.csv"),
                "readme": str(args.output_dir / "README_训练趋势与LoRA结论.md"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
