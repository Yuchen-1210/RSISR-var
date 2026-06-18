#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_vqvae_highfreq import (  # noqa: E402
    ImagePathDataset,
    build_plain_vae,
    build_stage1_vae,
    discover_images,
    high_frequency_batch,
    make_radial_index,
    radial_energy_batch,
    ssim_batch,
)


def parse_model_spec(value: str) -> Tuple[str, str, Path, int]:
    parts = value.split("|")
    if len(parts) != 4:
        raise ValueError(f"model spec must be label|kind|checkpoint|vocab_size, got {value!r}")
    label, kind, ckpt, vocab = parts
    if kind not in {"plain", "stage1"}:
        raise ValueError(f"model kind must be plain or stage1, got {kind!r}")
    return label, kind, Path(ckpt), int(vocab)


def parse_sharpen_spec(value: str) -> Dict[str, object]:
    if value == "none":
        return {"label": "none", "strength": 0.0, "kernel": 0, "sigma": 0.0}
    parts = value.split(":")
    if len(parts) != 3 or parts[0] != "unsharp":
        raise ValueError(f"sharpen spec must be none or unsharp:strength:kernel, got {value!r}")
    strength = float(parts[1])
    kernel = int(parts[2])
    if kernel < 3 or kernel % 2 == 0:
        raise ValueError(f"unsharp kernel must be odd and >=3, got {kernel}")
    sigma = max(kernel / 6.0, 0.1)
    return {
        "label": f"unsharp_s{strength:g}_k{kernel}",
        "strength": strength,
        "kernel": kernel,
        "sigma": sigma,
    }


def gaussian_kernel(channels: int, kernel: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(kernel, device=device, dtype=dtype) - kernel // 2
    kernel_1d = torch.exp(-(coords.square()) / (2 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.expand(channels, 1, kernel, kernel).contiguous()


def apply_sharpen(x01: torch.Tensor, spec: Dict[str, object]) -> torch.Tensor:
    strength = float(spec["strength"])
    if strength == 0.0:
        return x01
    kernel = int(spec["kernel"])
    sigma = float(spec["sigma"])
    weight = gaussian_kernel(x01.shape[1], kernel, sigma, x01.device, x01.dtype)
    blur = F.conv2d(x01, weight, padding=kernel // 2, groups=x01.shape[1])
    return (x01 + strength * (x01 - blur)).clamp(0.0, 1.0)


def empty_sums() -> Dict[str, float]:
    return {
        "mse": 0.0,
        "mae": 0.0,
        "psnr": 0.0,
        "ssim": 0.0,
        "orig_grad_mean": 0.0,
        "recon_grad_mean": 0.0,
        "orig_lap_var": 0.0,
        "recon_lap_var": 0.0,
        "orig_fft_high_energy": 0.0,
        "recon_fft_high_energy": 0.0,
        "orig_fft_total_energy": 0.0,
        "recon_fft_total_energy": 0.0,
    }


def update_metrics(
    sums: Dict[str, float],
    x01: torch.Tensor,
    recon01: torch.Tensor,
    bin_index: torch.Tensor,
    bin_count: torch.Tensor,
    high_mask: torch.Tensor,
    fft_bins: int,
):
    diff = recon01 - x01
    batch_mse = diff.square().flatten(1).mean(dim=1)
    batch_mae = diff.abs().flatten(1).mean(dim=1)
    batch_psnr = -10.0 * torch.log10(batch_mse.clamp_min(1e-12))
    batch_ssim = ssim_batch(recon01.float(), x01.float())
    orig_hf = high_frequency_batch(x01.float())
    recon_hf = high_frequency_batch(recon01.float())
    orig_spectra, orig_high, orig_total = radial_energy_batch(x01, bin_index, bin_count, high_mask, fft_bins)
    recon_spectra, recon_high, recon_total = radial_energy_batch(recon01, bin_index, bin_count, high_mask, fft_bins)
    del orig_spectra, recon_spectra

    sums["mse"] += float(batch_mse.sum().item())
    sums["mae"] += float(batch_mae.sum().item())
    sums["psnr"] += float(batch_psnr.sum().item())
    sums["ssim"] += float(batch_ssim.sum().item())
    sums["orig_grad_mean"] += float(orig_hf["grad_mean"].sum().item())
    sums["recon_grad_mean"] += float(recon_hf["grad_mean"].sum().item())
    sums["orig_lap_var"] += float(orig_hf["lap_var"].sum().item())
    sums["recon_lap_var"] += float(recon_hf["lap_var"].sum().item())
    sums["orig_fft_high_energy"] += float(orig_high.sum().item())
    sums["recon_fft_high_energy"] += float(recon_high.sum().item())
    sums["orig_fft_total_energy"] += float(orig_total.sum().item())
    sums["recon_fft_total_energy"] += float(recon_total.sum().item())


def finalize_metrics(sums: Dict[str, float], total_images: int) -> Dict[str, float]:
    metrics = {key: value / max(total_images, 1) for key, value in sums.items()}
    metrics["fft_high_freq_retention"] = sums["recon_fft_high_energy"] / max(sums["orig_fft_high_energy"], 1e-12)
    metrics["fft_total_energy_retention"] = sums["recon_fft_total_energy"] / max(sums["orig_fft_total_energy"], 1e-12)
    metrics["grad_ratio_recon_over_orig"] = metrics["recon_grad_mean"] / max(metrics["orig_grad_mean"], 1e-12)
    metrics["lap_var_ratio_recon_over_orig"] = metrics["recon_lap_var"] / max(metrics["orig_lap_var"], 1e-12)
    return metrics


def build_vae_for_spec(args, kind: str, ckpt: Path, vocab_size: int):
    model_args = SimpleNamespace(**vars(args))
    model_args.model_kind = kind
    model_args.ckpt = ckpt
    model_args.plain_vocab_size = vocab_size
    if kind == "stage1":
        vae, load_info = build_stage1_vae(model_args, ckpt)
    else:
        vae, load_info = build_plain_vae(model_args, ckpt, vocab_size)
    return vae, load_info


def write_csv(path: Path, rows: Sequence[Dict[str, object]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(output_dir: Path, rows: Sequence[Dict[str, object]]):
    labels = [f"{row['model']}\\n{row['postprocess']}" for row in rows]
    x = list(range(len(rows)))
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5), dpi=180)
    axes[0].bar(x, [float(row["psnr"]) for row in rows], color="#345995")
    axes[0].set_title("PSNR")
    axes[1].bar(x, [float(row["fft_high_freq_retention"]) for row in rows], color="#b84a4a")
    axes[1].set_title("FFT high-frequency retention")
    axes[2].bar(x, [float(row["grad_ratio_recon_over_orig"]) for row in rows], color="#58a06a")
    axes[2].set_title("Gradient retention")
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=6)
        ax.grid(axis="y", linewidth=0.35, color="#dddddd")
    fig.tight_layout()
    fig.savefig(output_dir / "fig_post_sharpen_metrics.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate deterministic post-reconstruction sharpening for VQ-VAE outputs.")
    parser.add_argument("--data_root", type=Path, default=Path("/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train"))
    parser.add_argument("--base_vae_ckpt", type=Path, default=Path("/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth"))
    parser.add_argument("--kmeans_centers", type=Path, default=Path("results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/codebook_expansion/blur_reduction_20260618/13_post_sharpen_sweep"))
    parser.add_argument("--model", action="append", default=[], help="label|plain_or_stage1|checkpoint|vocab_size")
    parser.add_argument("--sharpen", action="append", default=None)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--fft_bins", type=int, default=128)
    parser.add_argument("--old_vocab_size", type=int, default=4096)
    parser.add_argument("--z_channels", type=int, default=32)
    parser.add_argument("--ch", type=int, default=160)
    parser.add_argument("--patch_nums", type=str, default="1_2_3_4_6_9_13_18_24_32")
    parser.add_argument("--share_quant_resi", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=None)
    parser.add_argument("--lora_target_include", type=str, default="")
    parser.add_argument("--lora_target_exclude", type=str, default="")
    parser.add_argument("--preview_images", type=int, default=4)
    args = parser.parse_args()

    if not args.model:
        root = Path("results/codebook_expansion")
        args.model = [
            "C2_expanded_only|plain|results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/VQVAE_codebook_5120_loveda_residual_frest_scale_matched.pth|5120",
            f"12_teacher_mid_last|stage1|{root}/blur_reduction_20260618/12_c2_tailblock_lora_teacher_mid_earlysave_r4/stage1-last.pth|5120",
        ]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = discover_images(args.data_root)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise FileNotFoundError(f"no images found under {args.data_root}")

    dataset = ImagePathDataset(image_paths, args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    device = torch.device(args.device)
    sharpen_values = args.sharpen or ["none", "unsharp:0.25:9", "unsharp:0.5:9", "unsharp:0.75:9"]
    sharpen_specs = [parse_sharpen_spec(item) for item in sharpen_values]
    seen_labels = set()
    for spec in sharpen_specs:
        label = str(spec["label"])
        if label in seen_labels:
            raise ValueError(f"duplicate sharpen label {label!r}; use each sharpen setting once")
        seen_labels.add(label)
    model_specs = [parse_model_spec(item) for item in args.model]
    bin_index, bin_count, high_mask, _radius = make_radial_index(args.image_size, args.fft_bins, device)

    summary_rows = []
    load_rows = []
    for model_label, kind, ckpt, vocab_size in model_specs:
        vae, load_info = build_vae_for_spec(args, kind, ckpt, vocab_size)
        vae = vae.to(device).eval()
        for param in vae.parameters():
            param.requires_grad_(False)
        load_rows.append({
            "model": model_label,
            "kind": kind,
            "ckpt": str(ckpt),
            "loaded_strict": load_info.get("loaded_strict"),
            "old_codebook_prefix_drift_max_abs": load_info.get("old_codebook_prefix_drift_max_abs"),
        })

        sums_by_label = {str(spec["label"]): empty_sums() for spec in sharpen_specs}
        total_images = 0
        preview_saved = {str(spec["label"]): False for spec in sharpen_specs}

        with torch.no_grad():
            for images, _paths in tqdm(loader, desc=model_label):
                images = images.to(device, non_blocking=True)
                f = vae.quant_conv(vae.encoder(images))
                f_hat, _usages, _vq_loss = vae.quantize(f, ret_usages=False)
                recon = vae.decoder(vae.post_quant_conv(f_hat)).clamp(-1, 1)
                x01 = (images + 1.0) * 0.5
                recon01 = (recon + 1.0) * 0.5
                total_images += images.shape[0]

                for spec in sharpen_specs:
                    label = str(spec["label"])
                    processed = apply_sharpen(recon01, spec)
                    update_metrics(sums_by_label[label], x01, processed, bin_index, bin_count, high_mask, args.fft_bins)
                    if not preview_saved[label] and args.preview_images > 0:
                        count = min(args.preview_images, images.shape[0])
                        preview = torch.cat([x01[:count], processed[:count]], dim=0)
                        save_image(preview, args.output_dir / f"preview_{model_label}_{label}.png", nrow=count)
                        preview_saved[label] = True

        for spec in sharpen_specs:
            label = str(spec["label"])
            metrics = finalize_metrics(sums_by_label[label], total_images)
            summary_rows.append({
                "model": model_label,
                "kind": kind,
                "ckpt": str(ckpt),
                "postprocess": label,
                "strength": spec["strength"],
                "kernel": spec["kernel"],
                "num_images": total_images,
                **metrics,
                "preview": str(args.output_dir / f"preview_{model_label}_{label}.png") if preview_saved[label] else "",
            })
        del vae
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_csv(args.output_dir / "post_sharpen_summary.csv", summary_rows)
    write_csv(args.output_dir / "load_info.csv", load_rows)
    with (args.output_dir / "post_sharpen_summary.json").open("w") as handle:
        json.dump(summary_rows, handle, indent=2)
    plot_summary(args.output_dir, summary_rows)
    print(json.dumps({"output_dir": str(args.output_dir), "summary": summary_rows}, indent=2))


if __name__ == "__main__":
    main()
