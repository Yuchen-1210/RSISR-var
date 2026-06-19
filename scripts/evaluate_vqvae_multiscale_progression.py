#!/usr/bin/env python3
"""Evaluate VQ-VAE reconstruction quality after each residual VQ scale."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Sequence, Tuple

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
        raise ValueError(f"model spec must be label|plain_or_stage1|checkpoint|vocab_size, got {value!r}")
    label, kind, ckpt, vocab_size = parts
    if kind not in {"plain", "stage1"}:
        raise ValueError(f"model kind must be plain or stage1, got {kind!r}")
    return label, kind, Path(ckpt), int(vocab_size)


def build_vae_for_spec(args: argparse.Namespace, kind: str, ckpt: Path, vocab_size: int):
    model_args = SimpleNamespace(**vars(args))
    model_args.model_kind = kind
    model_args.ckpt = ckpt
    model_args.plain_vocab_size = vocab_size
    if kind == "stage1":
        return build_stage1_vae(model_args, ckpt)
    return build_plain_vae(model_args, ckpt, vocab_size)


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
        "count": 0.0,
    }


def update_sums(
    sums: Dict[str, float],
    x01: torch.Tensor,
    recon01: torch.Tensor,
    bin_index: torch.Tensor,
    bin_count: torch.Tensor,
    high_mask: torch.Tensor,
    fft_bins: int,
) -> None:
    diff = recon01 - x01
    batch_mse = diff.square().flatten(1).mean(dim=1)
    batch_mae = diff.abs().flatten(1).mean(dim=1)
    batch_psnr = -10.0 * torch.log10(batch_mse.clamp_min(1e-12))
    batch_ssim = ssim_batch(recon01.float(), x01.float())
    orig_hf = high_frequency_batch(x01.float())
    recon_hf = high_frequency_batch(recon01.float())
    _orig_spectra, orig_high, orig_total = radial_energy_batch(x01, bin_index, bin_count, high_mask, fft_bins)
    _recon_spectra, recon_high, recon_total = radial_energy_batch(
        recon01, bin_index, bin_count, high_mask, fft_bins
    )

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
    sums["count"] += float(x01.shape[0])


def finalize_sums(sums: Dict[str, float]) -> Dict[str, float]:
    count = max(sums["count"], 1.0)
    row = {
        "mse": sums["mse"] / count,
        "mae": sums["mae"] / count,
        "psnr": sums["psnr"] / count,
        "ssim": sums["ssim"] / count,
        "orig_grad_mean": sums["orig_grad_mean"] / count,
        "recon_grad_mean": sums["recon_grad_mean"] / count,
        "orig_lap_var": sums["orig_lap_var"] / count,
        "recon_lap_var": sums["recon_lap_var"] / count,
        "orig_fft_high_energy": sums["orig_fft_high_energy"] / count,
        "recon_fft_high_energy": sums["recon_fft_high_energy"] / count,
        "orig_fft_total_energy": sums["orig_fft_total_energy"] / count,
        "recon_fft_total_energy": sums["recon_fft_total_energy"] / count,
        "num_images": int(sums["count"]),
    }
    row["fft_high_freq_retention"] = sums["recon_fft_high_energy"] / max(sums["orig_fft_high_energy"], 1e-12)
    row["fft_total_energy_retention"] = sums["recon_fft_total_energy"] / max(sums["orig_fft_total_energy"], 1e-12)
    row["grad_ratio_recon_over_orig"] = row["recon_grad_mean"] / max(row["orig_grad_mean"], 1e-12)
    row["lap_var_ratio_recon_over_orig"] = row["recon_lap_var"] / max(row["orig_lap_var"], 1e-12)
    return row


def write_csv(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    fieldnames = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_progression(output_dir: Path, rows: Sequence[Dict[str, object]]) -> None:
    by_model: Dict[str, list[Dict[str, object]]] = {}
    for row in rows:
        by_model.setdefault(str(row["model"]), []).append(row)
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=180)
    metrics = [
        ("psnr", "PSNR"),
        ("grad_ratio_recon_over_orig", "Gradient retention"),
        ("lap_var_ratio_recon_over_orig", "Laplacian retention"),
    ]
    for ax, (key, title) in zip(axes, metrics):
        for model, model_rows in by_model.items():
            model_rows = sorted(model_rows, key=lambda item: int(item["scale_index"]))
            ax.plot(
                [int(item["patch_num"]) for item in model_rows],
                [float(item[key]) for item in model_rows],
                marker="o",
                linewidth=1.5,
                markersize=3.0,
                label=model,
            )
        ax.set_title(title)
        ax.set_xlabel("VQ patch scale")
        ax.grid(True, linewidth=0.35, color="#dddddd")
    axes[-1].legend(fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(output_dir / "fig_multiscale_progression.png")
    plt.close(fig)


def default_models(args: argparse.Namespace) -> list[str]:
    blur_root = Path("results/codebook_expansion/blur_reduction_20260618")
    c2_root = Path("results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics")
    return [
        f"base_4096|plain|{args.base_vae_ckpt}|4096",
        (
            "C2_expanded_only|plain|"
            f"{c2_root}/C2_residual_frest_scale_matched/VQVAE_codebook_5120_loveda_residual_frest_scale_matched.pth|5120"
        ),
        (
            "36_tail2_hf_lowpass|stage1|"
            f"{blur_root}/36_c2_tail2block_lora_hf_lowpass_guard_from34_r4/stage1-last.pth|5120"
        ),
        (
            "37_target_unsharp|stage1|"
            f"{blur_root}/37_c2_tail2block_lora_target_unsharp030_hf_from34_r4/stage1-last.pth|5120"
        ),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, default=Path("/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train"))
    parser.add_argument("--base_vae_ckpt", type=Path, default=Path("/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth"))
    parser.add_argument(
        "--kmeans_centers",
        type=Path,
        default=Path(
            "results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/"
            "C2_residual_frest_scale_matched/centers_residual_frest_scale_matched_mean_std.pt"
        ),
    )
    parser.add_argument("--output_dir", type=Path, default=Path("results/codebook_expansion/blur_reduction_20260618/38_multiscale_quant_path_diagnosis"))
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_images", type=int, default=512)
    parser.add_argument("--preview_images", type=int, default=4)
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
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model_specs = [parse_model_spec(item) for item in (args.model or default_models(args))]
    image_paths = discover_images(args.data_root)
    if args.max_images > 0:
        image_paths = image_paths[: args.max_images]
    if not image_paths:
        raise FileNotFoundError(f"no images found under {args.data_root}")

    loader = DataLoader(
        ImagePathDataset(image_paths, args.image_size),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    device = torch.device(args.device)
    bin_index, bin_count, high_mask, _radius = make_radial_index(args.image_size, args.fft_bins, device)

    all_rows: list[Dict[str, object]] = []
    load_rows: list[Dict[str, object]] = []
    preview_rows: Dict[str, torch.Tensor] = {}
    patch_nums: Tuple[int, ...] | None = None

    for label, kind, ckpt, vocab_size in model_specs:
        vae, load_info = build_vae_for_spec(args, kind, ckpt, vocab_size)
        vae = vae.to(device).eval()
        for param in vae.parameters():
            param.requires_grad_(False)
        current_patch_nums = tuple(int(item) for item in vae.quantize.v_patch_nums)
        patch_nums = current_patch_nums if patch_nums is None else patch_nums
        sums_by_scale = [empty_sums() for _ in current_patch_nums]
        preview_saved = False

        load_rows.append(
            {
                "model": label,
                "kind": kind,
                "ckpt": str(ckpt),
                "loaded_strict": load_info.get("loaded_strict"),
                "old_codebook_prefix_drift_max_abs": load_info.get("old_codebook_prefix_drift_max_abs"),
            }
        )

        with torch.no_grad():
            for images, _paths in tqdm(loader, desc=label):
                images = images.to(device, non_blocking=True)
                recons = vae.img_to_reconstructed_img(images, v_patch_nums=current_patch_nums, last_one=False)
                x01 = (images + 1.0) * 0.5
                for scale_index, recon in enumerate(recons):
                    recon01 = ((recon.clamp(-1, 1) + 1.0) * 0.5).clamp(0.0, 1.0)
                    update_sums(
                        sums_by_scale[scale_index],
                        x01,
                        recon01,
                        bin_index,
                        bin_count,
                        high_mask,
                        args.fft_bins,
                    )
                if not preview_saved and args.preview_images > 0:
                    count = min(args.preview_images, images.shape[0])
                    rows = [x01[:count].detach().cpu()]
                    for recon in recons:
                        rows.append(((recon[:count].clamp(-1, 1) + 1.0) * 0.5).detach().cpu())
                    preview_tensor = torch.cat(rows, dim=0)
                    save_image(
                        preview_tensor,
                        args.output_dir / f"preview_multiscale_{label}.png",
                        nrow=count,
                    )
                    preview_rows[label] = preview_tensor
                    preview_saved = True

        previous = None
        for scale_index, (pn, sums) in enumerate(zip(current_patch_nums, sums_by_scale)):
            row = finalize_sums(sums)
            row.update(
                {
                    "model": label,
                    "kind": kind,
                    "ckpt": str(ckpt),
                    "vocab_size": vocab_size,
                    "scale_index": scale_index,
                    "patch_num": pn,
                    "preview": str(args.output_dir / f"preview_multiscale_{label}.png"),
                }
            )
            if previous is not None:
                row["delta_psnr_from_prev_scale"] = row["psnr"] - previous["psnr"]
                row["delta_grad_ratio_from_prev_scale"] = (
                    row["grad_ratio_recon_over_orig"] - previous["grad_ratio_recon_over_orig"]
                )
                row["delta_lap_ratio_from_prev_scale"] = (
                    row["lap_var_ratio_recon_over_orig"] - previous["lap_var_ratio_recon_over_orig"]
                )
            else:
                row["delta_psnr_from_prev_scale"] = ""
                row["delta_grad_ratio_from_prev_scale"] = ""
                row["delta_lap_ratio_from_prev_scale"] = ""
            all_rows.append(row)
            previous = row

        del vae
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    write_csv(args.output_dir / "multiscale_progression.csv", all_rows)
    write_csv(args.output_dir / "load_info.csv", load_rows)
    plot_progression(args.output_dir, all_rows)
    with (args.output_dir / "multiscale_progression.json").open("w") as handle:
        json.dump(
            {
                "output_dir": str(args.output_dir),
                "num_images": len(image_paths),
                "patch_nums": list(patch_nums or ()),
                "rows": all_rows,
                "load_info": load_rows,
            },
            handle,
            indent=2,
        )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "num_images": len(image_paths),
                "csv": str(args.output_dir / "multiscale_progression.csv"),
                "plot": str(args.output_dir / "fig_multiscale_progression.png"),
                "models": [item[0] for item in model_specs],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
