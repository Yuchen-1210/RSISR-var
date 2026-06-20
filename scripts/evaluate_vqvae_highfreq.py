#!/usr/bin/env python3
import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.utils import save_image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models import VQVAE

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_patch_nums(value: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in value.replace("-", "_").split("_") if x)


def parse_pattern_list(value) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value if str(item))
    normalized = str(value).replace(";", ",").replace("|", ",")
    return tuple(item.strip() for item in normalized.split(",") if item.strip())


def parse_lora_parts(value: str) -> Tuple[str, ...]:
    if value == "decoder":
        return ("decoder",)
    if value == "encoder_decoder":
        return ("encoder", "decoder")
    raise ValueError(f"unsupported lora_parts={value!r}")


def discover_images(root: Path) -> List[Path]:
    preferred = sorted(p for p in root.glob("*/images_png/*") if p.suffix.lower() in IMG_EXTENSIONS)
    if preferred:
        return preferred
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)


class ImagePathDataset(Dataset):
    def __init__(self, image_paths: Sequence[Path], image_size: int):
        self.image_paths = list(image_paths)
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size), interpolation=InterpolationMode.LANCZOS),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        path = self.image_paths[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB")) * 2.0 - 1.0
        return tensor, str(path)


def load_state_payload(path: Path):
    checkpoint = torch.load(path, map_location="cpu")
    state_dict = checkpoint.get("trainer", {}).get("vae_local", checkpoint)
    return checkpoint, state_dict


def build_plain_vae(args, checkpoint_path: Path, vocab_size: int):
    vae = VQVAE(
        vocab_size=vocab_size,
        z_channels=args.z_channels,
        ch=args.ch,
        test_mode=True,
        share_quant_resi=args.share_quant_resi,
        v_patch_nums=parse_patch_nums(args.patch_nums),
    )
    checkpoint, state_dict = load_state_payload(checkpoint_path)
    vae.load_state_dict(state_dict, strict=True)
    return vae, {
        "checkpoint": checkpoint,
        "loaded_strict": True,
        "old_codebook_prefix_drift_max_abs": None,
    }


def build_stage1_vae(args, checkpoint_path: Path):
    vae, base_info = build_plain_vae(args, args.base_vae_ckpt, args.old_vocab_size)
    base_codebook_prefix = vae.quantize.embedding.weight.detach().clone()
    checkpoint, state_dict = load_state_payload(checkpoint_path)
    checkpoint_args = checkpoint.get("args", {}) if isinstance(checkpoint, dict) else {}
    target_include = parse_pattern_list(args.lora_target_include or checkpoint_args.get("lora_target_include", ""))
    target_exclude = parse_pattern_list(args.lora_target_exclude or checkpoint_args.get("lora_target_exclude", ""))
    lora_rank = args.lora_rank if args.lora_rank is not None else int(checkpoint_args.get("lora_rank", 16))
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else int(checkpoint_args.get("lora_alpha", lora_rank))
    lora_dropout = (
        args.lora_dropout if args.lora_dropout is not None else float(checkpoint_args.get("lora_dropout", 0.0))
    )
    lora_parts = parse_lora_parts(args.lora_parts or checkpoint_args.get("lora_parts", "decoder"))
    setup_report = vae.prepare_codebook_decoder_lora_stage1(
        args.kmeans_centers,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_parts=lora_parts,
        lora_target_include=target_include,
        lora_target_exclude=target_exclude,
    )
    vae.load_state_dict(state_dict, strict=True)
    prefix_drift = (
        vae.quantize.embedding.weight[: args.old_vocab_size].detach().cpu() - base_codebook_prefix
    ).abs().max().item()
    return vae, {
        "checkpoint": checkpoint,
        "loaded_strict": True,
        "old_codebook_prefix_drift_max_abs": float(prefix_drift),
        "stage1_setup_report": setup_report,
        "base_load_info": {k: v for k, v in base_info.items() if k != "checkpoint"},
    }


def build_vae(args, checkpoint_path: Path, vocab_size: int) -> VQVAE:
    if args.model_kind == "stage1":
        vae, _load_info = build_stage1_vae(args, checkpoint_path)
    else:
        vae, _load_info = build_plain_vae(args, checkpoint_path, vocab_size)
    return vae


def gaussian_window(channels: int, device: torch.device, dtype: torch.dtype, window_size: int = 11, sigma: float = 1.5):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    kernel_1d = torch.exp(-(coords.square()) / (2 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.expand(channels, 1, window_size, window_size).contiguous()


def ssim_batch(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    channels = x.shape[1]
    window = gaussian_window(channels, x.device, x.dtype)
    padding = window.shape[-1] // 2
    mu_x = F.conv2d(x, window, padding=padding, groups=channels)
    mu_y = F.conv2d(y, window, padding=padding, groups=channels)
    mu_x_sq = mu_x.pow(2)
    mu_y_sq = mu_y.pow(2)
    mu_xy = mu_x * mu_y
    sigma_x_sq = F.conv2d(x * x, window, padding=padding, groups=channels) - mu_x_sq
    sigma_y_sq = F.conv2d(y * y, window, padding=padding, groups=channels) - mu_y_sq
    sigma_xy = F.conv2d(x * y, window, padding=padding, groups=channels) - mu_xy
    c1 = 0.01**2
    c2 = 0.03**2
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    )
    return ssim_map.flatten(1).mean(dim=1)


def high_frequency_batch(x01: torch.Tensor) -> Dict[str, torch.Tensor]:
    gray = 0.299 * x01[:, 0] + 0.587 * x01[:, 1] + 0.114 * x01[:, 2]
    dx = gray[:, :, 1:] - gray[:, :, :-1]
    dy = gray[:, 1:, :] - gray[:, :-1, :]
    grad_mean = (dx.abs().flatten(1).mean(dim=1) + dy.abs().flatten(1).mean(dim=1)) * 0.5
    lap = -4 * gray[:, 1:-1, 1:-1]
    lap = lap + gray[:, :-2, 1:-1] + gray[:, 2:, 1:-1] + gray[:, 1:-1, :-2] + gray[:, 1:-1, 2:]
    lap_var = lap.flatten(1).var(dim=1, unbiased=False)
    return {"grad_mean": grad_mean, "lap_var": lap_var}


def make_radial_index(size: int, bins: int, device: torch.device):
    freq = torch.fft.fftshift(torch.fft.fftfreq(size, d=1.0)).to(device)
    yy, xx = torch.meshgrid(freq, freq, indexing="ij")
    radius = torch.sqrt(xx.square() + yy.square())
    radius = radius / radius.max().clamp_min(1e-12)
    bin_index = torch.clamp((radius * bins).long(), max=bins - 1).reshape(-1)
    bin_count = torch.bincount(bin_index, minlength=bins).float().clamp_min(1.0)
    high_mask = (radius >= 0.5).reshape(-1)
    centers = ((torch.arange(bins, device=device).float() + 0.5) / bins).detach().cpu()
    return bin_index, bin_count, high_mask, centers


def radial_energy_batch(
    x01: torch.Tensor,
    bin_index: torch.Tensor,
    bin_count: torch.Tensor,
    high_mask: torch.Tensor,
    bins: int,
):
    gray = 0.299 * x01[:, 0] + 0.587 * x01[:, 1] + 0.114 * x01[:, 2]
    fft = torch.fft.fftshift(torch.fft.fft2(gray.float()), dim=(-2, -1))
    power = fft.abs().square().reshape(gray.shape[0], -1)
    spectra = []
    high_energy = []
    total_energy = []
    for item in range(power.shape[0]):
        spec = torch.bincount(bin_index, weights=power[item], minlength=bins).float() / bin_count
        spectra.append(spec.detach().cpu())
        high_energy.append(power[item, high_mask].sum().detach().cpu())
        total_energy.append(power[item].sum().detach().cpu())
    return torch.stack(spectra), torch.stack(high_energy), torch.stack(total_energy)


def parse_model_spec(value: str):
    parts = value.split("|")
    if len(parts) != 3:
        raise ValueError(f"model spec must be label|checkpoint|vocab_size, got {value!r}")
    label, ckpt, vocab = parts
    return label, Path(ckpt), int(vocab)


def default_model_specs(args):
    root = Path("results/codebook_expansion/_organized_20260618")
    return [
        ("base_4096", args.base_vae_ckpt, 4096),
        ("A_full_ze_kmeans", root / "03_checkpoints_and_centers/VQVAE_codebook_5120_loveda_kmeans.pth", 5120),
        ("B_full_ze_scale_matched", root / "06_codebook_init_diagnostics/B_scale_matched/VQVAE_codebook_5120_loveda_kmeans_scale_matched.pth", 5120),
        ("C_residual_frest", root / "06_codebook_init_diagnostics/C_residual_frest/VQVAE_codebook_5120_loveda_residual_frest.pth", 5120),
        (
            "C2_residual_frest_scale_matched",
            root / "06_codebook_init_diagnostics/C2_residual_frest_scale_matched/VQVAE_codebook_5120_loveda_residual_frest_scale_matched.pth",
            5120,
        ),
    ]


def evaluate_one_model(args, model_label: str, ckpt: Path, vocab_size: int, loader: DataLoader, device: torch.device):
    vae = build_vae(args, ckpt, vocab_size).to(device).eval()
    for param in vae.parameters():
        param.requires_grad_(False)

    bin_index, bin_count, high_mask, radius = make_radial_index(args.image_size, args.fft_bins, device)
    metric_sums = {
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
    spectrum_sums = {"original": torch.zeros(args.fft_bins), "recon": torch.zeros(args.fft_bins)}
    total_images = 0
    preview_saved = False
    preview_path = args.output_dir / f"preview_{model_label}.png"

    with torch.no_grad():
        for images, _paths in tqdm(loader, desc=model_label):
            images = images.to(device, non_blocking=True)
            f = vae.quant_conv(vae.encoder(images))
            f_hat, _usages, _vq_loss = vae.quantize(f, ret_usages=False)
            recon = vae.decoder(vae.post_quant_conv(f_hat)).clamp(-1, 1)

            x01 = (images + 1.0) * 0.5
            recon01 = (recon + 1.0) * 0.5
            diff = recon01 - x01
            batch_mse = diff.square().flatten(1).mean(dim=1)
            batch_mae = diff.abs().flatten(1).mean(dim=1)
            batch_psnr = -10.0 * torch.log10(batch_mse.clamp_min(1e-12))
            batch_ssim = ssim_batch(recon01.float(), x01.float())
            orig_hf = high_frequency_batch(x01.float())
            recon_hf = high_frequency_batch(recon01.float())

            orig_spectra, orig_high, orig_total = radial_energy_batch(x01, bin_index, bin_count, high_mask, args.fft_bins)
            recon_spectra, recon_high, recon_total = radial_energy_batch(
                recon01, bin_index, bin_count, high_mask, args.fft_bins
            )

            batch_size = images.shape[0]
            metric_sums["mse"] += float(batch_mse.sum().item())
            metric_sums["mae"] += float(batch_mae.sum().item())
            metric_sums["psnr"] += float(batch_psnr.sum().item())
            metric_sums["ssim"] += float(batch_ssim.sum().item())
            metric_sums["orig_grad_mean"] += float(orig_hf["grad_mean"].sum().item())
            metric_sums["recon_grad_mean"] += float(recon_hf["grad_mean"].sum().item())
            metric_sums["orig_lap_var"] += float(orig_hf["lap_var"].sum().item())
            metric_sums["recon_lap_var"] += float(recon_hf["lap_var"].sum().item())
            metric_sums["orig_fft_high_energy"] += float(orig_high.sum().item())
            metric_sums["recon_fft_high_energy"] += float(recon_high.sum().item())
            metric_sums["orig_fft_total_energy"] += float(orig_total.sum().item())
            metric_sums["recon_fft_total_energy"] += float(recon_total.sum().item())
            spectrum_sums["original"].add_(orig_spectra.sum(dim=0))
            spectrum_sums["recon"].add_(recon_spectra.sum(dim=0))
            total_images += batch_size

            if not preview_saved and args.preview_images > 0:
                count = min(args.preview_images, images.shape[0])
                save_image(torch.cat([x01[:count], recon01[:count]], dim=0), preview_path, nrow=count)
                preview_saved = True

    metrics = {key: value / max(total_images, 1) for key, value in metric_sums.items()}
    metrics["model"] = model_label
    metrics["ckpt"] = str(ckpt)
    metrics["vocab_size"] = vocab_size
    metrics["num_images"] = total_images
    metrics["fft_high_freq_retention"] = metric_sums["recon_fft_high_energy"] / max(
        metric_sums["orig_fft_high_energy"], 1e-12
    )
    metrics["fft_total_energy_retention"] = metric_sums["recon_fft_total_energy"] / max(
        metric_sums["orig_fft_total_energy"], 1e-12
    )
    metrics["grad_ratio_recon_over_orig"] = metrics["recon_grad_mean"] / max(metrics["orig_grad_mean"], 1e-12)
    metrics["lap_var_ratio_recon_over_orig"] = metrics["recon_lap_var"] / max(metrics["orig_lap_var"], 1e-12)
    metrics["preview"] = str(preview_path) if preview_saved else ""

    spectra = {
        key: (value / max(total_images, 1)).numpy()
        for key, value in spectrum_sums.items()
    }
    del vae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics, spectra, radius.numpy()


def write_csv(path: Path, rows: Sequence[Dict]):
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


def plot_summary(args, rows: Sequence[Dict]):
    labels = [row["model"] for row in rows]
    metrics = [
        ("fft_high_freq_retention", "FFT high-frequency retention"),
        ("grad_ratio_recon_over_orig", "Gradient retention"),
        ("lap_var_ratio_recon_over_orig", "Laplacian variance retention"),
    ]
    palette = ["#555555", "#b84a4a", "#5b7db8", "#58a06a", "#8c6bb1", "#d98b2b", "#2b9a9a", "#9a4f8c"]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), dpi=180)
    for ax, (key, title) in zip(axes, metrics):
        values = [float(row[key]) for row in rows]
        colors = [palette[index % len(palette)] for index in range(len(values))]
        ax.bar(range(len(values)), values, color=colors)
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
        ax.grid(axis="y", linewidth=0.35, color="#dddddd")
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_highfreq_metric_bars.png")
    plt.close(fig)


def plot_fft(args, spectra_by_model: Dict[str, Dict[str, object]]):
    fig, ax = plt.subplots(figsize=(7.8, 5.0), dpi=180)
    palette = ["#555555", "#b84a4a", "#5b7db8", "#58a06a", "#8c6bb1", "#d98b2b", "#2b9a9a", "#9a4f8c"]
    colors = {
        "base_4096": "#555555",
        "A_full_ze_kmeans": "#b84a4a",
        "B_full_ze_scale_matched": "#5b7db8",
        "C_residual_frest": "#58a06a",
        "C2_residual_frest_scale_matched": "#8c6bb1",
    }
    original_plotted = False
    for model_index, (model, payload) in enumerate(spectra_by_model.items()):
        radius = payload["radius"]
        original = payload["original"]
        recon = payload["recon"]
        denom = max(float(original.max()), 1e-12)
        if not original_plotted:
            ax.plot(radius, original / denom, color="#222222", linewidth=2.0, linestyle="--", label="Original")
            original_plotted = True
        ax.plot(radius, recon / denom, linewidth=1.5, color=colors.get(model, palette[model_index % len(palette)]), label=model)
    ax.axvspan(0.5, 1.0, color="#e5c36a", alpha=0.16, label="rho >= 0.5")
    ax.set_title("Radial FFT energy spectrum on LoveDA")
    ax.set_xlabel("Normalized frequency radius")
    ax.set_ylabel("Energy normalized by original max")
    ax.grid(True, linewidth=0.35, color="#dddddd")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_fft_energy_spectrum.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate VQ-VAE high-frequency retention for codebook diagnostics.")
    parser.add_argument("--data_root", type=Path, default=Path("/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train"))
    parser.add_argument("--base_vae_ckpt", type=Path, default=Path("/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth"))
    parser.add_argument("--model_kind", choices=("plain", "stage1"), default="plain")
    parser.add_argument("--kmeans_centers", type=Path, default=Path("results/codebook_expansion/kmeans_1024_centers_fullfeat_sample524k.pt"))
    parser.add_argument("--old_vocab_size", type=int, default=4096)
    parser.add_argument("--lora_rank", type=int, default=None)
    parser.add_argument("--lora_alpha", type=int, default=None)
    parser.add_argument("--lora_dropout", type=float, default=None)
    parser.add_argument("--lora_parts", choices=("decoder", "encoder_decoder"), default=None)
    parser.add_argument("--lora_target_include", type=str, default="")
    parser.add_argument("--lora_target_exclude", type=str, default="")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_highfreq_analysis"),
    )
    parser.add_argument("--model", action="append", default=[], help="label|checkpoint|vocab_size. Defaults to base/A/B/C/C2.")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--fft_bins", type=int, default=128)
    parser.add_argument("--z_channels", type=int, default=32)
    parser.add_argument("--ch", type=int, default=160)
    parser.add_argument("--patch_nums", type=str, default="1_2_3_4_6_9_13_18_24_32")
    parser.add_argument("--share_quant_resi", type=int, default=4)
    parser.add_argument("--preview_images", type=int, default=4)
    args = parser.parse_args()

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
    specs = [parse_model_spec(item) for item in args.model] if args.model else default_model_specs(args)

    summary_rows = []
    spectrum_rows = []
    spectra_by_model = {}
    for label, ckpt, vocab_size in specs:
        metrics, spectra, radius = evaluate_one_model(args, label, ckpt, vocab_size, loader, device)
        summary_rows.append(metrics)
        spectra_by_model[label] = {"radius": radius, "original": spectra["original"], "recon": spectra["recon"]}
        for curve_name, values in spectra.items():
            denom = max(float(spectra["original"].max()), 1e-12)
            for radius_value, energy_value in zip(radius, values):
                spectrum_rows.append(
                    {
                        "model": label,
                        "curve": curve_name,
                        "rho": float(radius_value),
                        "energy": float(energy_value),
                        "energy_norm_by_original_max": float(energy_value / denom),
                    }
                )

    write_csv(args.output_dir / "highfreq_summary.csv", summary_rows)
    write_csv(args.output_dir / "fft_spectrum.csv", spectrum_rows)
    with (args.output_dir / "highfreq_summary.json").open("w") as handle:
        json.dump(summary_rows, handle, indent=2)
    plot_summary(args, summary_rows)
    plot_fft(args, spectra_by_model)
    print(json.dumps({"output_dir": str(args.output_dir), "summary": summary_rows}, indent=2))


if __name__ == "__main__":
    main()
