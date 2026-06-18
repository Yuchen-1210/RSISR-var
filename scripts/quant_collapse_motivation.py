#!/usr/bin/env python3
import argparse
import csv
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models import VQVAE

IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_patch_nums(value: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in value.replace("-", "_").split("_") if x)


def discover_images(root: Path) -> List[Path]:
    preferred = sorted(p for p in root.glob("*/images_png/*") if p.suffix.lower() in IMG_EXTENSIONS)
    if preferred:
        return preferred
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)


def sample_balanced_by_parent(paths: Sequence[Path], limit: int, seed: int) -> List[Path]:
    if limit <= 0 or limit >= len(paths):
        return list(paths)
    rng = random.Random(seed)
    groups: Dict[str, List[Path]] = defaultdict(list)
    for path in paths:
        groups[str(path.parent)].append(path)
    for values in groups.values():
        rng.shuffle(values)
    keys = list(groups)
    rng.shuffle(keys)
    selected: List[Path] = []
    cursor = 0
    while len(selected) < limit and keys:
        key = keys[cursor % len(keys)]
        if groups[key]:
            selected.append(groups[key].pop())
        else:
            keys.remove(key)
            cursor -= 1
        cursor += 1
    return selected


def sample_random(paths: Sequence[Path], limit: int, seed: int) -> List[Path]:
    paths = list(paths)
    if limit <= 0 or limit >= len(paths):
        return paths
    rng = random.Random(seed)
    rng.shuffle(paths)
    return paths[:limit]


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
    return checkpoint, checkpoint.get("trainer", {}).get("vae_local", checkpoint)


def build_plain_vae(args, checkpoint_path: Path, vocab_size: int) -> VQVAE:
    vae = VQVAE(
        vocab_size=vocab_size,
        z_channels=args.z_channels,
        ch=args.ch,
        test_mode=True,
        share_quant_resi=args.share_quant_resi,
        v_patch_nums=parse_patch_nums(args.patch_nums),
    )
    _checkpoint, state_dict = load_state_payload(checkpoint_path)
    vae.load_state_dict(state_dict, strict=True)
    return vae


def build_stage1_vae(args) -> VQVAE:
    vae = build_plain_vae(args, args.base_vae_ckpt, args.old_vocab_size)
    vae.prepare_codebook_decoder_lora_stage1(
        args.kmeans_centers,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    _checkpoint, state_dict = load_state_payload(args.stage1_ckpt)
    vae.load_state_dict(state_dict, strict=True)
    return vae


def freeze_eval(vae: VQVAE, device: torch.device) -> VQVAE:
    vae.to(device).eval()
    for param in vae.parameters():
        param.requires_grad_(False)
    return vae


def nearest_code_distances(features: torch.Tensor, codebook: torch.Tensor, chunk_size: int) -> torch.Tensor:
    mins = []
    for start in range(0, features.shape[0], chunk_size):
        chunk = features[start : start + chunk_size]
        dist = torch.cdist(chunk.float(), codebook.float())
        mins.append(dist.min(dim=1).values.detach().cpu())
    return torch.cat(mins, dim=0)


def sample_feature_vectors(f: torch.Tensor, max_per_image: int) -> torch.Tensor:
    if max_per_image <= 0:
        return f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]).contiguous()
    batch, channels, height, width = f.shape
    flat = f.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
    samples = []
    count = min(max_per_image, flat.shape[1])
    for item in range(batch):
        indices = torch.randperm(flat.shape[1], device=f.device)[:count]
        samples.append(flat[item, indices])
    return torch.cat(samples, dim=0).contiguous()


def make_radial_index(size: int, bins: int, device: torch.device):
    freq = torch.fft.fftshift(torch.fft.fftfreq(size, d=1.0)).to(device)
    yy, xx = torch.meshgrid(freq, freq, indexing="ij")
    radius = torch.sqrt(xx.square() + yy.square())
    radius = radius / radius.max().clamp_min(1e-12)
    bin_index = torch.clamp((radius * bins).long(), max=bins - 1)
    bin_count = torch.bincount(bin_index.reshape(-1), minlength=bins).float().clamp_min(1.0)
    high_mask = radius >= 0.5
    centers = (torch.arange(bins, device=device).float() + 0.5) / bins
    return bin_index.reshape(-1), bin_count, high_mask.reshape(-1), centers.detach().cpu().numpy()


def radial_energy_batch(x01: torch.Tensor, bin_index: torch.Tensor, bin_count: torch.Tensor, high_mask: torch.Tensor, bins: int):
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


def psnr_from_mse(mse: torch.Tensor) -> torch.Tensor:
    return -10.0 * torch.log10(mse.clamp_min(1e-12))


def usage_stats(counts: np.ndarray, old_vocab_size: Optional[int] = None) -> Dict[str, float]:
    counts = counts.astype(np.float64)
    total = float(counts.sum())
    vocab_size = int(counts.shape[0])
    active = int((counts > 0).sum())
    probs = counts / max(total, 1.0)
    positive = probs[probs > 0]
    entropy = float(-(positive * np.log(positive)).sum()) if positive.size else 0.0
    perplexity = float(math.exp(entropy)) if positive.size else 0.0
    sorted_counts = np.sort(counts)[::-1]
    top_5pct = max(1, int(round(vocab_size * 0.05)))
    top_10pct = max(1, int(round(vocab_size * 0.10)))
    hhi = float((probs * probs).sum())
    if total > 0:
        asc = np.sort(counts)
        gini = float((2 * np.sum((np.arange(vocab_size) + 1) * asc) / (vocab_size * total)) - ((vocab_size + 1) / vocab_size))
    else:
        gini = 0.0
    stats = {
        "vocab_size": vocab_size,
        "total_assignments": int(total),
        "active_codes": active,
        "utilization": float(active / max(vocab_size, 1)),
        "perplexity": perplexity,
        "normalized_perplexity": float(perplexity / max(vocab_size, 1)),
        "entropy": entropy,
        "top1_mass": float(sorted_counts[:1].sum() / max(total, 1.0)),
        "top10_mass": float(sorted_counts[:10].sum() / max(total, 1.0)),
        "top5pct_mass": float(sorted_counts[:top_5pct].sum() / max(total, 1.0)),
        "top10pct_mass": float(sorted_counts[:top_10pct].sum() / max(total, 1.0)),
        "gini": gini,
        "hhi": hhi,
    }
    if old_vocab_size is not None and vocab_size > old_vocab_size:
        new_counts = counts[old_vocab_size:]
        stats["new_active_codes"] = int((new_counts > 0).sum())
        stats["new_hits"] = int(new_counts.sum())
        stats["new_hit_rate"] = float(new_counts.sum() / max(total, 1.0))
        old_counts = counts[:old_vocab_size]
        stats["old_active_codes"] = int((old_counts > 0).sum())
        stats["old_hits"] = int(old_counts.sum())
    return stats


def js_divergence(p_counts: np.ndarray, q_counts: np.ndarray) -> float:
    p = p_counts.astype(np.float64)
    q = q_counts.astype(np.float64)
    p = p / max(float(p.sum()), 1.0)
    q = q / max(float(q.sum()), 1.0)
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log(a[mask] / np.clip(b[mask], 1e-12, None))).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def write_rows_csv(path: Path, rows: Sequence[Dict]):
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


def write_code_usage_csv(path: Path, scale_counts: torch.Tensor, old_vocab_size: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    total_counts = scale_counts.sum(dim=0)
    total_assignments = max(int(total_counts.sum().item()), 1)
    with path.open("w", newline="") as handle:
        fieldnames = ["code_id", "split", "total_count", "total_rate"]
        fieldnames += [f"scale_{idx}_count" for idx in range(scale_counts.shape[0])]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for code_id in range(total_counts.shape[0]):
            count = int(total_counts[code_id].item())
            row = {
                "code_id": code_id,
                "split": "new" if code_id >= old_vocab_size else "old",
                "total_count": count,
                "total_rate": float(count / total_assignments),
            }
            for scale_index in range(scale_counts.shape[0]):
                row[f"scale_{scale_index}_count"] = int(scale_counts[scale_index, code_id].item())
            writer.writerow(row)


class AliasCollector:
    def __init__(self, max_samples: int, samples_per_image: int, image_size: int, patch_num: int):
        self.max_samples = max_samples
        self.samples_per_image = samples_per_image
        self.image_size = image_size
        self.patch_num = patch_num
        self.features: List[np.ndarray] = []
        self.token_ids: List[np.ndarray] = []
        self.patches: List[np.ndarray] = []

    @property
    def size(self) -> int:
        return int(sum(arr.shape[0] for arr in self.token_ids))

    def add_batch(self, images01: torch.Tensor, features: torch.Tensor, final_tokens: torch.Tensor):
        remaining = self.max_samples - self.size
        if remaining <= 0 or self.samples_per_image <= 0:
            return
        batch, channels, height, width = features.shape
        flat_features = features.permute(0, 2, 3, 1).reshape(batch * height * width, channels)
        flat_tokens = final_tokens.reshape(batch * height * width)
        max_take = min(remaining, batch * self.samples_per_image, flat_features.shape[0])
        indices = torch.randperm(flat_features.shape[0], device=features.device)[:max_take]
        sampled_features = flat_features[indices].detach().cpu().float().numpy()
        sampled_tokens = flat_tokens[indices].detach().cpu().long().numpy()
        images_np = images01.detach().cpu().permute(0, 2, 3, 1).numpy()
        patch_list = []
        for index in indices.detach().cpu().tolist():
            item = index // (height * width)
            pos = index % (height * width)
            y = pos // width
            x = pos % width
            y0 = int(round(y * self.image_size / self.patch_num))
            y1 = int(round((y + 1) * self.image_size / self.patch_num))
            x0 = int(round(x * self.image_size / self.patch_num))
            x1 = int(round((x + 1) * self.image_size / self.patch_num))
            patch = images_np[item, y0:y1, x0:x1]
            patch_list.append(np.clip(patch, 0.0, 1.0))
        self.features.append(sampled_features)
        self.token_ids.append(sampled_tokens)
        self.patches.extend(patch_list)

    def arrays(self):
        if self.size == 0:
            return None, None, []
        return np.concatenate(self.features, axis=0), np.concatenate(self.token_ids, axis=0), self.patches


class ResidualTsneCollector:
    def __init__(self, scale_indices: Sequence[int], max_samples_per_scale: int):
        self.scale_indices = tuple(sorted(set(int(idx) for idx in scale_indices)))
        self.max_samples_per_scale = int(max_samples_per_scale)
        self.features: Dict[int, List[np.ndarray]] = {idx: [] for idx in self.scale_indices}
        self.distances: Dict[int, List[np.ndarray]] = {idx: [] for idx in self.scale_indices}

    def size(self, scale_index: int) -> int:
        return int(sum(arr.shape[0] for arr in self.features.get(scale_index, [])))

    def add(self, scale_index: int, vectors: torch.Tensor, distances: torch.Tensor):
        if scale_index not in self.features or self.max_samples_per_scale <= 0:
            return
        remaining = self.max_samples_per_scale - self.size(scale_index)
        if remaining <= 0:
            return
        take = min(remaining, int(vectors.shape[0]))
        if take <= 0:
            return
        indices = torch.randperm(vectors.shape[0], device=vectors.device)[:take]
        self.features[scale_index].append(vectors[indices].detach().cpu().float().numpy())
        self.distances[scale_index].append(distances[indices].detach().cpu().float().numpy())

    def feature_arrays(self) -> Dict[int, np.ndarray]:
        output = {}
        for scale_index, chunks in self.features.items():
            if chunks:
                output[scale_index] = np.concatenate(chunks, axis=0)
        return output

    def distance_arrays(self) -> Dict[int, np.ndarray]:
        output = {}
        for scale_index, chunks in self.distances.items():
            if chunks:
                output[scale_index] = np.concatenate(chunks, axis=0)
        return output


def parse_int_indices(value: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in value.replace("-", "_").split("_") if x)


def collect_residual_tsne_batch(args, vae: VQVAE, f_BChw: torch.Tensor, collector: ResidualTsneCollector):
    if not collector.scale_indices:
        return
    B, C, H, W = f_BChw.shape
    quantizer = vae.quantize
    f_rest = f_BChw.detach().clone()
    patch_nums = parse_patch_nums(args.patch_nums)
    patch_hws = [(pn, pn) for pn in patch_nums]
    SN = len(patch_hws)
    embedding = quantizer.embedding.weight

    for si, (ph, pw) in enumerate(patch_hws):
        if si != SN - 1:
            z_NC = F.interpolate(f_rest, size=(ph, pw), mode="area").permute(0, 2, 3, 1).reshape(-1, C)
        else:
            z_NC = f_rest.permute(0, 2, 3, 1).reshape(-1, C)

        if quantizer.using_znorm:
            z_norm = F.normalize(z_NC, dim=-1)
            code_norm = F.normalize(embedding.data, dim=-1)
            sims = z_norm @ code_norm.T
            max_sims, idx_N = torch.max(sims, dim=1)
            nearest_distance = 1.0 - max_sims
        else:
            d_no_grad = torch.sum(z_NC.square(), dim=1, keepdim=True) + torch.sum(embedding.data.square(), dim=1)
            d_no_grad.addmm_(z_NC, embedding.data.T, alpha=-2, beta=1)
            min_dist_sq, idx_N = torch.min(d_no_grad, dim=1)
            nearest_distance = min_dist_sq.clamp_min(0).sqrt()

        collector.add(si, z_NC, nearest_distance)

        idx_Bhw = idx_N.view(B, ph, pw)
        if si != SN - 1:
            h_BChw = F.interpolate(embedding[idx_Bhw].permute(0, 3, 1, 2), size=(H, W), mode="bicubic").contiguous()
            h_BChw = quantizer.quant_resi[si / (SN - 1)](h_BChw)
        else:
            h_BChw = embedding[idx_Bhw].permute(0, 3, 1, 2).contiguous()
        f_rest.sub_(h_BChw)


def process_domain(
    args,
    model_name: str,
    domain_name: str,
    vae: VQVAE,
    image_paths: Sequence[Path],
    device: torch.device,
    collect_features: bool,
    collect_aliasing: bool,
):
    patch_nums = parse_patch_nums(args.patch_nums)
    vocab_size = int(vae.quantize.embedding.weight.shape[0])
    scale_counts = torch.zeros(len(patch_nums), vocab_size, dtype=torch.long)
    dataset = ImagePathDataset(image_paths, args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    bin_index, bin_count, high_mask, radius = make_radial_index(args.image_size, args.fft_bins, device)
    codebook = vae.quantize.embedding.weight.detach()
    feature_chunks: List[torch.Tensor] = []
    distance_chunks: List[torch.Tensor] = []
    residual_collector = ResidualTsneCollector(
        parse_int_indices(args.residual_tsne_scales),
        args.residual_tsne_max_samples_per_domain,
    )
    alias_collector = AliasCollector(
        max_samples=args.alias_max_samples,
        samples_per_image=args.alias_samples_per_image,
        image_size=args.image_size,
        patch_num=patch_nums[-1],
    )
    spectrum_sums = {
        "original": torch.zeros(args.fft_bins),
        "vq": torch.zeros(args.fft_bins),
        "continuous": torch.zeros(args.fft_bins),
    }
    high_sums = {"original": 0.0, "vq": 0.0, "continuous": 0.0}
    total_sums = {"original": 0.0, "vq": 0.0, "continuous": 0.0}
    metric_sums = {"vq_mse": 0.0, "vq_psnr": 0.0, "continuous_mse": 0.0, "continuous_psnr": 0.0}
    total_images = 0

    with torch.no_grad():
        for images, _paths in tqdm(loader, desc=f"{model_name} {domain_name}"):
            images = images.to(device, non_blocking=True)
            f = vae.encode_to_ze(images, apply_quant_conv=True)
            f_hat_or_idx_bl, idx_n_list = vae.quantize.f_to_idxBl_or_fhat(f, to_fhat=True)
            f_hat = f_hat_or_idx_bl[len(patch_nums) - 1]
            vq_recon = vae.decoder(vae.post_quant_conv(f_hat)).clamp(-1, 1)
            continuous_recon = vae.decoder(vae.post_quant_conv(f)).clamp(-1, 1)

            for scale_index, idx_n in enumerate(idx_n_list):
                counts = idx_n.reshape(-1).detach().cpu().bincount(minlength=vocab_size)
                scale_counts[scale_index].add_(counts.to(scale_counts.dtype))

            x01 = (images + 1.0) * 0.5
            vq01 = (vq_recon + 1.0) * 0.5
            cont01 = (continuous_recon + 1.0) * 0.5
            vq_mse = (vq01 - x01).square().flatten(1).mean(dim=1)
            cont_mse = (cont01 - x01).square().flatten(1).mean(dim=1)
            metric_sums["vq_mse"] += float(vq_mse.sum().item())
            metric_sums["vq_psnr"] += float(psnr_from_mse(vq_mse).sum().item())
            metric_sums["continuous_mse"] += float(cont_mse.sum().item())
            metric_sums["continuous_psnr"] += float(psnr_from_mse(cont_mse).sum().item())

            for key, tensor in (("original", x01), ("vq", vq01), ("continuous", cont01)):
                spectra, high_energy, total_energy = radial_energy_batch(tensor, bin_index, bin_count, high_mask, args.fft_bins)
                spectrum_sums[key].add_(spectra.sum(dim=0))
                high_sums[key] += float(high_energy.sum().item())
                total_sums[key] += float(total_energy.sum().item())

            if collect_features:
                sampled = sample_feature_vectors(f, args.features_per_image)
                distance_chunks.append(nearest_code_distances(sampled, codebook, args.distance_chunk_size))
                feature_chunks.append(sampled.detach().cpu().float())
                if not args.disable_residual_tsne:
                    collect_residual_tsne_batch(args, vae, f, residual_collector)

            if collect_aliasing:
                final_tokens = idx_n_list[-1].reshape(images.shape[0], patch_nums[-1], patch_nums[-1])
                alias_collector.add_batch(x01, f, final_tokens)

            total_images += int(images.shape[0])

    denom = max(total_images, 1)
    spectra_mean = {key: (value / denom).numpy() for key, value in spectrum_sums.items()}
    metrics = {
        "model": model_name,
        "domain": domain_name,
        "num_images": total_images,
        "image_size": args.image_size,
        "vq_mse": metric_sums["vq_mse"] / denom,
        "vq_psnr": metric_sums["vq_psnr"] / denom,
        "continuous_mse": metric_sums["continuous_mse"] / denom,
        "continuous_psnr": metric_sums["continuous_psnr"] / denom,
        "vq_high_freq_retention": high_sums["vq"] / max(high_sums["original"], 1e-12),
        "continuous_high_freq_retention": high_sums["continuous"] / max(high_sums["original"], 1e-12),
        "vq_total_energy_retention": total_sums["vq"] / max(total_sums["original"], 1e-12),
        "continuous_total_energy_retention": total_sums["continuous"] / max(total_sums["original"], 1e-12),
    }
    feature_array = torch.cat(feature_chunks, dim=0).numpy() if feature_chunks else None
    distance_array = torch.cat(distance_chunks, dim=0).numpy() if distance_chunks else None
    return {
        "scale_counts": scale_counts,
        "total_counts": scale_counts.sum(dim=0).numpy(),
        "features": feature_array,
        "distances": distance_array,
        "spectra": spectra_mean,
        "fft_radius": radius,
        "metrics": metrics,
        "alias": alias_collector,
        "residual_features": residual_collector.feature_arrays(),
        "residual_distances": residual_collector.distance_arrays(),
    }


def cap_rows(array: np.ndarray, limit: int, seed: int) -> np.ndarray:
    if array is None or limit <= 0 or array.shape[0] <= limit:
        return array
    rng = np.random.default_rng(seed)
    indices = rng.choice(array.shape[0], size=limit, replace=False)
    return array[indices]


def plot_tsne(args, natural_features: np.ndarray, remote_features: np.ndarray, codebook: np.ndarray):
    natural_features = cap_rows(natural_features, args.max_tsne_features_per_domain, args.seed + 1)
    remote_features = cap_rows(remote_features, args.max_tsne_features_per_domain, args.seed + 2)
    labels = (
        ["ImageNet z_e"] * natural_features.shape[0]
        + ["LoveDA z_e"] * remote_features.shape[0]
        + ["Codebook token"] * codebook.shape[0]
    )
    data = np.concatenate([natural_features, remote_features, codebook], axis=0).astype(np.float32)
    pca_dim = min(32, data.shape[1], data.shape[0] - 1)
    if pca_dim >= 2 and data.shape[1] > pca_dim:
        data_for_tsne = PCA(n_components=pca_dim, random_state=args.seed).fit_transform(data)
    else:
        data_for_tsne = data
    perplexity = min(30.0, max(5.0, (data_for_tsne.shape[0] - 1) / 3.0))
    points = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        random_state=args.seed,
    ).fit_transform(data_for_tsne)
    colors = {"ImageNet z_e": "#2f6fb0", "LoveDA z_e": "#2f9d63", "Codebook token": "#c7433e"}
    markers = {"ImageNet z_e": "o", "LoveDA z_e": "o", "Codebook token": "x"}
    sizes = {"ImageNet z_e": 7, "LoveDA z_e": 7, "Codebook token": 12}
    fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=180)
    start = 0
    for label in ("ImageNet z_e", "LoveDA z_e", "Codebook token"):
        count = labels.count(label)
        subset = points[start : start + count]
        ax.scatter(
            subset[:, 0],
            subset[:, 1],
            s=sizes[label],
            c=colors[label],
            marker=markers[label],
            alpha=0.62 if label != "Codebook token" else 0.82,
            linewidths=0.5,
            label=label,
        )
        start += count
    ax.set_title("Full z_e vs. codebook (diagnostic only, not residual lookup space)", fontsize=10)
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
    ax.grid(True, linewidth=0.4, color="#dddddd")
    ax.legend(frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_tsne_feature_island.png")
    plt.close(fig)


def plot_residual_tsne(
    args,
    natural_residuals: Dict[int, np.ndarray],
    remote_residuals: Dict[int, np.ndarray],
    codebook: np.ndarray,
):
    patch_nums = parse_patch_nums(args.patch_nums)
    colors = {"ImageNet residual": "#2f6fb0", "LoveDA residual": "#2f9d63", "Codebook token": "#c7433e"}
    markers = {"ImageNet residual": "o", "LoveDA residual": "o", "Codebook token": "x"}
    sizes = {"ImageNet residual": 7, "LoveDA residual": 7, "Codebook token": 12}
    outputs = {}

    for scale_index in parse_int_indices(args.residual_tsne_scales):
        if scale_index not in natural_residuals or scale_index not in remote_residuals:
            continue
        natural_features = cap_rows(
            natural_residuals[scale_index],
            args.residual_tsne_max_plot_features_per_domain,
            args.seed + 101 + scale_index,
        )
        remote_features = cap_rows(
            remote_residuals[scale_index],
            args.residual_tsne_max_plot_features_per_domain,
            args.seed + 201 + scale_index,
        )
        labels = (
            ["ImageNet residual"] * natural_features.shape[0]
            + ["LoveDA residual"] * remote_features.shape[0]
            + ["Codebook token"] * codebook.shape[0]
        )
        data = np.concatenate([natural_features, remote_features, codebook], axis=0).astype(np.float32)
        pca_dim = min(32, data.shape[1], data.shape[0] - 1)
        if pca_dim >= 2 and data.shape[1] > pca_dim:
            data_for_tsne = PCA(n_components=pca_dim, random_state=args.seed).fit_transform(data)
        else:
            data_for_tsne = data
        perplexity = min(30.0, max(5.0, (data_for_tsne.shape[0] - 1) / 3.0))
        points = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=args.seed,
        ).fit_transform(data_for_tsne)

        fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=180)
        start = 0
        for label in ("ImageNet residual", "LoveDA residual", "Codebook token"):
            count = labels.count(label)
            subset = points[start : start + count]
            ax.scatter(
                subset[:, 0],
                subset[:, 1],
                s=sizes[label],
                c=colors[label],
                marker=markers[label],
                alpha=0.62 if label != "Codebook token" else 0.82,
                linewidths=0.5,
                label=label,
            )
            start += count
        patch_num = patch_nums[scale_index] if scale_index < len(patch_nums) else "?"
        ax.set_title(f"Residual f_rest vs. codebook at scale {scale_index} ({patch_num}x{patch_num})", fontsize=11)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        ax.grid(True, linewidth=0.4, color="#dddddd")
        ax.legend(frameon=True, fontsize=9)
        fig.tight_layout()
        out_path = args.output_dir / f"fig_residual_tsne_scale_{scale_index}.png"
        fig.savefig(out_path)
        plt.close(fig)
        outputs[f"fig_residual_tsne_scale_{scale_index}"] = str(out_path)
    return outputs


def summarize_residual_distances(
    natural_distances: Dict[int, np.ndarray],
    remote_distances: Dict[int, np.ndarray],
    patch_nums: Sequence[int],
) -> List[Dict]:
    rows = []
    for scale_index in sorted(set(natural_distances) | set(remote_distances)):
        natural_values = natural_distances.get(scale_index)
        remote_values = remote_distances.get(scale_index)
        if natural_values is None or remote_values is None or natural_values.size == 0 or remote_values.size == 0:
            continue
        natural_threshold = float(np.quantile(natural_values, 0.95))
        patch_num = patch_nums[scale_index] if scale_index < len(patch_nums) else None
        for domain_name, values in (("ImageNet", natural_values), ("LoveDA", remote_values)):
            rows.append(
                {
                    "scale_index": int(scale_index),
                    "patch_num": int(patch_num) if patch_num is not None else None,
                    "domain": domain_name,
                    "num_residual_samples": int(values.shape[0]),
                    "mean_nearest_code_distance": float(np.mean(values)),
                    "median_nearest_code_distance": float(np.median(values)),
                    "p90_nearest_code_distance": float(np.quantile(values, 0.90)),
                    "p95_nearest_code_distance": float(np.quantile(values, 0.95)),
                    "imagenet_p95_threshold": natural_threshold,
                    "fraction_beyond_imagenet_p95": float(np.mean(values > natural_threshold)),
                }
            )
    return rows


def plot_usage(args, usage_series: Dict[str, np.ndarray]):
    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=180)
    for label, counts in usage_series.items():
        rates = counts.astype(np.float64) / max(float(counts.sum()), 1.0)
        rates = np.sort(rates[rates > 0])[::-1]
        ranks = np.arange(1, rates.shape[0] + 1)
        ax.loglog(ranks, rates, linewidth=1.7, label=label)
    ax.set_title("Code usage rank distribution")
    ax.set_xlabel("Code rank")
    ax.set_ylabel("Assignment probability")
    ax.grid(True, which="both", linewidth=0.35, color="#dddddd")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_code_usage_rank.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.4, 4.8), dpi=180)
    for label, counts in usage_series.items():
        rates = counts.astype(np.float64) / max(float(counts.sum()), 1.0)
        rates = np.sort(rates)[::-1]
        cumulative = np.cumsum(rates)
        x = np.arange(1, rates.shape[0] + 1) / rates.shape[0]
        ax.plot(x, cumulative, linewidth=1.8, label=label)
    ax.plot([0, 1], [0, 1], color="#999999", linestyle="--", linewidth=1.0, label="Uniform reference")
    ax.set_title("Pareto concentration of code assignments")
    ax.set_xlabel("Cumulative fraction of codes")
    ax.set_ylabel("Cumulative assignment mass")
    ax.grid(True, linewidth=0.35, color="#dddddd")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_code_usage_pareto.png")
    plt.close(fig)


def plot_fft(args, fft_rows: Dict[str, Dict]):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=180, sharey=True)
    for ax, key, title in (
        (axes[0], "base_4096_pretrained|ImageNet", "ImageNet"),
        (axes[1], "base_4096_pretrained|LoveDA", "LoveDA"),
    ):
        if key not in fft_rows:
            continue
        row = fft_rows[key]
        radius = row["radius"]
        for curve_name, color, style in (
            ("original", "#333333", "-"),
            ("vq", "#c7433e", "-"),
            ("continuous", "#2f6fb0", "--"),
        ):
            y = row[curve_name]
            y = y / max(float(np.max(y)), 1e-12)
            ax.plot(radius, y, color=color, linestyle=style, linewidth=1.7, label=curve_name)
        ax.axvspan(0.5, 1.0, color="#f0c36a", alpha=0.15, label="high freq" if ax is axes[0] else None)
        ax.set_title(title)
        ax.set_xlabel("Normalized frequency radius")
        ax.grid(True, linewidth=0.35, color="#dddddd")
    axes[0].set_ylabel("Normalized radial energy")
    axes[0].legend(fontsize=8)
    fig.suptitle("VQ-VAE quantization high-frequency energy loss", fontsize=12)
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_fft_energy_spectrum.png")
    plt.close(fig)


def analyze_aliasing(args, alias_collector: AliasCollector):
    features, token_ids, patches = alias_collector.arrays()
    report_rows = []
    if features is None or features.shape[0] < 2:
        fig, ax = plt.subplots(figsize=(6, 2), dpi=180)
        ax.text(0.5, 0.5, "Not enough aliasing samples", ha="center", va="center")
        ax.axis("off")
        fig.savefig(args.output_dir / "fig_aliasing_token_patches.png")
        plt.close(fig)
        return report_rows
    n_clusters = min(args.alias_clusters, features.shape[0])
    labels = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=args.seed,
        batch_size=min(2048, max(256, features.shape[0])),
        n_init="auto",
    ).fit_predict(features)
    token_to_indices: Dict[int, List[int]] = defaultdict(list)
    token_to_clusters: Dict[int, set] = defaultdict(set)
    for index, token_id in enumerate(token_ids.tolist()):
        token_to_indices[int(token_id)].append(index)
        token_to_clusters[int(token_id)].add(int(labels[index]))
    total_samples = max(int(token_ids.shape[0]), 1)
    for token_id, indices in token_to_indices.items():
        clusters = token_to_clusters[token_id]
        report_rows.append(
            {
                "token_id": token_id,
                "sample_count": len(indices),
                "sample_rate": len(indices) / total_samples,
                "cluster_count": len(clusters),
            }
        )
    report_rows.sort(key=lambda row: (row["cluster_count"], row["sample_count"]), reverse=True)
    selected = [row for row in report_rows if row["cluster_count"] > 1][: args.alias_tokens_to_show]
    if not selected:
        selected = report_rows[: args.alias_tokens_to_show]
    cols = args.alias_patches_per_token
    rows = max(1, len(selected))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.25, rows * 1.45), dpi=180)
    axes = np.atleast_2d(axes)
    for row_index, row in enumerate(selected):
        token_id = int(row["token_id"])
        indices = token_to_indices[token_id]
        by_cluster: Dict[int, List[int]] = defaultdict(list)
        for index in indices:
            by_cluster[int(labels[index])].append(index)
        chosen = []
        for cluster_id in sorted(by_cluster, key=lambda cid: len(by_cluster[cid]), reverse=True):
            chosen.append(by_cluster[cluster_id][0])
            if len(chosen) >= cols:
                break
        if len(chosen) < cols:
            chosen.extend(indices[: cols - len(chosen)])
        for col_index in range(cols):
            ax = axes[row_index, col_index]
            ax.axis("off")
            if col_index < len(chosen):
                ax.imshow(patches[chosen[col_index]])
        axes[row_index, 0].set_ylabel(
            f"token {token_id}\n{row['cluster_count']} clusters",
            fontsize=7,
            rotation=0,
            labelpad=38,
            va="center",
        )
    fig.suptitle("Remote patches sharing the same VQ token", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.output_dir / "fig_aliasing_token_patches.png")
    plt.close(fig)
    return report_rows


def summarize_distances(natural_distances: np.ndarray, remote_distances: np.ndarray):
    threshold = float(np.quantile(natural_distances, 0.95))
    rows = []
    for name, values in (("ImageNet", natural_distances), ("LoveDA", remote_distances)):
        rows.append(
            {
                "domain": name,
                "num_feature_samples": int(values.shape[0]),
                "mean_nearest_code_distance": float(np.mean(values)),
                "median_nearest_code_distance": float(np.median(values)),
                "p90_nearest_code_distance": float(np.quantile(values, 0.90)),
                "p95_nearest_code_distance": float(np.quantile(values, 0.95)),
                "natural_p95_threshold": threshold,
                "fraction_beyond_natural_p95": float(np.mean(values > threshold)),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Generate VARSR VQ-VAE quantization-collapse motivation figures.")
    parser.add_argument("--imagenet_root", type=Path, default=Path("/mnt/sata1/ssd2/yc/code/imagenet/val"))
    parser.add_argument("--remote_root", type=Path, default=Path("/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train"))
    parser.add_argument("--base_vae_ckpt", type=Path, default=Path("/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth"))
    parser.add_argument("--expanded_ckpt", type=Path, default=Path("results/codebook_expansion/_organized_20260618/03_checkpoints_and_centers/VQVAE_codebook_5120_loveda_kmeans.pth"))
    parser.add_argument("--stage1_ckpt", type=Path, default=Path("results/codebook_expansion/stage1_decoder_lora_loveda_5120/stage1-last.pth"))
    parser.add_argument("--kmeans_centers", type=Path, default=Path("results/codebook_expansion/_organized_20260618/03_checkpoints_and_centers/kmeans_1024_centers_fullfeat_sample524k.pt"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/quant_collapse_motivation"))
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_images", type=int, default=0, help="Override both domain image counts for smoke tests.")
    parser.add_argument("--imagenet_max_images", type=int, default=1000)
    parser.add_argument("--remote_max_images", type=int, default=0, help="0 means all LoveDA images.")
    parser.add_argument("--features_per_image", type=int, default=8)
    parser.add_argument("--max_tsne_features_per_domain", type=int, default=5000)
    parser.add_argument("--disable_residual_tsne", action="store_true")
    parser.add_argument("--residual_tsne_scales", type=str, default="0_4_7_9")
    parser.add_argument("--residual_tsne_max_samples_per_domain", type=int, default=6000)
    parser.add_argument("--residual_tsne_max_plot_features_per_domain", type=int, default=5000)
    parser.add_argument("--distance_chunk_size", type=int, default=4096)
    parser.add_argument("--fft_bins", type=int, default=128)
    parser.add_argument("--alias_max_samples", type=int, default=5000)
    parser.add_argument("--alias_samples_per_image", type=int, default=4)
    parser.add_argument("--alias_clusters", type=int, default=32)
    parser.add_argument("--alias_tokens_to_show", type=int, default=4)
    parser.add_argument("--alias_patches_per_token", type=int, default=8)
    parser.add_argument("--skip_comparison_models", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--old_vocab_size", type=int, default=4096)
    parser.add_argument("--expanded_vocab_size", type=int, default=5120)
    parser.add_argument("--z_channels", type=int, default=32)
    parser.add_argument("--ch", type=int, default=160)
    parser.add_argument("--patch_nums", type=str, default="1_2_3_4_6_9_13_18_24_32")
    parser.add_argument("--share_quant_resi", type=int, default=4)
    parser.add_argument("--lora_rank", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = False

    natural_paths = discover_images(args.imagenet_root)
    remote_paths = discover_images(args.remote_root)
    if not natural_paths:
        raise FileNotFoundError(f"no ImageNet images found under {args.imagenet_root}")
    if not remote_paths:
        raise FileNotFoundError(f"no remote images found under {args.remote_root}")
    if args.max_images > 0:
        natural_limit = remote_limit = args.max_images
    else:
        natural_limit = args.imagenet_max_images
        remote_limit = args.remote_max_images
    natural_paths = sample_balanced_by_parent(natural_paths, natural_limit, args.seed)
    remote_paths = sample_random(remote_paths, remote_limit, args.seed)

    device = torch.device(args.device)
    metrics_rows = []
    fft_rows_csv = []
    usage_series: Dict[str, np.ndarray] = {}
    fft_plot_rows: Dict[str, Dict] = {}

    print(f"ImageNet images: {len(natural_paths)}")
    print(f"LoveDA images: {len(remote_paths)}")

    base_vae = freeze_eval(build_plain_vae(args, args.base_vae_ckpt, args.old_vocab_size), device)
    base_codebook = base_vae.quantize.embedding.weight.detach().cpu().float().numpy()
    if base_codebook.shape != (args.old_vocab_size, args.z_channels):
        raise RuntimeError(f"unexpected base codebook shape: {base_codebook.shape}")

    natural_result = process_domain(args, "base_4096_pretrained", "ImageNet", base_vae, natural_paths, device, True, False)
    remote_result = process_domain(args, "base_4096_pretrained", "LoveDA", base_vae, remote_paths, device, True, True)
    write_code_usage_csv(args.output_dir / "code_usage_imagenet_base.csv", natural_result["scale_counts"], args.old_vocab_size)
    write_code_usage_csv(args.output_dir / "code_usage_loveda_base.csv", remote_result["scale_counts"], args.old_vocab_size)

    for result in (natural_result, remote_result):
        stats = usage_stats(result["total_counts"], old_vocab_size=args.old_vocab_size)
        metrics_rows.append({**result["metrics"], **stats})
        key = f"{result['metrics']['model']}|{result['metrics']['domain']}"
        usage_series[key] = result["total_counts"]
        fft_plot_rows[key] = {
            "radius": result["fft_radius"],
            "original": result["spectra"]["original"],
            "vq": result["spectra"]["vq"],
            "continuous": result["spectra"]["continuous"],
        }
        for curve_name, spectrum in result["spectra"].items():
            for radius_value, energy_value in zip(result["fft_radius"], spectrum):
                fft_rows_csv.append(
                    {
                        "model": result["metrics"]["model"],
                        "domain": result["metrics"]["domain"],
                        "curve": curve_name,
                        "radius": float(radius_value),
                        "energy": float(energy_value),
                    }
                )

    base_js = js_divergence(natural_result["total_counts"], remote_result["total_counts"])
    for row in metrics_rows:
        if row["model"] == "base_4096_pretrained":
            row["imagenet_loveda_js_divergence"] = base_js

    distance_rows = summarize_distances(natural_result["distances"], remote_result["distances"])
    residual_distance_rows = summarize_residual_distances(
        natural_result["residual_distances"],
        remote_result["residual_distances"],
        parse_patch_nums(args.patch_nums),
    )
    alias_rows = analyze_aliasing(args, remote_result["alias"])
    write_rows_csv(args.output_dir / "domain_distance_summary.csv", distance_rows)
    write_rows_csv(args.output_dir / "residual_distance_summary.csv", residual_distance_rows)
    write_rows_csv(args.output_dir / "aliasing_summary.csv", alias_rows)

    del base_vae
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not args.skip_comparison_models:
        comparison_specs = [
            ("expanded_only_5120", args.expanded_ckpt, args.expanded_vocab_size, "plain"),
            ("stage1_5120_decoder_lora", args.stage1_ckpt, args.expanded_vocab_size, "stage1"),
        ]
        for model_name, ckpt, vocab_size, kind in comparison_specs:
            if kind == "stage1":
                vae = build_stage1_vae(args)
            else:
                vae = build_plain_vae(args, ckpt, vocab_size)
            vae = freeze_eval(vae, device)
            codebook_shape = tuple(vae.quantize.embedding.weight.shape)
            if codebook_shape != (vocab_size, args.z_channels):
                raise RuntimeError(f"unexpected {model_name} codebook shape: {codebook_shape}")
            result = process_domain(args, model_name, "LoveDA", vae, remote_paths, device, False, False)
            write_code_usage_csv(args.output_dir / f"code_usage_loveda_{model_name}.csv", result["scale_counts"], args.old_vocab_size)
            stats = usage_stats(result["total_counts"], old_vocab_size=args.old_vocab_size)
            metrics_rows.append({**result["metrics"], **stats})
            usage_series[f"{model_name}|LoveDA"] = result["total_counts"]
            for curve_name, spectrum in result["spectra"].items():
                for radius_value, energy_value in zip(result["fft_radius"], spectrum):
                    fft_rows_csv.append(
                        {
                            "model": model_name,
                            "domain": "LoveDA",
                            "curve": curve_name,
                            "radius": float(radius_value),
                            "energy": float(energy_value),
                        }
                    )
            del vae
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    plot_tsne(args, natural_result["features"], remote_result["features"], base_codebook)
    residual_tsne_outputs = {}
    if not args.disable_residual_tsne:
        residual_tsne_outputs = plot_residual_tsne(
            args,
            natural_result["residual_features"],
            remote_result["residual_features"],
            base_codebook,
        )
    plot_usage(args, usage_series)
    plot_fft(args, fft_plot_rows)

    write_rows_csv(args.output_dir / "metrics_summary.csv", metrics_rows)
    write_rows_csv(args.output_dir / "fft_energy_summary.csv", fft_rows_csv)
    summary = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "num_imagenet_images": len(natural_paths),
        "num_remote_images": len(remote_paths),
        "base_codebook_shape": list(base_codebook.shape),
        "metrics": metrics_rows,
        "domain_distance": distance_rows,
        "residual_distance": residual_distance_rows,
        "aliasing_top_tokens": alias_rows[:20],
        "outputs": {
            "fig_tsne_feature_island": str(args.output_dir / "fig_tsne_feature_island.png"),
            **residual_tsne_outputs,
            "fig_code_usage_rank": str(args.output_dir / "fig_code_usage_rank.png"),
            "fig_code_usage_pareto": str(args.output_dir / "fig_code_usage_pareto.png"),
            "fig_fft_energy_spectrum": str(args.output_dir / "fig_fft_energy_spectrum.png"),
            "fig_aliasing_token_patches": str(args.output_dir / "fig_aliasing_token_patches.png"),
            "metrics_summary_csv": str(args.output_dir / "metrics_summary.csv"),
            "domain_distance_summary_csv": str(args.output_dir / "domain_distance_summary.csv"),
            "residual_distance_summary_csv": str(args.output_dir / "residual_distance_summary.csv"),
            "fft_energy_summary_csv": str(args.output_dir / "fft_energy_summary.csv"),
        },
    }
    with (args.output_dir / "metrics_summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary["outputs"], indent=2))


if __name__ == "__main__":
    main()
