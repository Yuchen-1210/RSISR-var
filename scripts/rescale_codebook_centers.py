#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models import VQVAE


def parse_patch_nums(value: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in value.replace('-', '_').split('_') if x)


def load_centers(path: Path) -> torch.Tensor:
    payload = torch.load(path, map_location='cpu')
    if torch.is_tensor(payload):
        return payload.float()
    if isinstance(payload, dict):
        for key in ('centers', 'cluster_centers', 'cluster_centers_', 'kmeans_centers', 'codebook_centers'):
            value = payload.get(key)
            if torch.is_tensor(value):
                return value.float()
    raise KeyError(f'could not find centers tensor in {path}')


def load_old_codebook(args) -> torch.Tensor:
    vae = VQVAE(
        vocab_size=args.vocab_size,
        z_channels=args.z_channels,
        ch=args.ch,
        test_mode=True,
        share_quant_resi=args.share_quant_resi,
        v_patch_nums=parse_patch_nums(args.patch_nums),
    )
    checkpoint = torch.load(args.vae_ckpt, map_location='cpu')
    state_dict = checkpoint.get('trainer', {}).get('vae_local', checkpoint)
    vae.load_state_dict(state_dict, strict=True)
    return vae.quantize.embedding.weight.detach().cpu().float()


def tensor_stats(tensor: torch.Tensor) -> Dict[str, float]:
    row_norm = tensor.norm(dim=1)
    return {
        'mean': float(tensor.mean().item()),
        'std': float(tensor.std(unbiased=False).item()),
        'min': float(tensor.min().item()),
        'max': float(tensor.max().item()),
        'row_norm_mean': float(row_norm.mean().item()),
        'row_norm_std': float(row_norm.std(unbiased=False).item()),
        'row_norm_min': float(row_norm.min().item()),
        'row_norm_max': float(row_norm.max().item()),
    }


def match_mean_std(source: torch.Tensor, target: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    source_mean = source.mean()
    source_std = source.std(unbiased=False).clamp_min(eps)
    target_mean = target.mean()
    target_std = target.std(unbiased=False).clamp_min(eps)
    return (source - source_mean) * (target_std / source_std) + target_mean


def main():
    parser = argparse.ArgumentParser(
        description='Rescale KMeans centers to match the pretrained VQ-VAE codebook scale.'
    )
    parser.add_argument('--vae_ckpt', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth'))
    parser.add_argument('--centers', type=Path, default=Path('results/codebook_expansion/_organized_20260618/03_checkpoints_and_centers/kmeans_1024_centers_fullfeat_sample524k.pt'))
    parser.add_argument('--output', type=Path, default=Path('results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/B_scale_matched/centers_scale_matched_mean_std.pt'))
    parser.add_argument('--report', type=Path, default=None)
    parser.add_argument('--mode', choices=('mean_std',), default='mean_std')
    parser.add_argument('--patch_nums', type=str, default='1_2_3_4_6_9_13_18_24_32')
    parser.add_argument('--vocab_size', type=int, default=4096)
    parser.add_argument('--z_channels', type=int, default=32)
    parser.add_argument('--ch', type=int, default=160)
    parser.add_argument('--share_quant_resi', type=int, default=4)
    args = parser.parse_args()

    old_codebook = load_old_codebook(args)
    centers = load_centers(args.centers)
    if centers.ndim != 2 or centers.shape[1] != old_codebook.shape[1]:
        raise ValueError(
            f'centers must have shape [N, {old_codebook.shape[1]}], got {tuple(centers.shape)}'
        )

    if args.mode == 'mean_std':
        matched = match_mean_std(centers, old_codebook)
    else:
        raise ValueError(f'unsupported mode: {args.mode}')

    old_stats = tensor_stats(old_codebook)
    original_stats = tensor_stats(centers)
    matched_stats = tensor_stats(matched)
    report = {
        'mode': args.mode,
        'source_vae_ckpt': str(args.vae_ckpt),
        'source_centers': str(args.centers),
        'output': str(args.output),
        'num_centers': int(matched.shape[0]),
        'feature_dim': int(matched.shape[1]),
        'old_codebook_stats': old_stats,
        'original_center_stats': original_stats,
        'matched_center_stats': matched_stats,
        'global_scale_factor': float(
            old_codebook.std(unbiased=False).clamp_min(1e-12).item()
            / centers.std(unbiased=False).clamp_min(1e-12).item()
        ),
        'global_mean_shift': float(old_codebook.mean().item() - centers.mean().item()),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'centers': matched.float(),
            'source_centers': str(args.centers),
            'source_vae_ckpt': str(args.vae_ckpt),
            'transform': report,
        },
        args.output,
    )

    report_path = args.report or args.output.with_suffix('.json')
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open('w') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
