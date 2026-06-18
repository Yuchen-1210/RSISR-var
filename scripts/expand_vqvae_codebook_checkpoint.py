#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Tuple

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


def load_vae(args):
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
    return vae, checkpoint


def main():
    parser = argparse.ArgumentParser(description='Append KMeans centers to a pretrained VQ-VAE codebook checkpoint.')
    parser.add_argument('--vae_ckpt', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth'))
    parser.add_argument('--kmeans_centers', type=Path, default=Path('results/codebook_expansion/kmeans_1024_centers.pt'))
    parser.add_argument('--output_ckpt', type=Path, default=Path('results/codebook_expansion/VQVAE_codebook_5120_loveda_kmeans.pth'))
    parser.add_argument('--report_path', type=Path, default=Path('results/codebook_expansion/expand_report.json'))
    parser.add_argument('--patch_nums', type=str, default='1_2_3_4_6_9_13_18_24_32')
    parser.add_argument('--vocab_size', type=int, default=4096)
    parser.add_argument('--z_channels', type=int, default=32)
    parser.add_argument('--ch', type=int, default=160)
    parser.add_argument('--share_quant_resi', type=int, default=4)
    parser.add_argument('--freeze_old', action='store_true', default=True)
    args = parser.parse_args()

    centers = load_centers(args.kmeans_centers)
    vae, checkpoint = load_vae(args)
    old_weight = vae.quantize.embedding.weight.detach().clone()
    old_vocab_size, new_vocab_size = vae.expand_codebook(centers, freeze_old=args.freeze_old)
    new_weight = vae.quantize.embedding.weight.detach().clone()

    old_preserved_max_abs = (new_weight[:old_vocab_size] - old_weight).abs().max().item()
    new_centers_max_abs = (new_weight[old_vocab_size:] - centers).abs().max().item()
    if old_preserved_max_abs != 0.0:
        raise RuntimeError(f'old codebook rows changed: max_abs={old_preserved_max_abs}')
    if new_centers_max_abs > 1e-6:
        raise RuntimeError(f'new codebook rows do not match centers: max_abs={new_centers_max_abs}')

    checkpoint = dict(checkpoint) if isinstance(checkpoint, dict) else {'trainer': {}}
    trainer = dict(checkpoint.get('trainer', {}))
    trainer['vae_local'] = vae.state_dict()
    checkpoint['trainer'] = trainer
    checkpoint['codebook_expansion'] = {
        'source_vae_ckpt': str(args.vae_ckpt),
        'kmeans_centers': str(args.kmeans_centers),
        'old_vocab_size': old_vocab_size,
        'new_vocab_size': new_vocab_size,
        'num_added_tokens': int(centers.shape[0]),
        'embedding_dim': int(centers.shape[1]),
        'freeze_old': bool(args.freeze_old),
        'old_preserved_max_abs': old_preserved_max_abs,
        'new_centers_max_abs': new_centers_max_abs,
    }

    args.output_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output_ckpt)
    args.report_path.parent.mkdir(parents=True, exist_ok=True)
    report = dict(checkpoint['codebook_expansion'])
    report['output_ckpt'] = str(args.output_ckpt)
    with args.report_path.open('w') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
