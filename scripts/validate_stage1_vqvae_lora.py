#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1')
allowed_devices = {'0', '1'}
requested_devices = {item.strip() for item in visible_devices.split(',') if item.strip()}
if requested_devices and not requested_devices.issubset(allowed_devices):
    raise RuntimeError(f'Only GPU 0 and 1 are allowed, got CUDA_VISIBLE_DEVICES={visible_devices!r}')
os.environ['CUDA_VISIBLE_DEVICES'] = visible_devices or '0,1'

from PIL import Image
import torch
from torchvision import transforms
from torchvision.utils import save_image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models import VQVAE

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def parse_patch_nums(value: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in value.replace('-', '_').split('_') if x)


def discover_images(root: Path) -> List[Path]:
    preferred = sorted(p for p in root.glob('*/images_png/*') if p.suffix.lower() in IMG_EXTENSIONS)
    if preferred:
        return preferred
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)


def load_state_payload(path: Path):
    checkpoint = torch.load(path, map_location='cpu')
    return checkpoint, checkpoint.get('trainer', {}).get('vae_local', checkpoint)


def build_base_vae(args) -> VQVAE:
    vae = VQVAE(
        vocab_size=args.vocab_size,
        z_channels=args.z_channels,
        ch=args.ch,
        test_mode=True,
        share_quant_resi=args.share_quant_resi,
        v_patch_nums=parse_patch_nums(args.patch_nums),
    )
    _base_checkpoint, base_state = load_state_payload(args.base_vae_ckpt)
    vae.load_state_dict(base_state, strict=True)
    return vae


def main():
    parser = argparse.ArgumentParser(description='Strict-load and forward-check a stage1 VQ-VAE Decoder-LoRA checkpoint.')
    parser.add_argument('--ckpt', type=Path, default=Path('results/codebook_expansion/stage1_decoder_lora_loveda_5120/stage1-last.pth'))
    parser.add_argument('--base_vae_ckpt', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth'))
    parser.add_argument('--kmeans_centers', type=Path, default=Path('results/codebook_expansion/kmeans_1024_centers_fullfeat_sample524k.pt'))
    parser.add_argument('--data_root', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train'))
    parser.add_argument('--output', type=Path, default=Path('results/codebook_expansion/stage1_decoder_lora_loveda_5120/sanity_stage1_recon.png'))
    parser.add_argument('--report', type=Path, default=Path('results/codebook_expansion/stage1_decoder_lora_loveda_5120/sanity_stage1_recon.json'))
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--vocab_size', type=int, default=4096)
    parser.add_argument('--z_channels', type=int, default=32)
    parser.add_argument('--ch', type=int, default=160)
    parser.add_argument('--patch_nums', type=str, default='1_2_3_4_6_9_13_18_24_32')
    parser.add_argument('--share_quant_resi', type=int, default=4)
    parser.add_argument('--lora_rank', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--lora_dropout', type=float, default=0.0)
    args = parser.parse_args()

    image_paths = discover_images(args.data_root)
    if not image_paths:
        raise FileNotFoundError(f'no LoveDA images found under {args.data_root}')
    image_path = image_paths[0]

    vae = build_base_vae(args)
    base_codebook_prefix = vae.quantize.embedding.weight.detach().clone()
    setup_report = vae.prepare_codebook_decoder_lora_stage1(
        args.kmeans_centers,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    stage1_checkpoint, stage1_state = load_state_payload(args.ckpt)
    ret = vae.load_state_dict(stage1_state, strict=True)
    prefix_rows = base_codebook_prefix.shape[0]
    loaded_prefix_drift = (
        vae.quantize.embedding.weight[:prefix_rows].detach().cpu() - base_codebook_prefix
    ).abs().max().item()

    device = torch.device(args.device)
    vae.to(device).eval()
    preprocess = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
    ])
    with Image.open(image_path) as image:
        x = preprocess(image.convert('RGB')).unsqueeze(0).to(device) * 2.0 - 1.0
    with torch.no_grad():
        recon, usages, vq_loss = vae(x, ret_usages=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(
        torch.cat([(x + 1.0) * 0.5, (recon.clamp(-1, 1) + 1.0) * 0.5], dim=0),
        args.output,
        nrow=2,
    )

    lora_keys = sorted(k for k in stage1_state if '.lora_' in k)
    report = {
        'ckpt': str(args.ckpt),
        'base_vae_ckpt': str(args.base_vae_ckpt),
        'kmeans_centers': str(args.kmeans_centers),
        'loaded_strict': True,
        'missing': list(ret.missing_keys),
        'unexpected': list(ret.unexpected_keys),
        'epoch': int(stage1_checkpoint.get('epoch', -1)),
        'global_step': int(stage1_checkpoint.get('global_step', -1)),
        'embedding_shape': list(vae.quantize.embedding.weight.shape),
        'old_codebook_prefix_drift_max_abs': float(loaded_prefix_drift),
        'num_lora_tensors': len(lora_keys),
        'first_lora_tensor': lora_keys[0] if lora_keys else None,
        'stage1_setup_report': setup_report,
        'image': str(image_path),
        'vq_loss': float(vq_loss.item()),
        'usages': usages,
        'preview': str(args.output),
    }
    with args.report.open('w') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
