#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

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


def parse_patch_nums(value: str):
    return tuple(int(x) for x in value.replace('-', '_').split('_') if x)


def main():
    parser = argparse.ArgumentParser(description='Strict-load and forward-check an expanded VQ-VAE checkpoint.')
    parser.add_argument('--ckpt', type=Path, default=Path('results/codebook_expansion/VQVAE_codebook_5120_loveda_kmeans.pth'))
    parser.add_argument('--data_root', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train'))
    parser.add_argument('--output', type=Path, default=Path('results/codebook_expansion/sanity_recon_expanded.png'))
    parser.add_argument('--report', type=Path, default=Path('results/codebook_expansion/sanity_recon_expanded.json'))
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--vocab_size', type=int, default=5120)
    parser.add_argument('--z_channels', type=int, default=32)
    parser.add_argument('--ch', type=int, default=160)
    parser.add_argument('--patch_nums', type=str, default='1_2_3_4_6_9_13_18_24_32')
    parser.add_argument('--share_quant_resi', type=int, default=4)
    args = parser.parse_args()

    image_paths = sorted(args.data_root.glob('*/images_png/*.png'))
    if not image_paths:
        raise FileNotFoundError(f'no LoveDA images found under {args.data_root}')
    image_path = image_paths[0]
    device = torch.device(args.device)
    vae = VQVAE(
        vocab_size=args.vocab_size,
        z_channels=args.z_channels,
        ch=args.ch,
        test_mode=True,
        share_quant_resi=args.share_quant_resi,
        v_patch_nums=parse_patch_nums(args.patch_nums),
    ).to(device)
    checkpoint = torch.load(args.ckpt, map_location='cpu')
    state_dict = checkpoint.get('trainer', {}).get('vae_local', checkpoint)
    ret = vae.load_state_dict(state_dict, strict=True)
    vae.eval()

    preprocess = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
    ])
    with Image.open(image_path) as image:
        x = preprocess(image.convert('RGB')).unsqueeze(0).to(device) * 2.0 - 1.0
    with torch.no_grad():
        recon, usages, vq_loss = vae(x, ret_usages=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_image(torch.cat([(x + 1.0) * 0.5, (recon.clamp(-1, 1) + 1.0) * 0.5], dim=0), args.output, nrow=2)
    report = {
        'ckpt': str(args.ckpt),
        'loaded_strict': True,
        'missing': list(ret.missing_keys),
        'unexpected': list(ret.unexpected_keys),
        'embedding_shape': list(vae.quantize.embedding.weight.shape),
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
