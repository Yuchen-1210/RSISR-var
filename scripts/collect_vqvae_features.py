#!/usr/bin/env python3
import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import List, Sequence, Tuple

visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1')
allowed_devices = {'0', '1'}
requested_devices = {item.strip() for item in visible_devices.split(',') if item.strip()}
if requested_devices and not requested_devices.issubset(allowed_devices):
    raise RuntimeError(f'Only GPU 0 and 1 are allowed, got CUDA_VISIBLE_DEVICES={visible_devices!r}')
os.environ['CUDA_VISIBLE_DEVICES'] = visible_devices or '0,1'
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

from models import VQVAE

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def parse_patch_nums(value: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in value.replace('-', '_').split('_') if x)


def discover_images(root: Path) -> List[Path]:
    preferred = sorted(p for p in root.glob('*/images_png/*') if p.suffix.lower() in IMG_EXTENSIONS)
    if preferred:
        return preferred
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)


class RemoteImageDataset(Dataset):
    def __init__(self, image_paths: Sequence[Path], image_size: int):
        self.image_paths = list(image_paths)
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=InterpolationMode.LANCZOS),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        path = self.image_paths[index]
        with Image.open(path) as image:
            image = image.convert('RGB')
            tensor = self.transform(image) * 2.0 - 1.0
        return tensor, str(path)


def load_vae(args, device):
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
    vae.to(device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad_(False)
    return vae


def flatten_ze(z_e: torch.Tensor, max_features_per_image: int) -> torch.Tensor:
    batch, channels, height, width = z_e.shape
    flat = z_e.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
    if max_features_per_image > 0 and max_features_per_image < flat.shape[1]:
        indices = torch.randperm(flat.shape[1], device=flat.device)[:max_features_per_image]
        flat = flat[:, indices]
    return flat.reshape(-1, channels).contiguous()


def main():
    parser = argparse.ArgumentParser(description='Collect VQ-VAE encoder z_e features for codebook expansion.')
    parser.add_argument('--data_root', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train'))
    parser.add_argument('--vae_ckpt', type=Path, default=Path('checkpoints/VQVAE.pth'))
    parser.add_argument('--output_dir', type=Path, default=Path('results/codebook_expansion/ze_features'))
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--patch_nums', type=str, default='1_2_3_4_6_9_13_18_24_32')
    parser.add_argument('--vocab_size', type=int, default=4096)
    parser.add_argument('--z_channels', type=int, default=32)
    parser.add_argument('--ch', type=int, default=160)
    parser.add_argument('--share_quant_resi', type=int, default=4)
    parser.add_argument('--no_quant_conv', action='store_true', help='Save raw encoder output instead of quant_conv(encoder(x)).')
    parser.add_argument('--max_images', type=int, default=0)
    parser.add_argument('--max_features_per_image', type=int, default=0)
    parser.add_argument('--max_total_features', type=int, default=0)
    parser.add_argument('--shard_size', type=int, default=250000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    image_paths = discover_images(args.data_root)
    if args.max_images > 0:
        image_paths = image_paths[:args.max_images]
    if not image_paths:
        raise FileNotFoundError(f'no images found under {args.data_root}')

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = RemoteImageDataset(image_paths, image_size=args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    device = torch.device(args.device)
    vae = load_vae(args, device=device)
    buffer = []
    buffered = 0
    total_vectors = 0
    total_images = 0
    shards = []
    shard_index = 0

    def flush():
        nonlocal buffer, buffered, shard_index
        if not buffer:
            return
        features = torch.cat(buffer, dim=0).contiguous()
        shard_path = args.output_dir / f'ze_shard_{shard_index:05d}.pt'
        torch.save({'features': features, 'dtype': str(features.dtype), 'shape': tuple(features.shape)}, shard_path)
        shards.append({'path': str(shard_path), 'vectors': int(features.shape[0])})
        shard_index += 1
        buffer = []
        buffered = 0

    with torch.no_grad():
        for images, _paths in tqdm(loader, desc='collect z_e'):
            images = images.to(device, non_blocking=True)
            z_e = vae.encode_to_ze(images, apply_quant_conv=not args.no_quant_conv)
            features = flatten_ze(z_e, args.max_features_per_image).cpu().float()
            if args.max_total_features > 0:
                remaining = args.max_total_features - total_vectors
                if remaining <= 0:
                    break
                features = features[:remaining]
            buffer.append(features)
            buffered += features.shape[0]
            total_vectors += features.shape[0]
            total_images += images.shape[0]
            if buffered >= args.shard_size:
                flush()
            if args.max_total_features > 0 and total_vectors >= args.max_total_features:
                break
    flush()

    manifest = {
        'data_root': str(args.data_root),
        'vae_ckpt': str(args.vae_ckpt),
        'image_size': args.image_size,
        'apply_quant_conv': not args.no_quant_conv,
        'num_images_seen': total_images,
        'num_images_available': len(image_paths),
        'total_vectors': total_vectors,
        'feature_dim': args.z_channels,
        'shards': shards,
    }
    with (args.output_dir / 'manifest.json').open('w') as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
