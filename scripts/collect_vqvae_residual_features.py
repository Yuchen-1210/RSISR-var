#!/usr/bin/env python3
import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1')
allowed_devices = {'0', '1'}
requested_devices = {item.strip() for item in visible_devices.split(',') if item.strip()}
if requested_devices and not requested_devices.issubset(allowed_devices):
    raise RuntimeError(f'Only GPU 0 and 1 are allowed, got CUDA_VISIBLE_DEVICES={visible_devices!r}')
os.environ['CUDA_VISIBLE_DEVICES'] = visible_devices or '0,1'

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm import tqdm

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
            tensor = self.transform(image.convert('RGB')) * 2.0 - 1.0
        return tensor, str(path)


def load_vae(args, device: torch.device) -> VQVAE:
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
    vae.to(device).eval()
    for param in vae.parameters():
        param.requires_grad_(False)
    return vae


class RunningStats:
    def __init__(self, dim: int):
        self.dim = dim
        self.count = 0
        self.sum = torch.zeros(dim, dtype=torch.float64)
        self.sumsq = torch.zeros(dim, dtype=torch.float64)
        self.norm_sum = 0.0
        self.norm_sumsq = 0.0

    def update(self, values: torch.Tensor):
        if values.numel() == 0:
            return
        values = values.detach().cpu().double()
        norms = values.norm(dim=1)
        self.count += int(values.shape[0])
        self.sum += values.sum(dim=0)
        self.sumsq += values.square().sum(dim=0)
        self.norm_sum += float(norms.sum().item())
        self.norm_sumsq += float(norms.square().sum().item())

    def as_dict(self) -> Dict[str, float]:
        if self.count == 0:
            return {
                'count': 0,
                'mean': 0.0,
                'std': 0.0,
                'row_norm_mean': 0.0,
                'row_norm_std': 0.0,
            }
        count = float(self.count)
        mean_per_dim = self.sum / count
        var_per_dim = (self.sumsq / count - mean_per_dim.square()).clamp_min(0.0)
        global_mean = float(mean_per_dim.mean().item())
        global_second = float((self.sumsq.sum() / (count * self.dim)).item())
        global_var = max(global_second - global_mean * global_mean, 0.0)
        norm_mean = self.norm_sum / count
        norm_var = max(self.norm_sumsq / count - norm_mean * norm_mean, 0.0)
        return {
            'count': self.count,
            'mean': global_mean,
            'std': float(global_var ** 0.5),
            'mean_of_dim_stds': float(var_per_dim.sqrt().mean().item()),
            'row_norm_mean': float(norm_mean),
            'row_norm_std': float(norm_var ** 0.5),
        }


def maybe_sample_rows(values: torch.Tensor, max_rows: int) -> torch.Tensor:
    if max_rows <= 0 or values.shape[0] <= max_rows:
        return values
    indices = torch.randperm(values.shape[0], device=values.device)[:max_rows]
    return values[indices]


def main():
    parser = argparse.ArgumentParser(
        description='Collect the actual residual f_rest vectors seen by VARSR multi-scale quantizer before code lookup.'
    )
    parser.add_argument('--data_root', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train'))
    parser.add_argument('--vae_ckpt', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth'))
    parser.add_argument('--output_dir', type=Path, default=Path('results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C_residual_frest/residual_features_full'))
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--patch_nums', type=str, default='1_2_3_4_6_9_13_18_24_32')
    parser.add_argument('--vocab_size', type=int, default=4096)
    parser.add_argument('--z_channels', type=int, default=32)
    parser.add_argument('--ch', type=int, default=160)
    parser.add_argument('--share_quant_resi', type=int, default=4)
    parser.add_argument('--max_images', type=int, default=0)
    parser.add_argument(
        '--max_vectors_per_scale_per_image',
        type=int,
        default=0,
        help='0 saves every residual vector; positive values sample this many vectors per image at each scale.',
    )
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
    vae = load_vae(args, device)
    quantizer = vae.quantize
    patch_nums = parse_patch_nums(args.patch_nums)
    num_scales = len(patch_nums)
    if tuple(quantizer.v_patch_nums) != patch_nums:
        raise RuntimeError(f'quantizer patch nums {quantizer.v_patch_nums} != requested {patch_nums}')

    all_stats = RunningStats(args.z_channels)
    per_scale_stats = [RunningStats(args.z_channels) for _ in patch_nums]
    buffer_features: List[torch.Tensor] = []
    buffer_scales: List[torch.Tensor] = []
    buffered = 0
    total_vectors = 0
    total_images = 0
    shards = []
    shard_index = 0

    def flush():
        nonlocal buffer_features, buffer_scales, buffered, shard_index
        if not buffer_features:
            return
        features = torch.cat(buffer_features, dim=0).contiguous()
        scale_indices = torch.cat(buffer_scales, dim=0).contiguous()
        shard_path = args.output_dir / f'residual_shard_{shard_index:05d}.pt'
        torch.save(
            {
                'features': features,
                'scale_indices': scale_indices,
                'dtype': str(features.dtype),
                'shape': tuple(features.shape),
            },
            shard_path,
        )
        scale_hist = torch.bincount(scale_indices.long(), minlength=num_scales)
        shards.append({
            'path': str(shard_path),
            'vectors': int(features.shape[0]),
            'scale_hist': [int(x) for x in scale_hist.tolist()],
        })
        shard_index += 1
        buffer_features = []
        buffer_scales = []
        buffered = 0

    with torch.no_grad():
        for images, _paths in tqdm(loader, desc='collect residual f_rest'):
            images = images.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=False):
                f_BChw = vae.quant_conv(vae.encoder(images)).float()
                batch, channels, height, width = f_BChw.shape
                f_rest = f_BChw.detach().clone()

                for scale_index, patch_num in enumerate(patch_nums):
                    is_last = scale_index == num_scales - 1
                    rest_NC = (
                        F.interpolate(f_rest, size=(patch_num, patch_num), mode='area')
                        .permute(0, 2, 3, 1)
                        .reshape(-1, channels)
                        if not is_last
                        else f_rest.permute(0, 2, 3, 1).reshape(-1, channels)
                    )

                    max_rows = 0
                    if args.max_vectors_per_scale_per_image > 0:
                        max_rows = args.max_vectors_per_scale_per_image * batch
                    sampled = maybe_sample_rows(rest_NC, max_rows).detach().cpu().float()
                    if sampled.numel() > 0:
                        all_stats.update(sampled)
                        per_scale_stats[scale_index].update(sampled)
                        scale_ids = torch.full(
                            (sampled.shape[0],),
                            fill_value=scale_index,
                            dtype=torch.int16,
                        )
                        buffer_features.append(sampled)
                        buffer_scales.append(scale_ids)
                        buffered += int(sampled.shape[0])
                        total_vectors += int(sampled.shape[0])
                        if buffered >= args.shard_size:
                            flush()

                    if quantizer.using_znorm:
                        lookup_NC = F.normalize(rest_NC, dim=-1)
                        idx_N = torch.argmax(
                            lookup_NC @ F.normalize(quantizer.embedding.weight.data.T, dim=0),
                            dim=1,
                        )
                    else:
                        d_no_grad = (
                            torch.sum(rest_NC.square(), dim=1, keepdim=True)
                            + torch.sum(quantizer.embedding.weight.data.square(), dim=1, keepdim=False)
                        )
                        d_no_grad.addmm_(rest_NC, quantizer.embedding.weight.data.T, alpha=-2, beta=1)
                        idx_N = torch.argmin(d_no_grad, dim=1)

                    idx_Bhw = idx_N.view(batch, patch_num, patch_num)
                    h_BChw = quantizer.embedding(idx_Bhw).permute(0, 3, 1, 2).contiguous()
                    if not is_last:
                        h_BChw = F.interpolate(h_BChw, size=(height, width), mode='bicubic').contiguous()
                    h_BChw = quantizer.quant_resi[scale_index / (num_scales - 1)](h_BChw)
                    f_rest.sub_(h_BChw)

            total_images += images.shape[0]

    flush()

    manifest = {
        'data_root': str(args.data_root),
        'vae_ckpt': str(args.vae_ckpt),
        'image_size': args.image_size,
        'num_images_seen': total_images,
        'num_images_available': len(image_paths),
        'total_vectors': total_vectors,
        'feature_dim': args.z_channels,
        'patch_nums': list(patch_nums),
        'feature_position': 'quant_conv(encoder(x)) residual f_rest before each VectorQuantizer2 code lookup',
        'sampling': {
            'max_vectors_per_scale_per_image': args.max_vectors_per_scale_per_image,
            'note': '0 means every residual vector at every quantizer scale was saved.',
        },
        'stats_all': all_stats.as_dict(),
        'stats_by_scale': [
            {
                'scale_index': scale_index,
                'patch_num': patch_num,
                **stats.as_dict(),
            }
            for scale_index, (patch_num, stats) in enumerate(zip(patch_nums, per_scale_stats))
        ],
        'shards': shards,
    }
    with (args.output_dir / 'manifest.json').open('w') as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
