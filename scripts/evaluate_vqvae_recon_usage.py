#!/usr/bin/env python3
import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1')
allowed_devices = {'0', '1', '2'}
requested_devices = {item.strip() for item in visible_devices.split(',') if item.strip()}
if requested_devices and not requested_devices.issubset(allowed_devices):
    raise RuntimeError(f'Only GPU 0, 1, and 2 are allowed, got CUDA_VISIBLE_DEVICES={visible_devices!r}')
os.environ['CUDA_VISIBLE_DEVICES'] = visible_devices or '0,1'

from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.utils import save_image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models import VQVAE

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def parse_patch_nums(value: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in value.replace('-', '_').split('_') if x)


def parse_pattern_list(value) -> Tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(str(item) for item in value if str(item))
    normalized = str(value).replace(';', ',').replace('|', ',')
    return tuple(item.strip() for item in normalized.split(',') if item.strip())


def parse_lora_parts(value: str) -> Tuple[str, ...]:
    if value == 'decoder':
        return ('decoder',)
    if value == 'encoder_decoder':
        return ('encoder', 'decoder')
    raise ValueError(f'unsupported lora_parts={value!r}')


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


def load_state_payload(path: Path):
    checkpoint = torch.load(path, map_location='cpu')
    return checkpoint, checkpoint.get('trainer', {}).get('vae_local', checkpoint)


def build_plain_vae(args, checkpoint_path: Path, vocab_size: int) -> Tuple[VQVAE, Dict]:
    vae = VQVAE(
        vocab_size=vocab_size,
        z_channels=args.z_channels,
        ch=args.ch,
        test_mode=True,
        share_quant_resi=args.share_quant_resi,
        v_patch_nums=parse_patch_nums(args.patch_nums),
    )
    checkpoint, state_dict = load_state_payload(checkpoint_path)
    ret = vae.load_state_dict(state_dict, strict=True)
    return vae, {
        'checkpoint': checkpoint,
        'loaded_strict': True,
        'missing': list(ret.missing_keys),
        'unexpected': list(ret.unexpected_keys),
        'old_codebook_prefix_drift_max_abs': None,
    }


def build_stage1_vae(args) -> Tuple[VQVAE, Dict]:
    vae, base_info = build_plain_vae(args, args.base_vae_ckpt, args.old_vocab_size)
    base_codebook_prefix = vae.quantize.embedding.weight.detach().clone()
    checkpoint, state_dict = load_state_payload(args.ckpt)
    checkpoint_args = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}
    target_include = parse_pattern_list(args.lora_target_include or checkpoint_args.get('lora_target_include', ''))
    target_exclude = parse_pattern_list(args.lora_target_exclude or checkpoint_args.get('lora_target_exclude', ''))
    lora_rank = args.lora_rank if args.lora_rank is not None else int(checkpoint_args.get('lora_rank', 16))
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else int(checkpoint_args.get('lora_alpha', lora_rank))
    lora_dropout = (
        args.lora_dropout if args.lora_dropout is not None else float(checkpoint_args.get('lora_dropout', 0.0))
    )
    lora_parts = parse_lora_parts(args.lora_parts or checkpoint_args.get('lora_parts', 'decoder'))
    setup_report = vae.prepare_codebook_decoder_lora_stage1(
        args.kmeans_centers,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_parts=lora_parts,
        lora_target_include=target_include,
        lora_target_exclude=target_exclude,
    )
    ret = vae.load_state_dict(state_dict, strict=True)
    prefix_drift = (
        vae.quantize.embedding.weight[:args.old_vocab_size].detach().cpu() - base_codebook_prefix
    ).abs().max().item()
    info = {
        'checkpoint': checkpoint,
        'loaded_strict': True,
        'missing': list(ret.missing_keys),
        'unexpected': list(ret.unexpected_keys),
        'old_codebook_prefix_drift_max_abs': float(prefix_drift),
        'stage1_setup_report': setup_report,
        'base_load_info': {k: v for k, v in base_info.items() if k != 'checkpoint'},
    }
    return vae, info


def gaussian_window(channels: int, device: torch.device, dtype: torch.dtype, window_size: int = 11, sigma: float = 1.5):
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    kernel_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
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
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / (
        (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    )
    return ssim_map.flatten(1).mean(dim=1)


def top_codes(counts: torch.Tensor, code_offset: int, limit: int = 20) -> List[Dict[str, float]]:
    if counts.numel() == 0:
        return []
    values, indices = torch.topk(counts, k=min(limit, counts.numel()))
    total = max(float(counts.sum().item()), 1.0)
    return [
        {'code_id': int(index.item() + code_offset), 'count': int(value.item()), 'rate': float(value.item() / total)}
        for value, index in zip(values, indices)
    ]


def write_code_usage_csv(path: Path, scale_counts: torch.Tensor, old_vocab_size: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    total_counts = scale_counts.sum(dim=0)
    total_assignments = max(int(total_counts.sum().item()), 1)
    with path.open('w', newline='') as handle:
        fieldnames = ['code_id', 'split', 'total_count', 'total_rate']
        fieldnames += [f'scale_{i}_count' for i in range(scale_counts.shape[0])]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for code_id in range(total_counts.shape[0]):
            row = {
                'code_id': code_id,
                'split': 'new' if code_id >= old_vocab_size else 'old',
                'total_count': int(total_counts[code_id].item()),
                'total_rate': float(total_counts[code_id].item() / total_assignments),
            }
            for scale_index in range(scale_counts.shape[0]):
                row[f'scale_{scale_index}_count'] = int(scale_counts[scale_index, code_id].item())
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description='Evaluate VQ-VAE reconstruction metrics and exact per-code usage.')
    parser.add_argument('--model_kind', choices=('stage1', 'plain'), default='stage1')
    parser.add_argument('--ckpt', type=Path, default=Path('results/codebook_expansion/stage1_decoder_lora_loveda_5120/stage1-last.pth'))
    parser.add_argument('--base_vae_ckpt', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth'))
    parser.add_argument('--kmeans_centers', type=Path, default=Path('results/codebook_expansion/kmeans_1024_centers_fullfeat_sample524k.pt'))
    parser.add_argument('--data_root', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train'))
    parser.add_argument('--output_json', type=Path, default=Path('results/codebook_expansion/stage1_decoder_lora_loveda_5120/eval_recon_usage.json'))
    parser.add_argument('--code_usage_csv', type=Path, default=Path('results/codebook_expansion/stage1_decoder_lora_loveda_5120/code_usage.csv'))
    parser.add_argument('--preview', type=Path, default=Path('results/codebook_expansion/stage1_decoder_lora_loveda_5120/eval_preview.png'))
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_images', type=int, default=0)
    parser.add_argument('--plain_vocab_size', type=int, default=4096)
    parser.add_argument('--old_vocab_size', type=int, default=4096)
    parser.add_argument('--z_channels', type=int, default=32)
    parser.add_argument('--ch', type=int, default=160)
    parser.add_argument('--patch_nums', type=str, default='1_2_3_4_6_9_13_18_24_32')
    parser.add_argument('--share_quant_resi', type=int, default=4)
    parser.add_argument('--lora_rank', type=int, default=None)
    parser.add_argument('--lora_alpha', type=int, default=None)
    parser.add_argument('--lora_dropout', type=float, default=None)
    parser.add_argument('--lora_parts', choices=('decoder', 'encoder_decoder'), default=None)
    parser.add_argument('--lora_target_include', type=str, default='')
    parser.add_argument('--lora_target_exclude', type=str, default='')
    parser.add_argument('--preview_images', type=int, default=4)
    args = parser.parse_args()

    image_paths = discover_images(args.data_root)
    if args.max_images > 0:
        image_paths = image_paths[:args.max_images]
    if not image_paths:
        raise FileNotFoundError(f'no images found under {args.data_root}')

    if args.model_kind == 'stage1':
        vae, load_info = build_stage1_vae(args)
    else:
        vae, load_info = build_plain_vae(args, args.ckpt, args.plain_vocab_size)

    device = torch.device(args.device)
    vae.to(device).eval()
    for param in vae.parameters():
        param.requires_grad_(False)

    dataset = RemoteImageDataset(image_paths, image_size=args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    patch_nums = parse_patch_nums(args.patch_nums)
    vocab_size = int(vae.quantize.embedding.weight.shape[0])
    scale_counts = torch.zeros(len(patch_nums), vocab_size, dtype=torch.long)
    metric_sums = {'mse': 0.0, 'mae': 0.0, 'psnr': 0.0, 'ssim': 0.0, 'vq_loss': 0.0}
    total_images = 0
    preview_saved = False

    with torch.no_grad():
        for images, _paths in tqdm(loader, desc=f'evaluate {args.model_kind}'):
            images = images.to(device, non_blocking=True)
            f = vae.quant_conv(vae.encoder(images))
            f_hat, _usages, vq_loss = vae.quantize(f, ret_usages=False)
            recon = vae.decoder(vae.post_quant_conv(f_hat)).clamp(-1, 1)

            x01 = (images + 1.0) * 0.5
            recon01 = (recon + 1.0) * 0.5
            diff = recon01 - x01
            batch_mse = diff.square().flatten(1).mean(dim=1)
            batch_mae = diff.abs().flatten(1).mean(dim=1)
            batch_psnr = -10.0 * torch.log10(batch_mse.clamp_min(1e-12))
            batch_ssim = ssim_batch(recon01.float(), x01.float())

            batch_size = images.shape[0]
            metric_sums['mse'] += float(batch_mse.sum().item())
            metric_sums['mae'] += float(batch_mae.sum().item())
            metric_sums['psnr'] += float(batch_psnr.sum().item())
            metric_sums['ssim'] += float(batch_ssim.sum().item())
            metric_sums['vq_loss'] += float(vq_loss.item() * batch_size)
            total_images += batch_size

            _gt_idx_bl, idx_n_list = vae.quantize.f_to_idxBl_or_fhat(f, to_fhat=False)
            for scale_index, idx_n in enumerate(idx_n_list):
                counts = idx_n.reshape(-1).detach().cpu().bincount(minlength=vocab_size)
                scale_counts[scale_index].add_(counts.to(scale_counts.dtype))

            if not preview_saved and args.preview_images > 0:
                count = min(args.preview_images, images.shape[0])
                args.preview.parent.mkdir(parents=True, exist_ok=True)
                save_image(torch.cat([x01[:count], recon01[:count]], dim=0), args.preview, nrow=count)
                preview_saved = True

    total_counts = scale_counts.sum(dim=0)
    total_assignments = int(total_counts.sum().item())
    old_counts = total_counts[:args.old_vocab_size]
    new_counts = total_counts[args.old_vocab_size:] if vocab_size > args.old_vocab_size else total_counts.new_zeros(0)
    per_scale = []
    for scale_index, patch_num in enumerate(patch_nums):
        counts = scale_counts[scale_index]
        assignments = int(counts.sum().item())
        new_scale_counts = counts[args.old_vocab_size:] if vocab_size > args.old_vocab_size else counts.new_zeros(0)
        per_scale.append({
            'scale_index': scale_index,
            'patch_num': patch_num,
            'assignments': assignments,
            'active_codes': int((counts > 0).sum().item()),
            'active_old_codes': int((counts[:args.old_vocab_size] > 0).sum().item()),
            'active_new_codes': int((new_scale_counts > 0).sum().item()),
            'new_hits': int(new_scale_counts.sum().item()),
            'new_hit_rate': float(new_scale_counts.sum().item() / max(assignments, 1)),
        })

    write_code_usage_csv(args.code_usage_csv, scale_counts, args.old_vocab_size)
    report = {
        'model_kind': args.model_kind,
        'ckpt': str(args.ckpt),
        'base_vae_ckpt': str(args.base_vae_ckpt),
        'data_root': str(args.data_root),
        'num_images': total_images,
        'image_size': args.image_size,
        'batch_size': args.batch_size,
        'load_info': {k: v for k, v in load_info.items() if k != 'checkpoint'},
        'metrics': {key: value / max(total_images, 1) for key, value in metric_sums.items()},
        'usage': {
            'vocab_size': vocab_size,
            'old_vocab_size': args.old_vocab_size,
            'new_vocab_size': max(vocab_size - args.old_vocab_size, 0),
            'total_assignments': total_assignments,
            'active_codes': int((total_counts > 0).sum().item()),
            'active_old_codes': int((old_counts > 0).sum().item()),
            'active_new_codes': int((new_counts > 0).sum().item()),
            'unused_codes': int((total_counts == 0).sum().item()),
            'unused_old_codes': int((old_counts == 0).sum().item()),
            'unused_new_codes': int((new_counts == 0).sum().item()),
            'old_hits': int(old_counts.sum().item()),
            'new_hits': int(new_counts.sum().item()),
            'new_hit_rate': float(new_counts.sum().item() / max(total_assignments, 1)),
            'top_all_codes': top_codes(total_counts, code_offset=0, limit=20),
            'top_new_codes': top_codes(new_counts, code_offset=args.old_vocab_size, limit=20),
        },
        'per_scale_usage': per_scale,
        'code_usage_csv': str(args.code_usage_csv),
        'preview': str(args.preview) if preview_saved else None,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open('w') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
