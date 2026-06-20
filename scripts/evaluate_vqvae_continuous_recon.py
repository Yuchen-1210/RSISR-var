#!/usr/bin/env python3
import argparse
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
    }


def build_stage1_vae(args) -> Tuple[VQVAE, Dict]:
    vae, base_info = build_plain_vae(args, args.base_vae_ckpt, args.old_vocab_size)
    checkpoint, state_dict = load_state_payload(args.ckpt)
    checkpoint_args = checkpoint.get('args', {}) if isinstance(checkpoint, dict) else {}
    target_include = parse_pattern_list(args.lora_target_include or checkpoint_args.get('lora_target_include', ''))
    target_exclude = parse_pattern_list(args.lora_target_exclude or checkpoint_args.get('lora_target_exclude', ''))
    lora_rank = args.lora_rank if args.lora_rank is not None else int(checkpoint_args.get('lora_rank', 16))
    lora_alpha = args.lora_alpha if args.lora_alpha is not None else int(checkpoint_args.get('lora_alpha', lora_rank))
    lora_dropout = args.lora_dropout if args.lora_dropout is not None else float(checkpoint_args.get('lora_dropout', 0.0))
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
    return vae, {
        'checkpoint': checkpoint,
        'loaded_strict': True,
        'missing': list(ret.missing_keys),
        'unexpected': list(ret.unexpected_keys),
        'stage1_setup_report': setup_report,
        'base_load_info': {k: v for k, v in base_info.items() if k != 'checkpoint'},
    }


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


def high_frequency_batch(x01: torch.Tensor) -> Dict[str, torch.Tensor]:
    gray = 0.299 * x01[:, 0] + 0.587 * x01[:, 1] + 0.114 * x01[:, 2]
    dx = gray[:, :, 1:] - gray[:, :, :-1]
    dy = gray[:, 1:, :] - gray[:, :-1, :]
    grad_mean = (dx.abs().flatten(1).mean(dim=1) + dy.abs().flatten(1).mean(dim=1)) * 0.5
    lap = -4 * gray[:, 1:-1, 1:-1]
    lap = lap + gray[:, :-2, 1:-1] + gray[:, 2:, 1:-1] + gray[:, 1:-1, :-2] + gray[:, 1:-1, 2:]
    lap_var = lap.flatten(1).var(dim=1, unbiased=False)
    return {'grad_mean': grad_mean, 'lap_var': lap_var}


def continuous_recon(vae: VQVAE, images: torch.Tensor, path_type: str) -> torch.Tensor:
    z = vae.encoder(images)
    if path_type == 'quant_conv_post':
        z = vae.quant_conv(z)
        return vae.decoder(vae.post_quant_conv(z)).clamp(-1, 1)
    if path_type == 'raw_encoder':
        return vae.decoder(z).clamp(-1, 1)
    raise ValueError(f'unsupported path_type: {path_type}')


def main():
    parser = argparse.ArgumentParser(description='Evaluate VQ-VAE continuous reconstruction without the vector quantizer.')
    parser.add_argument('--model_kind', choices=('base', 'stage1'), default='base')
    parser.add_argument('--path_type', choices=('quant_conv_post', 'raw_encoder'), default='quant_conv_post')
    parser.add_argument('--ckpt', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth'))
    parser.add_argument('--base_vae_ckpt', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth'))
    parser.add_argument('--stage1_ckpt', type=Path, default=Path('results/codebook_expansion/stage1_decoder_lora_loveda_5120/stage1-last.pth'))
    parser.add_argument('--kmeans_centers', type=Path, default=Path('results/codebook_expansion/_organized_20260618/03_checkpoints_and_centers/kmeans_1024_centers_fullfeat_sample524k.pt'))
    parser.add_argument('--data_root', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train'))
    parser.add_argument('--output_json', type=Path, default=Path('results/codebook_expansion/_organized_20260618/05_continuous_bypass/base_continuous_eval.json'))
    parser.add_argument('--preview', type=Path, default=Path('results/codebook_expansion/_organized_20260618/05_continuous_bypass/base_continuous_preview.png'))
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--max_images', type=int, default=0)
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

    if args.model_kind == 'base':
        vae, load_info = build_plain_vae(args, args.ckpt, args.old_vocab_size)
    else:
        args.ckpt = args.stage1_ckpt
        vae, load_info = build_stage1_vae(args)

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

    metric_sums = {
        'mse': 0.0,
        'mae': 0.0,
        'psnr': 0.0,
        'ssim': 0.0,
        'orig_grad_mean': 0.0,
        'recon_grad_mean': 0.0,
        'orig_lap_var': 0.0,
        'recon_lap_var': 0.0,
    }
    total_images = 0
    preview_saved = False

    with torch.no_grad():
        for images, _paths in tqdm(loader, desc=f'continuous {args.model_kind} {args.path_type}'):
            images = images.to(device, non_blocking=True)
            recon = continuous_recon(vae, images, args.path_type)
            x01 = (images + 1.0) * 0.5
            recon01 = (recon + 1.0) * 0.5
            diff = recon01 - x01
            batch_mse = diff.square().flatten(1).mean(dim=1)
            batch_mae = diff.abs().flatten(1).mean(dim=1)
            batch_psnr = -10.0 * torch.log10(batch_mse.clamp_min(1e-12))
            batch_ssim = ssim_batch(recon01.float(), x01.float())
            orig_hf = high_frequency_batch(x01.float())
            recon_hf = high_frequency_batch(recon01.float())

            batch_size = images.shape[0]
            metric_sums['mse'] += float(batch_mse.sum().item())
            metric_sums['mae'] += float(batch_mae.sum().item())
            metric_sums['psnr'] += float(batch_psnr.sum().item())
            metric_sums['ssim'] += float(batch_ssim.sum().item())
            metric_sums['orig_grad_mean'] += float(orig_hf['grad_mean'].sum().item())
            metric_sums['recon_grad_mean'] += float(recon_hf['grad_mean'].sum().item())
            metric_sums['orig_lap_var'] += float(orig_hf['lap_var'].sum().item())
            metric_sums['recon_lap_var'] += float(recon_hf['lap_var'].sum().item())
            total_images += batch_size

            if not preview_saved and args.preview_images > 0:
                count = min(args.preview_images, images.shape[0])
                args.preview.parent.mkdir(parents=True, exist_ok=True)
                save_image(torch.cat([x01[:count], recon01[:count]], dim=0), args.preview, nrow=count)
                preview_saved = True

    metrics = {key: value / max(total_images, 1) for key, value in metric_sums.items()}
    metrics['grad_ratio_recon_over_orig'] = metrics['recon_grad_mean'] / max(metrics['orig_grad_mean'], 1e-12)
    metrics['lap_var_ratio_recon_over_orig'] = metrics['recon_lap_var'] / max(metrics['orig_lap_var'], 1e-12)
    report = {
        'model_kind': args.model_kind,
        'path_type': args.path_type,
        'ckpt': str(args.ckpt),
        'data_root': str(args.data_root),
        'num_images': total_images,
        'image_size': args.image_size,
        'batch_size': args.batch_size,
        'load_info': {k: v for k, v in load_info.items() if k != 'checkpoint'},
        'metrics': metrics,
        'preview': str(args.preview) if preview_saved else None,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with args.output_json.open('w') as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
