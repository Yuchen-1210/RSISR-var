import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pyiqa
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

import dist
from models import build_var
from myutils.wavelet_color_fix import adain_color_fix, wavelet_color_fix


def parse_args():
    parser = argparse.ArgumentParser(description='Run VARSR baseline inference and metrics on LoveDA Val.')
    parser.add_argument('--loveda_root', default='LoveDA', help='Path to LoveDA root.')
    parser.add_argument('--split', default='Val', choices=['Train', 'Val', 'Test'])
    parser.add_argument('--out_dir', default='results/loveda_val_varsr_baseline')
    parser.add_argument('--vae_model_path', default='checkpoints/VQVAE.pth')
    parser.add_argument('--var_model_path', default='checkpoints/VARSR.pth')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--depth', type=int, default=24)
    parser.add_argument('--pn', default='1_2_3_4_6_9_13_18_24_32')
    parser.add_argument('--scale', type=int, default=4)
    parser.add_argument('--cfg', type=float, default=7.0)
    parser.add_argument('--top_k', type=int, default=1)
    parser.add_argument('--top_p', type=float, default=0.75)
    parser.add_argument('--tile_size', type=int, default=32, help='Latent tile size. 32 means 512x512 RGB tiles.')
    parser.add_argument('--tile_overlap', type=int, default=8)
    parser.add_argument('--tile_batch_size', type=int, default=9)
    parser.add_argument('--color_fix', default='adain', choices=['none', 'adain', 'wavelet'])
    parser.add_argument('--limit', type=int, default=0, help='Evaluate only the first N images. 0 means all.')
    parser.add_argument('--per_domain_limit', type=int, default=0, help='Sample this many Rural and Urban images. 0 means no per-domain limit.')
    parser.add_argument('--sample_seed', type=int, default=20260430)
    parser.add_argument('--num_shards', type=int, default=1)
    parser.add_argument('--shard_idx', type=int, default=0)
    parser.add_argument('--skip_inference', action='store_true')
    parser.add_argument('--skip_metrics', action='store_true')
    parser.add_argument('--skip_fid', action='store_true')
    return parser.parse_args()


def pil_resampling(name):
    return getattr(Image, 'Resampling', Image).__dict__[name]


BICUBIC = pil_resampling('BICUBIC')
LANCZOS = pil_resampling('LANCZOS')


def discover_images(loveda_root, split):
    root = Path(loveda_root) / split
    paths = []
    for domain in ('Rural', 'Urban'):
        paths.extend(sorted((root / domain / 'images_png').glob('*.png')))
    return paths


def select_images(paths, limit=0, per_domain_limit=0, sample_seed=0):
    if per_domain_limit > 0:
        rng = random.Random(sample_seed)
        selected = []
        for domain in ('Rural', 'Urban'):
            domain_paths = [p for p in paths if p.parents[1].name == domain]
            if len(domain_paths) > per_domain_limit:
                domain_paths = sorted(rng.sample(domain_paths, per_domain_limit))
            selected.extend(domain_paths)
        paths = selected

    if limit:
        paths = paths[:limit]
    return paths


def image_id(path):
    path = Path(path)
    domain = path.parents[1].name
    return f'{domain}_{path.stem}'


def ensure_parent(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def link_or_copy(src, dst):
    src = Path(src).resolve()
    dst = Path(dst)
    ensure_parent(dst)
    if dst.exists():
        return
    try:
        os.symlink(src, dst)
    except OSError:
        Image.open(src).convert('RGB').save(dst)


def save_lr_from_gt(gt_path, lr_path, scale):
    if Path(lr_path).exists():
        return
    ensure_parent(lr_path)
    gt = Image.open(gt_path).convert('RGB')
    lr_size = (max(1, gt.width // scale), max(1, gt.height // scale))
    gt.resize(lr_size, BICUBIC).save(lr_path)


def tensor_to_pil(x):
    x = torch.nan_to_num(x.detach().float().cpu(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
    arr = x.permute(1, 2, 0).numpy()
    arr = (arr * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr)


def gaussian_weights(tile_width, tile_height, channels, device):
    y, x = torch.meshgrid(
        torch.arange(tile_height, device=device, dtype=torch.float32),
        torch.arange(tile_width, device=device, dtype=torch.float32),
        indexing='ij',
    )
    midpoint_x = (tile_width - 1) / 2
    midpoint_y = (tile_height - 1) / 2
    var = 0.01
    weights = torch.exp(-((x - midpoint_x) ** 2) / (tile_width * tile_width * 2 * var))
    weights *= torch.exp(-((y - midpoint_y) ** 2) / (tile_height * tile_height * 2 * var))
    return weights.view(1, 1, tile_height, tile_width).repeat(1, channels, 1, 1)


def tile_starts(length, tile_size, overlap):
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, stride))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def load_model(args, device):
    patch_nums = tuple(map(int, args.pn.replace('-', '_').split('_')))
    vae, var = build_var(
        V=4096,
        Cvae=32,
        ch=160,
        share_quant_resi=4,
        controlnet_depth=args.depth,
        device=device,
        patch_nums=patch_nums,
        control_patch_nums=patch_nums,
        num_classes=2,
        depth=args.depth,
        shared_aln=False,
        attn_l2_norm=True,
        flash_if_available=False,
        fused_if_available=False,
        init_adaln=0.5,
        init_adaln_gamma=1e-5,
        init_head=0.02,
        init_std=-1,
    )
    vae_state = torch.load(args.vae_model_path, map_location='cpu')['trainer']['vae_local']
    vae.load_state_dict(vae_state, strict=True)
    ckpt = torch.load(args.var_model_path, map_location='cpu')
    var.load_state_dict(ckpt['trainer']['var_wo_ddp'], strict=True)
    del vae_state, ckpt
    vae.eval()
    var.eval()
    return vae, var


@torch.inference_mode()
def infer_one(lr_path, gt_path, vae, var, args, device, img_preproc):
    lr_pil = Image.open(lr_path).convert('RGB')
    target_w = max(math.ceil(lr_pil.width / 16) * 16 * args.scale, 512)
    target_h = max(math.ceil(lr_pil.height / 16) * 16 * args.scale, 512)
    lr_cond = lr_pil.resize((target_w, target_h), BICUBIC)
    lr_tensor = img_preproc(lr_cond).unsqueeze(0).mul_(2.0).sub_(1.0).to(device, non_blocking=True)

    latent_h = math.ceil(lr_tensor.shape[2] / 16)
    latent_w = math.ceil(lr_tensor.shape[3] / 16)
    row_starts = tile_starts(latent_h, args.tile_size, args.tile_overlap)
    col_starts = tile_starts(latent_w, args.tile_size, args.tile_overlap)
    coords = [(r, c) for r in row_starts for c in col_starts]

    preds = torch.zeros((1, 32, latent_h, latent_w), device=device)
    contributors = torch.zeros_like(preds)
    weights = gaussian_weights(args.tile_size, args.tile_size, 32, device)

    amp_enabled = device.type == 'cuda'
    for start in range(0, len(coords), args.tile_batch_size):
        batch_coords = coords[start:start + args.tile_batch_size]
        tiles = []
        for row, col in batch_coords:
            tiles.append(lr_tensor[:, :, row * 16:(row + args.tile_size) * 16, col * 16:(col + args.tile_size) * 16])
        tile_batch = torch.cat(tiles, dim=0)
        label_B = torch.zeros(tile_batch.shape[0], dtype=torch.long, device=device)

        with torch.autocast('cuda', enabled=amp_enabled, dtype=torch.float16, cache_enabled=True):
            f_hat_tiles = var.autoregressive_infer_cfg(
                B=tile_batch.shape[0],
                cfg=args.cfg,
                top_k=args.top_k,
                top_p=args.top_p,
                text_hidden=None,
                lr_inp=tile_batch,
                negative_text=None,
                label_B=label_B,
                lr_inp_scale=None,
                tile_flag=True,
                more_smooth=False,
            )

        for i, (row, col) in enumerate(batch_coords):
            preds[:, :, row:row + args.tile_size, col:col + args.tile_size] += f_hat_tiles[i:i + 1].float() * weights
            contributors[:, :, row:row + args.tile_size, col:col + args.tile_size] += weights

    preds /= contributors.clamp_min(1e-8)
    recon = vae.fhat_to_img(preds.float()).add_(1).mul_(0.5)
    sr = tensor_to_pil(recon[0])

    gt = Image.open(gt_path).convert('RGB')
    if sr.size != gt.size:
        sr = sr.resize(gt.size, LANCZOS)

    if args.color_fix == 'adain':
        sr = adain_color_fix(sr, lr_cond.resize(gt.size, BICUBIC))
    elif args.color_fix == 'wavelet':
        sr = wavelet_color_fix(sr, lr_cond.resize(gt.size, BICUBIC))
    return sr


def prepare_iqa_metrics(device):
    return {
        'psnr': pyiqa.create_metric('psnr', device=device),
        'ssim': pyiqa.create_metric('ssim', device=device),
        'lpips': pyiqa.create_metric('lpips', device=device),
        'dists': pyiqa.create_metric('dists', device=device),
        'niqe': pyiqa.create_metric('niqe', device=device),
        'brisque': pyiqa.create_metric('brisque', device=device),
        'clipiqa+': pyiqa.create_metric('clipiqa+', device=device),
    }


def metric_value(x):
    if hasattr(x, 'detach'):
        x = x.detach().float().mean().cpu().item()
    return float(x)


def safe_metric(name, fn, *args):
    try:
        return metric_value(fn(*args))
    except Exception as exc:
        print(f'[metrics] {name} failed for {args[0]}: {exc}')
        return float('nan')


def compute_metrics(records, gt_dir, sr_dir, out_dir, device, skip_fid=False):
    metrics = prepare_iqa_metrics(device)
    rows = []
    img_preproc = transforms.ToTensor()

    for record in tqdm(records, desc='metrics'):
        gt_path = record['gt']
        sr_path = record['sr']
        gt = img_preproc(Image.open(gt_path).convert('RGB')).unsqueeze(0).to(device)
        sr = img_preproc(Image.open(sr_path).convert('RGB')).unsqueeze(0).to(device)
        row = dict(record)
        row['psnr'] = safe_metric('psnr', metrics['psnr'], sr, gt)
        row['ssim'] = safe_metric('ssim', metrics['ssim'], sr, gt)
        row['lpips'] = safe_metric('lpips', metrics['lpips'], sr_path, gt_path)
        row['dists'] = safe_metric('dists', metrics['dists'], sr_path, gt_path)
        row['niqe'] = safe_metric('niqe', metrics['niqe'], sr_path)
        row['brisque'] = safe_metric('brisque', metrics['brisque'], sr_path)
        row['clipiqa+'] = safe_metric('clipiqa+', metrics['clipiqa+'], sr_path)
        rows.append(row)

    mean = lambda key: float(np.nanmean([row[key] for row in rows]))
    metric_keys = {
        'PSNR↑': 'psnr',
        'SSIM↑': 'ssim',
        'LPIPS↓': 'lpips',
        'DISTS↓': 'dists',
        'NIQE↓': 'niqe',
        'BRISQUE↓': 'brisque',
        'CLIP-IQA+↑': 'clipiqa+',
    }
    summary = {
        'num_images': len(rows),
        **{display: mean(key) for display, key in metric_keys.items()},
    }
    domain_summary = {}
    for domain in ('Rural', 'Urban'):
        domain_rows = [row for row in rows if row['domain'] == domain]
        if not domain_rows:
            continue
        domain_summary[domain] = {
            'num_images': len(domain_rows),
            **{
                display: float(np.nanmean([row[key] for row in domain_rows]))
                for display, key in metric_keys.items()
            },
        }
    summary['by_domain'] = domain_summary

    if not skip_fid:
        fid_metric = pyiqa.create_metric('fid', device=device)
        summary['FID↓'] = metric_value(fid_metric(str(gt_dir), str(sr_dir)))

    csv_path = Path(out_dir) / 'metrics_per_image.csv'
    json_path = Path(out_dir) / 'metrics_summary.json'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(json_path, 'w') as f:
        json.dump(summary, f, indent=2)
        f.write('\n')
    return summary, csv_path, json_path


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    gt_dir = out_dir / 'gt'
    lr_dir = out_dir / f'lr_x{args.scale}_bicubic'
    sr_dir = out_dir / 'varsr'
    for path in (gt_dir, lr_dir, sr_dir):
        path.mkdir(parents=True, exist_ok=True)

    paths = select_images(
        discover_images(args.loveda_root, args.split),
        limit=args.limit,
        per_domain_limit=args.per_domain_limit,
        sample_seed=args.sample_seed,
    )
    if args.num_shards < 1:
        raise ValueError('--num_shards must be >= 1')
    if not 0 <= args.shard_idx < args.num_shards:
        raise ValueError('--shard_idx must satisfy 0 <= shard_idx < num_shards')
    paths = paths[args.shard_idx::args.num_shards]
    if not paths:
        raise RuntimeError(f'No images found in {Path(args.loveda_root) / args.split}')

    records = []
    for gt_path in paths:
        name = image_id(gt_path)
        gt_link = gt_dir / f'{name}.png'
        lr_path = lr_dir / f'{name}.png'
        sr_path = sr_dir / f'{name}.png'
        link_or_copy(gt_path, gt_link)
        save_lr_from_gt(gt_path, lr_path, args.scale)
        records.append({
            'domain': Path(gt_path).parents[1].name,
            'name': Path(gt_path).name,
            'gt': str(gt_link),
            'lr': str(lr_path),
            'sr': str(sr_path),
        })

    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith('cuda') else 'cpu')
    if device.type == 'cuda':
        dist.set_gpu_id(device.index or 0)
        torch.backends.cudnn.benchmark = True

    if not args.skip_inference:
        img_preproc = transforms.ToTensor()
        vae, var = load_model(args, device)
        start_time = time.time()
        for record in tqdm(records, desc='inference'):
            if Path(record['sr']).exists():
                continue
            sr = infer_one(record['lr'], record['gt'], vae, var, args, device, img_preproc)
            sr.save(record['sr'])
        print(f'[inference] finished in {(time.time() - start_time) / 60:.2f} min')

    if not args.skip_metrics:
        summary, csv_path, json_path = compute_metrics(records, gt_dir, sr_dir, out_dir, device, skip_fid=args.skip_fid)
        print(json.dumps(summary, indent=2))
        print(f'[metrics] per-image: {csv_path}')
        print(f'[metrics] summary: {json_path}')


if __name__ == '__main__':
    main()
