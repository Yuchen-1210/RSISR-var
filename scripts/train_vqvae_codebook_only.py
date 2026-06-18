#!/usr/bin/env python3
import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
allowed_devices = {'0', '1', '2'}
requested_devices = {item.strip() for item in visible_devices.split(',') if item.strip()}
if requested_devices and not requested_devices.issubset(allowed_devices):
    raise RuntimeError(f'Only GPU 0, 1, and 2 are allowed, got CUDA_VISIBLE_DEVICES={visible_devices!r}')
os.environ['CUDA_VISIBLE_DEVICES'] = visible_devices or '0'

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / 'scripts'
for path in (REPO_ROOT, SCRIPTS_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from models import VQVAE
from train_vqvae_codebook_decoder_lora import (
    SobelGradientLoss,
    HighPassLoss,
    LaplacianLoss,
    RemoteImageDataset,
    build_fixed_preview_batch,
    build_perceptual_loss,
    compute_stage1_loss,
    denorm,
    discover_images,
    load_or_create_fixed_preview_paths,
    loss_dict_to_log_values,
    parse_patch_nums,
)

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None


def load_state_payload(path: Path):
    checkpoint = torch.load(path, map_location='cpu')
    return checkpoint, checkpoint.get('trainer', {}).get('vae_local', checkpoint)


def build_vae(args) -> Tuple[VQVAE, Dict[str, object]]:
    vae = VQVAE(
        vocab_size=args.vocab_size,
        z_channels=args.z_channels,
        ch=args.ch,
        test_mode=True,
        share_quant_resi=args.share_quant_resi,
        v_patch_nums=parse_patch_nums(args.patch_nums),
    )
    checkpoint, state_dict = load_state_payload(args.vae_ckpt)
    ret = vae.load_state_dict(state_dict, strict=True)
    return vae, {
        'checkpoint': str(args.vae_ckpt),
        'loaded_strict': True,
        'missing': list(ret.missing_keys),
        'unexpected': list(ret.unexpected_keys),
        'source_global_step': checkpoint.get('global_step'),
        'source_epoch': checkpoint.get('epoch'),
    }


def prepare_codebook_only_training(vae: VQVAE, old_vocab_size: int) -> Dict[str, object]:
    for param in vae.parameters():
        param.requires_grad_(False)
    vae.quantize.freeze_codebook_prefix(old_vocab_size)
    trainable = [(name, param) for name, param in vae.named_parameters() if param.requires_grad]
    return {
        'old_vocab_size': old_vocab_size,
        'new_vocab_size': int(vae.quantize.embedding.weight.shape[0]),
        'trainable_parameters': [name for name, _ in trainable],
        'num_trainable_parameters': int(sum(param.numel() for _, param in trainable)),
    }


def restore_frozen_codebook_prefix(vae: VQVAE):
    vae.quantize.restore_frozen_codebook_prefix()


def quantize_with_codebook_recon_grad(vae: VQVAE, f_BChw: torch.Tensor):
    quantize = vae.quantize
    if f_BChw.dtype != torch.float32:
        f_BChw = f_BChw.float()

    B, C, H, W = f_BChw.shape
    f_target = f_BChw.detach()
    f_rest = f_target.clone()
    f_hat = torch.zeros_like(f_target)
    vocab_size = int(quantize.embedding.weight.shape[0])
    scale_counts = torch.zeros(len(quantize.v_patch_nums), vocab_size, dtype=torch.long, device=f_BChw.device)
    codebook_loss = f_BChw.new_zeros(())
    commitment_loss = f_BChw.new_zeros(())
    SN = len(quantize.v_patch_nums)

    for si, pn in enumerate(quantize.v_patch_nums):
        with torch.no_grad():
            if si != SN - 1:
                rest_NC = F.interpolate(f_rest, size=(pn, pn), mode='area').permute(0, 2, 3, 1).reshape(-1, C)
            else:
                rest_NC = f_rest.permute(0, 2, 3, 1).reshape(-1, C)

            embedding_weight = quantize.embedding.weight.detach()
            if quantize.using_znorm:
                rest_NC = F.normalize(rest_NC, dim=-1)
                idx_N = torch.argmax(rest_NC @ F.normalize(embedding_weight.T, dim=0), dim=1)
            else:
                d_no_grad = torch.sum(rest_NC.square(), dim=1, keepdim=True) + torch.sum(
                    embedding_weight.square(), dim=1, keepdim=False
                )
                d_no_grad.addmm_(rest_NC, embedding_weight.T, alpha=-2, beta=1)
                idx_N = torch.argmin(d_no_grad, dim=1)
            scale_counts[si].add_(idx_N.bincount(minlength=vocab_size).to(scale_counts.dtype))

        idx_Bhw = idx_N.view(B, pn, pn)
        h_BChw = quantize.embedding(idx_Bhw).permute(0, 3, 1, 2).contiguous()
        if si != SN - 1:
            h_BChw = F.interpolate(h_BChw, size=(H, W), mode='bicubic').contiguous()
        h_BChw = quantize.quant_resi[si / (SN - 1)](h_BChw)
        f_hat = f_hat + h_BChw
        f_rest = f_rest - h_BChw.detach()

        codebook_loss = codebook_loss + F.mse_loss(f_hat, f_target)
        commitment_loss = commitment_loss + F.mse_loss(f_hat.detach(), f_target).mul(quantize.beta)

    codebook_loss = codebook_loss / SN
    commitment_loss = commitment_loss / SN
    vq_loss = codebook_loss + commitment_loss
    return f_hat, vq_loss, {
        'scale_counts': scale_counts,
        'codebook_loss': codebook_loss,
        'commitment_loss': commitment_loss,
    }


def forward_codebook_only(vae: VQVAE, images: torch.Tensor):
    with torch.no_grad():
        f_BChw = vae.quant_conv(vae.encoder(images))
    f_hat, vq_loss, aux = quantize_with_codebook_recon_grad(vae, f_BChw)
    recon = vae.decoder(vae.post_quant_conv(f_hat)).clamp(-1, 1)
    return recon, vq_loss, aux


@torch.no_grad()
def render_preview_grid(vae: VQVAE, fixed_preview_batch: torch.Tensor) -> torch.Tensor:
    was_training = vae.training
    vae.eval()
    recon, _usages, _vq_loss = vae(fixed_preview_batch)
    if was_training:
        vae.eval()
    return torch.cat([fixed_preview_batch, recon], dim=0)


def usage_log_values(scale_counts: torch.Tensor, old_vocab_size: int) -> Dict[str, float]:
    counts = scale_counts.detach().sum(dim=0).float()
    total = counts.sum().clamp_min(1.0)
    new_counts = counts[old_vocab_size:]
    return {
        'new_hit_rate': float((new_counts.sum() / total).item()),
        'active_new_codes': int((new_counts > 0).sum().item()),
        'active_total_codes': int((counts > 0).sum().item()),
    }


def save_checkpoint(path: Path, vae: VQVAE, optimizer, args, setup_report, global_step: int, epoch: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    restore_frozen_codebook_prefix(vae)
    torch.save({
        'epoch': epoch,
        'global_step': global_step,
        'trainer': {'vae_local': vae.state_dict()},
        'optimizer': optimizer.state_dict(),
        'codebook_only_report': setup_report,
        'args': vars(args),
    }, path)


def main():
    parser = argparse.ArgumentParser(description='Train only the expanded VQ-VAE codebook rows from a 5120-code checkpoint.')
    parser.add_argument('--data_root', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train'))
    parser.add_argument(
        '--vae_ckpt',
        type=Path,
        default=Path('results/codebook_expansion/_organized_20260618/06_codebook_init_diagnostics/C2_residual_frest_scale_matched/VQVAE_codebook_5120_loveda_residual_frest_scale_matched.pth'),
    )
    parser.add_argument('--output_dir', type=Path, default=Path('results/codebook_expansion/c2_codebook_only_l1_sobel_vgg'))
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--amp', choices=('none', 'fp16', 'bf16'), default='fp16')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--patch_nums', type=str, default='1_2_3_4_6_9_13_18_24_32')
    parser.add_argument('--vocab_size', type=int, default=5120)
    parser.add_argument('--old_vocab_size', type=int, default=4096)
    parser.add_argument('--z_channels', type=int, default=32)
    parser.add_argument('--ch', type=int, default=160)
    parser.add_argument('--share_quant_resi', type=int, default=4)
    parser.add_argument('--mse_weight', type=float, default=0.0)
    parser.add_argument('--l1_weight', type=float, default=1.0)
    parser.add_argument('--sobel_weight', type=float, default=0.5)
    parser.add_argument('--laplacian_weight', type=float, default=0.0)
    parser.add_argument('--highpass_weight', type=float, default=0.0)
    parser.add_argument('--highpass_kernel_size', type=int, default=9)
    parser.add_argument('--perceptual_weight', type=float, default=0.1)
    parser.add_argument('--perceptual_type', choices=('vgg16', 'none'), default='vgg16')
    parser.add_argument('--perceptual_layers', type=str, default='3_8_15')
    parser.add_argument('--perceptual_layer_weights', type=str, default='1_1_1')
    parser.add_argument('--perceptual_resize', type=int, default=224)
    parser.add_argument('--teacher_recon_weight', type=float, default=0.0)
    parser.add_argument('--teacher_sobel_weight', type=float, default=0.0)
    parser.add_argument('--teacher_laplacian_weight', type=float, default=0.0)
    parser.add_argument('--teacher_highpass_weight', type=float, default=0.0)
    parser.add_argument('--vq_weight', type=float, default=1.0)
    parser.add_argument('--random_crop', action='store_true')
    parser.add_argument('--no_random_flip', action='store_true')
    parser.add_argument('--no_tensorboard', action='store_true')
    parser.add_argument('--max_images', type=int, default=0)
    parser.add_argument('--log_every', type=int, default=20)
    parser.add_argument('--save_every', type=int, default=500)
    parser.add_argument('--preview_every', type=int, default=250)
    parser.add_argument('--preview_images', type=int, default=4)
    parser.add_argument('--preview_source', choices=('fixed',), default='fixed')
    parser.add_argument('--preview_manifest', type=Path, default=Path('results/codebook_expansion/_organized_20260618/fixed_preview_images.json'))
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    image_paths = discover_images(args.data_root)
    if args.max_images > 0:
        image_paths = image_paths[:args.max_images]
    if not image_paths:
        raise FileNotFoundError(f'no images found under {args.data_root}')

    dataset = RemoteImageDataset(
        image_paths,
        image_size=args.image_size,
        random_crop=args.random_crop,
        random_flip=not args.no_random_flip,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    vae, load_info = build_vae(args)
    setup_report = prepare_codebook_only_training(vae, args.old_vocab_size)
    trainable = [(name, param) for name, param in vae.named_parameters() if param.requires_grad]
    if [name for name, _ in trainable] != ['quantize.embedding.weight']:
        raise RuntimeError(f'codebook-only training expected only quantize.embedding.weight trainable, got {[name for name, _ in trainable]}')

    vae.to(device).eval()
    optimizer = torch.optim.AdamW([param for _, param in trainable], lr=args.lr, weight_decay=args.weight_decay)
    sobel_loss_fn = SobelGradientLoss().to(device) if args.sobel_weight > 0 else None
    perceptual_loss_fn = build_perceptual_loss(args, device)
    laplacian_loss_fn = LaplacianLoss().to(device) if args.laplacian_weight > 0 else None
    highpass_loss_fn = HighPassLoss(args.highpass_kernel_size).to(device) if args.highpass_weight > 0 else None

    args.output_dir.mkdir(parents=True, exist_ok=True)
    preview_dir = args.output_dir / 'previews'
    preview_dir.mkdir(parents=True, exist_ok=True)
    fixed_preview_paths = load_or_create_fixed_preview_paths(args, image_paths)
    fixed_preview_batch = build_fixed_preview_batch(fixed_preview_paths, args.image_size, device)
    if fixed_preview_batch is None:
        raise RuntimeError('codebook-only experiment requires fixed preview images')
    save_image(denorm(fixed_preview_batch), args.output_dir / 'fixed_preview_originals.png', nrow=len(fixed_preview_paths))
    initial_grid = render_preview_grid(vae, fixed_preview_batch)
    save_image(denorm(initial_grid), args.output_dir / 'initial_preview.png', nrow=fixed_preview_batch.shape[0])

    writer = None
    if not args.no_tensorboard:
        if SummaryWriter is None:
            print('TensorBoard is unavailable; continuing without event logging.')
        else:
            writer = SummaryWriter(log_dir=str(args.output_dir / 'tensorboard'))

    with (args.output_dir / 'codebook_only_setup.json').open('w') as handle:
        json.dump({
            'load_info': load_info,
            'setup_report': setup_report,
            'loss_config': {
                'mse_weight': args.mse_weight,
                'l1_weight': args.l1_weight,
                'sobel_weight': args.sobel_weight,
                'laplacian_weight': args.laplacian_weight,
                'highpass_weight': args.highpass_weight,
                'highpass_kernel_size': args.highpass_kernel_size,
                'perceptual_weight': args.perceptual_weight,
                'perceptual_type': args.perceptual_type,
                'perceptual_layers': args.perceptual_layers,
                'perceptual_layer_weights': args.perceptual_layer_weights,
                'perceptual_resize': args.perceptual_resize,
                'teacher_recon_weight': args.teacher_recon_weight,
                'teacher_sobel_weight': args.teacher_sobel_weight,
                'teacher_laplacian_weight': args.teacher_laplacian_weight,
                'teacher_highpass_weight': args.teacher_highpass_weight,
                'vq_weight': args.vq_weight,
                'reconstruction_gradient_path': 'selected_codebook_embeddings_only',
            },
            'preview_image_paths': [str(path) for path in fixed_preview_paths],
            'args': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        }, handle, indent=2)

    loss_log_path = args.output_dir / 'loss_log.jsonl'
    use_amp = args.amp != 'none' and device.type == 'cuda'
    amp_dtype = torch.float16 if args.amp == 'fp16' else torch.bfloat16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and args.amp == 'fp16')
    global_step = 0
    start_time = time.time()

    for epoch in range(args.epochs):
        pbar = tqdm(loader, desc=f'codebook-only epoch {epoch + 1}/{args.epochs}')
        for images, _paths in pbar:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            amp_context = torch.autocast(device_type='cuda', dtype=amp_dtype) if use_amp else nullcontext()
            with amp_context:
                recon, vq_loss, aux = forward_codebook_only(vae, images)
                loss, loss_dict = compute_stage1_loss(
                    recon=recon,
                    target=images,
                    vq_loss=vq_loss,
                    args=args,
                    sobel_loss_fn=sobel_loss_fn,
                    perceptual_loss_fn=perceptual_loss_fn,
                    laplacian_loss_fn=laplacian_loss_fn,
                    highpass_loss_fn=highpass_loss_fn,
                )
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([param for _, param in trainable], args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            restore_frozen_codebook_prefix(vae)

            global_step += 1
            if args.log_every > 0 and global_step % args.log_every == 0:
                log_values = loss_dict_to_log_values(loss_dict, {'distributed': False})
                log_values.update({
                    'codebook_loss': float(aux['codebook_loss'].detach().float().item()),
                    'commitment_loss': float(aux['commitment_loss'].detach().float().item()),
                })
                log_values.update(usage_log_values(aux['scale_counts'], args.old_vocab_size))
                pbar.set_postfix({
                    'loss': f'{log_values["total_loss"]:.4f}',
                    'l1': f'{log_values["l1_loss"]:.4f}',
                    'sobel': f'{log_values["sobel_loss"]:.4f}',
                    'perc': f'{log_values["perceptual_loss"]:.4f}',
                    'lap': f'{log_values["laplacian_loss"]:.4f}',
                    'hp': f'{log_values["highpass_loss"]:.4f}',
                    'vq': f'{log_values["vq_loss"]:.4f}',
                    'new': f'{100.0 * log_values["new_hit_rate"]:.1f}%',
                })
                with loss_log_path.open('a') as handle:
                    handle.write(json.dumps({'step': global_step, 'epoch': epoch, **log_values}) + '\n')
                if writer is not None:
                    for key, value in log_values.items():
                        writer.add_scalar(f'train/{key}', value, global_step)

            if args.preview_every > 0 and global_step % args.preview_every == 0:
                grid = render_preview_grid(vae, fixed_preview_batch)
                save_image(denorm(grid), preview_dir / f'step_{global_step:07d}.png', nrow=fixed_preview_batch.shape[0])

            if args.save_every > 0 and global_step % args.save_every == 0:
                save_checkpoint(args.output_dir / 'codebook-only-last.pth', vae, optimizer, args, setup_report, global_step, epoch)

    save_checkpoint(args.output_dir / 'codebook-only-last.pth', vae, optimizer, args, setup_report, global_step, args.epochs)
    grid = render_preview_grid(vae, fixed_preview_batch)
    save_image(denorm(grid), args.output_dir / 'final_preview.png', nrow=fixed_preview_batch.shape[0])
    if writer is not None:
        writer.close()
    elapsed = (time.time() - start_time) / 3600.0
    print(f'finished codebook-only training: steps={global_step}, elapsed_hours={elapsed:.2f}, ckpt={args.output_dir / "codebook-only-last.pth"}')


if __name__ == '__main__':
    main()
