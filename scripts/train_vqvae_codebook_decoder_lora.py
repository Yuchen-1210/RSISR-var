#!/usr/bin/env python3
import argparse
import json
import os
import time
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

visible_devices = os.environ.get('CUDA_VISIBLE_DEVICES', '0,1')
allowed_devices = {'0', '1', '2'}
requested_devices = {item.strip() for item in visible_devices.split(',') if item.strip()}
if requested_devices and not requested_devices.issubset(allowed_devices):
    raise RuntimeError(f'Only GPU 0, 1, and 2 are allowed, got CUDA_VISIBLE_DEVICES={visible_devices!r}')
os.environ['CUDA_VISIBLE_DEVICES'] = visible_devices or '0,1'
# This machine has repeatedly hit NCCL hangs on local 0/1 DDP runs. Keep these
# overridable via the shell, but default to the stable path for this experiment.
os.environ.setdefault('NCCL_P2P_DISABLE', '1')
os.environ.setdefault('NCCL_IB_DISABLE', '1')
os.environ.setdefault('TORCH_NCCL_ASYNC_ERROR_HANDLING', '1')
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from torchvision import transforms
from torchvision.models import VGG16_Weights, vgg16
from torchvision.transforms import InterpolationMode
from torchvision.utils import save_image
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    SummaryWriter = None

from models import VQVAE
import dist as varsr_dist

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def parse_patch_nums(value: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in value.replace('-', '_').split('_') if x)


def parse_int_tuple(value: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in value.replace('-', '_').split('_') if x)


def parse_float_tuple(value: str) -> Tuple[float, ...]:
    return tuple(float(x) for x in value.replace('-', '_').split('_') if x)


def parse_pattern_list(value: str) -> Tuple[str, ...]:
    if not value:
        return ()
    normalized = value.replace(';', ',').replace('|', ',')
    return tuple(item.strip() for item in normalized.split(',') if item.strip())


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, (nn.DataParallel, DDP)) else model


def freeze_encoder(model: nn.Module):
    unwrap_model(model).freeze_encoder()


def set_decoder_lora_trainable(model: nn.Module, trainable: bool):
    for name, param in unwrap_model(model).decoder.named_parameters():
        if 'lora_' in name:
            param.requires_grad_(trainable)


def set_encoder_lora_trainable(model: nn.Module, trainable: bool):
    for name, param in unwrap_model(model).encoder.named_parameters():
        if 'lora_' in name:
            param.requires_grad_(trainable)


def set_quant_resi_trainable(model: nn.Module, trainable: bool):
    for param in unwrap_model(model).quantize.quant_resi.parameters():
        param.requires_grad_(trainable)


def set_post_quant_conv_trainable(model: nn.Module, trainable: bool):
    for param in unwrap_model(model).post_quant_conv.parameters():
        param.requires_grad_(trainable)


def restore_frozen_codebook_prefix(model: nn.Module):
    unwrap_model(model).restore_frozen_codebook_prefix()


def parse_lora_parts(value: str) -> Tuple[str, ...]:
    if value == 'decoder':
        return ('decoder',)
    if value == 'encoder_decoder':
        return ('encoder', 'decoder')
    raise ValueError(f'unsupported lora_parts={value!r}')


def maybe_wrap_data_parallel(model: nn.Module, args, device: torch.device) -> Tuple[nn.Module, List[int]]:
    if device.type != 'cuda' or args.multi_gpu != 'data_parallel':
        return model, []
    visible_count = torch.cuda.device_count()
    requested_ids = list(parse_int_tuple(args.data_parallel_device_ids))
    usable_ids = [idx for idx in requested_ids if 0 <= idx < visible_count]
    if args.multi_gpu == 'auto' and len(usable_ids) < 2:
        return model, []
    if len(usable_ids) < 2:
        raise RuntimeError(
            f'DataParallel requires at least 2 visible CUDA devices, got visible_count={visible_count}, '
            f'requested={requested_ids}. Check CUDA_VISIBLE_DEVICES.'
        )
    primary = device.index if device.index is not None else usable_ids[0]
    if primary not in usable_ids:
        usable_ids = [primary] + usable_ids
    return nn.DataParallel(model, device_ids=usable_ids, output_device=primary), usable_ids


def setup_distributed(args) -> Dict[str, object]:
    env_world_size = int(os.environ.get('WORLD_SIZE', '1'))
    use_ddp = args.multi_gpu == 'ddp' or (args.multi_gpu == 'auto' and env_world_size > 1)
    if args.multi_gpu == 'ddp' and env_world_size <= 1:
        raise RuntimeError('DDP requires torchrun. Use torchrun --nproc_per_node=2 or set --multi_gpu none.')
    if use_ddp:
        if not torch.cuda.is_available():
            raise RuntimeError('DDP requires CUDA devices.')
        varsr_dist.initialize(backend=args.dist_backend, timeout=args.dist_timeout_minutes)
        local_rank = varsr_dist.get_local_rank()
        device = torch.device('cuda', local_rank)
        return {
            'distributed': True,
            'rank': varsr_dist.get_rank(),
            'local_rank': local_rank,
            'world_size': varsr_dist.get_world_size(),
            'device': device,
            'is_main': varsr_dist.is_master(),
        }

    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    return {
        'distributed': False,
        'rank': 0,
        'local_rank': device.index if device.index is not None else 0,
        'world_size': 1,
        'device': device,
        'is_main': True,
    }


def maybe_wrap_ddp(model: nn.Module, args, dist_info: Dict[str, object]) -> nn.Module:
    if not dist_info['distributed']:
        return model
    local_rank = int(dist_info['local_rank'])
    return DDP(
        model,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
        find_unused_parameters=args.ddp_find_unused_parameters,
    )


def discover_images(root: Path) -> List[Path]:
    preferred = sorted(p for p in root.glob('*/images_png/*') if p.suffix.lower() in IMG_EXTENSIONS)
    if preferred:
        return preferred
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS)


class RemoteImageDataset(Dataset):
    def __init__(self, image_paths: Sequence[Path], image_size: int, random_crop: bool, random_flip: bool):
        self.image_paths = list(image_paths)
        self.image_size = image_size
        self.random_crop = random_crop
        self.random_flip = transforms.RandomHorizontalFlip(p=0.5) if random_flip else None
        self.resize_square = transforms.Resize((image_size, image_size), interpolation=InterpolationMode.LANCZOS)
        self.resize_short = transforms.Resize(image_size, interpolation=InterpolationMode.LANCZOS)
        self.center_crop = transforms.CenterCrop(image_size)
        self.random_crop_transform = transforms.RandomCrop(image_size)
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        path = self.image_paths[index]
        with Image.open(path) as image:
            image = image.convert('RGB')
            if min(image.size) < self.image_size:
                image = self.resize_square(image)
            elif self.random_crop:
                image = self.random_crop_transform(image)
            else:
                image = self.center_crop(self.resize_short(image))
            if self.random_flip is not None:
                image = self.random_flip(image)
            tensor = self.to_tensor(image) * 2.0 - 1.0
        return tensor, str(path)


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
    return vae


def continuous_preserve_enabled(args) -> bool:
    return any(
        weight > 0
        for weight in (
            args.continuous_preserve_l1_weight,
            args.continuous_preserve_sobel_weight,
            args.continuous_preserve_highpass_weight,
        )
    )


def teacher_loss_enabled(args) -> bool:
    return any(
        weight > 0
        for weight in (
            args.teacher_recon_weight,
            args.teacher_lowpass_weight,
            args.teacher_sobel_weight,
            args.teacher_laplacian_weight,
            args.teacher_highpass_weight,
        )
    )


def delta_teacher_loss_enabled(args) -> bool:
    return args.delta_teacher_source != 'none' and any(
        weight > 0
        for weight in (
            args.delta_l1_weight,
            args.delta_sobel_weight,
            args.delta_laplacian_weight,
            args.delta_highpass_weight,
            args.delta_local_contrast_weight,
            args.delta_fft_highfreq_weight,
            args.delta_magnitude_weight,
        )
    )


def resolve_continuous_preserve_teacher_source(args) -> str:
    source = args.continuous_preserve_teacher_source
    return args.teacher_source if source == 'same_as_teacher' else source


def build_teacher_vae(args, device: torch.device, teacher_source: str) -> VQVAE:
    teacher = load_vae(args)
    if teacher_source in {'expanded_quantized', 'expanded_continuous_quant_conv_post'}:
        centers_payload = torch.load(args.kmeans_centers, map_location='cpu')
        if torch.is_tensor(centers_payload):
            centers = centers_payload
        elif isinstance(centers_payload, dict):
            for key in ('centers', 'cluster_centers', 'cluster_centers_', 'kmeans_centers', 'codebook_centers'):
                centers = centers_payload.get(key)
                if torch.is_tensor(centers):
                    break
            else:
                raise KeyError(f'could not find codebook centers tensor in {args.kmeans_centers}')
        else:
            raise TypeError(f'unsupported centers payload type: {type(centers_payload)!r}')
        teacher.expand_codebook(centers, freeze_old=True)
    teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad_(False)
    return teacher


def teacher_reconstruct(teacher: VQVAE, images: torch.Tensor, teacher_source: str) -> torch.Tensor:
    if teacher_source == 'expanded_quantized':
        recon, _teacher_usages, _teacher_vq_loss = teacher(images)
        return recon
    if teacher_source in {'base_continuous_quant_conv_post', 'expanded_continuous_quant_conv_post'}:
        f = teacher.quant_conv(teacher.encoder(images))
        return teacher.decoder(teacher.post_quant_conv(f))
    raise ValueError(f'unsupported teacher_source: {teacher_source}')


def student_continuous_reconstruct(vae: nn.Module, images: torch.Tensor) -> torch.Tensor:
    model = unwrap_model(vae)
    f = model.quant_conv(model.encoder(images))
    return model.decoder(model.post_quant_conv(f))


def gaussian_kernel(channels: int, kernel_size: int, sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(kernel_size, device=device, dtype=dtype) - kernel_size // 2
    kernel_1d = torch.exp(-(coords.square()) / (2 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    return kernel_2d.expand(channels, 1, kernel_size, kernel_size).contiguous()


def apply_unsharp_minus_one_to_one(x: torch.Tensor, strength: float, kernel_size: int) -> torch.Tensor:
    if strength == 0.0:
        return x
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f'teacher_unsharp_kernel_size must be odd and >= 3, got {kernel_size}')
    x01 = (x + 1.0) * 0.5
    sigma = max(kernel_size / 6.0, 0.1)
    weight = gaussian_kernel(x01.shape[1], kernel_size, sigma, x01.device, x01.dtype)
    blur = F.conv2d(x01, weight, padding=kernel_size // 2, groups=x01.shape[1])
    sharpened = (x01 + strength * (x01 - blur)).clamp(0.0, 1.0)
    return sharpened * 2.0 - 1.0


def denorm(x: torch.Tensor) -> torch.Tensor:
    return (x.detach().float().clamp(-1, 1) + 1.0) * 0.5


def load_eval_image(path: Path, image_size: int) -> torch.Tensor:
    resize_square = transforms.Resize((image_size, image_size), interpolation=InterpolationMode.LANCZOS)
    resize_short = transforms.Resize(image_size, interpolation=InterpolationMode.LANCZOS)
    center_crop = transforms.CenterCrop(image_size)
    to_tensor = transforms.ToTensor()
    with Image.open(path) as image:
        image = image.convert('RGB')
        if min(image.size) < image_size:
            image = resize_square(image)
        else:
            image = center_crop(resize_short(image))
        return to_tensor(image) * 2.0 - 1.0


def evenly_spaced_indices(num_items: int, count: int) -> List[int]:
    if count <= 0 or num_items <= 0:
        return []
    count = min(count, num_items)
    if count == 1:
        return [num_items // 2]
    indices = [round(i * (num_items - 1) / (count - 1)) for i in range(count)]
    deduped = []
    seen = set()
    for index in indices:
        if index in seen:
            for candidate in range(num_items):
                if candidate not in seen:
                    index = candidate
                    break
        seen.add(index)
        deduped.append(index)
    return deduped


def load_or_create_fixed_preview_paths(args, image_paths: Sequence[Path]) -> List[Path]:
    if args.preview_images <= 0 or args.preview_source != 'fixed':
        return []
    manifest = args.preview_manifest
    if manifest.is_file():
        with manifest.open() as handle:
            payload = json.load(handle)
        raw_paths = payload.get('preview_paths', payload if isinstance(payload, list) else [])
        preview_paths = [Path(path) for path in raw_paths[:args.preview_images]]
        missing = [str(path) for path in preview_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f'fixed preview manifest contains missing files: {missing[:5]}')
        return preview_paths

    indices = evenly_spaced_indices(len(image_paths), args.preview_images)
    preview_paths = [image_paths[index] for index in indices]
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open('w') as handle:
        json.dump({
            'data_root': str(args.data_root),
            'image_size': args.image_size,
            'selection': 'evenly_spaced_sorted_paths',
            'indices': indices,
            'preview_paths': [str(path) for path in preview_paths],
        }, handle, indent=2)
    return preview_paths


def build_fixed_preview_batch(preview_paths: Sequence[Path], image_size: int, device: torch.device) -> Optional[torch.Tensor]:
    if not preview_paths:
        return None
    batch = torch.stack([load_eval_image(path, image_size) for path in preview_paths], dim=0)
    return batch.to(device, non_blocking=True)


@torch.no_grad()
def render_preview_grid(
    vae: VQVAE,
    images: torch.Tensor,
    recon: torch.Tensor,
    fixed_preview_batch: Optional[torch.Tensor],
    preview_images: int,
    freeze_encoder_after_preview: bool = True,
) -> torch.Tensor:
    if fixed_preview_batch is None:
        count = min(preview_images, images.shape[0])
        return torch.cat([images[:count], recon[:count]], dim=0)

    was_training = vae.training
    vae.eval()
    preview_recon, _usages, _vq_loss = vae(fixed_preview_batch)
    if was_training:
        vae.train()
        if freeze_encoder_after_preview:
            freeze_encoder(vae)
    return torch.cat([fixed_preview_batch, preview_recon], dim=0)


class SobelGradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor(
            [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3) / 4.0
        sobel_y = torch.tensor(
            [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3) / 4.0
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred01 = (pred.float() + 1.0) * 0.5
        target01 = (target.float() + 1.0) * 0.5
        channels = pred01.shape[1]
        weight_x = self.sobel_x.repeat(channels, 1, 1, 1)
        weight_y = self.sobel_y.repeat(channels, 1, 1, 1)
        pred_pad = F.pad(pred01, (1, 1, 1, 1), mode='reflect')
        target_pad = F.pad(target01, (1, 1, 1, 1), mode='reflect')
        pred_gx = F.conv2d(pred_pad, weight_x, groups=channels)
        pred_gy = F.conv2d(pred_pad, weight_y, groups=channels)
        target_gx = F.conv2d(target_pad, weight_x, groups=channels)
        target_gy = F.conv2d(target_pad, weight_y, groups=channels)
        return F.l1_loss(pred_gx, target_gx) + F.l1_loss(pred_gy, target_gy)


class LaplacianLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kernel = torch.tensor(
            [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer('kernel', kernel)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred01 = (pred.float() + 1.0) * 0.5
        target01 = (target.float() + 1.0) * 0.5
        channels = pred01.shape[1]
        weight = self.kernel.repeat(channels, 1, 1, 1)
        pred_lap = F.conv2d(F.pad(pred01, (1, 1, 1, 1), mode='reflect'), weight, groups=channels)
        target_lap = F.conv2d(F.pad(target01, (1, 1, 1, 1), mode='reflect'), weight, groups=channels)
        return F.l1_loss(pred_lap, target_lap)


class HighPassLoss(nn.Module):
    def __init__(self, kernel_size: int = 9):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(f'highpass kernel_size must be an odd integer >= 3, got {kernel_size}')
        self.kernel_size = int(kernel_size)

    def _highpass(self, x: torch.Tensor) -> torch.Tensor:
        x01 = (x.float() + 1.0) * 0.5
        padding = self.kernel_size // 2
        smooth = F.avg_pool2d(
            F.pad(x01, (padding, padding, padding, padding), mode='reflect'),
            kernel_size=self.kernel_size,
            stride=1,
        )
        return x01 - smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._highpass(pred), self._highpass(target))


class LocalContrastLoss(nn.Module):
    def __init__(self, kernel_size: int = 9, eps: float = 1e-6):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(f'local_contrast kernel_size must be an odd integer >= 3, got {kernel_size}')
        self.kernel_size = int(kernel_size)
        self.eps = float(eps)

    @staticmethod
    def _gray01(x: torch.Tensor) -> torch.Tensor:
        x01 = (x.float() + 1.0) * 0.5
        if x01.shape[1] == 1:
            return x01
        return 0.299 * x01[:, 0:1] + 0.587 * x01[:, 1:2] + 0.114 * x01[:, 2:3]

    def _local_std(self, x: torch.Tensor) -> torch.Tensor:
        gray = self._gray01(x)
        padding = self.kernel_size // 2
        padded = F.pad(gray, (padding, padding, padding, padding), mode='reflect')
        mean = F.avg_pool2d(padded, kernel_size=self.kernel_size, stride=1)
        sq_mean = F.avg_pool2d(padded.square(), kernel_size=self.kernel_size, stride=1)
        var = (sq_mean - mean.square()).clamp_min(0.0)
        return torch.sqrt(var + self.eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._local_std(pred), self._local_std(target))


class FFTHighFrequencyLoss(nn.Module):
    def __init__(self, min_radius: float = 0.5):
        super().__init__()
        if not 0.0 <= min_radius <= 1.0:
            raise ValueError(f'fft_highfreq_min_radius must be in [0, 1], got {min_radius}')
        self.min_radius = float(min_radius)

    def _mask(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        fy = torch.fft.fftshift(torch.fft.fftfreq(height, d=1.0)).to(device)
        fx = torch.fft.fftshift(torch.fft.fftfreq(width, d=1.0)).to(device)
        yy, xx = torch.meshgrid(fy, fx, indexing='ij')
        radius = torch.sqrt(xx.square() + yy.square())
        radius = radius / radius.max().clamp_min(1e-12)
        return radius >= self.min_radius

    @staticmethod
    def _gray01(x: torch.Tensor) -> torch.Tensor:
        x01 = (x.float() + 1.0) * 0.5
        if x01.shape[1] == 1:
            return x01[:, 0]
        return 0.299 * x01[:, 0] + 0.587 * x01[:, 1] + 0.114 * x01[:, 2]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_gray = self._gray01(pred)
        target_gray = self._gray01(target)
        pred_fft = torch.fft.fftshift(torch.fft.fft2(pred_gray, norm='ortho'), dim=(-2, -1))
        target_fft = torch.fft.fftshift(torch.fft.fft2(target_gray, norm='ortho'), dim=(-2, -1))
        pred_amp = torch.log1p(pred_fft.abs())
        target_amp = torch.log1p(target_fft.abs())
        mask = self._mask(pred_amp.shape[-2], pred_amp.shape[-1], pred_amp.device)
        return F.l1_loss(pred_amp[:, mask], target_amp[:, mask])


class RawSobelGradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        sobel_x = torch.tensor(
            [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3) / 4.0
        sobel_y = torch.tensor(
            [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3) / 4.0
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()
        channels = pred.shape[1]
        weight_x = self.sobel_x.repeat(channels, 1, 1, 1)
        weight_y = self.sobel_y.repeat(channels, 1, 1, 1)
        pred_pad = F.pad(pred, (1, 1, 1, 1), mode='reflect')
        target_pad = F.pad(target, (1, 1, 1, 1), mode='reflect')
        pred_gx = F.conv2d(pred_pad, weight_x, groups=channels)
        pred_gy = F.conv2d(pred_pad, weight_y, groups=channels)
        target_gx = F.conv2d(target_pad, weight_x, groups=channels)
        target_gy = F.conv2d(target_pad, weight_y, groups=channels)
        return F.l1_loss(pred_gx, target_gx) + F.l1_loss(pred_gy, target_gy)


class RawLaplacianLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kernel = torch.tensor(
            [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer('kernel', kernel)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.float()
        target = target.float()
        channels = pred.shape[1]
        weight = self.kernel.repeat(channels, 1, 1, 1)
        pred_lap = F.conv2d(F.pad(pred, (1, 1, 1, 1), mode='reflect'), weight, groups=channels)
        target_lap = F.conv2d(F.pad(target, (1, 1, 1, 1), mode='reflect'), weight, groups=channels)
        return F.l1_loss(pred_lap, target_lap)


class RawHighPassLoss(nn.Module):
    def __init__(self, kernel_size: int = 9):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(f'delta highpass kernel_size must be an odd integer >= 3, got {kernel_size}')
        self.kernel_size = int(kernel_size)

    def _highpass(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        padding = self.kernel_size // 2
        smooth = F.avg_pool2d(
            F.pad(x, (padding, padding, padding, padding), mode='reflect'),
            kernel_size=self.kernel_size,
            stride=1,
        )
        return x - smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._highpass(pred), self._highpass(target))


class RawLocalContrastLoss(nn.Module):
    def __init__(self, kernel_size: int = 9, eps: float = 1e-6):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(f'delta local_contrast kernel_size must be an odd integer >= 3, got {kernel_size}')
        self.kernel_size = int(kernel_size)
        self.eps = float(eps)

    @staticmethod
    def _gray(x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if x.shape[1] == 1:
            return x
        return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]

    def _local_std(self, x: torch.Tensor) -> torch.Tensor:
        gray = self._gray(x)
        padding = self.kernel_size // 2
        padded = F.pad(gray, (padding, padding, padding, padding), mode='reflect')
        mean = F.avg_pool2d(padded, kernel_size=self.kernel_size, stride=1)
        sq_mean = F.avg_pool2d(padded.square(), kernel_size=self.kernel_size, stride=1)
        var = (sq_mean - mean.square()).clamp_min(0.0)
        return torch.sqrt(var + self.eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._local_std(pred), self._local_std(target))


class RawFFTHighFrequencyLoss(nn.Module):
    def __init__(self, min_radius: float = 0.35):
        super().__init__()
        if not 0.0 <= min_radius <= 1.0:
            raise ValueError(f'delta_fft_highfreq_min_radius must be in [0, 1], got {min_radius}')
        self.min_radius = float(min_radius)

    def _mask(self, height: int, width: int, device: torch.device) -> torch.Tensor:
        fy = torch.fft.fftshift(torch.fft.fftfreq(height, d=1.0)).to(device)
        fx = torch.fft.fftshift(torch.fft.fftfreq(width, d=1.0)).to(device)
        yy, xx = torch.meshgrid(fy, fx, indexing='ij')
        radius = torch.sqrt(xx.square() + yy.square())
        radius = radius / radius.max().clamp_min(1e-12)
        return radius >= self.min_radius

    @staticmethod
    def _gray(x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        if x.shape[1] == 1:
            return x[:, 0]
        return 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_gray = self._gray(pred)
        target_gray = self._gray(target)
        pred_fft = torch.fft.fftshift(torch.fft.fft2(pred_gray, norm='ortho'), dim=(-2, -1))
        target_fft = torch.fft.fftshift(torch.fft.fft2(target_gray, norm='ortho'), dim=(-2, -1))
        pred_amp = torch.log1p(pred_fft.abs())
        target_amp = torch.log1p(target_fft.abs())
        mask = self._mask(pred_amp.shape[-2], pred_amp.shape[-1], pred_amp.device)
        return F.l1_loss(pred_amp[:, mask], target_amp[:, mask])


class LowPassLoss(nn.Module):
    def __init__(self, kernel_size: int = 15):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(f'lowpass kernel_size must be an odd integer >= 3, got {kernel_size}')
        self.kernel_size = int(kernel_size)

    def _lowpass(self, x: torch.Tensor) -> torch.Tensor:
        x01 = (x.float() + 1.0) * 0.5
        padding = self.kernel_size // 2
        return F.avg_pool2d(
            F.pad(x01, (padding, padding, padding, padding), mode='reflect'),
            kernel_size=self.kernel_size,
            stride=1,
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self._lowpass(pred), self._lowpass(target))


class EdgeWeightedHighPassLoss(nn.Module):
    def __init__(self, kernel_size: int = 9, edge_gain: float = 4.0, max_weight: float = 8.0):
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(f'edge highpass kernel_size must be an odd integer >= 3, got {kernel_size}')
        if max_weight < 1.0:
            raise ValueError(f'edge_highpass_max_weight must be >= 1.0, got {max_weight}')
        self.kernel_size = int(kernel_size)
        self.edge_gain = float(edge_gain)
        self.max_weight = float(max_weight)
        sobel_x = torch.tensor(
            [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3) / 4.0
        sobel_y = torch.tensor(
            [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3) / 4.0
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    def _highpass(self, x: torch.Tensor) -> torch.Tensor:
        x01 = (x.float() + 1.0) * 0.5
        padding = self.kernel_size // 2
        smooth = F.avg_pool2d(
            F.pad(x01, (padding, padding, padding, padding), mode='reflect'),
            kernel_size=self.kernel_size,
            stride=1,
        )
        return x01 - smooth

    def _edge_weight(self, target: torch.Tensor) -> torch.Tensor:
        target01 = (target.float() + 1.0) * 0.5
        gray = 0.299 * target01[:, 0:1] + 0.587 * target01[:, 1:2] + 0.114 * target01[:, 2:3]
        gray = F.pad(gray, (1, 1, 1, 1), mode='reflect')
        gx = F.conv2d(gray, self.sobel_x)
        gy = F.conv2d(gray, self.sobel_y)
        magnitude = torch.sqrt(gx.square() + gy.square() + 1e-12)
        mean = magnitude.flatten(1).mean(dim=1).view(-1, 1, 1, 1).clamp_min(1e-6)
        weight = 1.0 + self.edge_gain * (magnitude / mean)
        return weight.clamp(1.0, self.max_weight)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = (self._highpass(pred) - self._highpass(target)).abs()
        weight = self._edge_weight(target).detach()
        return (diff * weight).sum() / (weight.sum() * diff.shape[1]).clamp_min(1e-12)


class PatchDiscriminator(nn.Module):
    def __init__(self, in_channels: int = 3, base_channels: int = 32):
        super().__init__()
        ch = int(base_channels)
        layers: List[nn.Module] = [
            nn.utils.spectral_norm(nn.Conv2d(in_channels, ch, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ch, ch * 2, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ch * 2, ch * 4, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ch * 4, ch * 4, kernel_size=3, stride=1, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(ch * 4, 1, kernel_size=3, stride=1, padding=1)),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


def set_module_trainable(module: Optional[nn.Module], trainable: bool):
    if module is None:
        return
    for param in module.parameters():
        param.requires_grad_(trainable)


def optimizer_group_lr(args, group_name: str) -> float:
    override = {
        'codebook': args.codebook_lr,
        'lora': args.lora_lr,
        'quant_resi': args.quant_resi_lr,
        'post_quant_conv': args.post_quant_conv_lr,
    }.get(group_name, 0.0)
    return float(override if override > 0 else args.lr)


def classify_trainable_parameter(name: str) -> str:
    if name == 'quantize.embedding.weight':
        return 'codebook'
    if name.startswith('quantize.quant_resi.'):
        return 'quant_resi'
    if name.startswith('post_quant_conv.'):
        return 'post_quant_conv'
    if '.lora_A.' in name or '.lora_B.' in name:
        return 'lora'
    return 'other'


def build_optimizer_param_groups(trainable, args):
    grouped: Dict[str, Dict[str, object]] = {}
    for name, param in trainable:
        group_name = classify_trainable_parameter(name)
        group = grouped.setdefault(group_name, {'params': [], 'names': []})
        group['params'].append(param)
        group['names'].append(name)

    param_groups = []
    summary = []
    ordered_group_names = ['codebook', 'lora', 'quant_resi', 'post_quant_conv', 'other']
    for group_name in ordered_group_names:
        group = grouped.get(group_name)
        if not group:
            continue
        params = group['params']
        names = group['names']
        lr = optimizer_group_lr(args, group_name)
        param_groups.append({
            'params': params,
            'lr': lr,
            'weight_decay': args.weight_decay,
            'group_name': group_name,
        })
        summary.append({
            'group_name': group_name,
            'lr': lr,
            'weight_decay': args.weight_decay,
            'num_tensors': len(names),
            'num_parameters': int(sum(param.numel() for param in params)),
            'parameters': list(names),
        })
    return param_groups, summary


def reapply_optimizer_group_lrs(optimizer, args, fallback_group_names=None):
    fallback_group_names = fallback_group_names or []
    for idx, group in enumerate(optimizer.param_groups):
        group_name = group.get('group_name')
        if group_name is None and idx < len(fallback_group_names):
            group_name = fallback_group_names[idx]
        if group_name is None:
            group_name = 'other'
        group['group_name'] = group_name
        group['lr'] = optimizer_group_lr(args, group_name)
        group['weight_decay'] = args.weight_decay


def adversarial_enabled(args) -> bool:
    return args.adv_weight > 0.0


def build_adversarial_discriminator(args, device: torch.device) -> Optional[nn.Module]:
    if not adversarial_enabled(args):
        return None
    discriminator = PatchDiscriminator(
        in_channels=3,
        base_channels=args.adv_base_channels,
    )
    return discriminator.to(device).train()


def adversarial_highpass(x: torch.Tensor, kernel_size: int, scale: float) -> torch.Tensor:
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f'adv_highpass_kernel_size must be an odd integer >= 3, got {kernel_size}')
    x01 = (x.float() + 1.0) * 0.5
    padding = kernel_size // 2
    smooth = F.avg_pool2d(
        F.pad(x01, (padding, padding, padding, padding), mode='reflect'),
        kernel_size=kernel_size,
        stride=1,
    )
    return ((x01 - smooth) * scale).clamp(-1.0, 1.0)


def adversarial_input(x: torch.Tensor, args) -> torch.Tensor:
    if args.adv_input == 'rgb':
        return x.float().clamp(-1.0, 1.0)
    if args.adv_input == 'highpass':
        return adversarial_highpass(
            x,
            kernel_size=args.adv_highpass_kernel_size,
            scale=args.adv_highpass_scale,
        )
    raise ValueError(f'unsupported adv_input: {args.adv_input}')


def discriminator_hinge_loss(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> torch.Tensor:
    return F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()


class VGG16PerceptualLoss(nn.Module):
    def __init__(
        self,
        layer_ids: Sequence[int] = (3, 8, 15),
        layer_weights: Sequence[float] = (1.0, 1.0, 1.0),
        resize: int = 224,
    ):
        super().__init__()
        if len(layer_ids) != len(layer_weights):
            raise ValueError(f'perceptual layer count ({len(layer_ids)}) must match weight count ({len(layer_weights)})')
        if not layer_ids:
            raise ValueError('at least one perceptual layer is required')
        self.layer_ids = tuple(layer_ids)
        self.layer_weights = {int(layer): float(weight) for layer, weight in zip(layer_ids, layer_weights)}
        self.weight_sum = max(sum(abs(weight) for weight in self.layer_weights.values()), 1e-12)
        self.resize = resize
        max_layer = max(self.layer_ids)
        self.features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:max_layer + 1].eval()
        for param in self.features.parameters():
            param.requires_grad_(False)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1))

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        x = (x.float() + 1.0) * 0.5
        if self.resize > 0 and (x.shape[-2] != self.resize or x.shape[-1] != self.resize):
            x = F.interpolate(x, size=(self.resize, self.resize), mode='bilinear', align_corners=False)
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred_feat = self._prepare(pred)
            target_feat = self._prepare(target.detach())
            loss = pred_feat.new_zeros(())
            for layer_idx, layer in enumerate(self.features):
                pred_feat = layer(pred_feat)
                target_feat = layer(target_feat)
                if layer_idx in self.layer_weights:
                    loss = loss + self.layer_weights[layer_idx] * F.l1_loss(pred_feat, target_feat)
            return loss / self.weight_sum


def build_perceptual_loss(args, device: torch.device) -> Optional[nn.Module]:
    if args.perceptual_weight <= 0 or args.perceptual_type == 'none':
        return None
    if args.perceptual_type != 'vgg16':
        raise ValueError(f'unsupported perceptual_type: {args.perceptual_type}')
    perceptual = VGG16PerceptualLoss(
        layer_ids=parse_int_tuple(args.perceptual_layers),
        layer_weights=parse_float_tuple(args.perceptual_layer_weights),
        resize=args.perceptual_resize,
    )
    return perceptual.to(device).eval()


def compute_stage1_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    vq_loss: torch.Tensor,
    args,
    sobel_loss_fn: Optional[nn.Module],
    perceptual_loss_fn: Optional[nn.Module],
    laplacian_loss_fn: Optional[nn.Module] = None,
    highpass_loss_fn: Optional[nn.Module] = None,
    local_contrast_loss_fn: Optional[nn.Module] = None,
    fft_highfreq_loss_fn: Optional[nn.Module] = None,
    teacher_lowpass_loss_fn: Optional[nn.Module] = None,
    edge_highpass_loss_fn: Optional[nn.Module] = None,
    delta_sobel_loss_fn: Optional[nn.Module] = None,
    delta_laplacian_loss_fn: Optional[nn.Module] = None,
    delta_highpass_loss_fn: Optional[nn.Module] = None,
    delta_local_contrast_loss_fn: Optional[nn.Module] = None,
    delta_fft_highfreq_loss_fn: Optional[nn.Module] = None,
    teacher_recon: Optional[torch.Tensor] = None,
    delta_teacher_recon: Optional[torch.Tensor] = None,
    student_continuous_recon: Optional[torch.Tensor] = None,
    teacher_continuous_recon: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    zero = recon.new_zeros(())
    if vq_loss.ndim > 0:
        vq_loss = vq_loss.mean()
    target_for_main_losses = target
    if getattr(args, 'target_unsharp_strength', 0.0) > 0.0:
        target_for_main_losses = apply_unsharp_minus_one_to_one(
            target,
            strength=args.target_unsharp_strength,
            kernel_size=args.target_unsharp_kernel_size,
        )
    if args.mse_weight != 0:
        mse_loss = F.mse_loss(recon, target_for_main_losses)
    else:
        with torch.no_grad():
            mse_loss = F.mse_loss(recon.detach(), target)
    if args.l1_weight != 0:
        l1_loss = F.l1_loss(recon, target_for_main_losses)
    else:
        with torch.no_grad():
            l1_loss = F.l1_loss(recon.detach(), target)
    sobel_loss = sobel_loss_fn(recon, target_for_main_losses) if sobel_loss_fn is not None else zero
    perceptual_loss = perceptual_loss_fn(recon, target_for_main_losses) if perceptual_loss_fn is not None else zero
    laplacian_loss = laplacian_loss_fn(recon, target_for_main_losses) if laplacian_loss_fn is not None else zero
    highpass_loss = highpass_loss_fn(recon, target_for_main_losses) if highpass_loss_fn is not None else zero
    local_contrast_loss = local_contrast_loss_fn(recon, target_for_main_losses) if local_contrast_loss_fn is not None else zero
    fft_highfreq_loss = fft_highfreq_loss_fn(recon, target_for_main_losses) if fft_highfreq_loss_fn is not None else zero
    edge_highpass_loss = edge_highpass_loss_fn(recon, target_for_main_losses) if edge_highpass_loss_fn is not None else zero
    if teacher_recon is not None:
        teacher_recon = teacher_recon.detach()
        teacher_recon_loss = F.l1_loss(recon, teacher_recon) if args.teacher_recon_weight > 0 else zero
        teacher_lowpass_loss = (
            teacher_lowpass_loss_fn(recon, teacher_recon)
            if teacher_lowpass_loss_fn is not None and args.teacher_lowpass_weight > 0
            else zero
        )
        teacher_sobel_loss = sobel_loss_fn(recon, teacher_recon) if sobel_loss_fn is not None and args.teacher_sobel_weight > 0 else zero
        teacher_laplacian_loss = (
            laplacian_loss_fn(recon, teacher_recon)
            if laplacian_loss_fn is not None and args.teacher_laplacian_weight > 0
            else zero
        )
        teacher_highpass_loss = (
            highpass_loss_fn(recon, teacher_recon)
            if highpass_loss_fn is not None and args.teacher_highpass_weight > 0
            else zero
        )
    else:
        teacher_recon_loss = zero
        teacher_lowpass_loss = zero
        teacher_sobel_loss = zero
        teacher_laplacian_loss = zero
        teacher_highpass_loss = zero
    if student_continuous_recon is not None and teacher_continuous_recon is not None:
        teacher_continuous_recon = teacher_continuous_recon.detach()
        continuous_preserve_l1_loss = (
            F.l1_loss(student_continuous_recon, teacher_continuous_recon)
            if args.continuous_preserve_l1_weight > 0
            else zero
        )
        continuous_preserve_sobel_loss = (
            sobel_loss_fn(student_continuous_recon, teacher_continuous_recon)
            if sobel_loss_fn is not None and args.continuous_preserve_sobel_weight > 0
            else zero
        )
        continuous_preserve_highpass_loss = (
            highpass_loss_fn(student_continuous_recon, teacher_continuous_recon)
            if highpass_loss_fn is not None and args.continuous_preserve_highpass_weight > 0
            else zero
        )
    else:
        continuous_preserve_l1_loss = zero
        continuous_preserve_sobel_loss = zero
        continuous_preserve_highpass_loss = zero
    if delta_teacher_recon is not None:
        delta_teacher_recon = delta_teacher_recon.detach()
        student_delta = recon - delta_teacher_recon
        target_delta = target_for_main_losses - delta_teacher_recon
        delta_l1_loss = F.l1_loss(student_delta, target_delta) if args.delta_l1_weight > 0 else zero
        delta_sobel_loss = (
            delta_sobel_loss_fn(student_delta, target_delta)
            if delta_sobel_loss_fn is not None and args.delta_sobel_weight > 0
            else zero
        )
        delta_laplacian_loss = (
            delta_laplacian_loss_fn(student_delta, target_delta)
            if delta_laplacian_loss_fn is not None and args.delta_laplacian_weight > 0
            else zero
        )
        delta_highpass_loss = (
            delta_highpass_loss_fn(student_delta, target_delta)
            if delta_highpass_loss_fn is not None and args.delta_highpass_weight > 0
            else zero
        )
        delta_local_contrast_loss = (
            delta_local_contrast_loss_fn(student_delta, target_delta)
            if delta_local_contrast_loss_fn is not None and args.delta_local_contrast_weight > 0
            else zero
        )
        delta_fft_highfreq_loss = (
            delta_fft_highfreq_loss_fn(student_delta, target_delta)
            if delta_fft_highfreq_loss_fn is not None and args.delta_fft_highfreq_weight > 0
            else zero
        )
        delta_magnitude_loss = student_delta.abs().mean() if args.delta_magnitude_weight > 0 else zero
    else:
        delta_l1_loss = zero
        delta_sobel_loss = zero
        delta_laplacian_loss = zero
        delta_highpass_loss = zero
        delta_local_contrast_loss = zero
        delta_fft_highfreq_loss = zero
        delta_magnitude_loss = zero
    total_loss = (
        args.mse_weight * mse_loss
        + args.l1_weight * l1_loss
        + args.sobel_weight * sobel_loss
        + args.perceptual_weight * perceptual_loss
        + getattr(args, 'laplacian_weight', 0.0) * laplacian_loss
        + getattr(args, 'highpass_weight', 0.0) * highpass_loss
        + getattr(args, 'local_contrast_weight', 0.0) * local_contrast_loss
        + getattr(args, 'fft_highfreq_weight', 0.0) * fft_highfreq_loss
        + getattr(args, 'edge_highpass_weight', 0.0) * edge_highpass_loss
        + args.teacher_recon_weight * teacher_recon_loss
        + args.teacher_lowpass_weight * teacher_lowpass_loss
        + args.teacher_sobel_weight * teacher_sobel_loss
        + args.teacher_laplacian_weight * teacher_laplacian_loss
        + args.teacher_highpass_weight * teacher_highpass_loss
        + args.continuous_preserve_l1_weight * continuous_preserve_l1_loss
        + args.continuous_preserve_sobel_weight * continuous_preserve_sobel_loss
        + args.continuous_preserve_highpass_weight * continuous_preserve_highpass_loss
        + args.delta_l1_weight * delta_l1_loss
        + args.delta_sobel_weight * delta_sobel_loss
        + args.delta_laplacian_weight * delta_laplacian_loss
        + args.delta_highpass_weight * delta_highpass_loss
        + args.delta_local_contrast_weight * delta_local_contrast_loss
        + args.delta_fft_highfreq_weight * delta_fft_highfreq_loss
        + args.delta_magnitude_weight * delta_magnitude_loss
        + args.vq_weight * vq_loss
    )
    return total_loss, {
        'total_loss': total_loss,
        'mse_loss': mse_loss,
        'l1_loss': l1_loss,
        'sobel_loss': sobel_loss,
        'perceptual_loss': perceptual_loss,
        'laplacian_loss': laplacian_loss,
        'highpass_loss': highpass_loss,
        'local_contrast_loss': local_contrast_loss,
        'fft_highfreq_loss': fft_highfreq_loss,
        'edge_highpass_loss': edge_highpass_loss,
        'teacher_recon_loss': teacher_recon_loss,
        'teacher_lowpass_loss': teacher_lowpass_loss,
        'teacher_sobel_loss': teacher_sobel_loss,
        'teacher_laplacian_loss': teacher_laplacian_loss,
        'teacher_highpass_loss': teacher_highpass_loss,
        'continuous_preserve_l1_loss': continuous_preserve_l1_loss,
        'continuous_preserve_sobel_loss': continuous_preserve_sobel_loss,
        'continuous_preserve_highpass_loss': continuous_preserve_highpass_loss,
        'delta_l1_loss': delta_l1_loss,
        'delta_sobel_loss': delta_sobel_loss,
        'delta_laplacian_loss': delta_laplacian_loss,
        'delta_highpass_loss': delta_highpass_loss,
        'delta_local_contrast_loss': delta_local_contrast_loss,
        'delta_fft_highfreq_loss': delta_fft_highfreq_loss,
        'delta_magnitude_loss': delta_magnitude_loss,
        'adv_g_loss': zero,
        'adv_d_loss': zero,
        'adv_real_logits': zero,
        'adv_fake_logits': zero,
        'vq_loss': vq_loss,
    }


def loss_dict_to_log_values(loss_dict: Dict[str, torch.Tensor], dist_info: Dict[str, object]) -> Dict[str, float]:
    keys = [
        'total_loss',
        'mse_loss',
        'l1_loss',
        'sobel_loss',
        'perceptual_loss',
        'laplacian_loss',
        'highpass_loss',
        'local_contrast_loss',
        'fft_highfreq_loss',
        'edge_highpass_loss',
        'teacher_recon_loss',
        'teacher_lowpass_loss',
        'teacher_sobel_loss',
        'teacher_laplacian_loss',
        'teacher_highpass_loss',
        'continuous_preserve_l1_loss',
        'continuous_preserve_sobel_loss',
        'continuous_preserve_highpass_loss',
        'delta_l1_loss',
        'delta_sobel_loss',
        'delta_laplacian_loss',
        'delta_highpass_loss',
        'delta_local_contrast_loss',
        'delta_fft_highfreq_loss',
        'delta_magnitude_loss',
        'adv_g_loss',
        'adv_d_loss',
        'adv_real_logits',
        'adv_fake_logits',
        'vq_loss',
    ]
    values = torch.stack([loss_dict[key].detach().float() for key in keys])
    if dist_info['distributed']:
        varsr_dist.allreduce(values)
        values /= int(dist_info['world_size'])
    return {key: float(value.item()) for key, value in zip(keys, values)}


def per_sample_mean_loss(pred: torch.Tensor, target: torch.Tensor, kind: str) -> torch.Tensor:
    diff = pred.detach().float() - target.detach().float()
    if kind == 'mse':
        values = diff.square()
    elif kind == 'l1':
        values = diff.abs()
    else:
        raise ValueError(f'unsupported per-sample loss kind: {kind}')
    return values.flatten(1).mean(dim=1)


def build_loss_spike_record(
    *,
    attempted_step: int,
    epoch: int,
    paths: Sequence[str],
    images: torch.Tensor,
    recon: torch.Tensor,
    loss_dict: Dict[str, torch.Tensor],
    teacher_recon: Optional[torch.Tensor] = None,
    student_continuous_recon: Optional[torch.Tensor] = None,
    teacher_continuous_recon: Optional[torch.Tensor] = None,
) -> Dict[str, object]:
    recon_detached = recon.detach().float()
    images_detached = images.detach().float()
    per_mse = per_sample_mean_loss(recon_detached, images_detached, 'mse')
    per_l1 = per_sample_mean_loss(recon_detached, images_detached, 'l1')
    recon_flat = recon_detached.flatten(1)
    image_flat = images_detached.flatten(1)
    teacher_per_mse = None
    teacher_per_l1 = None
    if teacher_recon is not None:
        teacher_detached = teacher_recon.detach().float()
        teacher_per_mse = per_sample_mean_loss(recon_detached, teacher_detached, 'mse')
        teacher_per_l1 = per_sample_mean_loss(recon_detached, teacher_detached, 'l1')
    continuous_per_l1 = None
    if student_continuous_recon is not None and teacher_continuous_recon is not None:
        student_cont = student_continuous_recon.detach().float()
        teacher_cont = teacher_continuous_recon.detach().float()
        continuous_per_l1 = per_sample_mean_loss(student_cont, teacher_cont, 'l1')
    records = []
    for idx, path in enumerate(paths):
        item = {
            'index_in_batch': idx,
            'path': str(path),
            'mse': float(per_mse[idx].item()),
            'l1': float(per_l1[idx].item()),
            'recon_min': float(recon_flat[idx].min().item()),
            'recon_max': float(recon_flat[idx].max().item()),
            'recon_abs_max': float(recon_flat[idx].abs().max().item()),
            'target_min': float(image_flat[idx].min().item()),
            'target_max': float(image_flat[idx].max().item()),
        }
        if teacher_per_mse is not None and teacher_per_l1 is not None:
            item['teacher_mse'] = float(teacher_per_mse[idx].item())
            item['teacher_l1'] = float(teacher_per_l1[idx].item())
        if continuous_per_l1 is not None:
            item['continuous_preserve_l1'] = float(continuous_per_l1[idx].item())
        records.append(item)

    scalar_losses = {
        key: float(value.detach().float().item())
        for key, value in loss_dict.items()
        if value.numel() == 1
    }
    return {
        'attempted_step': attempted_step,
        'epoch': epoch,
        'batch_size': len(paths),
        'losses': scalar_losses,
        'per_sample': records,
    }


def write_loss_spike_diagnostic(
    *,
    args,
    record: Dict[str, object],
    images: torch.Tensor,
    recon: torch.Tensor,
    teacher_recon: Optional[torch.Tensor] = None,
    student_continuous_recon: Optional[torch.Tensor] = None,
    teacher_continuous_recon: Optional[torch.Tensor] = None,
) -> Path:
    spike_dir = args.loss_spike_dir or (args.output_dir / 'loss_spike_diagnostics')
    spike_dir.mkdir(parents=True, exist_ok=True)
    attempted_step = int(record['attempted_step'])
    json_path = spike_dir / f'loss_spike_step_{attempted_step:07d}.json'
    with json_path.open('w') as handle:
        json.dump(record, handle, indent=2)
    with (spike_dir / 'loss_spikes.jsonl').open('a') as handle:
        handle.write(json.dumps(record) + '\n')

    if args.loss_spike_save_images:
        rows = [images.detach(), recon.detach()]
        if teacher_recon is not None:
            rows.append(teacher_recon.detach())
        if student_continuous_recon is not None:
            rows.append(student_continuous_recon.detach())
        if teacher_continuous_recon is not None:
            rows.append(teacher_continuous_recon.detach())
        grid = torch.cat(rows, dim=0)
        save_image(
            denorm(grid),
            spike_dir / f'loss_spike_step_{attempted_step:07d}.png',
            nrow=images.shape[0],
        )
    return json_path


def save_checkpoint(
    path: Path,
    vae: VQVAE,
    optimizer,
    args,
    report,
    global_step: int,
    epoch: int,
    discriminator: Optional[nn.Module] = None,
    discriminator_optimizer=None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    restore_frozen_codebook_prefix(vae)
    payload = {
        'epoch': epoch,
        'global_step': global_step,
        'trainer': {'vae_local': unwrap_model(vae).state_dict()},
        'optimizer': optimizer.state_dict(),
        'stage1_report': report,
        'args': vars(args),
    }
    if discriminator is not None:
        payload['adversarial_discriminator'] = discriminator.state_dict()
    if discriminator_optimizer is not None:
        payload['adversarial_optimizer'] = discriminator_optimizer.state_dict()
    torch.save(payload, path)


def move_optimizer_state_to_device(optimizer, device: torch.device):
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device=device)


def adapt_resume_state_for_expanded_lora_targets(
    model: nn.Module,
    state_dict: Dict[str, torch.Tensor],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    current_state = model.state_dict()
    adapted: Dict[str, torch.Tensor] = {}
    remapped_plain_conv_keys: List[Dict[str, str]] = []
    ignored_source_keys: List[str] = []

    for key, value in state_dict.items():
        if key in current_state:
            adapted[key] = value
            continue
        remapped = False
        for suffix in ('.weight', '.bias'):
            if key.endswith(suffix):
                base_key = f'{key[:-len(suffix)]}.base_layer{suffix}'
                if base_key in current_state and current_state[base_key].shape == value.shape:
                    adapted[base_key] = value
                    remapped_plain_conv_keys.append({'from': key, 'to': base_key})
                    remapped = True
                break
        if not remapped:
            ignored_source_keys.append(key)

    initialized_current_keys = []
    missing_non_lora_keys = []
    for key, value in current_state.items():
        if key in adapted:
            continue
        if '.lora_A.' in key or '.lora_B.' in key:
            adapted[key] = value
            initialized_current_keys.append(key)
        else:
            missing_non_lora_keys.append(key)

    if missing_non_lora_keys:
        preview = missing_non_lora_keys[:20]
        raise RuntimeError(
            'resume checkpoint is incompatible even after LoRA target adaptation; '
            f'missing non-LoRA keys={preview}'
        )

    return adapted, {
        'remapped_plain_conv_keys': remapped_plain_conv_keys,
        'initialized_lora_keys': initialized_current_keys,
        'ignored_source_keys': ignored_source_keys,
    }


def load_stage1_resume_checkpoint(vae: VQVAE, optimizer, args, device: torch.device) -> Dict[str, object]:
    if args.resume_stage1_ckpt is None:
        return {
            'enabled': False,
            'checkpoint': '',
            'loaded_strict': False,
            'optimizer_loaded': False,
            'source_global_step': 0,
            'source_epoch': 0,
            'lora_target_adapted': False,
        }

    checkpoint = torch.load(args.resume_stage1_ckpt, map_location='cpu')
    state_dict = checkpoint.get('trainer', {}).get('vae_local')
    if state_dict is None:
        raise KeyError(f'could not find trainer.vae_local in resume checkpoint: {args.resume_stage1_ckpt}')
    adaptation_info = {}
    if args.resume_allow_lora_target_mismatch:
        state_dict, adaptation_info = adapt_resume_state_for_expanded_lora_targets(vae, state_dict)
    ret = vae.load_state_dict(state_dict, strict=True)
    optimizer_loaded = False
    if args.resume_optimizer:
        if args.resume_allow_lora_target_mismatch:
            raise RuntimeError('--resume_optimizer is not supported with --resume_allow_lora_target_mismatch')
        if 'optimizer' not in checkpoint:
            raise KeyError(f'could not find optimizer state in resume checkpoint: {args.resume_stage1_ckpt}')
        fallback_group_names = [group.get('group_name') for group in optimizer.param_groups]
        optimizer.load_state_dict(checkpoint['optimizer'])
        move_optimizer_state_to_device(optimizer, device)
        reapply_optimizer_group_lrs(optimizer, args, fallback_group_names)
        optimizer_loaded = True
    restore_frozen_codebook_prefix(vae)
    return {
        'enabled': True,
        'checkpoint': str(args.resume_stage1_ckpt),
        'loaded_strict': len(ret.missing_keys) == 0 and len(ret.unexpected_keys) == 0,
        'missing': list(ret.missing_keys),
        'unexpected': list(ret.unexpected_keys),
        'optimizer_loaded': optimizer_loaded,
        'source_global_step': int(checkpoint.get('global_step', 0)),
        'source_epoch': int(checkpoint.get('epoch', 0)),
        'lora_target_adapted': bool(args.resume_allow_lora_target_mismatch),
        'adaptation_info': adaptation_info,
    }


def load_adversarial_resume_checkpoint(
    discriminator: Optional[nn.Module],
    discriminator_optimizer,
    args,
    device: torch.device,
) -> Dict[str, object]:
    if discriminator is None or args.resume_stage1_ckpt is None:
        return {
            'loaded': False,
            'optimizer_loaded': False,
            'reason': 'disabled',
        }

    checkpoint = torch.load(args.resume_stage1_ckpt, map_location='cpu')
    if 'adversarial_discriminator' not in checkpoint:
        return {
            'loaded': False,
            'optimizer_loaded': False,
            'reason': 'not_present',
        }

    discriminator.load_state_dict(checkpoint['adversarial_discriminator'])
    optimizer_loaded = False
    if args.resume_optimizer and discriminator_optimizer is not None:
        if 'adversarial_optimizer' not in checkpoint:
            raise KeyError(f'could not find adversarial optimizer state in resume checkpoint: {args.resume_stage1_ckpt}')
        discriminator_optimizer.load_state_dict(checkpoint['adversarial_optimizer'])
        move_optimizer_state_to_device(discriminator_optimizer, device)
        for group in discriminator_optimizer.param_groups:
            group['lr'] = args.adv_discriminator_lr
        optimizer_loaded = True
    discriminator.train()
    return {
        'loaded': True,
        'optimizer_loaded': optimizer_loaded,
        'source': str(args.resume_stage1_ckpt),
    }


def main():
    parser = argparse.ArgumentParser(description='Stage-1 VQ-VAE tuning: frozen encoder, expanded codebook, decoder LoRA.')
    parser.add_argument('--data_root', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/datasets/LoveDA/Train'))
    parser.add_argument('--vae_ckpt', type=Path, default=Path('/mnt/sata1/ssd2/yc/code/VARSR-f2clean/checkpoints/VQVAE.pth'))
    parser.add_argument('--kmeans_centers', type=Path, default=Path('results/codebook_expansion/_organized_20260618/03_checkpoints_and_centers/kmeans_1024_centers_fullfeat_sample524k.pt'))
    parser.add_argument('--output_dir', type=Path, default=Path('results/codebook_expansion/stage1_decoder_lora_loveda_5120_l1_sobel_vgg_fixedpreview'))
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--codebook_lr', type=float, default=0.0, help='optional LR for quantize.embedding.weight; <=0 uses --lr')
    parser.add_argument('--lora_lr', type=float, default=0.0, help='optional LR for LoRA tensors; <=0 uses --lr')
    parser.add_argument('--quant_resi_lr', type=float, default=0.0, help='optional LR for quantize.quant_resi; <=0 uses --lr')
    parser.add_argument('--post_quant_conv_lr', type=float, default=0.0, help='optional LR for post_quant_conv; <=0 uses --lr')
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--amp', choices=('none', 'fp16', 'bf16'), default='fp16')
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--multi_gpu', choices=('auto', 'none', 'ddp', 'data_parallel'), default='auto')
    parser.add_argument('--data_parallel_device_ids', type=str, default='0_1')
    parser.add_argument('--dist_backend', type=str, default='nccl')
    parser.add_argument('--dist_timeout_minutes', type=int, default=30)
    parser.add_argument('--ddp_find_unused_parameters', action='store_true')
    parser.add_argument('--patch_nums', type=str, default='1_2_3_4_6_9_13_18_24_32')
    parser.add_argument('--vocab_size', type=int, default=4096)
    parser.add_argument('--z_channels', type=int, default=32)
    parser.add_argument('--ch', type=int, default=160)
    parser.add_argument('--share_quant_resi', type=int, default=4)
    parser.add_argument('--lora_rank', type=int, default=16)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--lora_dropout', type=float, default=0.0)
    parser.add_argument(
        '--lora_parts',
        choices=('decoder', 'encoder_decoder'),
        default='decoder',
        help='which VQ-VAE parts receive LoRA adapters; decoder preserves the original stage1 behavior',
    )
    parser.add_argument('--lora_target_include', type=str, default='')
    parser.add_argument('--lora_target_exclude', type=str, default='')
    parser.add_argument('--freeze_encoder_lora', action='store_true', help='freeze injected encoder LoRA weights after loading them from a resume checkpoint')
    parser.add_argument('--freeze_decoder_lora', action='store_true', help='freeze injected decoder LoRA weights after loading them from a resume checkpoint')
    parser.add_argument('--train_quant_resi', action='store_true', help='unfreeze quantize.quant_resi Phi modules; affects only the discrete quantized path')
    parser.add_argument('--train_post_quant_conv', action='store_true', help='unfreeze post_quant_conv in addition to the selected LoRA/codebook parameters')
    parser.add_argument('--freeze_codebook', action='store_true', help='freeze all 5120 codebook rows and train decoder LoRA only')
    parser.add_argument(
        '--codebook_recon_grad',
        action='store_true',
        help='let reconstruction/high-frequency losses backpropagate through selected codebook embeddings; useful when new code rows are trainable',
    )
    parser.add_argument('--mse_weight', type=float, default=0.0)
    parser.add_argument('--l1_weight', type=float, default=1.0)
    parser.add_argument('--sobel_weight', type=float, default=0.5)
    parser.add_argument('--laplacian_weight', type=float, default=0.0)
    parser.add_argument('--highpass_weight', type=float, default=0.0)
    parser.add_argument('--highpass_kernel_size', type=int, default=9)
    parser.add_argument('--local_contrast_weight', type=float, default=0.0)
    parser.add_argument('--local_contrast_kernel_size', type=int, default=9)
    parser.add_argument('--fft_highfreq_weight', type=float, default=0.0)
    parser.add_argument('--fft_highfreq_min_radius', type=float, default=0.5)
    parser.add_argument('--edge_highpass_weight', type=float, default=0.0)
    parser.add_argument('--edge_highpass_gain', type=float, default=4.0)
    parser.add_argument('--edge_highpass_max_weight', type=float, default=8.0)
    parser.add_argument('--adv_weight', type=float, default=0.0, help='generator weight for optional PatchGAN adversarial loss')
    parser.add_argument('--adv_start_new_steps', type=int, default=0, help='start adversarial updates after this many new optimizer steps from resume')
    parser.add_argument('--adv_discriminator_lr', type=float, default=1e-5)
    parser.add_argument('--adv_discriminator_weight_decay', type=float, default=0.0)
    parser.add_argument('--adv_base_channels', type=int, default=32)
    parser.add_argument('--adv_input', choices=('highpass', 'rgb'), default='highpass')
    parser.add_argument('--adv_highpass_kernel_size', type=int, default=9)
    parser.add_argument('--adv_highpass_scale', type=float, default=4.0)
    parser.add_argument('--perceptual_weight', type=float, default=0.1)
    parser.add_argument('--perceptual_type', choices=('vgg16', 'none'), default='vgg16')
    parser.add_argument('--perceptual_layers', type=str, default='3_8_15')
    parser.add_argument('--perceptual_layer_weights', type=str, default='1_1_1')
    parser.add_argument('--perceptual_resize', type=int, default=224)
    parser.add_argument('--teacher_recon_weight', type=float, default=0.0)
    parser.add_argument('--teacher_lowpass_weight', type=float, default=0.0)
    parser.add_argument('--teacher_lowpass_kernel_size', type=int, default=15)
    parser.add_argument('--teacher_sobel_weight', type=float, default=0.0)
    parser.add_argument('--teacher_laplacian_weight', type=float, default=0.0)
    parser.add_argument('--teacher_highpass_weight', type=float, default=0.0)
    parser.add_argument('--teacher_unsharp_strength', type=float, default=0.0)
    parser.add_argument('--teacher_unsharp_kernel_size', type=int, default=9)
    parser.add_argument('--target_unsharp_strength', type=float, default=0.0)
    parser.add_argument('--target_unsharp_kernel_size', type=int, default=9)
    parser.add_argument(
        '--continuous_preserve_l1_weight',
        type=float,
        default=0.0,
        help='match the LoRA decoder continuous path against the frozen teacher continuous reconstruction',
    )
    parser.add_argument(
        '--continuous_preserve_sobel_weight',
        type=float,
        default=0.0,
        help='Sobel loss for preserving the LoRA decoder continuous path',
    )
    parser.add_argument(
        '--continuous_preserve_highpass_weight',
        type=float,
        default=0.0,
        help='high-pass loss for preserving the LoRA decoder continuous path',
    )
    parser.add_argument(
        '--delta_teacher_source',
        choices=('none', 'expanded_quantized', 'base_continuous_quant_conv_post', 'expanded_continuous_quant_conv_post'),
        default='none',
        help='Frozen baseline reconstruction used to form residual targets: recon-baseline vs gt-baseline.',
    )
    parser.add_argument('--delta_l1_weight', type=float, default=0.0)
    parser.add_argument('--delta_sobel_weight', type=float, default=0.0)
    parser.add_argument('--delta_laplacian_weight', type=float, default=0.0)
    parser.add_argument('--delta_highpass_weight', type=float, default=0.0)
    parser.add_argument('--delta_highpass_kernel_size', type=int, default=9)
    parser.add_argument('--delta_local_contrast_weight', type=float, default=0.0)
    parser.add_argument('--delta_local_contrast_kernel_size', type=int, default=9)
    parser.add_argument('--delta_fft_highfreq_weight', type=float, default=0.0)
    parser.add_argument('--delta_fft_highfreq_min_radius', type=float, default=0.35)
    parser.add_argument(
        '--delta_magnitude_weight',
        type=float,
        default=0.0,
        help='Small penalty on |recon - delta_teacher_recon| to keep LoRA from rewriting the whole image.',
    )
    parser.add_argument(
        '--teacher_source',
        choices=('expanded_quantized', 'base_continuous_quant_conv_post', 'expanded_continuous_quant_conv_post'),
        default='expanded_quantized',
        help='Reconstruction path used for teacher_* losses.',
    )
    parser.add_argument(
        '--continuous_preserve_teacher_source',
        choices=(
            'same_as_teacher',
            'expanded_quantized',
            'base_continuous_quant_conv_post',
            'expanded_continuous_quant_conv_post',
        ),
        default='same_as_teacher',
        help='Teacher path used only for continuous_preserve_* losses.',
    )
    parser.add_argument('--vq_weight', type=float, default=1.0)
    parser.add_argument('--random_crop', action='store_true')
    parser.add_argument('--no_random_flip', action='store_true')
    parser.add_argument('--no_tensorboard', action='store_true')
    parser.add_argument('--max_images', type=int, default=0)
    parser.add_argument('--log_every', type=int, default=20)
    parser.add_argument('--save_every', type=int, default=1000)
    parser.add_argument('--keep_checkpoints_every', type=int, default=0, help='also keep stage1-step-XXXXXXX.pth every N steps')
    parser.add_argument('--max_steps', type=int, default=0, help='stop after this many optimizer steps; 0 means run all epochs')
    parser.add_argument(
        '--max_new_steps',
        type=int,
        default=0,
        help='stop after this many additional optimizer steps from the resume point; cannot be combined with --max_steps',
    )
    parser.add_argument('--preview_every', type=int, default=500)
    parser.add_argument('--preview_images', type=int, default=4)
    parser.add_argument('--preview_source', choices=('fixed', 'train_batch'), default='fixed')
    parser.add_argument('--preview_manifest', type=Path, default=Path('results/codebook_expansion/_organized_20260618/fixed_preview_images.json'))
    parser.add_argument('--resume_stage1_ckpt', type=Path, default=None, help='strict-load an existing stage1 checkpoint after LoRA setup')
    parser.add_argument('--resume_optimizer', action='store_true', help='also restore optimizer state from --resume_stage1_ckpt')
    parser.add_argument(
        '--resume_allow_lora_target_mismatch',
        action='store_true',
        help='resume from a checkpoint with narrower LoRA targets by mapping plain Conv weights into new LoRA base_layer weights',
    )
    parser.add_argument(
        '--loss_spike_threshold',
        type=float,
        default=0.0,
        help='when >0, write per-sample diagnostics if total loss exceeds this value before backward',
    )
    parser.add_argument(
        '--loss_spike_action',
        choices=('error', 'skip'),
        default='error',
        help='what to do after writing a loss spike diagnostic; default errors loudly',
    )
    parser.add_argument(
        '--loss_spike_dir',
        type=Path,
        default=None,
        help='directory for loss spike JSON/images; defaults to output_dir/loss_spike_diagnostics',
    )
    parser.add_argument(
        '--loss_spike_save_images',
        action='store_true',
        help='also save original/reconstruction/teacher rows for spike batches',
    )
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    if args.max_steps > 0 and args.max_new_steps > 0:
        raise ValueError('--max_steps and --max_new_steps are mutually exclusive')

    dist_info = setup_distributed(args)
    device = dist_info['device']
    rank = int(dist_info['rank'])
    is_main = bool(dist_info['is_main'])

    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)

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
    sampler = DistributedSampler(
        dataset,
        num_replicas=int(dist_info['world_size']),
        rank=rank,
        shuffle=True,
        drop_last=True,
    ) if dist_info['distributed'] else None
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )

    vae = load_vae(args)
    lora_parts = parse_lora_parts(args.lora_parts)
    report = vae.prepare_codebook_decoder_lora_stage1(
        args.kmeans_centers,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_parts=lora_parts,
        lora_target_include=parse_pattern_list(args.lora_target_include),
        lora_target_exclude=parse_pattern_list(args.lora_target_exclude),
    )
    report['codebook_trainable'] = not args.freeze_codebook
    if args.freeze_codebook:
        vae.quantize.embedding.weight.requires_grad_(False)
    if args.freeze_encoder_lora:
        set_encoder_lora_trainable(vae, False)
    if args.freeze_decoder_lora:
        set_decoder_lora_trainable(vae, False)
    if args.train_quant_resi:
        set_quant_resi_trainable(vae, True)
    if args.train_post_quant_conv:
        set_post_quant_conv_trainable(vae, True)
    report['freeze_decoder_lora'] = bool(args.freeze_decoder_lora)
    report['train_quant_resi'] = bool(args.train_quant_resi)
    report['train_post_quant_conv'] = bool(args.train_post_quant_conv)
    vae.to(device)
    vae.train()
    train_encoder_lora = 'encoder' in lora_parts and not args.freeze_encoder_lora
    if not train_encoder_lora:
        freeze_encoder(vae)

    trainable = [(name, param) for name, param in vae.named_parameters() if param.requires_grad]
    if not trainable:
        raise RuntimeError('no trainable parameters found after stage1 setup')
    optimizer_param_groups, optimizer_group_summary = build_optimizer_param_groups(trainable, args)
    optimizer = torch.optim.AdamW(optimizer_param_groups, lr=args.lr, weight_decay=args.weight_decay)
    resume_info = load_stage1_resume_checkpoint(vae, optimizer, args, device)
    global_step = int(resume_info['source_global_step'])
    epoch_offset = int(resume_info['source_epoch'])
    stop_step = global_step + args.max_new_steps if args.max_new_steps > 0 else args.max_steps
    if adversarial_enabled(args) and (dist_info['distributed'] or args.multi_gpu == 'data_parallel'):
        raise RuntimeError('adversarial PatchGAN path is intentionally single-GPU only; use --multi_gpu none')
    discriminator = build_adversarial_discriminator(args, device)
    discriminator_optimizer = (
        torch.optim.AdamW(
            discriminator.parameters(),
            lr=args.adv_discriminator_lr,
            weight_decay=args.adv_discriminator_weight_decay,
            betas=(0.5, 0.9),
        )
        if discriminator is not None
        else None
    )
    adversarial_resume_info = load_adversarial_resume_checkpoint(
        discriminator,
        discriminator_optimizer,
        args,
        device,
    )
    adv_start_global_step = global_step + max(0, args.adv_start_new_steps)

    fixed_preview_paths = []
    fixed_preview_batch = None
    if is_main:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        preview_dir = args.output_dir / 'previews'
        preview_dir.mkdir(parents=True, exist_ok=True)
        fixed_preview_paths = load_or_create_fixed_preview_paths(args, image_paths)
        fixed_preview_batch = build_fixed_preview_batch(fixed_preview_paths, args.image_size, device)
        if fixed_preview_batch is not None:
            with (args.output_dir / 'fixed_preview_paths.json').open('w') as handle:
                json.dump([str(path) for path in fixed_preview_paths], handle, indent=2)
            save_image(denorm(fixed_preview_batch), args.output_dir / 'fixed_preview_originals.png', nrow=len(fixed_preview_paths))
    teacher_vae = build_teacher_vae(args, device, args.teacher_source) if teacher_loss_enabled(args) else None
    continuous_teacher_source = resolve_continuous_preserve_teacher_source(args)
    if continuous_preserve_enabled(args):
        if teacher_vae is not None and continuous_teacher_source == args.teacher_source:
            continuous_teacher_vae = teacher_vae
        else:
            continuous_teacher_vae = build_teacher_vae(args, device, continuous_teacher_source)
    else:
        continuous_teacher_vae = None
    if delta_teacher_loss_enabled(args):
        if teacher_vae is not None and args.delta_teacher_source == args.teacher_source:
            delta_teacher_vae = teacher_vae
        elif continuous_teacher_vae is not None and args.delta_teacher_source == continuous_teacher_source:
            delta_teacher_vae = continuous_teacher_vae
        else:
            delta_teacher_vae = build_teacher_vae(args, device, args.delta_teacher_source)
    else:
        delta_teacher_vae = None
    vae, data_parallel_device_ids = maybe_wrap_data_parallel(vae, args, device)
    vae = maybe_wrap_ddp(vae, args, dist_info)
    sobel_loss_fn = (
        SobelGradientLoss().to(device)
        if args.sobel_weight > 0 or args.teacher_sobel_weight > 0 or args.continuous_preserve_sobel_weight > 0
        else None
    )
    perceptual_loss_fn = build_perceptual_loss(args, device)
    laplacian_loss_fn = LaplacianLoss().to(device) if args.laplacian_weight > 0 or args.teacher_laplacian_weight > 0 else None
    highpass_loss_fn = (
        HighPassLoss(args.highpass_kernel_size).to(device)
        if args.highpass_weight > 0 or args.teacher_highpass_weight > 0 or args.continuous_preserve_highpass_weight > 0
        else None
    )
    local_contrast_loss_fn = (
        LocalContrastLoss(args.local_contrast_kernel_size).to(device)
        if args.local_contrast_weight > 0
        else None
    )
    fft_highfreq_loss_fn = (
        FFTHighFrequencyLoss(args.fft_highfreq_min_radius).to(device)
        if args.fft_highfreq_weight > 0
        else None
    )
    teacher_lowpass_loss_fn = (
        LowPassLoss(args.teacher_lowpass_kernel_size).to(device)
        if args.teacher_lowpass_weight > 0
        else None
    )
    edge_highpass_loss_fn = (
        EdgeWeightedHighPassLoss(
            kernel_size=args.highpass_kernel_size,
            edge_gain=args.edge_highpass_gain,
            max_weight=args.edge_highpass_max_weight,
        ).to(device)
        if args.edge_highpass_weight > 0
        else None
    )
    delta_sobel_loss_fn = RawSobelGradientLoss().to(device) if args.delta_sobel_weight > 0 else None
    delta_laplacian_loss_fn = RawLaplacianLoss().to(device) if args.delta_laplacian_weight > 0 else None
    delta_highpass_loss_fn = (
        RawHighPassLoss(args.delta_highpass_kernel_size).to(device)
        if args.delta_highpass_weight > 0
        else None
    )
    delta_local_contrast_loss_fn = (
        RawLocalContrastLoss(args.delta_local_contrast_kernel_size).to(device)
        if args.delta_local_contrast_weight > 0
        else None
    )
    delta_fft_highfreq_loss_fn = (
        RawFFTHighFrequencyLoss(args.delta_fft_highfreq_min_radius).to(device)
        if args.delta_fft_highfreq_weight > 0
        else None
    )
    writer = None
    if is_main and not args.no_tensorboard:
        if SummaryWriter is None:
            print('TensorBoard is unavailable; continuing without event logging.')
        else:
            writer = SummaryWriter(log_dir=str(args.output_dir / 'tensorboard'))
    loss_log_path = args.output_dir / 'loss_log.jsonl'
    if is_main:
        with (args.output_dir / 'stage1_setup.json').open('w') as handle:
            json.dump({
                'report': report,
                'trainable_parameters': [name for name, _ in trainable],
                'num_trainable_parameters': sum(param.numel() for _, param in trainable),
                'optimizer_param_groups': optimizer_group_summary,
                'loss_config': {
                    'lora_parts': args.lora_parts,
                    'lr': args.lr,
                    'codebook_lr': args.codebook_lr,
                    'lora_lr': args.lora_lr,
                    'quant_resi_lr': args.quant_resi_lr,
                    'post_quant_conv_lr': args.post_quant_conv_lr,
                    'freeze_codebook': args.freeze_codebook,
                    'freeze_encoder_lora': args.freeze_encoder_lora,
                    'freeze_decoder_lora': args.freeze_decoder_lora,
                    'train_quant_resi': args.train_quant_resi,
                    'train_post_quant_conv': args.train_post_quant_conv,
                    'codebook_recon_grad': args.codebook_recon_grad,
                    'mse_weight': args.mse_weight,
                    'l1_weight': args.l1_weight,
                    'sobel_weight': args.sobel_weight,
                    'laplacian_weight': args.laplacian_weight,
                    'highpass_weight': args.highpass_weight,
                    'highpass_kernel_size': args.highpass_kernel_size,
                    'local_contrast_weight': args.local_contrast_weight,
                    'local_contrast_kernel_size': args.local_contrast_kernel_size,
                    'fft_highfreq_weight': args.fft_highfreq_weight,
                    'fft_highfreq_min_radius': args.fft_highfreq_min_radius,
                    'edge_highpass_weight': args.edge_highpass_weight,
                    'edge_highpass_gain': args.edge_highpass_gain,
                    'edge_highpass_max_weight': args.edge_highpass_max_weight,
                    'adv_weight': args.adv_weight,
                    'adv_start_new_steps': args.adv_start_new_steps,
                    'adv_start_global_step': adv_start_global_step,
                    'adv_discriminator_lr': args.adv_discriminator_lr,
                    'adv_discriminator_weight_decay': args.adv_discriminator_weight_decay,
                    'adv_base_channels': args.adv_base_channels,
                    'adv_input': args.adv_input,
                    'adv_highpass_kernel_size': args.adv_highpass_kernel_size,
                    'adv_highpass_scale': args.adv_highpass_scale,
                    'perceptual_weight': args.perceptual_weight,
                    'perceptual_type': args.perceptual_type,
                    'perceptual_layers': args.perceptual_layers,
                    'perceptual_layer_weights': args.perceptual_layer_weights,
                    'perceptual_resize': args.perceptual_resize,
                    'teacher_enabled': teacher_vae is not None or continuous_teacher_vae is not None or delta_teacher_vae is not None,
                    'teacher_loss_enabled': teacher_loss_enabled(args),
                    'teacher_recon_weight': args.teacher_recon_weight,
                    'teacher_lowpass_weight': args.teacher_lowpass_weight,
                    'teacher_lowpass_kernel_size': args.teacher_lowpass_kernel_size,
                    'teacher_sobel_weight': args.teacher_sobel_weight,
                    'teacher_laplacian_weight': args.teacher_laplacian_weight,
                    'teacher_highpass_weight': args.teacher_highpass_weight,
                    'teacher_unsharp_strength': args.teacher_unsharp_strength,
                    'teacher_unsharp_kernel_size': args.teacher_unsharp_kernel_size,
                    'target_unsharp_strength': args.target_unsharp_strength,
                    'target_unsharp_kernel_size': args.target_unsharp_kernel_size,
                    'teacher_source': args.teacher_source,
                    'continuous_preserve_enabled': continuous_preserve_enabled(args),
                    'continuous_preserve_teacher_source': continuous_teacher_source,
                    'continuous_preserve_l1_weight': args.continuous_preserve_l1_weight,
                    'continuous_preserve_sobel_weight': args.continuous_preserve_sobel_weight,
                    'continuous_preserve_highpass_weight': args.continuous_preserve_highpass_weight,
                    'delta_teacher_enabled': delta_teacher_loss_enabled(args),
                    'delta_teacher_source': args.delta_teacher_source,
                    'delta_l1_weight': args.delta_l1_weight,
                    'delta_sobel_weight': args.delta_sobel_weight,
                    'delta_laplacian_weight': args.delta_laplacian_weight,
                    'delta_highpass_weight': args.delta_highpass_weight,
                    'delta_highpass_kernel_size': args.delta_highpass_kernel_size,
                    'delta_local_contrast_weight': args.delta_local_contrast_weight,
                    'delta_local_contrast_kernel_size': args.delta_local_contrast_kernel_size,
                    'delta_fft_highfreq_weight': args.delta_fft_highfreq_weight,
                    'delta_fft_highfreq_min_radius': args.delta_fft_highfreq_min_radius,
                    'delta_magnitude_weight': args.delta_magnitude_weight,
                    'vq_weight': args.vq_weight,
                    'loss_spike_threshold': args.loss_spike_threshold,
                    'loss_spike_action': args.loss_spike_action,
                    'loss_spike_dir': str(args.loss_spike_dir) if args.loss_spike_dir is not None else None,
                    'loss_spike_save_images': args.loss_spike_save_images,
                },
                'preview_config': {
                    'preview_source': args.preview_source,
                    'preview_manifest': str(args.preview_manifest),
                    'preview_image_paths': [str(path) for path in fixed_preview_paths],
                },
                'parallel_config': {
                    'multi_gpu': args.multi_gpu,
                    'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
                    'torch_cuda_device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
                    'distributed': bool(dist_info['distributed']),
                    'rank': rank,
                    'world_size': int(dist_info['world_size']),
                    'data_parallel_device_ids': data_parallel_device_ids,
                },
                'adversarial_discriminator_trainable_parameters': (
                    [name for name, _param in discriminator.named_parameters()]
                    if discriminator is not None
                    else []
                ),
                'adversarial_resume_info': adversarial_resume_info,
                'resume_info': resume_info,
                'stop_step': stop_step,
                'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            }, handle, indent=2)

    use_amp = args.amp != 'none' and device.type == 'cuda'
    amp_dtype = torch.float16 if args.amp == 'fp16' else torch.bfloat16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and args.amp == 'fp16')
    start_time = time.time()
    stop_training = False

    for local_epoch in range(args.epochs):
        epoch = epoch_offset + local_epoch
        if sampler is not None:
            sampler.set_epoch(epoch)
        vae.train()
        if not train_encoder_lora:
            freeze_encoder(vae)
        pbar = tqdm(
            loader,
            desc=f'epoch {local_epoch + 1}/{args.epochs} (epoch {epoch}, step {global_step})',
            disable=not is_main,
        )
        for images, paths in pbar:
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            amp_context = torch.autocast(device_type='cuda', dtype=amp_dtype) if use_amp else nullcontext()
            with amp_context:
                teacher_recon = None
                teacher_continuous_recon = None
                delta_teacher_recon = None
                raw_teacher_recon = None
                if teacher_vae is not None:
                    with torch.no_grad():
                        raw_teacher_recon = teacher_reconstruct(teacher_vae, images, args.teacher_source)
                        teacher_recon = raw_teacher_recon
                        teacher_recon = apply_unsharp_minus_one_to_one(
                            teacher_recon,
                            strength=args.teacher_unsharp_strength,
                            kernel_size=args.teacher_unsharp_kernel_size,
                        )
                if continuous_teacher_vae is not None:
                    with torch.no_grad():
                        if continuous_teacher_vae is teacher_vae and continuous_teacher_source == args.teacher_source:
                            teacher_continuous_recon = raw_teacher_recon
                        else:
                            teacher_continuous_recon = teacher_reconstruct(
                                continuous_teacher_vae,
                                images,
                                continuous_teacher_source,
                            )
                if delta_teacher_vae is not None:
                    with torch.no_grad():
                        if (
                            delta_teacher_vae is teacher_vae
                            and args.delta_teacher_source == args.teacher_source
                            and raw_teacher_recon is not None
                        ):
                            delta_teacher_recon = raw_teacher_recon
                        elif (
                            delta_teacher_vae is continuous_teacher_vae
                            and args.delta_teacher_source == continuous_teacher_source
                            and teacher_continuous_recon is not None
                        ):
                            delta_teacher_recon = teacher_continuous_recon
                        else:
                            delta_teacher_recon = teacher_reconstruct(
                                delta_teacher_vae,
                                images,
                                args.delta_teacher_source,
                            )
                recon, _usages, vq_loss = vae(images, codebook_recon_grad=args.codebook_recon_grad)
                student_continuous_recon = (
                    student_continuous_reconstruct(vae, images)
                    if continuous_preserve_enabled(args)
                    else None
                )
                loss, loss_dict = compute_stage1_loss(
                    recon=recon,
                    target=images,
                    vq_loss=vq_loss,
                    args=args,
                    sobel_loss_fn=sobel_loss_fn,
                    perceptual_loss_fn=perceptual_loss_fn,
                    laplacian_loss_fn=laplacian_loss_fn,
                    highpass_loss_fn=highpass_loss_fn,
                    local_contrast_loss_fn=local_contrast_loss_fn,
                    fft_highfreq_loss_fn=fft_highfreq_loss_fn,
                    teacher_lowpass_loss_fn=teacher_lowpass_loss_fn,
                    edge_highpass_loss_fn=edge_highpass_loss_fn,
                    delta_sobel_loss_fn=delta_sobel_loss_fn,
                    delta_laplacian_loss_fn=delta_laplacian_loss_fn,
                    delta_highpass_loss_fn=delta_highpass_loss_fn,
                    delta_local_contrast_loss_fn=delta_local_contrast_loss_fn,
                    delta_fft_highfreq_loss_fn=delta_fft_highfreq_loss_fn,
                    teacher_recon=teacher_recon,
                    delta_teacher_recon=delta_teacher_recon,
                    student_continuous_recon=student_continuous_recon,
                    teacher_continuous_recon=teacher_continuous_recon,
                )
                adv_active = discriminator is not None and global_step >= adv_start_global_step
                if adv_active:
                    set_module_trainable(discriminator, False)
                    discriminator.train()
                    fake_logits_for_generator = discriminator(adversarial_input(recon, args))
                    adv_g_loss = -fake_logits_for_generator.mean()
                    loss = loss + args.adv_weight * adv_g_loss
                    loss_dict['total_loss'] = loss
                    loss_dict['adv_g_loss'] = adv_g_loss
                if not torch.isfinite(loss.detach()).all():
                    bad_terms = {
                        key: float(value.detach().float().item())
                        for key, value in loss_dict.items()
                        if value.numel() == 1 and not torch.isfinite(value.detach()).all()
                    }
                    raise RuntimeError(
                        f'non-finite loss at step={global_step + 1}, epoch={epoch}; '
                        f'bad_terms={bad_terms}'
                    )
                attempted_step = global_step + 1
                if args.loss_spike_threshold > 0 and float(loss.detach().float().item()) > args.loss_spike_threshold:
                    if is_main:
                        record = build_loss_spike_record(
                            attempted_step=attempted_step,
                            epoch=epoch,
                            paths=paths,
                            images=images,
                            recon=recon,
                            loss_dict=loss_dict,
                            teacher_recon=teacher_recon,
                            student_continuous_recon=student_continuous_recon,
                            teacher_continuous_recon=teacher_continuous_recon,
                        )
                        spike_path = write_loss_spike_diagnostic(
                            args=args,
                            record=record,
                            images=images,
                            recon=recon,
                            teacher_recon=teacher_recon,
                            student_continuous_recon=student_continuous_recon,
                            teacher_continuous_recon=teacher_continuous_recon,
                        )
                    else:
                        spike_path = None
                    restore_frozen_codebook_prefix(vae)
                    if args.loss_spike_action == 'skip':
                        optimizer.zero_grad(set_to_none=True)
                        if is_main:
                            pbar.write(
                                f'skipped loss spike at attempted_step={attempted_step}; '
                                f'loss={float(loss.detach().float().item()):.6f}; diagnostic={spike_path}'
                            )
                        continue
                    raise RuntimeError(
                        f'loss spike at attempted_step={attempted_step}, epoch={epoch}; '
                        f'loss={float(loss.detach().float().item()):.6f}; diagnostic={spike_path}'
                    )
            scaler.scale(loss).backward()
            if args.grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_([param for _, param in trainable], args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            restore_frozen_codebook_prefix(vae)

            if discriminator is not None and discriminator_optimizer is not None and global_step >= adv_start_global_step:
                set_module_trainable(discriminator, True)
                discriminator.train()
                discriminator_optimizer.zero_grad(set_to_none=True)
                with amp_context:
                    real_logits = discriminator(adversarial_input(images.detach(), args))
                    fake_logits = discriminator(adversarial_input(recon.detach(), args))
                    adv_d_loss = discriminator_hinge_loss(real_logits, fake_logits)
                if not torch.isfinite(adv_d_loss.detach()).all():
                    raise RuntimeError(
                        f'non-finite adversarial discriminator loss at step={global_step + 1}, '
                        f'loss={float(adv_d_loss.detach().float().item())}'
                    )
                scaler.scale(adv_d_loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(discriminator_optimizer)
                    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), args.grad_clip)
                scaler.step(discriminator_optimizer)
                scaler.update()
                loss_dict['adv_d_loss'] = adv_d_loss.detach()
                loss_dict['adv_real_logits'] = real_logits.detach().float().mean()
                loss_dict['adv_fake_logits'] = fake_logits.detach().float().mean()

            global_step += 1
            if args.log_every > 0 and global_step % args.log_every == 0:
                log_values = loss_dict_to_log_values(loss_dict, dist_info)
                if is_main:
                    pbar.set_postfix({
                        'loss': f'{log_values["total_loss"]:.4f}',
                        'mse': f'{log_values["mse_loss"]:.4f}',
                        'l1': f'{log_values["l1_loss"]:.4f}',
                        'sobel': f'{log_values["sobel_loss"]:.4f}',
                        'perc': f'{log_values["perceptual_loss"]:.4f}',
                        'lap': f'{log_values["laplacian_loss"]:.4f}',
                        'hp': f'{log_values["highpass_loss"]:.4f}',
                        'lc': f'{log_values["local_contrast_loss"]:.4f}',
                        'fft': f'{log_values["fft_highfreq_loss"]:.4f}',
                        'ehp': f'{log_values["edge_highpass_loss"]:.4f}',
                        'tlp': f'{log_values["teacher_lowpass_loss"]:.4f}',
                        'thp': f'{log_values["teacher_highpass_loss"]:.4f}',
                        'cpl1': f'{log_values["continuous_preserve_l1_loss"]:.4f}',
                        'cps': f'{log_values["continuous_preserve_sobel_loss"]:.4f}',
                        'cphp': f'{log_values["continuous_preserve_highpass_loss"]:.4f}',
                        'dlc': f'{log_values["delta_local_contrast_loss"]:.4f}',
                        'dfft': f'{log_values["delta_fft_highfreq_loss"]:.4f}',
                        'dmag': f'{log_values["delta_magnitude_loss"]:.4f}',
                        'advg': f'{log_values["adv_g_loss"]:.4f}',
                        'advd': f'{log_values["adv_d_loss"]:.4f}',
                        'vq': f'{log_values["vq_loss"]:.4f}',
                    })
                    with loss_log_path.open('a') as handle:
                        handle.write(json.dumps({'step': global_step, 'epoch': epoch, **log_values}) + '\n')
                    if writer is not None:
                        for key, value in log_values.items():
                            writer.add_scalar(f'loss/{key}', value, global_step)
            if is_main and args.preview_every > 0 and global_step % args.preview_every == 0:
                preview_nrow = fixed_preview_batch.shape[0] if fixed_preview_batch is not None else min(args.preview_images, images.shape[0])
                grid = render_preview_grid(
                    vae=vae,
                    images=images,
                    recon=recon,
                    fixed_preview_batch=fixed_preview_batch,
                    preview_images=args.preview_images,
                    freeze_encoder_after_preview=not train_encoder_lora,
                )
                save_image(denorm(grid), preview_dir / f'step_{global_step:07d}.png', nrow=preview_nrow)
            if is_main and args.save_every > 0 and global_step % args.save_every == 0:
                save_checkpoint(
                    args.output_dir / 'stage1-last.pth',
                    vae,
                    optimizer,
                    args,
                    report,
                    global_step,
                    epoch,
                    discriminator=discriminator,
                    discriminator_optimizer=discriminator_optimizer,
                )
            if is_main and args.keep_checkpoints_every > 0 and global_step % args.keep_checkpoints_every == 0:
                save_checkpoint(
                    args.output_dir / f'stage1-step-{global_step:07d}.pth',
                    vae,
                    optimizer,
                    args,
                    report,
                    global_step,
                    epoch,
                    discriminator=discriminator,
                    discriminator_optimizer=discriminator_optimizer,
                )
            if stop_step > 0 and global_step >= stop_step:
                stop_training = True
                break
        if stop_training:
            break

    if is_main:
        final_epoch = epoch if 'epoch' in locals() else epoch_offset
        save_checkpoint(
            args.output_dir / 'stage1-last.pth',
            vae,
            optimizer,
            args,
            report,
            global_step,
            final_epoch,
            discriminator=discriminator,
            discriminator_optimizer=discriminator_optimizer,
        )
    if writer is not None:
        writer.close()
    elapsed = (time.time() - start_time) / 3600.0
    if is_main:
        print(f'finished stage1 training: steps={global_step}, elapsed_hours={elapsed:.2f}, ckpt={args.output_dir / "stage1-last.pth"}')
    if dist_info['distributed']:
        varsr_dist.barrier()
        varsr_dist.finalize()


if __name__ == '__main__':
    main()
