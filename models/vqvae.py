"""
References:
- VectorQuantizer2: https://github.com/CompVis/taming-transformers/blob/3ba01b241669f5ade541ce990f7650a3b8f65318/taming/modules/vqvae/quantize.py#L110
- GumbelQuantize: https://github.com/CompVis/taming-transformers/blob/3ba01b241669f5ade541ce990f7650a3b8f65318/taming/modules/vqvae/quantize.py#L213
- VQVAE (VQModel): https://github.com/CompVis/stable-diffusion/blob/21f890f9da3cfbeaba8e2ac3c425ee9e998d5229/ldm/models/autoencoder.py#L14
"""
import os
import fnmatch
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .basic_vae import Decoder, Encoder
from .quant import VectorQuantizer2


def _find_lora_target_modules(module: nn.Module) -> List[str]:
    return [
        name for name, child in module.named_modules()
        if name and isinstance(child, (nn.Conv2d, nn.Linear))
    ]


def _match_lora_pattern(name: str, pattern: str) -> bool:
    return pattern in name or fnmatch.fnmatch(name, pattern)


def _filter_lora_target_modules(
    target_modules: Sequence[str],
    include: Optional[Sequence[str]] = None,
    exclude: Optional[Sequence[str]] = None,
) -> List[str]:
    include = tuple(pattern for pattern in (include or ()) if pattern)
    exclude = tuple(pattern for pattern in (exclude or ()) if pattern)
    filtered = []
    for name in target_modules:
        if include and not any(_match_lora_pattern(name, pattern) for pattern in include):
            continue
        if exclude and any(_match_lora_pattern(name, pattern) for pattern in exclude):
            continue
        filtered.append(name)
    return filtered


def _load_codebook_vectors(vectors_or_path: Union[str, os.PathLike, torch.Tensor]) -> torch.Tensor:
    if torch.is_tensor(vectors_or_path):
        return vectors_or_path
    if not isinstance(vectors_or_path, (str, os.PathLike)):
        raise TypeError(f'expected a tensor or path, got {type(vectors_or_path)!r}')
    payload = torch.load(vectors_or_path, map_location='cpu')
    if torch.is_tensor(payload):
        return payload
    if isinstance(payload, dict):
        for key in ('centers', 'cluster_centers', 'cluster_centers_', 'kmeans_centers', 'codebook_centers'):
            value = payload.get(key)
            if torch.is_tensor(value):
                return value
    raise KeyError(f'could not find codebook centers tensor in {vectors_or_path}')


class VQVAE(nn.Module):
    def __init__(
        self, vocab_size=4096, z_channels=32, ch=128, dropout=0.0,
        beta=0.25,              # commitment loss weight
        using_znorm=False,      # whether to normalize when computing the nearest neighbors
        quant_conv_ks=3,        # quant conv kernel size
        quant_resi=0.5,         # 0.5 means \phi(x) = 0.5conv(x) + (1-0.5)x
        share_quant_resi=4,     # use 4 \phi layers for K scales: partially-shared \phi
        default_qresi_counts=0, # if is 0: automatically set to len(v_patch_nums)
        v_patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16), # number of patches for each scale, h_{1 to K} = w_{1 to K} = v_patch_nums[k]
        test_mode=True,
    ):
        super().__init__()
        self.test_mode = test_mode
        self.V, self.Cvae = vocab_size, z_channels
        # ddconfig is copied from https://github.com/CompVis/latent-diffusion/blob/e66308c7f2e64cb581c6d27ab6fbeb846828253b/models/first_stage_models/vq-f16/config.yaml
        ddconfig = dict(
            dropout=dropout, ch=ch, z_channels=z_channels,
            in_channels=3, ch_mult=(1, 1, 2, 2, 4), num_res_blocks=2,   # from vq-f16/config.yaml above
            using_sa=True, using_mid_sa=True,                           # from vq-f16/config.yaml above
            # resamp_with_conv=True,   # always True, removed.
        )
        ddconfig.pop('double_z', None)  # only KL-VAE should use double_z=True
        self.encoder = Encoder(double_z=False, **ddconfig)
        self.decoder = Decoder(**ddconfig)

        self.vocab_size = vocab_size
        self.downsample = 2 ** (len(ddconfig['ch_mult'])-1)
        self.quantize: VectorQuantizer2 = VectorQuantizer2(
            vocab_size=vocab_size, Cvae=self.Cvae, using_znorm=using_znorm, beta=beta,
            default_qresi_counts=default_qresi_counts, v_patch_nums=v_patch_nums, quant_resi=quant_resi, share_quant_resi=share_quant_resi,
        )
        self.quant_conv = torch.nn.Conv2d(self.Cvae, self.Cvae, quant_conv_ks, stride=1, padding=quant_conv_ks//2)
        self.post_quant_conv = torch.nn.Conv2d(self.Cvae, self.Cvae, quant_conv_ks, stride=1, padding=quant_conv_ks//2)

        if self.test_mode:
            self.eval()
            [p.requires_grad_(False) for p in self.parameters()]

    def encode_to_ze(self, inp: torch.Tensor, apply_quant_conv: bool = True) -> torch.Tensor:
        z_e = self.encoder(inp)
        return self.quant_conv(z_e) if apply_quant_conv else z_e

    def expand_codebook(self, new_vectors: torch.Tensor, freeze_old: bool = True) -> Tuple[int, int]:
        old_vocab_size, new_vocab_size = self.quantize.expand_codebook(new_vectors, freeze_old=freeze_old)
        self.V = self.vocab_size = new_vocab_size
        return old_vocab_size, new_vocab_size

    def freeze_encoder(self):
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad_(False)

    def inject_lora_adapters(
        self,
        parts: Sequence[str] = ('decoder',),
        rank: int = 16,
        alpha: Optional[int] = None,
        dropout: float = 0.0,
        adapter_name: str = 'default',
        target_include: Optional[Sequence[str]] = None,
        target_exclude: Optional[Sequence[str]] = None,
    ) -> Dict[str, List[str]]:
        try:
            from peft import LoraConfig
        except ImportError as exc:
            raise ImportError('peft is required for VQ-VAE LoRA injection; install it in the varsr env first.') from exc
        try:
            from peft import inject_adapter_in_model
        except ImportError:
            inject_adapter_in_model = None
            from peft import get_peft_model
        else:
            get_peft_model = None

        injected: Dict[str, List[str]] = {}
        for part in parts:
            if part not in {'encoder', 'decoder'}:
                raise ValueError(f'unsupported LoRA part {part!r}; expected encoder or decoder')
            module = getattr(self, part)
            target_modules = _filter_lora_target_modules(
                _find_lora_target_modules(module),
                include=target_include,
                exclude=target_exclude,
            )
            if not target_modules:
                raise ValueError(f'no Conv2d/Linear modules found under VQ-VAE {part}')
            config = LoraConfig(
                r=rank,
                lora_alpha=alpha or rank,
                lora_dropout=dropout,
                bias='none',
                target_modules=target_modules,
            )
            if inject_adapter_in_model is not None:
                module = inject_adapter_in_model(config, module, adapter_name=adapter_name)
            else:
                module = get_peft_model(module, config, adapter_name=adapter_name)
            setattr(self, part, module)
            for name, param in module.named_parameters():
                if 'lora_' in name:
                    param.requires_grad_(True)
            injected[part] = target_modules
        return injected

    def prepare_codebook_decoder_lora_stage1(
        self,
        kmeans_centers: Union[str, os.PathLike, torch.Tensor],
        lora_rank: int = 16,
        lora_alpha: Optional[int] = None,
        lora_dropout: float = 0.0,
        lora_parts: Sequence[str] = ('decoder',),
        adapter_name: str = 'stage1_decoder',
        lora_target_include: Optional[Sequence[str]] = None,
        lora_target_exclude: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        for param in self.parameters():
            param.requires_grad_(False)
        centers = _load_codebook_vectors(kmeans_centers)
        old_vocab_size, new_vocab_size = self.expand_codebook(centers, freeze_old=True)
        self.quantize.embedding.weight.requires_grad_(True)
        self.freeze_encoder()
        injected = self.inject_lora_adapters(
            parts=lora_parts,
            rank=lora_rank,
            alpha=lora_alpha,
            dropout=lora_dropout,
            adapter_name=adapter_name,
            target_include=lora_target_include,
            target_exclude=lora_target_exclude,
        )
        return {
            'old_vocab_size': old_vocab_size,
            'new_vocab_size': new_vocab_size,
            'lora_parts': list(lora_parts),
            'lora_targets': injected,
            'lora_target_include': list(lora_target_include or []),
            'lora_target_exclude': list(lora_target_exclude or []),
        }

    def restore_frozen_codebook_prefix(self):
        self.quantize.restore_frozen_codebook_prefix()

    def quantize_with_codebook_recon_grad(
        self,
        f_BChw: torch.Tensor,
        ret_usages: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[float]], torch.Tensor]:
        quantize = self.quantize
        if f_BChw.dtype != torch.float32:
            f_BChw = f_BChw.float()

        B, C, H, W = f_BChw.shape
        f_target = f_BChw.detach()
        f_rest = f_target.clone()
        f_hat = torch.zeros_like(f_target)
        vocab_hit_V = torch.zeros(quantize.vocab_size, dtype=torch.float, device=f_BChw.device)
        codebook_loss = f_BChw.new_zeros(())
        commitment_loss = f_BChw.new_zeros(())
        SN = len(quantize.v_patch_nums)

        for si, pn in enumerate(quantize.v_patch_nums):
            with torch.no_grad():
                rest_NC = (
                    F.interpolate(f_rest, size=(pn, pn), mode='area').permute(0, 2, 3, 1).reshape(-1, C)
                    if si != SN - 1
                    else f_rest.permute(0, 2, 3, 1).reshape(-1, C)
                )
                embedding_weight = quantize.embedding.weight.detach()
                if quantize.using_znorm:
                    idx_N = torch.argmax(
                        F.normalize(rest_NC, dim=-1) @ F.normalize(embedding_weight.T, dim=0),
                        dim=1,
                    )
                else:
                    d_no_grad = torch.sum(rest_NC.square(), dim=1, keepdim=True) + torch.sum(
                        embedding_weight.square(), dim=1, keepdim=False
                    )
                    d_no_grad.addmm_(rest_NC, embedding_weight.T, alpha=-2, beta=1)
                    idx_N = torch.argmin(d_no_grad, dim=1)
                if ret_usages:
                    vocab_hit_V.add_(idx_N.bincount(minlength=quantize.vocab_size).float())

            idx_Bhw = idx_N.view(B, pn, pn)
            h_BChw = quantize.embedding(idx_Bhw).permute(0, 3, 1, 2).contiguous()
            if si != SN - 1:
                h_BChw = F.interpolate(h_BChw, size=(H, W), mode='bicubic').contiguous()
            h_BChw = quantize.quant_resi[si / (SN - 1)](h_BChw)
            f_hat = f_hat + h_BChw
            f_rest = f_rest - h_BChw.detach()
            codebook_loss = codebook_loss + F.mse_loss(f_hat, f_target)
            commitment_loss = commitment_loss + F.mse_loss(f_hat.detach(), f_BChw).mul(quantize.beta)

        vq_loss = (codebook_loss + commitment_loss) / SN
        usages = None
        if ret_usages:
            margin = (f_BChw.numel() / f_BChw.shape[1]) / quantize.vocab_size * 0.08
            usages = [(vocab_hit_V >= margin).float().mean().item() * 100]
        return f_hat, usages, vq_loss

    # ===================== `forward` is only used in VAE training =====================
    def forward(self, inp, ret_usages=False, codebook_recon_grad: bool = False):   # -> rec_B3HW, idx_N, loss
        VectorQuantizer2.forward
        f = self.quant_conv(self.encoder(inp))
        if codebook_recon_grad:
            f_hat, usages, vq_loss = self.quantize_with_codebook_recon_grad(f, ret_usages=ret_usages)
        else:
            f_hat, usages, vq_loss = self.quantize(f, ret_usages=ret_usages)
        return self.decoder(self.post_quant_conv(f_hat)), usages, vq_loss
    # ===================== `forward` is only used in VAE training =====================

    def fhat_to_img(self, f_hat: torch.Tensor):
        return self.decoder(self.post_quant_conv(f_hat)).clamp_(-1, 1)

    def img_to_idxBl(self, inp_img_no_grad: torch.Tensor, v_patch_nums: Optional[Sequence[Union[int, Tuple[int, int]]]] = None) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        f = self.quant_conv(self.encoder(inp_img_no_grad))
        return self.quantize.f_to_idxBl_or_fhat(f, to_fhat=False, v_patch_nums=v_patch_nums)

    def idxBl_to_img(self, ms_idx_Bl: List[torch.Tensor], same_shape: bool, last_one=False) -> Union[List[torch.Tensor], torch.Tensor]:
        B = ms_idx_Bl[0].shape[0]
        ms_h_BChw = []
        for idx_Bl in ms_idx_Bl:
            l = idx_Bl.shape[1]
            pn = round(l ** 0.5)
            ms_h_BChw.append(self.quantize.embedding(idx_Bl).transpose(1, 2).view(B, self.Cvae, pn, pn))
        return self.embed_to_img(ms_h_BChw=ms_h_BChw, all_to_max_scale=same_shape, last_one=last_one)

    def embed_to_img(self, ms_h_BChw: List[torch.Tensor], all_to_max_scale: bool, last_one=False) -> Union[List[torch.Tensor], torch.Tensor]:
        if last_one:
            return self.decoder(self.post_quant_conv(self.quantize.embed_to_fhat(ms_h_BChw, all_to_max_scale=all_to_max_scale, last_one=True))).clamp_(-1, 1)
        else:
            return [self.decoder(self.post_quant_conv(f_hat)).clamp_(-1, 1) for f_hat in self.quantize.embed_to_fhat(ms_h_BChw, all_to_max_scale=all_to_max_scale, last_one=False)]

    def img_to_reconstructed_img(self, x, v_patch_nums: Optional[Sequence[Union[int, Tuple[int, int]]]] = None, last_one=False) -> List[torch.Tensor]:
        f = self.quant_conv(self.encoder(x))
        f_hat_or_idx_Bl, _idx_N_list = self.quantize.f_to_idxBl_or_fhat(f, to_fhat=True, v_patch_nums=v_patch_nums)
        num_scales = len(v_patch_nums or self.quantize.v_patch_nums)
        ls_f_hat_BChw = f_hat_or_idx_Bl[:num_scales]
        if last_one:
            return self.decoder(self.post_quant_conv(ls_f_hat_BChw[-1])).clamp_(-1, 1)
        else:
            return [self.decoder(self.post_quant_conv(f_hat)).clamp_(-1, 1) for f_hat in ls_f_hat_BChw]

    def load_state_dict(self, state_dict: Dict[str, Any], strict=True, assign=False):
        state_dict = dict(state_dict)
        emb_key = 'quantize.embedding.weight'
        if emb_key in state_dict and state_dict[emb_key].shape != self.quantize.embedding.weight.shape:
            resized = self.quantize.embedding.weight.detach().clone()
            src = state_dict[emb_key]
            rows = min(src.shape[0], resized.shape[0])
            cols = min(src.shape[1], resized.shape[1])
            resized[:rows, :cols].copy_(src[:rows, :cols])
            state_dict[emb_key] = resized
        ema_key = 'quantize.ema_vocab_hit_SV'
        if ema_key in state_dict and state_dict[ema_key].shape != self.quantize.ema_vocab_hit_SV.shape:
            state_dict[ema_key] = self.quantize.ema_vocab_hit_SV
        return super().load_state_dict(state_dict=state_dict, strict=strict, assign=assign)
