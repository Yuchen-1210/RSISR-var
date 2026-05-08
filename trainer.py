import time
from typing import List, Optional, Tuple, Union
import os
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

import dist
from models import VAR_RoPE, VQVAE, VectorQuantizer2
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor, CLIPVisionModel
from utils.amp_sc import AmpOptimizer
from utils.misc import MetricLogger, TensorboardLogger
import wandb
import torch.nn.functional as F
from test_varsr import metrics, numpy_to_pil, pt_to_numpy
from myutils.wavelet_color_fix import wavelet_color_fix, adain_color_fix

Ten = torch.Tensor
FTen = torch.Tensor
ITen = torch.LongTensor
BTen = torch.BoolTensor


class LuminanceOrderConsistencyLoss(nn.Module):
    def __init__(self, patch_size: int = 8, threshold: float = 0.1):
        super().__init__()
        self.patch_size = int(patch_size)
        self.threshold = float(threshold)
        self.offsets = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    @staticmethod
    def _to_y(x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            return x
        r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        return 0.299 * r + 0.587 * g + 0.114 * b

    @staticmethod
    def _shift_with_border(x: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
        y = torch.roll(x, shifts=(dy, dx), dims=(2, 3))
        if dy > 0:
            y[:, :, :dy, :] = x[:, :, :1, :].expand(-1, -1, dy, -1)
        elif dy < 0:
            y[:, :, dy:, :] = x[:, :, -1:, :].expand(-1, -1, -dy, -1)
        if dx > 0:
            y[:, :, :, :dx] = x[:, :, :, :1].expand(-1, -1, -1, dx)
        elif dx < 0:
            y[:, :, :, dx:] = x[:, :, :, -1:].expand(-1, -1, -1, -dx)
        return y

    def forward(self, target_01: torch.Tensor, pred_01: torch.Tensor) -> torch.Tensor:
        target = F.avg_pool2d(self._to_y(target_01).detach(), self.patch_size, stride=self.patch_size)
        pred = F.avg_pool2d(self._to_y(pred_01), self.patch_size, stride=self.patch_size)
        losses = []
        for dy, dx in self.offsets:
            d_target = target - self._shift_with_border(target, dy, dx)
            d_pred = pred - self._shift_with_border(pred, dy, dx)
            weight = (d_target.abs() >= self.threshold).float() if self.threshold > 0 else 1.0
            losses.append(F.relu(-(d_pred * d_target)) * weight)
        return torch.stack(losses, dim=0).mean()


class VARTrainer(object):
    def __init__(
        self, device, patch_nums: Tuple[int, ...], resos: Tuple[int, ...],
        vae_local: VQVAE, var_wo_ddp, var: DDP, 
        text_encoder, clip_vision, exp_name,
        var_opt: AmpOptimizer, label_smooth: float, wandb_flag=False,
        cac_mse_weight: float = 0.0, cac_edge_weight: float = 0.0,
        cac_ltoc_weight: float = 0.0, cac_ltoc_patch_size: int = 8,
    ):
        super(VARTrainer, self).__init__()
        
        self.var, self.vae_local, self.quantize_local = var, vae_local, vae_local.quantize
        self.quantize_local: VectorQuantizer2
        self.var_wo_ddp: VAR = var_wo_ddp  # after torch.compile
        self.var_opt = var_opt
        self.wandb_flag = wandb_flag
        self.exp_name = exp_name

        del self.var_wo_ddp.rng
        self.var_wo_ddp.rng = torch.Generator(device=device)
        
        self.text_encoder = text_encoder
        self.clip_vision = clip_vision
        self.label_smooth = label_smooth
        self.train_loss = nn.CrossEntropyLoss(label_smoothing=label_smooth, reduction='none')
        self.val_loss = nn.CrossEntropyLoss(label_smoothing=0.0, reduction='mean')
        self.cac_mse_weight = float(cac_mse_weight)
        self.cac_edge_weight = float(cac_edge_weight)
        self.cac_ltoc_weight = float(cac_ltoc_weight)
        self.cac_loss_enabled = bool(getattr(var_wo_ddp, "use_cac", False)) and (self.cac_mse_weight > 0 or self.cac_edge_weight > 0 or self.cac_ltoc_weight > 0)
        self.luminance_order_loss = LuminanceOrderConsistencyLoss(patch_size=cac_ltoc_patch_size).to(device)
        self.L = sum(pn * pn for pn in patch_nums)
        self.last_l = patch_nums[-1] * patch_nums[-1]
        self.loss_weight = []
        self.loss_weight = torch.ones(1, self.L, device=device) / self.L
        self.start_token = self.L - patch_nums[-1] * patch_nums[-1]
        
        self.patch_nums, self.resos = patch_nums, resos
        self.begin_ends = []
        cur = 0
        for i, pn in enumerate(patch_nums):
            self.begin_ends.append((cur, cur + pn * pn))
            cur += pn*pn
        
        self.prog_it = 0
        self.last_prog_si = -1
        self.first_prog = True

    def _decode_logits_to_img(self, logits_BLV: torch.Tensor, gt_idx_Bl: List[torch.Tensor], mask_wo_prev_stages, cb_h_Br: Optional[torch.Tensor] = None) -> torch.Tensor:
        pred_BL = logits_BLV.argmax(dim=-1).long()
        ms_idx_Bl = []
        cur = 0
        for stage_idx, pn in enumerate(self.patch_nums):
            stage_len = pn * pn
            if stage_idx == len(self.patch_nums) - 1 and pred_BL.shape[1] - cur != stage_len:
                full_last_idx = gt_idx_Bl[len(self.patch_nums) - 1].clone()
                full_last_idx[mask_wo_prev_stages] = pred_BL[:, cur:].reshape(-1)
                ms_idx_Bl.append(full_last_idx)
                cur = pred_BL.shape[1]
            else:
                ms_idx_Bl.append(pred_BL[:, cur:cur + stage_len])
                cur += stage_len
        if cb_h_Br is not None and getattr(self.var_wo_ddp, "use_cac", False):
            return self.vae_local.idxBl_to_img_lora(ms_idx_Bl, cb_h_Br, same_shape=True, last_one=True)
        return self.vae_local.idxBl_to_img(ms_idx_Bl, same_shape=True, last_one=True)

    @staticmethod
    def _pm1_to_01(x: torch.Tensor) -> torch.Tensor:
        return x.add(1.0).mul(0.5).clamp(0.0, 1.0)

    @staticmethod
    def _sobel(x: torch.Tensor) -> torch.Tensor:
        sobel_x = torch.tensor(
            [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
            dtype=x.dtype, device=x.device,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
            dtype=x.dtype, device=x.device,
        ).view(1, 1, 3, 3)
        gx = F.conv2d(x, sobel_x.repeat(x.shape[1], 1, 1, 1), padding=1, groups=x.shape[1])
        gy = F.conv2d(x, sobel_y.repeat(x.shape[1], 1, 1, 1), padding=1, groups=x.shape[1])
        return torch.sqrt(gx.square() + gy.square() + 1e-12)

    def _cac_loss_terms(self, pred_pm1: torch.Tensor, target_pm1: torch.Tensor):
        pred_01 = self._pm1_to_01(pred_pm1)
        target_01 = self._pm1_to_01(target_pm1)
        mse_loss = F.mse_loss(pred_01, target_01) if self.cac_mse_weight > 0 else pred_01.new_zeros(())
        edge_loss = F.l1_loss(self._sobel(pred_01), self._sobel(target_01)) if self.cac_edge_weight > 0 else pred_01.new_zeros(())
        ltoc_loss = self.luminance_order_loss(target_01, pred_01) if self.cac_ltoc_weight > 0 else pred_01.new_zeros(())
        weighted = self.cac_mse_weight * mse_loss + self.cac_edge_weight * edge_loss + self.cac_ltoc_weight * ltoc_loss
        return weighted, mse_loss, edge_loss, ltoc_loss

    @staticmethod
    def _batch_psnr(pred_pm1: torch.Tensor, target_pm1: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        pred = pred_pm1.add(1.0).mul(0.5).clamp(0.0, 1.0)
        target = target_pm1.add(1.0).mul(0.5).clamp(0.0, 1.0)
        mse = (pred - target).square().flatten(1).mean(dim=1).clamp_min(eps)
        return -10.0 * torch.log10(mse)

    @staticmethod
    def _batch_psnr_01(pred_01: torch.Tensor, target_pm1: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        target_01 = target_pm1.add(1.0).mul(0.5).clamp(0.0, 1.0)
        pred_01 = pred_01.clamp(0.0, 1.0)
        mse = (pred_01 - target_01).square().flatten(1).mean(dim=1).clamp_min(eps)
        return -10.0 * torch.log10(mse)
    
    @torch.no_grad()
    def eval_ep(self, ld_val: DataLoader):
        tot = 0
        L_mean, L_tail, diff_sum, acc_mean, acc_tail, psnr_sum = 0, 0, 0, 0, 0, 0
        cac_mse_sum, cac_edge_sum, cac_ltoc_sum = 0, 0, 0
        stt = time.time()
        training = self.var_wo_ddp.training
        self.var_wo_ddp.eval()
        for batch in ld_val:

            inp_B3HW = batch["pixel_values"].to(dist.get_device(), non_blocking=True)
            lr_inp = batch["conditioning_pixel_values"].to(dist.get_device(), non_blocking=True)
            label_B = batch["label_B"].to(dist.get_device(), non_blocking=True)
            B, V = inp_B3HW.shape[0], self.vae_local.vocab_size
            gt_idx_Bl, idx_N_list = self.vae_local.img_to_idxBl(inp_B3HW)
            gt_BL = torch.cat(gt_idx_Bl[0:len(self.patch_nums)], dim=1)
            x_BLCv_wo_first_l: Ten = self.quantize_local.idxBl_to_var_input(idx_N_list)

            with torch.no_grad():
                self.var_wo_ddp.forward
                logits_BLV, diff_loss, _, mask_wo_prev_stages, cb_h_Br = self.var(x_BLCv_wo_first_l, label_B, lr_inp, text_hidden=None,
                                    last_layer_gt = gt_idx_Bl[-1], last_layer_gt_discrete = gt_idx_Bl[-2], lr_inp_scale = None)
            gt_BL = torch.cat((gt_BL[:, :-self.var_wo_ddp.last_level_pns], gt_BL[:, -self.var_wo_ddp.last_level_pns:][mask_wo_prev_stages].view(B,-1)), dim=1)
            L_mean += self.val_loss(logits_BLV.contiguous().data.view(-1, V), gt_BL.view(-1)) * B
            L_tail += self.val_loss(logits_BLV.contiguous().data[:, self.start_token:].reshape(-1, V), gt_BL[:, self.start_token:].reshape(-1)) * B
            diff_sum += diff_loss * B
            acc_mean += (logits_BLV.contiguous().data.argmax(dim=-1) == gt_BL).sum() * (100/gt_BL.shape[1])
            acc_tail += (logits_BLV.contiguous().data[:, self.start_token:].argmax(dim=-1) == gt_BL[:, self.start_token:]).sum() * (100 / (gt_BL.shape[1]-self.start_token))
            pred_pm1 = self._decode_logits_to_img(logits_BLV, gt_idx_Bl, mask_wo_prev_stages, cb_h_Br=cb_h_Br)
            psnr_sum += self._batch_psnr(pred_pm1, inp_B3HW).sum()
            if self.cac_loss_enabled:
                _, cac_mse, cac_edge, cac_ltoc = self._cac_loss_terms(pred_pm1, inp_B3HW)
                cac_mse_sum += cac_mse * B
                cac_edge_sum += cac_edge * B
                cac_ltoc_sum += cac_ltoc * B

            tot += B
        self.var_wo_ddp.train(training)
        
        stats = L_mean.new_tensor([
            L_mean.item(), L_tail.item(), diff_sum.item(), acc_mean.item(), acc_tail.item(), psnr_sum.item(),
            cac_mse_sum.item() if hasattr(cac_mse_sum, "item") else cac_mse_sum,
            cac_edge_sum.item() if hasattr(cac_edge_sum, "item") else cac_edge_sum,
            cac_ltoc_sum.item() if hasattr(cac_ltoc_sum, "item") else cac_ltoc_sum,
            tot,
        ])
        dist.allreduce(stats)
        tot = round(stats[-1].item())
        stats /= tot
        L_mean, L_tail, diff_loss, acc_mean, acc_tail, psnr, cac_mse, cac_edge, cac_ltoc, _ = stats.tolist()
        total_loss = L_mean + 2.0 * diff_loss + self.cac_mse_weight * cac_mse + self.cac_edge_weight * cac_edge + self.cac_ltoc_weight * cac_ltoc
        return L_mean, L_tail, acc_mean, acc_tail, psnr, total_loss, cac_mse, cac_edge, cac_ltoc, tot, time.time()-stt

    @torch.no_grad()
    def eval_ar_psnr(
        self,
        ld_val: DataLoader,
        limit: int = 0,
        cfg: float = 7.0,
        top_k: int = 1,
        top_p: float = 0.75,
        seed: int = 20260508,
        max_batch_size: int = 0,
    ):
        stt = time.time()
        training = self.var_wo_ddp.training
        self.var_wo_ddp.eval()

        world_size = max(1, dist.get_world_size())
        local_limit = 0
        if limit and limit > 0:
            local_limit = int(limit) // world_size
            if dist.get_rank() < int(limit) % world_size:
                local_limit += 1

        tot = 0
        psnr_sum = torch.zeros((), device=dist.get_device())
        amp_enabled = str(dist.get_device()).startswith('cuda')
        for batch in ld_val:
            if local_limit and tot >= local_limit:
                break

            inp_B3HW = batch["pixel_values"].to(dist.get_device(), non_blocking=True)
            lr_inp = batch["conditioning_pixel_values"].to(dist.get_device(), non_blocking=True)
            label_B = batch["label_B"].to(dist.get_device(), non_blocking=True)

            if local_limit:
                keep = min(inp_B3HW.shape[0], local_limit - tot)
                inp_B3HW = inp_B3HW[:keep]
                lr_inp = lr_inp[:keep]
                label_B = label_B[:keep]

            batch_B = inp_B3HW.shape[0]
            if batch_B <= 0:
                continue

            chunk_size = int(max_batch_size) if max_batch_size and max_batch_size > 0 else batch_B
            for start in range(0, batch_B, chunk_size):
                end = min(start + chunk_size, batch_B)
                cur_inp = inp_B3HW[start:end]
                cur_lr = lr_inp[start:end]
                cur_label = label_B[start:end]
                B = cur_inp.shape[0]

                if seed is not None and seed >= 0:
                    cur_seed = int(seed) + dist.get_rank() * 100000 + tot + start
                    torch.manual_seed(cur_seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(cur_seed)

                with torch.autocast('cuda', enabled=amp_enabled, dtype=torch.float16, cache_enabled=True):
                    pred_01 = self.var_wo_ddp.autoregressive_infer_cfg(
                        B=B,
                        cfg=cfg,
                        top_k=top_k,
                        top_p=top_p,
                        text_hidden=None,
                        lr_inp=cur_lr,
                        negative_text=None,
                        label_B=cur_label,
                        lr_inp_scale=None,
                        tile_flag=False,
                        more_smooth=False,
                    )

                psnr_sum += self._batch_psnr_01(pred_01.float(), cur_inp).sum()
                tot += B

        self.var_wo_ddp.train(training)

        stats = psnr_sum.new_tensor([psnr_sum.item(), tot])
        dist.allreduce(stats)
        tot = round(stats[-1].item())
        psnr = (stats[0] / max(tot, 1)).item()
        return psnr, tot, time.time()-stt
    
    def train_step(
        self, it: int, g_it: int, stepping: bool, metric_lg: MetricLogger,
        inp_B3HW: FTen, lr_inp: Union[ITen, FTen], label_B,
        text, prog_si: int, prog_wp_it: float, lr, wd,
    ) -> Tuple[Optional[Union[Ten, float]], Optional[float]]:
        # if progressive training
        self.var_wo_ddp.prog_si = self.vae_local.quantize.prog_si = prog_si
        if self.last_prog_si != prog_si:
            if self.last_prog_si != -1: self.first_prog = False
            self.last_prog_si = prog_si
            self.prog_it = 0
        self.prog_it += 1
        prog_wp = max(min(self.prog_it / prog_wp_it, 1), 0.01)
        if self.first_prog: prog_wp = 1    # no prog warmup at first prog stage, as it's already solved in wp
        if prog_si == len(self.patch_nums) - 1: prog_si = -1    # max prog, as if no prog
        
        # forward
        B, V = inp_B3HW.shape[0], self.vae_local.vocab_size
        self.var.require_backward_grad_sync = stepping
        
        with torch.no_grad():
            gt_idx_Bl, idx_N_list = self.vae_local.img_to_idxBl(inp_B3HW)
            gt_BL = torch.cat(gt_idx_Bl[0:len(self.patch_nums)], dim=1)
            x_BLCv_wo_first_l: Ten = self.quantize_local.idxBl_to_var_input(idx_N_list)

        with self.var_opt.amp_ctx:
            self.var_wo_ddp.forward
            logits_BLV, diff_loss, out_rgbs, mask_wo_prev_stages, cb_h_Br = self.var(x_BLCv_wo_first_l, label_B, lr_inp, text_hidden=None,
                                last_layer_gt = gt_idx_Bl[-1], last_layer_gt_discrete = gt_idx_Bl[-2], lr_inp_scale = None)

            
            gt_BL = torch.cat((gt_BL[:, :-self.var_wo_ddp.last_level_pns], gt_BL[:, -self.var_wo_ddp.last_level_pns:][mask_wo_prev_stages].view(B,-1)), dim=1)
            logits_loss = self.train_loss(logits_BLV.contiguous().view(-1, V), gt_BL.view(-1)).view(B, -1)

            if prog_si >= 0:    # in progressive training
                bg, ed = self.begin_ends[prog_si]
                assert logits_BLV.shape[1] == gt_BL.shape[1] == ed
                lw = self.loss_weight[:, :ed].clone()
                lw[:, bg:ed] *= min(max(prog_wp, 0), 1)
            else:               # not in progressive training
                lw = self.loss_weight
            logits_loss = logits_loss.mean(dim=-1).mean()
            loss = logits_loss + diff_loss * 2.0 #+ degradation_loss
            cac_mse_loss = logits_loss.new_zeros(())
            cac_edge_loss = logits_loss.new_zeros(())
            cac_ltoc_loss = logits_loss.new_zeros(())
            if self.cac_loss_enabled:
                pred_pm1 = self._decode_logits_to_img(logits_BLV, gt_idx_Bl, mask_wo_prev_stages, cb_h_Br=cb_h_Br)
                cac_loss, cac_mse_loss, cac_edge_loss, cac_ltoc_loss = self._cac_loss_terms(pred_pm1, inp_B3HW)
                loss = loss + cac_loss
        
        # backward
        grad_norm, scale_log2 = self.var_opt.backward_clip_step(loss=loss, stepping=stepping)
        
        # log
        pred_BL = logits_BLV.data.argmax(dim=-1)
        if it == 0 or it in metric_lg.log_iters:
            Lmean = self.val_loss(logits_BLV.contiguous().view(-1, V), gt_BL.view(-1)).item()
            acc_mean = (pred_BL == gt_BL).float().mean().item() * 100
            if prog_si >= 0:    # in progressive training
                Ltail = acc_tail = -1
            else:               # not in progressive training
                Ltail = self.val_loss(logits_BLV.contiguous().data[:, self.start_token:].reshape(-1, V), gt_BL[:, self.start_token:].reshape(-1)).item()
                acc_tail = (pred_BL[:, self.start_token:] == gt_BL[:, self.start_token:]).float().mean().item() * 100
            grad_norm = grad_norm.item() if grad_norm is not None else -1.0
            metric_lg.update(
                Lm=Lmean, Lt=Ltail, Accm=acc_mean, Acct=acc_tail, tnm=grad_norm,
                Tloss=loss.item(), CMSE=cac_mse_loss.item(), CEdge=cac_edge_loss.item(), CLTOC=cac_ltoc_loss.item(),
            )
        
        # log to tensorboard
        if self.wandb_flag:
            if dist.is_master():
                #wandb.log({"train/loss": loss.item(), "train/logits_loss": logits_loss.item(), "train/diff_loss": diff_loss.item(), "train/degradation_loss": degradation_loss.item(), "train/grad_norm": grad_norm, "train/lr": lr, "train/wd": wd})
                wandb.log({
                    "train/loss": loss.item(), "train/logits_loss": logits_loss.item(), "train/diff_loss": diff_loss.item(),
                    "train/cac_mse": cac_mse_loss.item(), "train/cac_edge": cac_edge_loss.item(), "train/cac_ltoc": cac_ltoc_loss.item(),
                    "train/grad_norm": grad_norm, "train/lr": lr, "train/wd": wd,
                })

        self.var_wo_ddp.prog_si = self.vae_local.quantize.prog_si = -1
        return grad_norm, scale_log2
    
    def get_config(self):
        return {
            'patch_nums':   self.patch_nums, 'resos': self.resos,
            'label_smooth': self.label_smooth,
            'prog_it':      self.prog_it, 'last_prog_si': self.last_prog_si, 'first_prog': self.first_prog,
        }
    
    def state_dict(self):
        state = {'config': self.get_config()}
        for k in ('var_wo_ddp', 'vae_local', 'var_opt'):
            m = getattr(self, k)
            if m is not None:
                if hasattr(m, '_orig_mod'):
                    m = m._orig_mod
                state[k] = m.state_dict()
        return state
    
    def load_state_dict(self, state, strict=True, skip_vae=False):
        for k in ('var_wo_ddp', 'vae_local', 'var_opt'):
            if skip_vae and 'vae' in k: continue
            m = getattr(self, k)
            if m is not None:
                if hasattr(m, '_orig_mod'):
                    m = m._orig_mod
                ret = m.load_state_dict(state[k], strict=strict)
                if ret is not None:
                    missing, unexpected = ret
                    print(f'[VARTrainer.load_state_dict] {k} missing:  {missing}')
                    print(f'[VARTrainer.load_state_dict] {k} unexpected:  {unexpected}')
        
        config: dict = state.pop('config', None)
        self.prog_it = config.get('prog_it', 0)
        self.last_prog_si = config.get('last_prog_si', -1)
        self.first_prog = config.get('first_prog', True)
        if config is not None:
            for k, v in self.get_config().items():
                if config.get(k, None) != v:
                    err = f'[VAR.load_state_dict] config mismatch:  this.{k}={v} (ckpt.{k}={config.get(k, None)})'
                    if strict: raise AttributeError(err)
                    else: print(err)
