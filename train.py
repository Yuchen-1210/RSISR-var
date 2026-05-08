import gc
import os
import shutil
import sys
import time
import warnings
from functools import partial
import wandb
import torch
from torch.utils.data import DataLoader

import dist
from utils import arg_util, experiment_recorder, misc
from utils.data import build_dataset
from utils.data_sampler import DistInfiniteBatchSampler, EvalDistributedSampler
from utils.misc import auto_resume
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor, CLIPVisionModel
from utils.lr_control import lr_wd_annealing

def from_pretrained_orig(var, state_dict):
    for k, v in var.state_dict().items():
        if '.cross_attn.' in k:
            if 'mat_q' in k:
                key = k.replace(".cross_attn", ".attn").replace("mat_q", "mat_qkv")
                state_dict[k] = state_dict[key][0:state_dict[key].shape[0]//3,:]
            elif 'mat_kv' in k:
                key = k.replace(".cross_attn", ".attn").replace("mat_kv", "mat_qkv")
                state_dict[k] = state_dict[key][state_dict[key].shape[0]//3:,:v.shape[1]]
            else:
                key = k.replace(".cross_attn", ".attn")
                state_dict[k] = state_dict[key]
        elif 'class_emb' in k:
            value = state_dict[k]
            if value.shape[0]>v.shape[0]:
                state_dict[k] = state_dict[k][:v.shape[0],:]
            elif value.shape[0] < v.shape[0]:
                state_dict[k] = torch.cat((state_dict[k][:3830,:], state_dict[k][:3830,:]), dim=0)
    for key, value in var.state_dict().items():
        if key in state_dict and state_dict[key].shape != value.shape:
            print(key)
            state_dict.pop(key)
    ret = var.load_state_dict(state_dict, strict=False)
    missing, unexpected = ret
    print(f'[VARTrainer.load_state_dict] missing:  {missing}')
    print(f'[VARTrainer.load_state_dict] unexpected:  {unexpected}')
    del state_dict

    return var

def build_everything(args: arg_util.Args):
    if args.wandb_flag:
        if dist.is_master():
            wandb_run = wandb.init(
                project="var",
                name=args.exp_name,
                reinit=True,
                config=args,
            )
        else:
            wandb_run = None
    else:
        wandb_run = None

    # resume
    auto_resume_info, start_ep, start_it, trainer_state, args_state = auto_resume(args, 'ar-ckpt*.pth')
    # create tensorboard logger
    dist.barrier()
    
    # log args
    print(f'global bs={args.glb_batch_size}, local bs={args.batch_size}')
    print(f'initial args:\n{str(args)}')
    
    # build data
    vae_ckpt =  args.vae_model_path
    if dist.is_local_master():
        if not os.path.exists(vae_ckpt):
            os.system(f'wget https://huggingface.co/FoundationVision/var/resolve/main/{vae_ckpt}')
    if not args.local_debug:
        print(f'[build PT data] ...\n')
        num_classes, dataset_train, dataset_val = build_dataset(
            args.valid_data_path,
            final_reso=args.data_load_reso,
            tokenizer=None,
            null_text_ratio=0.3,
            original_image_ratio=0.0,
            train_data_path=args.train_data_path,
            train_neg_data_path=args.train_neg_data_path,
            degradation_config_path=args.degradation_config_path,
        )
        types = str((type(dataset_train).__name__, type(dataset_val).__name__))
        
        ld_val = DataLoader(
            dataset_val, num_workers=0, pin_memory=True,
            batch_size=round(args.batch_size*1.5), sampler=EvalDistributedSampler(dataset_val, num_replicas=dist.get_world_size(), rank=dist.get_rank()),
            shuffle=False, drop_last=False,
        )
        del dataset_val
        
        ld_train = DataLoader(
            dataset=dataset_train, num_workers=args.workers, pin_memory=True,
            generator=args.get_different_generator_for_each_rank(), # worker_init_fn=worker_init_fn,
            batch_sampler=DistInfiniteBatchSampler(
                dataset_len=len(dataset_train), glb_batch_size=args.glb_batch_size, same_seed_for_all_ranks=args.same_seed_for_all_ranks,
                shuffle=True, fill_last=True, rank=dist.get_rank(), world_size=dist.get_world_size(), start_ep=start_ep, start_it=start_it,
            ),
        )
        del dataset_train
        
        [print(line) for line in auto_resume_info]
        print(f'[dataloader multi processing] ...', end='', flush=True)
        stt = time.time()
        iters_train = len(ld_train)
        ld_train = iter(ld_train)
        # noinspection PyArgumentList
        print(f'     [dataloader multi processing](*) finished! ({time.time()-stt:.2f}s)', flush=True, clean=True)
        print(f'[dataloader] gbs={args.glb_batch_size}, lbs={args.batch_size}, iters_train={iters_train}, types(tr, va)={types}')
    
    else:
        num_classes = 1000
        ld_val = ld_train = None
        iters_train = 10
    
    # build models
    from torch.nn.parallel import DistributedDataParallel as DDP
    from models import VQVAE, build_var
    from trainer import VARTrainer
    from utils.amp_sc import AmpOptimizer
    from utils.lr_control import filter_params
    
    vae_local, var_wo_ddp = build_var(
        V=4096, Cvae=32, ch=160, share_quant_resi=4, controlnet_depth= args.depth,       # hard-coded VQVAE hyperparameters
        device=dist.get_device(), patch_nums=args.patch_nums, control_patch_nums = args.patch_nums,
        num_classes=1+1, depth=args.depth, shared_aln=args.saln, attn_l2_norm=args.anorm,
        flash_if_available=args.fuse, fused_if_available=args.fuse,
        init_adaln=args.aln, init_adaln_gamma=args.alng, init_head=args.hd, init_std=args.ini,
        use_cac=args.use_cac, cac_rank=args.cac_rank, use_edge_condition=args.use_edge_condition,
    )
    
    dist.barrier()
    vae_state = torch.load(vae_ckpt, map_location='cpu')['trainer']['vae_local']
    vae_local.load_state_dict(vae_state, strict=not args.use_cac)

    var_state = torch.load(args.var_pretrain_path, map_location='cpu')["trainer"]["var_wo_ddp"]
    var_wo_ddp = from_pretrained_orig(var_wo_ddp, var_state)
    del vae_state, var_state

    vae_local: VQVAE = args.compile_model(vae_local, args.vfast)
    var_wo_ddp: VAR = args.compile_model(var_wo_ddp, args.tfast)
    var: DDP = (DDP if dist.initialized() else NullDDP)(var_wo_ddp, device_ids=[dist.get_local_rank()], find_unused_parameters=False, broadcast_buffers=False)


    print(f'[INIT] VAR model = {var_wo_ddp}\n\n')
    count_p = lambda m: f'{sum(p.numel() for p in m.parameters())/1e6:.2f}'
    print(f'[INIT][#para] ' + ', '.join([f'{k}={count_p(m)}' for k, m in (('VAE', vae_local), ('VAE.enc', vae_local.encoder), ('VAE.dec', vae_local.decoder), ('VAE.quant', vae_local.quantize))]))
    print(f'[INIT][#para] ' + ', '.join([f'{k}={count_p(m)}' for k, m in (('VAR', var_wo_ddp),)]) + '\n\n')
    
    # build optimizer
    names, paras, para_groups = filter_params(var_wo_ddp, nowd_keys={
        'cls_token', 'start_token', 'task_token', 'cfg_uncond',
        'pos_embed', 'pos_1LC', 'pos_start', 'start_pos', 'lvl_embed',
        'gamma', 'beta',
        'ada_gss', 'moe_bias',
        'scale_mul', "diffloss"
    })
    opt_clz = {
        'adam':  partial(torch.optim.AdamW, betas=(0.9, 0.95), fused=args.afuse),
        'adamw': partial(torch.optim.AdamW, betas=(0.9, 0.95), fused=args.afuse),
    }[args.opt.lower().strip()]
    opt_kw = dict(lr=args.tlr, weight_decay=0)
    print(f'[INIT] optim={opt_clz}, opt_kw={opt_kw}\n')

    var_optim = AmpOptimizer(
        mixed_precision=args.fp16, optimizer=opt_clz(params=para_groups, **opt_kw), names=names, paras=paras,
        grad_clip=args.tclip, n_gradient_accumulation=args.ac
    )
    del names, paras, para_groups
    
    # build trainer
    trainer = VARTrainer(
        device=args.device, patch_nums=args.patch_nums, resos=args.resos,
        vae_local=vae_local, var_wo_ddp=var_wo_ddp, var=var, text_encoder = None,
        clip_vision = None, exp_name = args.exp_name,
        var_opt=var_optim, label_smooth=args.ls, wandb_flag = args.wandb_flag,
        cac_mse_weight=args.cac_mse_weight, cac_edge_weight=args.cac_edge_weight,
        cac_ltoc_weight=args.cac_ltoc_weight, cac_ltoc_patch_size=args.cac_ltoc_patch_size,
    )

    if trainer_state is not None and len(trainer_state):
        trainer.load_state_dict(trainer_state, strict=False, skip_vae=True) # don't load vae again
    del vae_local, var_wo_ddp, var, var_optim
    
    if start_it > 0:
        start_ep = 0
        while start_it >= iters_train:
            start_it = start_it - iters_train
            start_ep = start_ep + 1
    dist.barrier()
    return (
        trainer, start_ep, start_it,
        iters_train, ld_train, ld_val, wandb_run
    )

def main_training():
    args: arg_util.Args = arg_util.init_dist_and_get_args()
    experiment_recorder.write_startup_record(args)
    if args.local_debug:
        torch.autograd.set_detect_anomaly(True)
    
    (
        trainer,
        start_ep, start_it,
        iters_train, ld_train, ld_val, wandb_run,
    ) = build_everything(args)
    
    # train
    start_time = time.time()
    best_L_mean, best_L_tail, best_acc_mean, best_acc_tail = 999., 999., -1., -1.
    best_val_loss_mean, best_val_loss_tail, best_val_total_loss, best_val_acc_mean, best_val_acc_tail = 999, 999, 999, -1, -1
    best_val_hard_psnr = -1.
    best_val_ar_psnr = -1.
    
    L_mean, L_tail = -1, -1
    for ep in range(start_ep, args.ep):
        if hasattr(ld_train, 'sampler') and hasattr(ld_train.sampler, 'set_epoch'):
            ld_train.sampler.set_epoch(ep)
            if ep < 3:
                # noinspection PyArgumentList
                print(f'[{type(ld_train).__name__}] [ld_train.sampler.set_epoch({ep})]', flush=True, force=True)

        # train
        step_cnt = 0
        me = misc.MetricLogger(delimiter='  ')
        me.add_meter('tlr', misc.SmoothedValue(window_size=1, fmt='{value:.2g}'))
        me.add_meter('tnm', misc.SmoothedValue(window_size=1, fmt='{value:.2f}'))
        [me.add_meter(x, misc.SmoothedValue(fmt='{median:.3f} ({global_avg:.3f})')) for x in ['Lm', 'Lt']]
        [me.add_meter(x, misc.SmoothedValue(fmt='{median:.2f} ({global_avg:.2f})')) for x in ['Accm', 'Acct']]
        [me.add_meter(x, misc.SmoothedValue(fmt='{median:.4f} ({global_avg:.4f})')) for x in ['Tloss', 'CMSE', 'CEdge', 'CLTOC']]
        header = f'[Ep]: [{ep:4d}/{args.ep}]'
        if ep == start_ep:
            warnings.filterwarnings('ignore', category=DeprecationWarning)
            warnings.filterwarnings('ignore', category=UserWarning)
        g_it, max_it = ep * iters_train, args.ep * iters_train
        if ep == start_ep:
            start_it = start_it
        else: 
            start_it = 0

        for it, (batch) in me.log_every(start_it, iters_train, ld_train, 300 if iters_train > 8000 else 5, header):
            g_it = ep * iters_train + it
            if it < start_it: continue
            if ep == start_ep and it == start_it: warnings.resetwarnings()
        
            inp = batch["pixel_values"].to(args.device, non_blocking=True)
            lr_inp = batch["conditioning_pixel_values"].to(args.device, non_blocking=True)
            label_B = batch["label_B"].to(args.device, non_blocking=True)        
            args.cur_it = f'{it+1}/{iters_train}'
            wp_it = args.wp * iters_train
            min_tlr, max_tlr, min_twd, max_twd = lr_wd_annealing(args.sche, trainer.var_opt.optimizer, args.tlr, args.twd, args.twde, g_it, wp_it, max_it, wp0=args.wp0, wpe=args.wpe)
            args.cur_lr, args.cur_wd = max_tlr, max_twd
        
            if args.pg: # default: args.pg == 0.0, means no progressive training, won't get into this
                if g_it <= wp_it: prog_si = args.pg0
                elif g_it >= max_it*args.pg: prog_si = len(args.patch_nums) - 1
                else:
                    delta = len(args.patch_nums) - 1 - args.pg0
                    progress = min(max((g_it - wp_it) / (max_it*args.pg - wp_it), 0), 1) # from 0 to 1
                    prog_si = args.pg0 + round(progress * delta)    # from args.pg0 to len(args.patch_nums)-1
            else:
                prog_si = -1
        
            stepping = (g_it + 1) % args.ac == 0
            step_cnt += int(stepping)
            
            grad_norm, scale_log2 = trainer.train_step(
                it=it, g_it=g_it, stepping=stepping, metric_lg=me,
                inp_B3HW=inp, lr_inp=lr_inp, label_B=label_B,
                text=None, prog_si=prog_si, prog_wp_it=args.pgwp * iters_train,
                lr = args.cur_lr, wd =args.cur_wd 
            )
            me.update(tlr=max_tlr)
            if (g_it != 0 and g_it % 1000 == 0) or ((it + 1) % iters_train == 0):
                val_loss_mean, val_loss_tail, val_acc_mean, val_acc_tail, val_psnr, val_total_loss, val_cac_mse, val_cac_edge, val_cac_ltoc, tot, cost = trainer.eval_ep(ld_val)
                best_tail_updated = best_val_loss_tail > val_loss_tail
                best_total_updated = best_val_total_loss > val_total_loss
                best_updated = best_total_updated if args.use_cac else best_tail_updated
                best_hard_psnr_updated = best_val_hard_psnr < val_psnr
                best_val_loss_mean, best_val_loss_tail = min(best_val_loss_mean, val_loss_mean), min(best_val_loss_tail, val_loss_tail)
                best_val_total_loss = min(best_val_total_loss, val_total_loss)
                best_val_acc_mean, best_val_acc_tail = max(best_val_acc_mean, val_acc_mean), max(best_val_acc_tail, val_acc_tail)
                best_val_hard_psnr = max(best_val_hard_psnr, val_psnr)
                args.vL_mean, args.vL_tail, args.vacc_mean, args.vacc_tail, args.vpsnr = val_loss_mean, val_loss_tail, val_acc_mean, val_acc_tail, val_psnr
                args.vtotal_loss, args.vcac_mse, args.vcac_edge, args.vcac_ltoc = val_total_loss, val_cac_mse, val_cac_edge, val_cac_ltoc
                val_ar_psnr = None
                best_ar_psnr_updated = False
                if args.val_ar_psnr_limit != 0 and (args.val_ar_psnr_every <= 1 or (ep + 1) % args.val_ar_psnr_every == 0):
                    val_ar_psnr, ar_tot, ar_cost = trainer.eval_ar_psnr(
                        ld_val,
                        limit=args.val_ar_psnr_limit,
                        cfg=args.val_ar_cfg,
                        top_k=args.val_ar_top_k,
                        top_p=args.val_ar_top_p,
                        seed=args.val_ar_seed,
                        max_batch_size=args.val_ar_batch_size,
                    )
                    args.varpsnr = val_ar_psnr
                    best_ar_psnr_updated = best_val_ar_psnr < val_ar_psnr
                    print(f' [*] [ep{ep}]  (AR val {ar_tot})  AR-PSNR: {val_ar_psnr:.4f},  AR Val cost: {ar_cost:.2f}s')
                print(f' [*] [ep{ep}]  (val {tot})  Lm: {val_loss_mean:.4f}, Lt: {val_loss_tail:.4f}, total: {val_total_loss:.4f}, Acc m&t: {val_acc_mean:.2f} {val_acc_tail:.2f}, hardPSNR: {val_psnr:.4f}, CMSE: {val_cac_mse:.4f}, CEdge: {val_cac_edge:.4f}, CLTOC: {val_cac_ltoc:.4f},  Val cost: {cost:.2f}s')
                experiment_recorder.append_event(args, "validation", {
                    "epoch": ep,
                    "global_iter": g_it,
                    "val_count": tot,
                    "val_loss_mean": val_loss_mean,
                    "val_loss_tail": val_loss_tail,
                    "val_total_loss": val_total_loss,
                    "val_acc_mean": val_acc_mean,
                    "val_acc_tail": val_acc_tail,
                    "hard_psnr": val_psnr,
                    "cac_mse": val_cac_mse,
                    "cac_edge": val_cac_edge,
                    "cac_ltoc": val_cac_ltoc,
                    "ar_psnr": val_ar_psnr,
                    "cost_sec": cost,
                })
                if dist.is_local_master():
                    os.makedirs(args.local_out_dir_path, exist_ok=True)
                    local_out_ckpt = os.path.join(args.local_out_dir_path, 'ar-ckpt-last.pth')
                    local_out_ckpt_best = os.path.join(args.local_out_dir_path, 'ar-ckpt-best.pth')
                    local_out_ckpt_best_tail = os.path.join(args.local_out_dir_path, 'ar-ckpt-best-tail.pth')
                    local_out_ckpt_best_total = os.path.join(args.local_out_dir_path, 'ar-ckpt-best-total.pth')
                    local_out_ckpt_best_hard_psnr = os.path.join(args.local_out_dir_path, 'ar-ckpt-best-hardpsnr.pth')
                    local_out_ckpt_best_psnr = os.path.join(args.local_out_dir_path, 'ar-ckpt-best-psnr.pth')
                    print(f'[saving ckpt] ...', end='', flush=True)
                    torch.save({
                            'epoch':    ep+1,
                            'iter':     g_it,
                            'trainer':  trainer.state_dict(),
                            'args':     args.state_dict(),
                        }, local_out_ckpt)
                    if best_updated:
                        shutil.copy(local_out_ckpt, local_out_ckpt_best)
                    if best_tail_updated:
                        shutil.copy(local_out_ckpt, local_out_ckpt_best_tail)
                    if best_total_updated:
                        shutil.copy(local_out_ckpt, local_out_ckpt_best_total)
                    if best_hard_psnr_updated:
                        shutil.copy(local_out_ckpt, local_out_ckpt_best_hard_psnr)
                    if best_ar_psnr_updated:
                        best_val_ar_psnr = val_ar_psnr
                        shutil.copy(local_out_ckpt, local_out_ckpt_best_psnr)
                    experiment_recorder.append_event(args, "checkpoint_saved", {
                        "epoch": ep,
                        "global_iter": g_it,
                        "last": local_out_ckpt,
                        "best_loss": local_out_ckpt_best if best_updated else None,
                        "best_tail": local_out_ckpt_best_tail if best_tail_updated else None,
                        "best_total": local_out_ckpt_best_total if best_total_updated else None,
                        "best_hard_psnr": local_out_ckpt_best_hard_psnr if best_hard_psnr_updated else None,
                        "best_ar_psnr": local_out_ckpt_best_psnr if best_ar_psnr_updated else None,
                    })
                    print(f'     [saving ckpt](*) finished!  @ {local_out_ckpt_best}, best-tail @ {local_out_ckpt_best_tail}, best-total @ {local_out_ckpt_best_total}, best-hardpsnr @ {local_out_ckpt_best_hard_psnr}, best-psnr @ {local_out_ckpt_best_psnr}', flush=True, clean=True)
                    if args.wandb_flag and dist.is_master():
                        wandb_log = {
                            "val/L_mean": val_loss_mean, "val/L_tail": val_loss_tail, "val/total_loss": val_total_loss,
                            "val/acc_mean": val_acc_mean, "val/acc_tail": val_acc_tail, "val/hard_psnr": val_psnr,
                            "val/cac_mse": val_cac_mse, "val/cac_edge": val_cac_edge, "val/cac_ltoc": val_cac_ltoc,
                        }
                        if val_ar_psnr is not None:
                            wandb_log["val/ar_psnr"] = val_ar_psnr
                        wandb.log(wandb_log)
                dist.barrier()
        
        me.synchronize_between_processes()
        stats = {k: meter.global_avg for k, meter in me.meters.items()}
        (sec, remain_time, finish_time) = me.iter_time.time_preds(max_it - (g_it + 1) + (args.ep - ep) * 15)
        
        L_mean, L_tail, acc_mean, acc_tail, grad_norm = stats['Lm'], stats['Lt'], stats['Accm'], stats['Acct'], stats['tnm']
        best_L_mean, best_acc_mean = min(best_L_mean, L_mean), max(best_acc_mean, acc_mean)
        if L_tail != -1: best_L_tail, best_acc_tail = min(best_L_tail, L_tail), max(best_acc_tail, acc_tail)
        args.L_mean, args.L_tail, args.acc_mean, args.acc_tail, args.grad_norm = L_mean, L_tail, acc_mean, acc_tail, grad_norm
        args.cur_ep = f'{ep+1}/{args.ep}'
        args.remain_time, args.finish_time = remain_time, finish_time

        print(    f'     [ep{ep}]  (training )  Lm: {best_L_mean:.3f} ({L_mean:.3f}), Lt: {best_L_tail:.3f} ({L_tail:.3f}),  Acc m&t: {best_acc_mean:.2f} {best_acc_tail:.2f},  Remain: {remain_time},  Finish: {finish_time}', flush=True)
        args.dump_log()
    
    total_time = f'{(time.time() - start_time) / 60 / 60:.1f}h'
    print('\n\n')
    print(f'  [*] [PT finished]  Total cost: {total_time},   Lm: {best_L_mean:.3f} ({L_mean}),   Lt: {best_L_tail:.3f} ({L_tail})')
    print('\n\n')
    experiment_recorder.append_event(args, "finished", {
        "total_time": total_time,
        "best_L_mean": best_L_mean,
        "best_L_tail": best_L_tail,
        "best_acc_mean": best_acc_mean,
        "best_acc_tail": best_acc_tail,
        "best_val_loss_mean": best_val_loss_mean,
        "best_val_loss_tail": best_val_loss_tail,
        "best_val_total_loss": best_val_total_loss,
        "best_val_acc_mean": best_val_acc_mean,
        "best_val_acc_tail": best_val_acc_tail,
        "best_val_hard_psnr": best_val_hard_psnr,
        "best_val_ar_psnr": best_val_ar_psnr,
    })
    
    del stats
    del iters_train, ld_train
    time.sleep(3), gc.collect(), torch.cuda.empty_cache(), time.sleep(3)
    
    args.remain_time, args.finish_time = '-', time.strftime("%Y-%m-%d %H:%M", time.localtime(time.time() - 60))
    print(f'final args:\n\n{str(args)}')
    args.dump_log()
    if args.wandb_flag:
        if dist.is_master():
            wandb_run.finish()
    dist.barrier()


class NullDDP(torch.nn.Module):
    def __init__(self, module, *args, **kwargs):
        super(NullDDP, self).__init__()
        self.module = module
        self.require_backward_grad_sync = False
    
    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

if __name__ == '__main__':
    try: main_training()
    finally:
        dist.finalize()
        if isinstance(sys.stdout, misc.SyncPrint) and isinstance(sys.stderr, misc.SyncPrint):
            sys.stdout.close(), sys.stderr.close()
