#!/usr/bin/env python3
"""Build a compact comparison pack for the active VQ-VAE blur-reduction goal."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path("results/codebook_expansion")
BLUR_ROOT = ROOT / "blur_reduction_20260618"
OUT_DIR = BLUR_ROOT / "00_current_blur_goal"


MODELS = [
    {
        "id": "base_4096",
        "label": "base 4096",
        "highfreq": ROOT / "_organized_20260618/06_codebook_init_diagnostics/C2_highfreq_analysis/highfreq_summary.csv",
        "model_key": "base_4096",
        "eval": None,
    },
    {
        "id": "C2_expanded_only",
        "label": "C2 expanded only",
        "highfreq": ROOT / "_organized_20260618/06_codebook_init_diagnostics/C2_highfreq_analysis/highfreq_summary.csv",
        "model_key": "C2_residual_frest_scale_matched",
        "eval": ROOT / "_organized_20260618/metrics_summary.json",
    },
    {
        "id": "early_codebook_only",
        "label": "early codebook-only",
        "highfreq": ROOT / "c2_codebook_only_l1_sobel_vgg/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_codebook_only",
        "eval": ROOT / "c2_codebook_only_l1_sobel_vgg/eval_recon_usage.json",
    },
    {
        "id": "early_decoder_lora_newcode",
        "label": "early decoder LoRA + new code",
        "highfreq": ROOT / "c2_decoder_lora_l1_sobel_vgg_fixedpreview/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_decoder_lora",
        "eval": ROOT / "c2_decoder_lora_l1_sobel_vgg_fixedpreview/eval_recon_usage.json",
    },
    {
        "id": "10_codebook_only_long",
        "label": "10 codebook-only long",
        "highfreq": BLUR_ROOT / "10_c2_codebook_only_hfstrong_long/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_codebook_only_hfstrong_long",
        "eval": BLUR_ROOT / "10_c2_codebook_only_hfstrong_long/eval_recon_usage.json",
    },
    {
        "id": "14_decoder_tail_lora",
        "label": "14 decoder tail LoRA",
        "highfreq": BLUR_ROOT / "14_c2_tailblock_lora_teacher_unsharp025_r4/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_tailblock_lora_teacher_unsharp025_r4",
        "eval": BLUR_ROOT / "14_c2_tailblock_lora_teacher_unsharp025_r4/eval_recon_usage.json",
    },
    {
        "id": "31_decoder_tail2_hf",
        "label": "31 tail-2 LoRA HF",
        "highfreq": BLUR_ROOT / "31_c2_tail2block_lora_continuous_preserve_hf_r4_long/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_continuous_preserve_hf_r4_long",
        "eval": BLUR_ROOT / "31_c2_tail2block_lora_continuous_preserve_hf_r4_long/eval_recon_usage.json",
    },
    {
        "id": "34_decoder_tail2_hf_lowlr",
        "label": "34 tail-2 LoRA HF lowlr",
        "highfreq": BLUR_ROOT / "34_c2_tail2block_lora_continuous_preserve_hf_lowlr_resume/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_continuous_preserve_hf_lowlr_resume",
        "eval": BLUR_ROOT / "34_c2_tail2block_lora_continuous_preserve_hf_lowlr_resume/eval_recon_usage.json",
    },
    {
        "id": "36_decoder_tail2_hf_lowpass",
        "label": "36 tail-2 HF lowpass",
        "highfreq": BLUR_ROOT / "36_c2_tail2block_lora_hf_lowpass_guard_from34_r4/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_hf_lowpass_guard_from34_r4",
        "eval": BLUR_ROOT / "36_c2_tail2block_lora_hf_lowpass_guard_from34_r4/eval_recon_usage.json",
    },
    {
        "id": "37_decoder_tail2_target_unsharp",
        "label": "37 target-unsharp",
        "highfreq": BLUR_ROOT / "37_c2_tail2block_lora_target_unsharp030_hf_from34_r4/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_target_unsharp030_hf_from34_r4",
        "eval": BLUR_ROOT / "37_c2_tail2block_lora_target_unsharp030_hf_from34_r4/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "39_tail2_stronger_hf_step10750",
        "label": "39 tail-2 stronger HF step10750",
        "highfreq": BLUR_ROOT / "39_c2_tail2block_lora_hf_lowpass_guard_from36_dp_r4/highfreq_eval_step10750/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_hf_lowpass_guard_from36_dp_r4_step10750",
        "eval": BLUR_ROOT / "39_c2_tail2block_lora_hf_lowpass_guard_from36_dp_r4/eval_recon_usage_step10750.json",
        "optional": True,
    },
    {
        "id": "40_up4block_from36_fp32",
        "label": "40 up4.block all LoRA",
        "highfreq": BLUR_ROOT / "40_c2_up4block_lora_hf_lowpass_guard_from36_fp32_dp_r4/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_up4block_lora_hf_lowpass_guard_from36_fp32_dp_r4",
        "eval": BLUR_ROOT / "40_c2_up4block_lora_hf_lowpass_guard_from36_fp32_dp_r4/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "41_newcode_tail2_recongrad",
        "label": "41 new-code tail-2 recon-grad",
        "highfreq": BLUR_ROOT / "41_c2_newcode_tail2_lora_recongrad_from36_r4/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_newcode_tail2_lora_recongrad_from36_r4",
        "eval": BLUR_ROOT / "41_c2_newcode_tail2_lora_recongrad_from36_r4/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "42_decoder_tail2_lowlr_fp32",
        "label": "42 tail-2 lowlr fp32",
        "highfreq": BLUR_ROOT / "42_c2_tail2block_lora_hf_lowpass_guard_from36_lowlr_fp32_dp_r4/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_hf_lowpass_guard_from36_lowlr_fp32_dp_r4",
        "eval": BLUR_ROOT / "42_c2_tail2block_lora_hf_lowpass_guard_from36_lowlr_fp32_dp_r4/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "43_decoder_tail2_basecontinuous_distill",
        "label": "43 base-cont distill",
        "highfreq": BLUR_ROOT / "43_c2_tail2block_lora_basecontinuous_distill_from36_r4/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_basecontinuous_distill_from36_r4",
        "eval": BLUR_ROOT / "43_c2_tail2block_lora_basecontinuous_distill_from36_r4/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "44_decoder_tail2_basecontinuous_delta",
        "label": "44 base-cont delta",
        "highfreq": BLUR_ROOT / "44_c2_tail2block_lora_basecontinuous_delta_from36_r4/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_basecontinuous_delta_from36_r4",
        "eval": BLUR_ROOT / "44_c2_tail2block_lora_basecontinuous_delta_from36_r4/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "45_decoder_tail2_basecontinuous_delta_tiny",
        "label": "45 base-cont delta tiny",
        "highfreq": BLUR_ROOT / "45_c2_tail2block_lora_basecontinuous_delta_tiny_from36_r4/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_basecontinuous_delta_tiny_from36_r4",
        "eval": BLUR_ROOT / "45_c2_tail2block_lora_basecontinuous_delta_tiny_from36_r4/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "46_alldecoder_lora_step10600",
        "label": "46 all-decoder step10600",
        "highfreq": BLUR_ROOT / "46_c2_alldecoder_lora_hf_lowpass_guard_from36_r4/checkpoint_eval_step10600_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_hf_lowpass_guard_from36_r4_step10600",
        "eval": BLUR_ROOT / "46_c2_alldecoder_lora_hf_lowpass_guard_from36_r4/eval_recon_usage_step10600.json",
        "optional": True,
    },
    {
        "id": "47_alldecoder_lowlr_step10700",
        "label": "47 all-decoder lowlr step10700",
        "highfreq": BLUR_ROOT / "47_c2_alldecoder_lora_hf_lowpass_guard_from46_step10600_lowlr_r4/checkpoint_eval_step10700_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_hf_lowpass_guard_from46_step10600_lowlr_r4_step10700",
        "eval": BLUR_ROOT / "47_c2_alldecoder_lora_hf_lowpass_guard_from46_step10600_lowlr_r4/eval_recon_usage_step10700.json",
        "optional": True,
    },
    {
        "id": "50_alldecoder_single_gpu_step10600",
        "label": "50 all-decoder singleGPU step10600",
        "highfreq": BLUR_ROOT / "50_c2_alldecoder_lora_hf_lowpass_guard_from36_r4_single_gpu/checkpoint_eval_step10600_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_hf_lowpass_guard_from36_r4_single_gpu_step10600",
        "eval": BLUR_ROOT / "50_c2_alldecoder_lora_hf_lowpass_guard_from36_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "50_alldecoder_single_gpu_step10800",
        "label": "50 all-decoder singleGPU step10800",
        "highfreq": BLUR_ROOT / "50_c2_alldecoder_lora_hf_lowpass_guard_from36_r4_single_gpu/checkpoint_eval_step10800_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_hf_lowpass_guard_from36_r4_single_gpu_step10800",
        "eval": BLUR_ROOT / "50_c2_alldecoder_lora_hf_lowpass_guard_from36_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "51_tail2_vggsmall_step10600",
        "label": "51 tail-2 small VGG step10600",
        "highfreq": BLUR_ROOT / "51_c2_tail2block_lora_hf_lowpass_guard_vggsmall_from36_r4_single_gpu/checkpoint_eval_step10600_highfreq/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_hf_lowpass_guard_vggsmall_from36_r4_single_gpu_step10600",
        "eval": BLUR_ROOT / "51_c2_tail2block_lora_hf_lowpass_guard_vggsmall_from36_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "51_tail2_vggsmall_step10800",
        "label": "51 tail-2 small VGG step10800",
        "highfreq": BLUR_ROOT / "51_c2_tail2block_lora_hf_lowpass_guard_vggsmall_from36_r4_single_gpu/checkpoint_eval_step10800_highfreq/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_hf_lowpass_guard_vggsmall_from36_r4_single_gpu_step10800",
        "eval": BLUR_ROOT / "51_c2_tail2block_lora_hf_lowpass_guard_vggsmall_from36_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "52_tail2_delta_mid_step10600",
        "label": "52 tail-2 delta mid step10600",
        "highfreq": BLUR_ROOT / "52_c2_tail2block_lora_basecontinuous_delta_mid_from36_r4_single_gpu/checkpoint_eval_step10600_highfreq/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_basecontinuous_delta_mid_from36_r4_single_gpu_step10600",
        "eval": BLUR_ROOT / "52_c2_tail2block_lora_basecontinuous_delta_mid_from36_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "52_tail2_delta_mid_step10800",
        "label": "52 tail-2 delta mid step10800",
        "highfreq": BLUR_ROOT / "52_c2_tail2block_lora_basecontinuous_delta_mid_from36_r4_single_gpu/checkpoint_eval_step10800_highfreq/highfreq_summary.csv",
        "model_key": "C2_tail2block_lora_basecontinuous_delta_mid_from36_r4_single_gpu_step10800",
        "eval": BLUR_ROOT / "52_c2_tail2block_lora_basecontinuous_delta_mid_from36_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "53_alldecoder_single_gpu_from50_step11000",
        "label": "53 all-decoder from50 step11000",
        "highfreq": BLUR_ROOT / "53_c2_alldecoder_lora_hf_lowpass_guard_from50_step10800_r4_single_gpu/checkpoint_eval_step11000_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_hf_lowpass_guard_from50_step10800_r4_single_gpu_step11000",
        "eval": BLUR_ROOT / "53_c2_alldecoder_lora_hf_lowpass_guard_from50_step10800_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "53_alldecoder_single_gpu_from50_step11200",
        "label": "53 all-decoder from50 step11200",
        "highfreq": BLUR_ROOT / "53_c2_alldecoder_lora_hf_lowpass_guard_from50_step10800_r4_single_gpu/checkpoint_eval_step11200_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_hf_lowpass_guard_from50_step10800_r4_single_gpu_step11200",
        "eval": BLUR_ROOT / "53_c2_alldecoder_lora_hf_lowpass_guard_from50_step10800_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "54_quantresi_only_from36_step10900",
        "label": "54 quant-resi only step10900",
        "highfreq": BLUR_ROOT / "54_c2_quantresi_only_from36_frozen_lora_single_gpu/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_quantresi_only_from36_frozen_lora_single_gpu",
        "eval": BLUR_ROOT / "54_c2_quantresi_only_from36_frozen_lora_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "55_alldecoder_lowlr_from53_step11300",
        "label": "55 all-decoder lowlr step11300",
        "highfreq": BLUR_ROOT / "55_c2_alldecoder_lora_hf_lowpass_guard_from53_step11200_lowlr_r4_single_gpu/checkpoint_eval_step11300_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_hf_lowpass_guard_from53_step11200_lowlr_r4_single_gpu_step11300",
        "eval": BLUR_ROOT / "55_c2_alldecoder_lora_hf_lowpass_guard_from53_step11200_lowlr_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "55_alldecoder_lowlr_from53_step11400",
        "label": "55 all-decoder lowlr step11400",
        "highfreq": BLUR_ROOT / "55_c2_alldecoder_lora_hf_lowpass_guard_from53_step11200_lowlr_r4_single_gpu/checkpoint_eval_step11400_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_hf_lowpass_guard_from53_step11200_lowlr_r4_single_gpu_step11400",
        "eval": BLUR_ROOT / "55_c2_alldecoder_lora_hf_lowpass_guard_from53_step11200_lowlr_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "55_alldecoder_lowlr_from53_step11500",
        "label": "55 all-decoder lowlr step11500",
        "highfreq": BLUR_ROOT / "55_c2_alldecoder_lora_hf_lowpass_guard_from53_step11200_lowlr_r4_single_gpu/checkpoint_eval_step11500_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_hf_lowpass_guard_from53_step11200_lowlr_r4_single_gpu_step11500",
        "eval": BLUR_ROOT / "55_c2_alldecoder_lora_hf_lowpass_guard_from53_step11200_lowlr_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "56_newcode_recongrad_alldecoder_step11600",
        "label": "56 new-code recon-grad step11600",
        "highfreq": BLUR_ROOT / "56_c2_newcode_recongrad_alldecoder_lora_from55_step11500_lowlr_r4_single_gpu/checkpoint_eval_step11600_highfreq/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_alldecoder_lora_from55_step11500_lowlr_r4_single_gpu_step11600",
        "eval": BLUR_ROOT / "56_c2_newcode_recongrad_alldecoder_lora_from55_step11500_lowlr_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "56_newcode_recongrad_alldecoder_step11700",
        "label": "56 new-code recon-grad step11700",
        "highfreq": BLUR_ROOT / "56_c2_newcode_recongrad_alldecoder_lora_from55_step11500_lowlr_r4_single_gpu/checkpoint_eval_step11700_highfreq/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_alldecoder_lora_from55_step11500_lowlr_r4_single_gpu_step11700",
        "eval": BLUR_ROOT / "56_c2_newcode_recongrad_alldecoder_lora_from55_step11500_lowlr_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "56_newcode_recongrad_alldecoder_step11800",
        "label": "56 new-code recon-grad step11800",
        "highfreq": BLUR_ROOT / "56_c2_newcode_recongrad_alldecoder_lora_from55_step11500_lowlr_r4_single_gpu/checkpoint_eval_step11800_highfreq/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_alldecoder_lora_from55_step11500_lowlr_r4_single_gpu_step11800",
        "eval": BLUR_ROOT / "56_c2_newcode_recongrad_alldecoder_lora_from55_step11500_lowlr_r4_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "57_alldecoder_lora_from55_step11600",
        "label": "57 all-decoder lr1e-7 step11600",
        "highfreq": BLUR_ROOT / "57_c2_alldecoder_lora_from55_step11500_lr1e7_single_gpu/checkpoint_eval_step11600_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_from55_step11500_lr1e7_single_gpu_step11600",
        "eval": BLUR_ROOT / "57_c2_alldecoder_lora_from55_step11500_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "57_alldecoder_lora_from55_step11700",
        "label": "57 all-decoder lr1e-7 step11700",
        "highfreq": BLUR_ROOT / "57_c2_alldecoder_lora_from55_step11500_lr1e7_single_gpu/checkpoint_eval_step11700_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_from55_step11500_lr1e7_single_gpu_step11700",
        "eval": BLUR_ROOT / "57_c2_alldecoder_lora_from55_step11500_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "57_alldecoder_lora_from55_step11800",
        "label": "57 all-decoder lr1e-7 step11800",
        "highfreq": BLUR_ROOT / "57_c2_alldecoder_lora_from55_step11500_lr1e7_single_gpu/checkpoint_eval_step11800_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_from55_step11500_lr1e7_single_gpu_step11800",
        "eval": BLUR_ROOT / "57_c2_alldecoder_lora_from55_step11500_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "58_alldecoder_edgehp_from55_step11600",
        "label": "58 all-decoder edgeHP step11600",
        "highfreq": BLUR_ROOT / "58_c2_alldecoder_lora_edgehp_from55_step11500_lr1e7_single_gpu/checkpoint_eval_step11600_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_edgehp_from55_step11500_lr1e7_single_gpu_step11600",
        "eval": BLUR_ROOT / "58_c2_alldecoder_lora_edgehp_from55_step11500_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "58_alldecoder_edgehp_from55_step11700",
        "label": "58 all-decoder edgeHP step11700",
        "highfreq": BLUR_ROOT / "58_c2_alldecoder_lora_edgehp_from55_step11500_lr1e7_single_gpu/checkpoint_eval_step11700_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_edgehp_from55_step11500_lr1e7_single_gpu_step11700",
        "eval": BLUR_ROOT / "58_c2_alldecoder_lora_edgehp_from55_step11500_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "58_alldecoder_edgehp_from55_step11800",
        "label": "58 all-decoder edgeHP step11800",
        "highfreq": BLUR_ROOT / "58_c2_alldecoder_lora_edgehp_from55_step11500_lr1e7_single_gpu/checkpoint_eval_step11800_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_edgehp_from55_step11500_lr1e7_single_gpu_step11800",
        "eval": BLUR_ROOT / "58_c2_alldecoder_lora_edgehp_from55_step11500_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "59_alldecoder_midfft_from55_step11600",
        "label": "59 all-decoder midFFT step11600",
        "highfreq": BLUR_ROOT / "59_c2_alldecoder_lora_midfft_from55_step11500_lr1e7_single_gpu/checkpoint_eval_step11600_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_midfft_from55_step11500_lr1e7_single_gpu_step11600",
        "eval": BLUR_ROOT / "59_c2_alldecoder_lora_midfft_from55_step11500_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "59_alldecoder_midfft_from55_step11700",
        "label": "59 all-decoder midFFT step11700",
        "highfreq": BLUR_ROOT / "59_c2_alldecoder_lora_midfft_from55_step11500_lr1e7_single_gpu/checkpoint_eval_step11700_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_midfft_from55_step11500_lr1e7_single_gpu_step11700",
        "eval": BLUR_ROOT / "59_c2_alldecoder_lora_midfft_from55_step11500_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "59_alldecoder_midfft_from55_step11800",
        "label": "59 all-decoder midFFT step11800",
        "highfreq": BLUR_ROOT / "59_c2_alldecoder_lora_midfft_from55_step11500_lr1e7_single_gpu/checkpoint_eval_step11800_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_midfft_from55_step11500_lr1e7_single_gpu_step11800",
        "eval": BLUR_ROOT / "59_c2_alldecoder_lora_midfft_from55_step11500_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "60_postquant_alldecoder_from57_step11900",
        "label": "60 post-quant + all-decoder step11900",
        "highfreq": BLUR_ROOT / "60_c2_postquant_alldecoder_lora_from57_step11800_lr5e8_single_gpu/checkpoint_eval_step11900_highfreq/highfreq_summary.csv",
        "model_key": "C2_postquant_alldecoder_lora_from57_step11800_lr5e8_single_gpu_step11900",
        "eval": BLUR_ROOT / "60_c2_postquant_alldecoder_lora_from57_step11800_lr5e8_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "60_postquant_alldecoder_from57_step12000",
        "label": "60 post-quant + all-decoder step12000",
        "highfreq": BLUR_ROOT / "60_c2_postquant_alldecoder_lora_from57_step11800_lr5e8_single_gpu/checkpoint_eval_step12000_highfreq/highfreq_summary.csv",
        "model_key": "C2_postquant_alldecoder_lora_from57_step11800_lr5e8_single_gpu_step12000",
        "eval": BLUR_ROOT / "60_c2_postquant_alldecoder_lora_from57_step11800_lr5e8_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "60_postquant_alldecoder_from57_step12100",
        "label": "60 post-quant + all-decoder step12100",
        "highfreq": BLUR_ROOT / "60_c2_postquant_alldecoder_lora_from57_step11800_lr5e8_single_gpu/checkpoint_eval_step12100_highfreq/highfreq_summary.csv",
        "model_key": "C2_postquant_alldecoder_lora_from57_step11800_lr5e8_single_gpu_step12100",
        "eval": BLUR_ROOT / "60_c2_postquant_alldecoder_lora_from57_step11800_lr5e8_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "61_highpass_gan_alldecoder_from57_step11900",
        "label": "61 high-pass GAN + all-decoder step11900",
        "highfreq": BLUR_ROOT / "61_c2_highpass_gan_alldecoder_lora_from57_step11800_lr1e7_single_gpu/checkpoint_eval_step11900_highfreq/highfreq_summary.csv",
        "model_key": "C2_highpass_gan_alldecoder_lora_from57_step11800_lr1e7_single_gpu_step11900",
        "eval": BLUR_ROOT / "61_c2_highpass_gan_alldecoder_lora_from57_step11800_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "61_highpass_gan_alldecoder_from57_step12000",
        "label": "61 high-pass GAN + all-decoder step12000",
        "highfreq": BLUR_ROOT / "61_c2_highpass_gan_alldecoder_lora_from57_step11800_lr1e7_single_gpu/checkpoint_eval_step12000_highfreq/highfreq_summary.csv",
        "model_key": "C2_highpass_gan_alldecoder_lora_from57_step11800_lr1e7_single_gpu_step12000",
        "eval": BLUR_ROOT / "61_c2_highpass_gan_alldecoder_lora_from57_step11800_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "61_highpass_gan_alldecoder_from57_step12100",
        "label": "61 high-pass GAN + all-decoder step12100",
        "highfreq": BLUR_ROOT / "61_c2_highpass_gan_alldecoder_lora_from57_step11800_lr1e7_single_gpu/checkpoint_eval_step12100_highfreq/highfreq_summary.csv",
        "model_key": "C2_highpass_gan_alldecoder_lora_from57_step11800_lr1e7_single_gpu_step12100",
        "eval": BLUR_ROOT / "61_c2_highpass_gan_alldecoder_lora_from57_step11800_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "62_highpass_gan_stronger_from61_step12200",
        "label": "62 stronger high-pass GAN step12200",
        "highfreq": BLUR_ROOT / "62_c2_highpass_gan_stronger_from61_step12100_lr1e7_single_gpu/checkpoint_eval_step12200_highfreq/highfreq_summary.csv",
        "model_key": "C2_highpass_gan_stronger_from61_step12100_lr1e7_single_gpu_step12200",
        "eval": BLUR_ROOT / "62_c2_highpass_gan_stronger_from61_step12100_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "62_highpass_gan_stronger_from61_step12300",
        "label": "62 stronger high-pass GAN step12300",
        "highfreq": BLUR_ROOT / "62_c2_highpass_gan_stronger_from61_step12100_lr1e7_single_gpu/checkpoint_eval_step12300_highfreq/highfreq_summary.csv",
        "model_key": "C2_highpass_gan_stronger_from61_step12100_lr1e7_single_gpu_step12300",
        "eval": BLUR_ROOT / "62_c2_highpass_gan_stronger_from61_step12100_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "62_highpass_gan_stronger_from61_step12400",
        "label": "62 stronger high-pass GAN step12400",
        "highfreq": BLUR_ROOT / "62_c2_highpass_gan_stronger_from61_step12100_lr1e7_single_gpu/checkpoint_eval_step12400_highfreq/highfreq_summary.csv",
        "model_key": "C2_highpass_gan_stronger_from61_step12100_lr1e7_single_gpu_step12400",
        "eval": BLUR_ROOT / "62_c2_highpass_gan_stronger_from61_step12100_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "63_encoder_decoder_lora_from57_vq005_bs2_step11900",
        "label": "63 encoder+decoder LoRA vq0.05 bs2 step11900",
        "highfreq": BLUR_ROOT / "63_c2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu/checkpoint_eval_step11900_highfreq/highfreq_summary.csv",
        "model_key": "C2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu_step11900",
        "eval": BLUR_ROOT / "63_c2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "63_encoder_decoder_lora_from57_vq005_bs2_step12000",
        "label": "63 encoder+decoder LoRA vq0.05 bs2 step12000",
        "highfreq": BLUR_ROOT / "63_c2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu/checkpoint_eval_step12000_highfreq/highfreq_summary.csv",
        "model_key": "C2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu_step12000",
        "eval": BLUR_ROOT / "63_c2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "63_encoder_decoder_lora_from57_vq005_bs2_step12100",
        "label": "63 encoder+decoder LoRA vq0.05 bs2 step12100",
        "highfreq": BLUR_ROOT / "63_c2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu/checkpoint_eval_step12100_highfreq/highfreq_summary.csv",
        "model_key": "C2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu_step12100",
        "eval": BLUR_ROOT / "63_c2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "63_encoder_decoder_lora_from57_vq005_bs2_last",
        "label": "63 encoder+decoder LoRA vq0.05 bs2 last",
        "highfreq": BLUR_ROOT / "63_c2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu",
        "eval": BLUR_ROOT / "63_c2_encoder_decoder_lora_from57_step11800_vq005_lr1e7_bs2_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "64_alldecoder_vgg_delta_from57_last",
        "label": "64 all-decoder VGG + delta-detail last",
        "highfreq": BLUR_ROOT / "64_c2_alldecoder_lora_vgg_delta_from57_step11800_lr1e7_single_gpu/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_vgg_delta_from57_step11800_lr1e7_single_gpu",
        "eval": BLUR_ROOT / "64_c2_alldecoder_lora_vgg_delta_from57_step11800_lr1e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "65_alldecoder_rank16_from_c2_step400",
        "label": "65 all-decoder rank16 from C2 step400",
        "highfreq": BLUR_ROOT / "65_c2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu/checkpoint_eval_step400_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu_step400",
        "eval": BLUR_ROOT / "65_c2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "65_alldecoder_rank16_from_c2_step800",
        "label": "65 all-decoder rank16 from C2 step800",
        "highfreq": BLUR_ROOT / "65_c2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu/checkpoint_eval_step800_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu_step800",
        "eval": BLUR_ROOT / "65_c2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "65_alldecoder_rank16_from_c2_step1200",
        "label": "65 all-decoder rank16 from C2 step1200",
        "highfreq": BLUR_ROOT / "65_c2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu/checkpoint_eval_step1200_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu_step1200",
        "eval": BLUR_ROOT / "65_c2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "65_alldecoder_rank16_from_c2_last",
        "label": "65 all-decoder rank16 from C2 last",
        "highfreq": BLUR_ROOT / "65_c2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu",
        "eval": BLUR_ROOT / "65_c2_alldecoder_lora_rank16_from_c2_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "66_rank16_continue_from65_step1600",
        "label": "66 rank16 continue from65 step1600",
        "highfreq": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/checkpoint_eval_step1600_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu_step1600",
        "eval": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "66_rank16_continue_from65_step2000",
        "label": "66 rank16 continue from65 step2000",
        "highfreq": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/checkpoint_eval_step2000_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu_step2000",
        "eval": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "66_rank16_continue_from65_step2400",
        "label": "66 rank16 continue from65 step2400",
        "highfreq": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/checkpoint_eval_step2400_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu_step2400",
        "eval": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "66_rank16_continue_from65_step2800",
        "label": "66 rank16 continue from65 step2800",
        "highfreq": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/checkpoint_eval_step2800_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu_step2800",
        "eval": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "66_rank16_continue_from65_step3200",
        "label": "66 rank16 continue from65 step3200",
        "highfreq": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/checkpoint_eval_step3200_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu_step3200",
        "eval": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "66_rank16_continue_from65_step3600",
        "label": "66 rank16 continue from65 step3600",
        "highfreq": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/checkpoint_eval_step3600_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu_step3600",
        "eval": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "66_rank16_continue_from65_step4000",
        "label": "66 rank16 continue from65 step4000",
        "highfreq": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/checkpoint_eval_step4000_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu_step4000",
        "eval": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "66_rank16_continue_from65_last",
        "label": "66 rank16 continue from65 last",
        "highfreq": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu",
        "eval": BLUR_ROOT / "66_c2_alldecoder_lora_rank16_continue_from65_step1200_lr5e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "67_rank16_highpass_gan_from66_step3000",
        "label": "67 rank16 HP-GAN step3000",
        "highfreq": BLUR_ROOT / "67_c2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu/checkpoint_eval_step3000_highfreq/highfreq_summary.csv",
        "model_key": "C2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu_step3000",
        "eval": BLUR_ROOT / "67_c2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "67_rank16_highpass_gan_from66_step3200",
        "label": "67 rank16 HP-GAN step3200",
        "highfreq": BLUR_ROOT / "67_c2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu/checkpoint_eval_step3200_highfreq/highfreq_summary.csv",
        "model_key": "C2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu_step3200",
        "eval": BLUR_ROOT / "67_c2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "67_rank16_highpass_gan_from66_step3400",
        "label": "67 rank16 HP-GAN step3400",
        "highfreq": BLUR_ROOT / "67_c2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu/checkpoint_eval_step3400_highfreq/highfreq_summary.csv",
        "model_key": "C2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu_step3400",
        "eval": BLUR_ROOT / "67_c2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "67_rank16_highpass_gan_from66_last",
        "label": "67 rank16 HP-GAN last",
        "highfreq": BLUR_ROOT / "67_c2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu",
        "eval": BLUR_ROOT / "67_c2_rank16_highpass_gan_from66_step2800_lr2e7_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "68_newcode_recongrad_rank16_splitlr_step400",
        "label": "68 new-code + r16 splitLR step400",
        "highfreq": BLUR_ROOT / "68_c2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu/checkpoint_eval_step400_highfreq/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu_step400",
        "eval": BLUR_ROOT / "68_c2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "68_newcode_recongrad_rank16_splitlr_step800",
        "label": "68 new-code + r16 splitLR step800",
        "highfreq": BLUR_ROOT / "68_c2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu/checkpoint_eval_step800_highfreq/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu_step800",
        "eval": BLUR_ROOT / "68_c2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "68_newcode_recongrad_rank16_splitlr_step1200",
        "label": "68 new-code + r16 splitLR step1200",
        "highfreq": BLUR_ROOT / "68_c2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu/checkpoint_eval_step1200_highfreq/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu_step1200",
        "eval": BLUR_ROOT / "68_c2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "68_newcode_recongrad_rank16_splitlr_last",
        "label": "68 new-code + r16 splitLR last",
        "highfreq": BLUR_ROOT / "68_c2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu",
        "eval": BLUR_ROOT / "68_c2_newcode_recongrad_rank16_splitlr_from_c2_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "69_alldecoder_delta_guard_from_c2_step300",
        "label": "69 all-decoder delta guard step300",
        "highfreq": BLUR_ROOT / "69_c2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/checkpoint_eval_step300_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu_step300",
        "eval": BLUR_ROOT / "69_c2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "69_alldecoder_delta_guard_from_c2_step600",
        "label": "69 all-decoder delta guard step600",
        "highfreq": BLUR_ROOT / "69_c2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/checkpoint_eval_step600_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu_step600",
        "eval": BLUR_ROOT / "69_c2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "69_alldecoder_delta_guard_from_c2_step900",
        "label": "69 all-decoder delta guard step900",
        "highfreq": BLUR_ROOT / "69_c2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/checkpoint_eval_step900_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu_step900",
        "eval": BLUR_ROOT / "69_c2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "69_alldecoder_delta_guard_from_c2_step1200",
        "label": "69 all-decoder delta guard step1200",
        "highfreq": BLUR_ROOT / "69_c2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/checkpoint_eval_step1200_highfreq/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu_step1200",
        "eval": BLUR_ROOT / "69_c2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "69_alldecoder_delta_guard_from_c2_last",
        "label": "69 all-decoder delta guard last",
        "highfreq": BLUR_ROOT / "69_c2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu",
        "eval": BLUR_ROOT / "69_c2_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "70_newcode_delta_guard_from_c2_step300",
        "label": "70 new-code delta guard step300",
        "highfreq": BLUR_ROOT / "70_c2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/checkpoint_eval_step300_highfreq/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu_step300",
        "eval": BLUR_ROOT / "70_c2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "70_newcode_delta_guard_from_c2_step600",
        "label": "70 new-code delta guard step600",
        "highfreq": BLUR_ROOT / "70_c2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/checkpoint_eval_step600_highfreq/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu_step600",
        "eval": BLUR_ROOT / "70_c2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "70_newcode_delta_guard_from_c2_step900",
        "label": "70 new-code delta guard step900",
        "highfreq": BLUR_ROOT / "70_c2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/checkpoint_eval_step900_highfreq/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu_step900",
        "eval": BLUR_ROOT / "70_c2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "70_newcode_delta_guard_from_c2_step1200",
        "label": "70 new-code delta guard step1200",
        "highfreq": BLUR_ROOT / "70_c2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/checkpoint_eval_step1200_highfreq/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu_step1200",
        "eval": BLUR_ROOT / "70_c2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
    {
        "id": "70_newcode_delta_guard_from_c2_last",
        "label": "70 new-code delta guard last",
        "highfreq": BLUR_ROOT / "70_c2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/highfreq_eval/highfreq_summary.csv",
        "model_key": "C2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu",
        "eval": BLUR_ROOT / "70_c2_newcode_recongrad_alldecoder_lora_delta_guard_from_c2_r16_single_gpu/eval_recon_usage.json",
        "optional": True,
    },
]


CSV_FIELDS = [
    "id",
    "label",
    "model",
    "psnr",
    "ssim",
    "mae",
    "fft_high_freq_retention",
    "grad_ratio_recon_over_orig",
    "lap_var_ratio_recon_over_orig",
    "new_hit_rate",
    "active_new_codes",
    "old_codebook_prefix_drift_max_abs",
    "preview",
    "ckpt",
]


def read_highfreq_row(path: Path, model_key: str) -> dict[str, str] | None:
    if not path.is_file():
        return None
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row.get("model") == model_key:
            return row
    return rows[0] if len(rows) == 1 else None


def read_eval_usage(path: Path | None) -> dict[str, object]:
    if path is None or not path.is_file():
        return {}
    payload = json.load(path.open())
    if isinstance(payload, list):
        return {}
    usage = payload.get("usage", {}) if isinstance(payload, dict) else {}
    load_info = payload.get("load_info", {}) if isinstance(payload, dict) else {}
    return {
        "new_hit_rate": usage.get("new_hit_rate"),
        "active_new_codes": usage.get("active_new_codes"),
        "old_codebook_prefix_drift_max_abs": load_info.get("old_codebook_prefix_drift_max_abs"),
    }


def build_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec in MODELS:
        highfreq = read_highfreq_row(spec["highfreq"], spec["model_key"])
        if highfreq is None:
            if spec.get("optional"):
                continue
            raise FileNotFoundError(f"missing highfreq row for {spec['id']}: {spec['highfreq']}")
        row = {
            "id": spec["id"],
            "label": spec["label"],
            "model": highfreq.get("model", spec["model_key"]),
            "psnr": highfreq.get("psnr", ""),
            "ssim": highfreq.get("ssim", ""),
            "mae": highfreq.get("mae", ""),
            "fft_high_freq_retention": highfreq.get("fft_high_freq_retention", ""),
            "grad_ratio_recon_over_orig": highfreq.get("grad_ratio_recon_over_orig", ""),
            "lap_var_ratio_recon_over_orig": highfreq.get("lap_var_ratio_recon_over_orig", ""),
            "preview": highfreq.get("preview", ""),
            "ckpt": highfreq.get("ckpt", ""),
        }
        row.update(read_eval_usage(spec.get("eval")))
        rows.append(row)
    return rows


def write_metric_csv(rows: list[dict[str, object]]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "current_metric_summary.csv"
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})
    return out


def crop_original_row(image: Image.Image) -> Image.Image:
    width, height = image.size
    half = height // 2
    return image.crop((0, 0, width, half))


def crop_recon_row(image: Image.Image) -> Image.Image:
    width, height = image.size
    half = height // 2
    return image.crop((0, half, width, height))


def draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, fill: tuple[int, int, int]) -> None:
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    draw.text(xy, text, fill=fill, font=font)


def build_visual(rows: list[dict[str, object]]) -> tuple[Path, Path]:
    previews = []
    for row in rows:
        preview = Path(str(row.get("preview", "")))
        if preview.is_file():
            previews.append((row, preview))
    if not previews:
        raise FileNotFoundError("no preview images found")

    first_image = Image.open(previews[0][1]).convert("RGB")
    original = crop_original_row(first_image)
    row_width, row_height = original.size
    label_width = 360
    header_height = 42
    gap = 8
    canvas = Image.new(
        "RGB",
        (label_width + row_width, header_height + (row_height + gap) * (len(previews) + 1)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    draw_label(draw, (12, 10), "fixed originals", (0, 0, 0))
    canvas.paste(original, (label_width, header_height))
    y = header_height + row_height + gap

    for row, preview_path in previews:
        image = Image.open(preview_path).convert("RGB")
        recon = crop_recon_row(image)
        metrics = (
            f"{row['label']}\n"
            f"PSNR {float(row['psnr']):.3f} SSIM {float(row['ssim']):.4f}\n"
            f"FFT {float(row['fft_high_freq_retention']):.3f} "
            f"Grad {float(row['grad_ratio_recon_over_orig']):.3f} "
            f"Lap {float(row['lap_var_ratio_recon_over_orig']):.3f}"
        )
        draw_label(draw, (12, y + 10), metrics, (0, 0, 0))
        canvas.paste(recon, (label_width, y))
        y += row_height + gap

    full = OUT_DIR / "current_visual_recon_rows.png"
    half = OUT_DIR / "current_visual_recon_rows_half.png"
    canvas.save(full)
    canvas.resize((canvas.width // 2, canvas.height // 2), Image.Resampling.LANCZOS).save(half)
    return full, half


def main() -> None:
    rows = build_rows()
    metric_csv = write_metric_csv(rows)
    full, half = build_visual(rows)
    print(
        json.dumps(
            {
                "output_dir": str(OUT_DIR),
                "metric_csv": str(metric_csv),
                "visual_full": str(full),
                "visual_half": str(half),
                "models": [row["id"] for row in rows],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
