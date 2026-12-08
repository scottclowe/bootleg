# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright (c) Scott C. Lowe.
#
# This file is derived from https://github.com/facebookresearch/ijepa
# and has been modified from the original.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os
import time

_GLOBAL_T0 = time.time()

# -- SET ENV VARS FOR NCCL
os.environ["TORCH_NCCL_TRACE_BUFFER_SIZE"] = "1048576"  # 1MB buffer size
os.environ["NCCL_MIN_NCHANNELS"] = "8"  # Force 8 channels (auto-detects 2 on L40S; 8 rescues slow allocations)

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    # -- WARNING: IF DOING DISTRIBUTED TRAINING ON A NON-SLURM CLUSTER, MAKE
    # --          SURE TO UPDATE THIS TO GET LOCAL-RANK ON NODE, OR ENSURE
    # --          THAT YOUR JOBS ARE LAUNCHED WITH ONLY 1 DEVICE VISIBLE
    # --          TO EACH PROCESS
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
    print(f"Set CUDA_VISIBLE_DEVICES to {os.environ['CUDA_VISIBLE_DEVICES']}")
except Exception:
    pass

try:
    from src.utils.diagnostics import bind_to_gpu_numa

    bind_to_gpu_numa()
except Exception:
    pass

import copy
import logging
import math
import random
import subprocess
import sys
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
import torchvision.utils
import yaml
from torch.nn.parallel import DistributedDataParallel

from src.datasets.image_dataset import make_image_dataloader
from src.helper import init_model, init_opt, load_checkpoint
from src.masks.colornoise import MaskCollator as ColorNoiseMaskCollator
from src.masks.cyclic import MaskCollator as CyclicMaskCollator
from src.masks.inverseblock import MaskCollator as InverseBlockMaskCollator
from src.masks.multiblock import MaskCollator as MBMaskCollator
from src.masks.random import MaskCollator as RandomMaskCollator
from src.masks.utils import apply_masks, mask_distance_weights
from src.masks.vjepa import MaskCollator as VJEPAMaskCollator
from src.transforms import make_galileo_transforms, make_transforms
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import AllReduce, init_distributed
from src.utils.logging import (
    AverageMeter,
    CSVLogger,
    compute_activation_stats,
    grad_logger,
    weight_logger,
)
from src.utils.loss_functions import MSELossNoForward
from src.utils.optim import adaptive_clip_grad, autoclip_grad
from src.utils.schedulers import update_ema_decoupled
from src.utils.standardization import apply_standardization
from src.utils.tensors import repeat_interleave_batch

logging.basicConfig(stream=sys.stdout, level=logging.WARNING)
logger = logging.getLogger()


def _redirect_tmpdir():
    """Point TMPDIR at SLURM_TMPDIR so tempfile avoids small /tmp on shared nodes."""
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR")
    if slurm_tmpdir and os.path.isdir(slurm_tmpdir):
        os.environ["TMPDIR"] = slurm_tmpdir
        logger.info(f"Set TMPDIR={slurm_tmpdir} (from SLURM_TMPDIR)")


def _report_node_config():
    """Run the node configuration report script, if it exists."""
    script = os.path.join(os.path.dirname(__file__), "utils", "report_node_config.sh")
    if os.path.isfile(script):
        subprocess.run(["bash", script], check=False)


def main(args, resume_preempt=False, timeout=None, fork_path=None):
    _redirect_tmpdir()
    _report_node_config()

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- META
    use_bfloat16 = args["meta"]["use_bfloat16"] = args["meta"].get("use_bfloat16", True)
    use_sdpa = args["meta"]["use_sdpa"] = args["meta"].get(
        "use_sdpa", True
    )  # whether to use PyTorch's scaled dot-product attention (flash attention)
    model_name = args["meta"]["model_name"]
    load_model = args["meta"]["load_checkpoint"] or resume_preempt
    r_file = args["meta"]["read_checkpoint"]
    copy_data = args["meta"].get("copy_data", None)
    pred_depth = args["meta"]["pred_depth"]
    pred_emb_dim = args["meta"]["pred_emb_dim"]
    pred_attn_heads = args["meta"].get("pred_attn_heads", None)
    pred_cross_attention = args["meta"]["pred_cross_attention"] = args["meta"].get("pred_cross_attention", False)
    pred_per_target = args["meta"]["pred_per_target"] = args["meta"].get("pred_per_target", False)
    pred_self_attn = args["meta"]["pred_self_attn"] = args["meta"].get("pred_self_attn", "none")
    pred_type = args["meta"]["pred_type"] = args["meta"].get("pred_type", None)
    pred_weight_fm = args["meta"]["pred_weight_fm"] = args["meta"].get("pred_weight_fm", False)
    pred_weight_fm_use_tok = args["meta"]["pred_weight_fm_use_tok"] = args["meta"].get("pred_weight_fm_use_tok", False)
    pred_kernel_size = args["meta"]["pred_kernel_size"] = args["meta"].get("pred_kernel_size", 5)
    pred_groups = args["meta"]["pred_groups"] = args["meta"].get("pred_groups", 16)
    pred_residual = args["meta"]["pred_residual"] = args["meta"].get("pred_residual", True)
    pred_input_dropout = args["meta"]["pred_input_dropout"] = args["meta"].get("pred_input_dropout", 0.1)
    pred_mask_noise_std = args["meta"]["pred_mask_noise_std"] = args["meta"].get("pred_mask_noise_std", 0.0)
    # Encoder layers fed to the predictor, fused by an MLP (V-JEPA 2.1 multi-level predictor). None: final only
    pred_input_layers = args["meta"]["pred_input_layers"] = args["meta"].get("pred_input_layers", None)
    zero_init_mask_tokens = args["meta"]["zero_init_mask_tokens"] = args["meta"].get("zero_init_mask_tokens", False)
    zero_init_teacher = args["meta"]["zero_init_teacher"] = args["meta"].get("zero_init_teacher", False)
    use_rope = args["meta"]["use_rope"] = args["meta"].get("use_rope", False)
    learnable_pos_emb = args["meta"]["learnable_pos_emb"] = args["meta"].get("learnable_pos_emb", False)
    use_layer_scale = args["meta"]["use_layer_scale"] = args["meta"].get("use_layer_scale", False)
    use_layer_scale_pred = args["meta"]["use_layer_scale_pred"] = args["meta"].get(
        "use_layer_scale_pred", use_layer_scale
    )
    layer_scale_init_values = args["meta"]["layer_scale_init_values"] = args["meta"].get(
        "layer_scale_init_values", 1e-5
    )
    cls_tokens = args["meta"]["cls_tokens"] = args["meta"].get("cls_tokens", 0)
    reg_tokens = args["meta"]["reg_tokens"] = args["meta"].get("reg_tokens", 0)
    pred_reg_tokens = args["meta"]["pred_reg_tokens"] = args["meta"].get("pred_reg_tokens", 0)
    target_names = args["meta"]["targets"] = args["meta"].get("targets", ["final"])
    target_reg_tokens = args["meta"]["target_reg_tokens"] = args["meta"].get("target_reg_tokens", False)
    target_standardization = args["meta"]["target_standardization"] = args["meta"].get(
        "target_standardization", "layer_norm"
    )
    multitarget_standardization = args["meta"]["multitarget_standardization"] = args["meta"].get(
        "multitarget_standardization", True
    )
    use_predictor = args["meta"]["use_predictor"] = args["meta"].get("use_predictor", True)
    target_combine_method = args["meta"]["target_combine_method"] = args["meta"].get("target_combine_method", "concat")
    target_combine_standardization = args["meta"]["target_combine_standardization"] = args["meta"].get(
        "target_combine_standardization", "noop"
    )
    if not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    global_seed = args["meta"]["seed"] = args["meta"].get("seed", 0)
    seeding_decorrelated = args["meta"]["seeding_decorrelated"] = args["meta"].get("seeding_decorrelated", True)

    # seed each GPU worker with the same seed, so we generate the same initial parameters (reseeded later)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    # -- DATA
    dataset_name = args["data"]["dataset_name"] = args["data"].get("dataset_name", "ImageNet1k")
    galileo_bands = args["data"]["galileo_bands"] = args["data"].get("galileo_bands", "s_t_x")
    if dataset_name.lower() == "galileo":
        from src.datasets.galileo import get_galileo_n_channels

        in_chans = get_galileo_n_channels(galileo_bands)
    else:
        in_chans = args["meta"].get("in_chans", 3)
    args["meta"]["in_chans"] = in_chans
    use_gaussian_blur = args["data"]["use_gaussian_blur"]
    use_horizontal_flip = args["data"]["use_horizontal_flip"]
    use_color_distortion = args["data"]["use_color_distortion"]
    color_jitter = args["data"]["color_jitter_strength"]
    interpolation = args["data"]["interpolation"] = args["data"].get("interpolation", "bilinear")
    # --
    total_batch_size = args["data"]["batch_size"]
    pin_mem = args["data"]["pin_mem"]
    num_workers = args["data"]["num_workers"]
    root_path = args["data"]["root_path"]
    image_folder = args["data"]["image_folder"]
    crop_size = args["data"]["crop_size"]
    crop_scale = args["data"]["crop_scale"]
    subset_file = args["data"].get("subset_file", None)
    persistent_workers = args["data"]["persistent_workers"] = args["data"].get("persistent_workers", True)
    dataloader_timeout = args["data"]["dataloader_timeout"] = args["data"].get("dataloader_timeout", 300)
    use_multi_epochs_loader = args["data"]["use_multi_epochs_loader"] = args["data"].get(
        "use_multi_epochs_loader", False
    )
    # --

    # -- MASK
    mask_strategy = args["mask"]["strategy"] = args["mask"].get(
        "strategy", "multiblock"
    )  # masking strategy, e.g. "multiblock", "random"
    patch_size = args["mask"]["patch_size"]  # patch-size for model training
    if mask_strategy == "multiblock":
        allow_overlap = args["mask"]["allow_overlap"]  # whether to allow overlap b/w context and target blocks
        num_enc_masks = args["mask"]["num_enc_masks"]  # number of context blocks
        min_keep = args["mask"]["min_keep"]  # min number of patches in context block
        enc_mask_scale = args["mask"]["enc_mask_scale"]  # scale of context blocks
        num_pred_masks = args["mask"]["num_pred_masks"]  # number of target blocks
        pred_mask_scale = args["mask"]["pred_mask_scale"]  # scale of target blocks
        aspect_ratio = args["mask"]["aspect_ratio"]  # aspect ratio of target blocks
        fix_size_bug = args["mask"]["fix_size_bug"] = args["mask"].get(
            "fix_size_bug", True
        )  # correct bug where encoder masks can't be the full image
        fix_place_bug = args["mask"]["fix_place_bug"] = args["mask"].get(
            "fix_place_bug", True
        )  # correct bug where masks can't be placed on bottom row or right column
        alternating_orientation = args["mask"]["alternating_orientation"] = args["mask"].get(
            "alternating_orientation", False
        )  # whether to alternate orientation of target blocks
        log_uniform_aspect_ratio = args["mask"]["log_uniform_aspect_ratio"] = args["mask"].get(
            "log_uniform_aspect_ratio", False
        )  # whether to sample aspect ratio from log-uniform distribution
        truncation_method = args["mask"]["truncation_method"] = args["mask"].get(
            "truncation_method", "last"
        )  # method for truncating masks
        decorrelate_rng = args["mask"]["decorrelate_rng"] = args["mask"].get("decorrelate_rng", False)
        conditional_hw = args["mask"]["conditional_hw"] = args["mask"].get("conditional_hw", False)
        paired_mask_groups = args["mask"]["paired_mask_groups"] = args["mask"].get("paired_mask_groups", False)
    elif mask_strategy == "inverseblock":
        # Data2Vec 2.0 style inverse block masking
        # Seeds computed as num_seeds = L * ((1 - R) + A) / B
        # Seeds are expanded into blocks; blocks become visible, rest is masked
        block_size = args["mask"]["block_size"] = args["mask"].get("block_size", 3)
        mask_ratio = args["mask"]["mask_ratio"] = args["mask"].get("mask_ratio", 0.8)
        mask_prob_adjust = args["mask"]["mask_prob_adjust"] = args["mask"].get("mask_prob_adjust", 0.07)
        # num_masks: number of different masks per image (Data2Vec 2.0 multi-mask training)
        # This allows amortizing teacher forward pass across multiple student mask variations
        inverseblock_num_masks = args["mask"]["num_masks"] = args["mask"].get("num_masks", 1)
        num_enc_masks = inverseblock_num_masks
        num_pred_masks = inverseblock_num_masks
        paired_mask_groups = False
    elif mask_strategy == "cyclic":
        # Franca CyclicMask-style masking with circular shifts
        mask_ratio = args["mask"]["mask_ratio"] = args["mask"].get("mask_ratio", (0.7, 0.8))
        cyclic_aspect_ratio = args["mask"]["aspect_ratio"] = args["mask"].get("aspect_ratio", (0.5, 2.0))
        cyclic_log_uniform_aspect_ratio = args["mask"]["log_uniform_aspect_ratio"] = args["mask"].get(
            "log_uniform_aspect_ratio", True
        )
        cyclic_use_inverse_block = args["mask"]["use_inverse_block"] = args["mask"].get("use_inverse_block", True)
        cyclic_roll = args["mask"]["roll"] = args["mask"].get("roll", True)
        num_enc_masks = 1
        num_pred_masks = 1
        paired_mask_groups = False
    elif mask_strategy == "vjepa":
        # V-JEPA 2.1 image masking: the union of num_blocks blocks is predicted, the complement is context
        vjepa_num_blocks = args["mask"]["num_blocks"] = args["mask"].get("num_blocks", 10)
        vjepa_spatial_scale = args["mask"]["spatial_scale"] = args["mask"].get("spatial_scale", (0.15, 0.15))
        vjepa_aspect_ratio = args["mask"]["aspect_ratio"] = args["mask"].get("aspect_ratio", (0.75, 1.5))
        vjepa_max_keep = args["mask"]["max_keep"] = args["mask"].get("max_keep", None)
        num_enc_masks = 1
        num_pred_masks = 1
        paired_mask_groups = False
    else:
        mask_ratio = args["mask"]["mask_out_ratio"]  # ratio of patches to mask out in random masking
        num_enc_masks = 1
        num_pred_masks = 1
        paired_mask_groups = False
        if mask_strategy == "colornoise":
            # ColorMAE-style colored noise masking
            noise_color = args["mask"]["noise_color"] = args["mask"].get("noise_color", "green")
            noise_data_path = args["mask"]["noise_data_path"] = args["mask"].get("noise_data_path", None)
    # --

    # -- OPTIMIZATION
    loss_name = args["optimization"]["loss"] = args["optimization"].get(
        "loss", "smooth_l1_loss"
    )  # loss function name in torch.nn.functional
    loss_name_sh = loss_name.replace("_no_forward", "")
    use_grad_scaler = args["optimization"].get("use_grad_scaler", False)
    ema = args["optimization"]["ema"]
    ema_method = args["optimization"]["ema_method"] = args["optimization"].get("ema_method", "straight")
    debias_ema = args["optimization"]["debias_ema"] = args["optimization"].get(
        "debias_ema", False
    )  # whether to debias the EMA for target_encoder
    ema_scale_bs = args["optimization"].get("ema_scale_bs", False)  # Whether to scale EMA for batch size vs 2048
    ema_interpolation = args["optimization"].get("ema_interpolation", "linear")  # how to interpolate EMA momentum
    opt_name = args["optimization"]["optimizer"] = args["optimization"].get("optimizer", "AdamW")
    opt_betas = args["optimization"]["optimizer_betas"] = args["optimization"].get("optimizer_betas", (0.9, 0.999))
    opt_betas_scale_bs = args["optimization"].get("optimizer_betas_scale_bs", False)  # scale opt betas for batch size
    # False restores the pre-2025-12-10 grouping that weight-decays multi-dim token params (e.g. predictor mask_token)
    wd_exclude_tokens = args["optimization"]["wd_exclude_tokens"] = args["optimization"].get("wd_exclude_tokens", True)
    ipe_scale = args["optimization"]["ipe_scale"]  # scheduler scale factor (def: 1.0)
    wd_ref = float(args["optimization"]["weight_decay"])
    wd_start = args["optimization"].get("wd_start", args["optimization"].get("start_weight_decay", None))
    if wd_start is not None:
        wd_start = float(wd_start)
    wd_start = args["optimization"]["start_weight_decay"] = wd_start
    wd_final = float(args["optimization"].get("wd_final", args["optimization"].get("final_weight_decay", wd_ref)))
    num_epochs = args["optimization"]["epochs"]
    warmup = args["optimization"]["warmup"]
    warmup_mode_lr = args["optimization"]["warmup_mode_lr"] = args["optimization"].get("warmup_mode_lr", "linear")
    warmup_mode_wd = args["optimization"]["warmup_mode_wd"] = args["optimization"].get("warmup_mode_wd", warmup_mode_lr)
    ema_warmup = args["optimization"].get("ema_warmup", None)  # num epochs to warm up EMA momentum, defaults to warmup
    lr_start = args["optimization"].get("lr_start", args["optimization"].get("start_lr", None))
    if lr_start is None:
        raise ValueError("lr_start must be specified in the config file")
    lr_ref = args["optimization"]["lr"]
    lr_final = args["optimization"].get("lr_final", args["optimization"].get("final_lr", None))
    if lr_final is None:
        raise ValueError("lr_final must be specified in the config file")
    # -- GRADIENT CLIPPING
    clip_grad_norm = args["optimization"]["clip_grad_norm"] = args["optimization"].get("clip_grad_norm", None)
    clip_grad_agc = args["optimization"]["clip_grad_agc"] = args["optimization"].get("clip_grad_agc", None)
    clip_grad_autoclip = args["optimization"]["clip_grad_autoclip"] = args["optimization"].get(
        "clip_grad_autoclip", None
    )
    clip_grad_autoclip_history = args["optimization"]["clip_grad_autoclip_history"] = args["optimization"].get(
        "clip_grad_autoclip_history", 1000
    )
    cls_loss_weight = args["optimization"]["cls_loss_weight"] = args["optimization"].get("cls_loss_weight", 0.0)
    # -- V-JEPA 2.1 dense predictive loss (arXiv:2603.14482): the predictor also predicts the teacher's
    #    targets at the context (visible) tokens, weighted by context_loss_weight relative to the main loss.
    context_loss_weight = args["optimization"]["context_loss_weight"] = args["optimization"].get(
        "context_loss_weight", 0.0
    )
    # [start_epoch, end_epoch]: the weight is 0 until start_epoch, then ramps linearly to its full value at
    # end_epoch. Upstream ramps over iterations 15k-30k of 300k, i.e. 5-10% of training. None: constant weight.
    context_loss_warmup = args["optimization"]["context_loss_warmup"] = args["optimization"].get(
        "context_loss_warmup", None
    )
    # Weight each context token by 1/sqrt(distance to the nearest predicted token), as upstream does
    context_loss_distance_weighting = args["optimization"]["context_loss_distance_weighting"] = args[
        "optimization"
    ].get("context_loss_distance_weighting", True)
    use_context_loss = context_loss_weight > 0

    # -- LOGGING
    folder = args["logging"]["folder"]
    tag = args["logging"]["write_tag"]
    checkpoint_freq = args["logging"]["checkpoint_freq"] = args["logging"].get("checkpoint_freq", 300)
    log_freq = args["logging"]["log_freq"] = args["logging"].get("log_freq", 20)
    use_wandb = args["logging"]["use_wandb"] = args["logging"].get("use_wandb", False)
    decompose_loss_every_step = args["logging"]["decompose_loss_every_step"] = args["logging"].get(
        "decompose_loss_every_step", loss_name != "mse_loss_no_forward"
    )
    log_timings = args["logging"]["log_timings"] = args["logging"].get("log_timings", True)
    log_gradients = args["logging"]["log_gradients"] = args["logging"].get("log_gradients", True)
    log_weights = args["logging"]["log_weights"] = args["logging"].get("log_weights", True)
    log_activations = args["logging"]["log_activations"] = args["logging"].get("log_activations", True)

    # -- KNN PROBE
    knn_cfg = args.get("knn_monitor", {})
    knn_enabled = knn_cfg["enabled"] = knn_cfg.get("enabled", True)
    knn_every_n_epochs = knn_cfg["every_n_epochs"] = knn_cfg.get("every_n_epochs", 10)
    knn_epochs = knn_cfg["epochs"] = set(knn_cfg.get("epochs", [1, 2, 5]))
    knn_nb_knn = knn_cfg["nb_knn"] = knn_cfg.get("nb_knn", [1, 2, 5, 10, 20, 50, 100, 200, 500])
    knn_temperature = knn_cfg["temperature"] = knn_cfg.get("temperature", 0.07)
    knn_train_per_class = knn_cfg["train_per_class"] = knn_cfg.get("train_per_class", 100)
    knn_test_per_class = knn_cfg["test_per_class"] = knn_cfg.get("test_per_class", 20)
    knn_batch_size = knn_cfg["batch_size"] = knn_cfg.get("batch_size", 256)
    knn_seed = knn_cfg["seed"] = knn_cfg.get("seed", 0)
    knn_num_workers = knn_cfg["num_workers"] = knn_cfg.get("num_workers", 4)
    knn_cache = knn_cfg["cache"] = knn_cfg.get("cache", True)
    # Feature analysis on kNN features
    fa_cfg = knn_cfg.get("feature_analysis", {})
    fa_enabled = fa_cfg.get("enabled", True) if isinstance(fa_cfg, dict) else bool(fa_cfg)
    if fa_enabled and not isinstance(fa_cfg, dict):
        fa_cfg = {}
    # Default analyses exclude feature_norms since kNN features are L2-normalized
    fa_analyses = (
        fa_cfg.get("analyses", ["svd", "class_separation", "mahalanobis"]) if isinstance(fa_cfg, dict) else None
    )

    # -- if folder has no subdir, use the config file name to add one
    if folder and (os.path.sep not in folder.strip(os.path.sep)) and args.get("config_file", False):
        config_filename = os.path.splitext(os.path.basename(args["config_file"]))[0]
        folder = args["logging"]["folder"] = os.path.join(folder, config_filename)

    os.makedirs(folder, exist_ok=True)
    dump = os.path.join(folder, "params-pretrain.yaml")
    with open(dump, "w") as f:
        yaml.dump(args, f)
    # ----------------------------------------------------------------------- #

    # Ensure target names is a list of lists
    if target_names is None:
        target_names = [["final"]]
    elif isinstance(target_names[0], str):
        target_names = [target_names]
    else:
        pass

    args["meta"]["targets"] = target_names
    num_target_groups = len(target_names)
    u_target_names = sorted({name for sublist in target_names for name in sublist})
    assert (
        num_pred_masks % num_target_groups == 0
    ), f"Number of pred masks ({num_pred_masks}) must be divisible by number of target groups ({num_target_groups})"

    if num_enc_masks > 1 and num_target_groups > 1:
        if not paired_mask_groups:
            raise NotImplementedError(
                "Masking with multiple encoder masks and multiple target groups is not supported."
            )
        # With paired groups, check per-group divisibility
        assert (num_pred_masks // num_enc_masks) % num_target_groups == 0, (
            f"Per-group pred masks ({num_pred_masks // num_enc_masks}) must be divisible"
            f" by number of target groups ({num_target_groups})"
        )

    if use_context_loss:
        if not use_predictor:
            raise ValueError("context_loss_weight > 0 requires use_predictor=True")
        if num_target_groups != 1:
            raise NotImplementedError("The context loss is not supported with multiple target groups.")
        if num_enc_masks > 1 and mask_strategy != "inverseblock":
            raise NotImplementedError("The context loss is not supported with multiple encoder masks.")
        if paired_mask_groups:
            raise NotImplementedError("The context loss is not supported with paired_mask_groups.")
        if target_reg_tokens and reg_tokens > 0:
            raise NotImplementedError("The context loss is not supported with target_reg_tokens.")
        if context_loss_warmup is not None and not (
            len(context_loss_warmup) == 2 and 0 <= context_loss_warmup[0] < context_loss_warmup[1]
        ):
            raise ValueError(f"context_loss_warmup must be [start_epoch, end_epoch], not {context_loss_warmup}")

    try:
        mp.set_start_method("spawn")
    except Exception:
        pass

    # -- init torch distributed backend
    world_size, rank = init_distributed()
    if total_batch_size % world_size != 0:
        raise ValueError(f"Total batch size {total_batch_size} must be divisible by world size {world_size}")
    batch_size = total_batch_size // world_size
    args["data"]["world_size"] = world_size
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")

    from src.utils.logging import log_git_info

    log_git_info()

    if rank > 0:
        logger.info("Reducing logging level to ERROR")
        logger.setLevel(logging.WARNING)
        use_wandb = False

    # -- log/checkpointing paths
    log_file = os.path.join(folder, f"{tag}_r{rank}.csv")
    save_path = os.path.join(folder, f"{tag}" r"-ep{epoch}.pth.tar")
    latest_path = os.path.join(folder, f"{tag}-latest.pth.tar")
    possible_ckpt_paths = []
    if load_model:
        possible_ckpt_paths.append(latest_path)
    if r_file is not None:
        r_file = os.path.join(folder, r_file)
        possible_ckpt_paths.append(r_file)
    if str(load_model) not in {"True", "False"}:
        possible_ckpt_paths.append(load_model)
    if fork_path is not None:
        if os.path.abspath(fork_path) == os.path.abspath(latest_path):
            raise ValueError(
                "Fork path can not be the same as the resume latest path:\n"
                f"  fork_path:{fork_path}\n  latest_path:{latest_path}"
            )
        possible_ckpt_paths.append(fork_path)
    load_model = False
    load_path = None
    if len(possible_ckpt_paths) > 0:
        logger.info("Looking for checkpoints in:\n  " + "\n  ".join(possible_ckpt_paths))
    for possible_ckpt_path in possible_ckpt_paths:
        if os.path.exists(possible_ckpt_path):
            load_model = True
            load_path = possible_ckpt_path
            logger.info(f"Will load checkpoint from {possible_ckpt_path}")
            break
    else:
        if len(possible_ckpt_paths) > 0:
            logger.info(f"Checkpoint not found at {possible_ckpt_paths}")

    # -- make csv_logger
    csv_logger = CSVLogger(
        log_file,
        ("%d", "epoch"),
        ("%d", "itr"),
        ("%.5f", "loss"),
        ("%.5f", "mask-A"),
        ("%.5f", "mask-B"),
        ("%d", "time (ms)"),
    )

    # -- init model
    input_dim = (patch_size**2) * in_chans
    num_global_targets = reg_tokens if target_reg_tokens else 0
    _resolved_pred_type = pred_type or ("cross_attention" if pred_cross_attention else "transformer")
    stack_pred_masks = _resolved_pred_type == "cross_attention"
    encoder, predictor = init_model(
        device=device,
        patch_size=patch_size,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_emb_dim=pred_emb_dim,
        pred_attn_heads=pred_attn_heads,
        pred_cross_attention=pred_cross_attention,
        pred_per_target=pred_per_target,
        pred_type=pred_type,
        pred_self_attn=pred_self_attn,
        pred_weight_fm=pred_weight_fm,
        pred_weight_fm_use_tok=pred_weight_fm_use_tok,
        pred_kernel_size=pred_kernel_size,
        pred_groups=pred_groups,
        pred_residual=pred_residual,
        pred_input_dropout=pred_input_dropout,
        pred_mask_noise_std=pred_mask_noise_std,
        pred_input_layers=pred_input_layers,
        pred_context_head=use_context_loss,
        model_name=model_name,
        cls_tokens=cls_tokens,
        reg_tokens=reg_tokens,
        pred_reg_tokens=pred_reg_tokens,
        target_names=target_names,
        target_combine_method=target_combine_method,
        num_global_targets=num_global_targets,
        zero_init_mask_tokens=zero_init_mask_tokens,
        use_rope=use_rope,
        learnable_pos_emb=learnable_pos_emb,
        use_sdpa=use_sdpa,
        use_layer_scale=use_layer_scale,
        use_layer_scale_pred=use_layer_scale_pred,
        layer_scale_init_values=layer_scale_init_values,
        use_predictor=use_predictor,
        in_chans=in_chans,
    )
    target_encoder = copy.deepcopy(encoder)
    if zero_init_teacher:
        with torch.no_grad():
            for layer in target_encoder.blocks:
                layer.attn.proj.weight.data.zero_()
                layer.mlp.fc2.weight.data.zero_()

    enc_names = None
    if pred_weight_fm:
        enc_names = [f"block{i}.out" for i in range(len(encoder.blocks))]
        if pred_weight_fm_use_tok:
            enc_names = ["tokenize.out"] + enc_names
    elif pred_input_layers:
        enc_names = list(pred_input_layers)

    start_epoch = 0
    # -- load checkpoint to resume (need to know start_epoch now for seeding transforms)
    if load_model:
        checkpoint = torch.load(load_path, map_location=torch.device("cpu"))
        start_epoch = checkpoint["epoch"]

    # -- seed each GPU worker's RNG with a seed based on the epoch number
    #    to ensure variability in augmentations in the event of resumption from preemption
    seed_offset = rank if seeding_decorrelated else 0
    random.seed(global_seed + seed_offset + start_epoch * world_size)
    np.random.seed(global_seed + seed_offset + start_epoch * world_size)
    torch.manual_seed(global_seed + seed_offset + start_epoch * world_size)

    # -- make data transforms
    if mask_strategy == "multiblock":
        mask_collator = MBMaskCollator(
            input_size=crop_size,
            patch_size=patch_size,
            pred_mask_scale=pred_mask_scale,
            enc_mask_scale=enc_mask_scale,
            aspect_ratio=aspect_ratio,
            nenc=num_enc_masks,
            npred=num_pred_masks,
            min_keep=min_keep,
            allow_overlap=allow_overlap,
            fix_size_bug=fix_size_bug,
            fix_place_bug=fix_place_bug,
            decorrelate_rng=decorrelate_rng,
            conditional_hw=conditional_hw,
            alternating_orientation=alternating_orientation,
            log_uniform_aspect_ratio=log_uniform_aspect_ratio,
            truncation_method=truncation_method,
            world_size=world_size,
            rank=seed_offset,
            seed=global_seed,
        )
    elif mask_strategy == "random":
        mask_collator = RandomMaskCollator(
            input_size=crop_size,
            patch_size=patch_size,
            ratio=mask_ratio,
            world_size=world_size,
            rank=seed_offset,
            seed=global_seed,
        )
    elif mask_strategy == "inverseblock":
        mask_collator = InverseBlockMaskCollator(
            input_size=crop_size,
            patch_size=patch_size,
            block_size=block_size,
            mask_ratio=mask_ratio,
            mask_prob_adjust=mask_prob_adjust,
            num_masks=inverseblock_num_masks,
            world_size=world_size,
            rank=seed_offset,
            seed=global_seed,
        )
    elif mask_strategy == "colornoise":
        mask_collator = ColorNoiseMaskCollator(
            color=noise_color,
            ratio=mask_ratio,
            input_size=crop_size,
            patch_size=patch_size,
            noise_data_path=noise_data_path,
            world_size=world_size,
            rank=seed_offset,
            seed=global_seed,
        )
    elif mask_strategy == "cyclic":
        mask_collator = CyclicMaskCollator(
            input_size=crop_size,
            patch_size=patch_size,
            mask_ratio=mask_ratio,
            aspect_ratio=cyclic_aspect_ratio,
            log_uniform_aspect_ratio=cyclic_log_uniform_aspect_ratio,
            use_inverse_block=cyclic_use_inverse_block,
            roll=cyclic_roll,
            world_size=world_size,
            rank=seed_offset,
            seed=global_seed,
        )
    elif mask_strategy == "vjepa":
        mask_collator = VJEPAMaskCollator(
            input_size=crop_size,
            patch_size=patch_size,
            num_blocks=vjepa_num_blocks,
            spatial_scale=vjepa_spatial_scale,
            aspect_ratio=vjepa_aspect_ratio,
            max_keep=vjepa_max_keep,
            world_size=world_size,
            rank=seed_offset,
            seed=global_seed,
        )
    else:
        raise ValueError(f"Unknown mask strategy: {mask_strategy}")
    if dataset_name.lower() == "galileo":
        transform = make_galileo_transforms(
            crop_size=crop_size,
            crop_scale=crop_scale,
            horizontal_flip=use_horizontal_flip,
            interpolation=interpolation,
        )
    else:
        transform = make_transforms(
            crop_size=crop_size,
            crop_scale=crop_scale,
            gaussian_blur=use_gaussian_blur,
            horizontal_flip=use_horizontal_flip,
            color_distortion=use_color_distortion,
            color_jitter=color_jitter,
            interpolation=interpolation,
        )

    # -- init data-loaders/samplers
    _, unsupervised_loader, unsupervised_sampler = make_image_dataloader(
        transform=transform,
        batch_size=batch_size,
        dataset_name=dataset_name,
        collator=mask_collator,
        pin_mem=pin_mem,
        training=True,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        world_size=world_size,
        rank=rank,
        seed_offset=seed_offset,
        root_path=root_path,
        image_folder=image_folder,
        copy_data=copy_data,
        subset_file=subset_file,
        drop_last=True,
        use_multi_epochs_loader=use_multi_epochs_loader,
        epoch=start_epoch,
        seed=global_seed,
        galileo_bands=galileo_bands,
        timeout=dataloader_timeout,
    )
    ipe = len(unsupervised_loader)

    # -- kNN eval (lazily initialized on first use to avoid competing with
    #    train dataloader warmup and dataset copy at startup)
    knn_train_loader = None
    knn_test_loader = None
    knn_train_size = None
    knn_test_size = None

    # -- init optimizer and scheduler
    optimizer, scaler, scheduler, wd_scheduler, momentum_scheduler = init_opt(
        encoder=encoder,
        predictor=predictor,
        opt_name=opt_name,
        opt_betas=opt_betas,
        lr_start=lr_start,
        lr_ref=lr_ref,
        lr_final=lr_final,
        wd_start=wd_start,
        wd_ref=wd_ref,
        wd_final=wd_final,
        warmup_mode_lr=warmup_mode_lr,
        warmup_mode_wd=warmup_mode_wd,
        ema=ema,
        ema_scale_bs=ema_scale_bs,
        ema_interpolation=ema_interpolation,
        iterations_per_epoch=ipe,
        warmup=warmup,
        ema_warmup=ema_warmup,
        num_epochs=num_epochs,
        ipe_scale=ipe_scale,
        use_grad_scaler=use_grad_scaler,
        total_batch_size=total_batch_size,
        opt_betas_scale_bs=opt_betas_scale_bs,
        wd_exclude_tokens=wd_exclude_tokens,
    )

    # -- load checkpoint state dicts
    wandb_run_id = None
    ema_bias = 1.0
    loaded_grad_history = None
    if load_model:
        encoder, predictor, target_encoder, optimizer, scaler, _, wandb_run_id = load_checkpoint(
            checkpoint=checkpoint,
            encoder=encoder,
            predictor=predictor,
            target_encoder=target_encoder,
            opt=optimizer,
            scaler=scaler,
        )
        loaded_grad_history = checkpoint.get("grad_history", None)
        del checkpoint
        for _ in range(start_epoch * ipe):
            scheduler.step()
            wd_scheduler.step()
            ema_bias *= momentum_scheduler.step()
    for p in target_encoder.parameters():
        p.requires_grad = False

    # -- add DDP wrapper
    # Because we used CUDA_VISIBLE_DEVICES to restrict the visible devices to only a
    # single GPU, this GPU worker's device index is always 0, no matter its global rank.
    # We don't need to use DDP wrapper for the target_encoder because we don't take
    # gradients for it.
    #
    # DDP init performs an ALLGATHER collective. If a node can't communicate via
    # NCCL, the watchdog thread calls abort() (SIGABRT), bypassing Python's
    # try/except.  Sentinel files let the next job attempt detect this failure.
    from src.slurm_node_tracker import ddp_init_sentinel

    with ddp_init_sentinel():
        encoder_ddp = DistributedDataParallel(
            encoder,
            static_graph=True,
            device_ids=[device],
            output_device=device,
            bucket_cap_mb=100,  # default is 25
        )
        if predictor is not None:
            predictor_ddp = DistributedDataParallel(
                predictor,
                static_graph=True,
                device_ids=[device],
                output_device=device,
                bucket_cap_mb=100,  # default is 25
            )
        else:
            predictor_ddp = None

    # -- make wandb logger
    if use_wandb:
        import wandb

        wandb_run_name = os.path.basename(folder.strip("/"))
        if load_path == fork_path:
            resume_wandb_run_id = wandb_run_id
            wandb_run_id = None
        else:
            resume_wandb_run_id = None
        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            "dir": folder,
            "job_type": "pretrain",
            "tags": ["pretrain"],
            "settings": wandb.Settings(init_timeout=120),
        }
        if start_epoch == 0:
            wandb_args["resume"] = "never"
        elif load_path == fork_path:
            total_batches = start_epoch * ipe
            wandb_args["fork_from"] = f"{resume_wandb_run_id}?_step={total_batches}"
        elif wandb_run_id is not None:
            total_batches = start_epoch * ipe
            # wandb_args["resume_from"] = f"{wandb_run_id}?_step={total_batches}"
            wandb_args["resume"] = "must"
        try:
            wandb.init(**wandb_args)
        except Exception as e:
            logger.info(f"Failed to initialize wandb: {e}\nWhile using arguments: {wandb_args}")
            if "resume_from" in wandb_args:
                logger.info("Falling back to allow resuming from the latest run, instead of using resume_from.")
                wandb_args.pop("resume_from")
                wandb_args["resume"] = "allow"
                logger.info(f"Reinitializing wandb using arguments: {wandb_args}")
            wandb.init(**wandb_args)

        # -- Log GPU/node diagnostics to wandb config
        _hostname = log_gpu_diagnostics(device=device)

    def save_checkpoint(epoch):
        save_dict = {
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict() if predictor is not None else None,
            "target_encoder": target_encoder.state_dict(),
            "opt": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "epoch": epoch,
            "loss": loss_meter.avg,
            "batch_size": batch_size,
            "world_size": world_size,
            "config": args,
            "run_id": wandb_run_id,
            "grad_history": grad_history,
        }
        if rank == 0:
            safe_torch_save(save_dict, latest_path)
            if epoch % checkpoint_freq == 0:
                safe_torch_save(save_dict, save_path.format(epoch=f"{epoch}"))

    @torch.no_grad()
    def prepare_targets(
        hs,
        masks_enc,
        masks_pred,
        target_names=target_names,
        num_global_targets=num_global_targets,
        target_standardization=target_standardization,
        multitarget_standardization=multitarget_standardization,
        target_combine_method=target_combine_method,
        target_combine_standardization=target_combine_standardization,
        eps=1e-05,
    ):
        # Apply masks to each target (need to cut out global targets first)
        hs_global = {}
        if num_global_targets != 0:
            for k in u_target_names:
                hs_global[k] = hs[k][:, :num_global_targets]
                hs[k] = hs[k][:, num_global_targets:]
        hs_groups = []
        for i_pred, masks_pred_i in enumerate(masks_pred):
            i_target_group = (i_pred * num_target_groups) // num_pred_masks
            group_target_names = target_names[i_target_group]
            hs_group = {}
            for k in group_target_names:
                hs_group[k] = apply_masks(hs[k], [masks_pred_i], cat_dim=None)[0]  # stack=stack_pred_masks)
                # -- Add back any global targets
                if num_global_targets != 0:
                    hs_group[k] = torch.cat([hs_global[k], hs_group[k]], dim=-2)
            hs_groups.append(hs_group)

        # Store individual targets before combining (for per-target loss computation when averaging)
        hs_individual_groups = None

        if multitarget_standardization:
            # Combine features first, then standardize jointly
            # -- Concat or average all target features first
            if target_combine_method == "average":
                # Store individual targets before averaging (after standardization will be applied)
                hs_individual_groups = [
                    torch.stack([hs_group[k] for k in target_names[(i * num_target_groups) // num_pred_masks]], dim=0)
                    for i, hs_group in enumerate(hs_groups)
                ]
                hs_groups = [h.mean(dim=0) for h in hs_individual_groups]
            else:  # concat (default)
                hs_groups = [
                    torch.cat([hs_group[k] for k in target_names[(i * num_target_groups) // num_pred_masks]], dim=-1)
                    for i, hs_group in enumerate(hs_groups)
                ]
            # -- Standardize combined targets
            hs_groups = apply_standardization(hs_groups, target_standardization, eps)
            # Also standardize individual targets if we have them
            if hs_individual_groups is not None:
                hs_individual_groups = [
                    apply_standardization(list(h), target_standardization, eps) for h in hs_individual_groups
                ]
                hs_individual_groups = [torch.stack(h, dim=0) for h in hs_individual_groups]

        else:
            # Standardize each target individually, then combine features
            # -- Standardize each target
            for hs_group in hs_groups:
                for k in hs_group:
                    [hs_group[k]] = apply_standardization([hs_group[k]], target_standardization, eps)
            # -- Concat or average standardized target features
            if target_combine_method == "average":
                # Store individual targets before averaging
                hs_individual_groups = [
                    torch.stack([hs_group[k] for k in target_names[(i * num_target_groups) // num_pred_masks]], dim=0)
                    for i, hs_group in enumerate(hs_groups)
                ]
                hs_groups = [h.mean(dim=0) for h in hs_individual_groups]
            else:  # concat (default)
                hs_groups = [
                    torch.cat([hs_group[k] for k in target_names[(i * num_target_groups) // num_pred_masks]], dim=-1)
                    for i, hs_group in enumerate(hs_groups)
                ]

        # Apply standardization after combining targets
        hs_groups = apply_standardization(hs_groups, target_combine_standardization, eps)

        # Merge targets for each prediction mask
        if stack_pred_masks:
            h = torch.stack(hs_groups, dim=0)
        else:
            h = torch.cat(hs_groups, dim=0)
        # Repeat targets for each encoder mask (no-op when len(masks_enc)=1)
        h = repeat_interleave_batch(h, len(h), repeat=len(masks_enc))

        # Also return individual targets (before averaging) for per-target loss computation
        hs_individual = hs_individual_groups if target_combine_method == "average" else None
        return h, hs_individual

    def split_into_target_components(z):
        z_components = []
        for group_target_names, zg in zip(target_names, z):
            n_hidden_targets = len(group_target_names)
            # When targets are averaged, they become a single combined target
            if target_combine_method == "average":
                n_hidden_targets = 1
            if group_target_names[0].startswith("image"):
                n_hidden_targets -= 1
                z_component_img = zg[:input_dim].mean(dim=-1, keepdim=True)
                zg = zg[input_dim:]
                if len(group_target_names) == 1:
                    z_components.append(z_component_img)
                    continue
            zg = zg.reshape(n_hidden_targets, -1).mean(dim=-1)
            if group_target_names[0].startswith("image"):
                zg = torch.cat([z_component_img, zg], dim=0)
            z_components.append(zg)
        z_components = torch.stack(z_components, dim=0)
        return z_components

    def compute_per_target_losses(z, h_individual, loss_name):
        """
        Compute loss between prediction z and each individual target.
        Used when target_combine_method == "average" to show per-target breakdown.

        Args:
            z: prediction tensor, shape depends on stack_pred_masks
            h_individual: list of tensors, each with shape (n_targets, ...) for each pred mask group
            loss_name: name of the loss function to use

        Returns:
            loss_components: tensor of shape (num_target_groups, n_targets_per_group)
        """

        def l1_plus_l2_loss(x, y):
            return 0.5 * (F.l1_loss(x, y) + F.mse_loss(x, y))

        # Get the appropriate loss function
        if loss_name == "mse_loss_no_forward" or loss_name == "mse_loss":
            loss_func = F.mse_loss
        elif loss_name == "l1_loss":
            loss_func = F.l1_loss
        elif loss_name == "l1+l2":
            loss_func = l1_plus_l2_loss
        elif hasattr(F, loss_name):
            loss_func = getattr(F, loss_name)
        else:
            loss_func = F.mse_loss

        loss_components = []
        # Reshape z to separate pred mask groups
        if not stack_pred_masks:
            z_groups = z.unflatten(0, (num_target_groups, num_pred_masks // num_target_groups, -1))
        else:
            z_groups = z.unflatten(0, (num_target_groups, num_pred_masks // num_target_groups))

        for z_group, h_ind in zip(z_groups, h_individual):
            # z_group: (num_pred_masks_per_group, batch, tokens, features) or similar
            # h_ind: (n_targets, batch_total, tokens, features) - individual targets before averaging
            #   batch_total may be num_pred_masks_per_group * batch in multi-mask mode
            n_pred_per_group = z_group.shape[0]
            B_per_pred = z_group.shape[1]

            # In multi-mask mode, h_ind has packed batch dim (n_pred * B)
            # while z_group is unflattened to (n_pred, B, ...). Unflatten h_ind to match.
            packed_batch = h_ind.shape[1] != B_per_pred
            if packed_batch:
                h_ind = h_ind.unflatten(1, (n_pred_per_group, B_per_pred))

            n_targets = h_ind.shape[0]
            group_losses = []
            for i_target in range(n_targets):
                h_target = h_ind[i_target]  # (batch, ...) or (n_pred, batch, ...)
                # Compute mean loss across all pred masks in this group
                target_loss = 0.0
                for i_p in range(n_pred_per_group):
                    z_pred = z_group[i_p]
                    h_t = h_target[i_p] if packed_batch else h_target
                    target_loss = target_loss + loss_func(z_pred, h_t)
                target_loss = target_loss / n_pred_per_group
                group_losses.append(target_loss)
            loss_components.append(torch.stack(group_losses))

        # Stack across target groups
        loss_components = torch.stack(loss_components, dim=0)
        return loss_components

    def generalized_loss_fn(z, h, loss_name, compute_components=True, h_individual=None):
        reduction = "none" if compute_components else "mean"
        dummy_loss = None
        if loss_name == "mse_loss_no_forward":
            dummy_loss = MSELossNoForward.apply(z, h)
            if dist.is_initialized() and world_size > 1:
                # BUG (kept deliberately, for consistency with existing runs): unlike AllReduce, whose backward
                # passes gradients through unscaled, this scales each rank's gradient by 1/world_size before DDP
                # averages them, so the final gradient is 1/world_size of the true one. AdamW is nearly invariant
                # to this, but terms added to dummy_loss (e.g. the CLS loss) and gradient-clipping thresholds are
                # effectively world_size times larger relative to this loss. Do not change the relative weights.
                dummy_loss = dummy_loss / world_size
            if compute_components:
                with torch.no_grad():
                    loss = F.mse_loss(z, h, reduction=reduction)
            else:
                loss = None
        elif hasattr(F, loss_name):
            loss = getattr(F, loss_name)(z, h, reduction=reduction)
        elif loss_name == "l1+l2":
            loss = 0.5 * (F.l1_loss(z, h, reduction=reduction) + F.mse_loss(z, h, reduction=reduction))
        else:
            raise ValueError(f"Unknown loss function: {loss_name}")
        async_handles = []
        if compute_components:
            # Reshape loss to (num_target_groups, num_pred_masks_per_target_group, batch, tokens, feature)
            if not stack_pred_masks:
                loss = loss.unflatten(0, (num_target_groups, num_pred_masks // num_target_groups, -1))
            else:
                loss = loss.unflatten(0, (num_target_groups, num_pred_masks // num_target_groups))
            # Take mean over all dims except num_target_groups and feature dims
            loss = loss.mean(dim=tuple(range(1, loss.ndim - 1)))
            # Compute mean of each loss component for logging
            with torch.no_grad():
                if target_combine_method == "average" and h_individual is not None:
                    # Compute per-target losses: MSE between prediction and each individual target
                    loss_components = compute_per_target_losses(z, h_individual, loss_name)
                else:
                    loss_components = split_into_target_components(loss.detach().clone())
            if dist.is_initialized() and world_size > 1:
                loss_components /= world_size
                async_handles.append(dist.reduce(loss_components, dst=0, async_op=True))
            loss = loss.mean()  # Mean over feature dim
            # Measure min and max error across all targets in the batch
            error = z - h
            error_bounds = (error.min(), error.max())
        else:
            loss_components = None
            error_bounds = None
        if loss is not None:
            if dummy_loss is not None:
                # Loss is only needed for logging, not the backward pass (dummy_loss
                # handles that). Use async all_reduce to overlap with backward.
                if dist.is_initialized() and world_size > 1:
                    loss = loss.contiguous() / world_size
                    async_handles.append(dist.all_reduce(loss, async_op=True))
            else:
                loss = AllReduce.apply(loss)
        if dummy_loss is None:
            dummy_loss = loss
        # Return async_handles for deferred waiting (caller waits after backward)
        return dummy_loss, loss, loss_components, error_bounds, async_handles

    loss_fn = partial(generalized_loss_fn, loss_name=loss_name)

    def context_loss_fn(z_ctx, h_ctx, weights=None):
        """
        V-JEPA 2.1 context loss: the per-token loss at the context tokens, optionally weighted per token.

        z_ctx is shaped (num_pred_masks, B, N_ctx, D); h_ctx is shaped (B, N_ctx, D) and is shared by
        every prediction mask, since the context tokens are the same for each; weights, if given, is
        shaped (num_pred_masks, B, N_ctx).
        """
        h_ctx = h_ctx.unsqueeze(0).expand_as(z_ctx)
        if loss_name in ("mse_loss", "mse_loss_no_forward"):
            loss_el = F.mse_loss(z_ctx, h_ctx, reduction="none")
        elif loss_name == "l1+l2":
            loss_el = 0.5 * (F.l1_loss(z_ctx, h_ctx, reduction="none") + F.mse_loss(z_ctx, h_ctx, reduction="none"))
        else:
            loss_el = getattr(F, loss_name)(z_ctx, h_ctx, reduction="none")
        loss_tok = loss_el.float().mean(dim=-1)
        if weights is not None:
            # Not renormalized by the weights, as upstream: mean(w * loss), with w in (0, 1]
            loss_tok = loss_tok * weights
        return loss_tok.mean()

    def context_loss_weight_at(step):
        """Context loss weight at a global iteration, linearly ramped over context_loss_warmup epochs."""
        if context_loss_warmup is None:
            return context_loss_weight
        start, end = context_loss_warmup[0] * ipe, context_loss_warmup[1] * ipe
        return context_loss_weight * min(max((step - start) / (end - start), 0.0), 1.0)

    # MSELossNoForward's dummy loss is scaled by 1/world_size (a kept bug, see generalized_loss_fn), so the
    # gradient of the main loss is too. Apply the same scale to the context loss, so its weight is relative to
    # the main loss as in V-JEPA 2.1.
    context_loss_grad_scale = 1.0 / world_size if loss_name == "mse_loss_no_forward" and world_size > 1 else 1.0

    # Initialize gradient history for AutoClip (restore from checkpoint if available)
    if clip_grad_autoclip:
        grad_history = loaded_grad_history if loaded_grad_history is not None else []
    else:
        grad_history = None

    eval_duration = 0

    # -- TRAINING LOOP
    for epoch in range(start_epoch, num_epochs):
        # Initialize epoch timer
        t_start_epoch = time.time()

        logger.info("Epoch %d" % (epoch + 1))

        # -- update distributed-data-loader epoch
        unsupervised_sampler.set_epoch(epoch)
        if hasattr(unsupervised_loader.dataset, "set_epoch"):
            unsupervised_loader.dataset.set_epoch(epoch)
        if hasattr(mask_collator, "set_epoch"):
            mask_collator.set_epoch(epoch)
        # -- seed each GPU worker's RNG with a seed based on the epoch number
        #    to ensure stability in augmentations even in the event of preemption
        random.seed(global_seed + seed_offset + epoch * world_size)
        np.random.seed(global_seed + seed_offset + epoch * world_size)
        torch.manual_seed(global_seed + seed_offset + epoch * world_size)

        loss_meter = AverageMeter()
        cls_loss_meter = AverageMeter()
        ctx_loss_meter = AverageMeter()
        loss_component_meters = {k: AverageMeter() for k in u_target_names}
        activation_stat_meters = {}
        time_logging_meter = AverageMeter()
        maskA_meter = AverageMeter()
        maskB_meter = AverageMeter()
        time_data_meter = AverageMeter()
        time_model_meter = AverageMeter()
        time_target_fwd_meter = AverageMeter()
        time_target_prep_meter = AverageMeter()
        time_enc_fwd_meter = AverageMeter()
        time_pred_fwd_meter = AverageMeter()
        time_loss_meter = AverageMeter()
        time_backward_meter = AverageMeter()
        time_optimizer_meter = AverageMeter()
        time_teacher_ema_meter = AverageMeter()

        # Use training mode for trainable modules; use eval mode for target_encoder
        target_encoder.eval()
        encoder_ddp.train()
        if predictor_ddp is not None:
            predictor_ddp.train()

        # Initialize batch timer
        t_end_batch = time.time()

        for itr, (udata, masks_enc, masks_pred) in enumerate(unsupervised_loader):

            # -- unsupervised imgs
            imgs_cpu = udata[0]
            imgs = imgs_cpu.to(device, non_blocking=True)
            masks_enc = [u.to(device, non_blocking=True) for u in masks_enc]
            masks_pred = [u.to(device, non_blocking=True) for u in masks_pred]

            maskA_meter.update(len(masks_enc[0][0]))
            maskB_meter.update(len(masks_pred[0][0]))

            if itr == 0:
                logger.info(f"imgs input shape...........: {imgs.shape}")

            # Measure time taken to load the batch
            etime_data = time.time() - t_end_batch
            time_data_meter.update(etime_data)

            # Check whether we will log this step
            log_this_step = (itr % log_freq == 0) or (itr == len(unsupervised_loader) - 1)
            decompose_loss = log_this_step or decompose_loss_every_step

            # --
            _new_lr = scheduler.step()
            _new_wd = wd_scheduler.step()
            # --

            if log_timings:
                event_start_forward = torch.cuda.Event(enable_timing=True)
                event_end_target_fwd = torch.cuda.Event(enable_timing=True)
                event_end_target_prep = torch.cuda.Event(enable_timing=True)
                event_end_enc_fwd = torch.cuda.Event(enable_timing=True)
                event_end_pred_fwd = torch.cuda.Event(enable_timing=True)
                event_end_loss = torch.cuda.Event(enable_timing=True)
                event_end_backward = torch.cuda.Event(enable_timing=True)
                event_end_optimizer = torch.cuda.Event(enable_timing=True)
                event_end_teacher_ema = torch.cuda.Event(enable_timing=True)
                event_start_forward.record()

            # Step 1. Forward
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat16):
                # -- Forward pass of teacher encoder to get prediction targets
                with torch.no_grad():
                    # -- Step 1.1. Forward pass of teacher encoder
                    _remove_cls = not (cls_loss_weight > 0 and cls_tokens > 0)
                    hs = target_encoder(
                        imgs,
                        target_names=target_names,
                        remove_cls_tokens=_remove_cls,
                        remove_reg_tokens=not target_reg_tokens,
                    )
                    if log_timings:
                        event_end_target_fwd.record()

                    # -- Step 1.1a. Extract teacher CLS tokens for auxiliary CLS loss
                    teacher_cls_avg = None
                    if cls_loss_weight > 0 and cls_tokens > 0 and isinstance(hs, dict):
                        # CLS token is at position 0 in each target layer
                        teacher_cls_layers = [v[:, :cls_tokens] for v in hs.values()]
                        # Average across target layers and standardize
                        teacher_cls_avg = torch.stack(teacher_cls_layers, dim=0).mean(dim=0)
                        teacher_cls_avg = F.layer_norm(teacher_cls_avg, (teacher_cls_avg.shape[-1],))
                        # Strip CLS tokens from targets before prepare_targets
                        hs = {k: v[:, cls_tokens:] for k, v in hs.items()}

                    # -- Step 1.1b. For multi-mask training, repeat teacher outputs K times
                    # This amortizes the teacher forward pass across K student mask variations
                    if num_enc_masks > 1 and len(masks_enc) == 1:
                        # Data2Vec 2.0 style: masks are (B*K, num_patches), need to repeat targets
                        K = masks_enc[0].shape[0] // len(imgs)
                        if isinstance(hs, dict):
                            hs = {k: v.repeat_interleave(K, dim=0) for k, v in hs.items()}
                        else:
                            hs = hs.repeat_interleave(K, dim=0)
                        if teacher_cls_avg is not None:
                            teacher_cls_avg = teacher_cls_avg.repeat_interleave(K, dim=0)
                        if itr == 0:
                            logger.info(f"multi-mask mode (K={K}): repeated teacher outputs")

                # -- Steps 1.2-1.6: Paired mask groups or standard path
                if paired_mask_groups and len(masks_enc) > 1:
                    # Paired mask groups: each encoder mask paired with its own pred masks
                    N_groups = len(masks_enc)
                    M_per_group = len(masks_pred) // N_groups

                    # Override closure-captured variable for per-group reshape functions
                    orig_num_pred_masks = num_pred_masks
                    num_pred_masks = M_per_group

                    group_dummy_losses = []
                    group_losses = []
                    group_loss_components = []
                    group_error_bounds = []
                    all_loss_async_handles = []
                    group_cls_losses = []

                    for g in range(N_groups):
                        g_masks_enc = [masks_enc[g]]
                        g_masks_pred = masks_pred[g * M_per_group : (g + 1) * M_per_group]

                        # -- Step 1.2. Prepare targets for this group
                        with torch.no_grad():
                            targets_g, targets_ind_g = prepare_targets(hs, g_masks_enc, g_masks_pred)

                        # -- Step 1.3. Forward pass of context encoder for this group
                        context_g = encoder_ddp(imgs, g_masks_enc, target_names=enc_names, remove_cls_tokens=False)

                        # -- Step 1.4. Forward pass of predictor for this group
                        if predictor_ddp is not None:
                            pred_g = predictor_ddp(context_g, g_masks_enc, g_masks_pred)
                        else:
                            pred_g = context_g

                        # -- Step 1.5. Loss calculation for this group
                        dummy_loss_g, loss_g, lc_g, eb_g, ah_g = loss_fn(
                            pred_g, targets_g, compute_components=decompose_loss, h_individual=targets_ind_g
                        )

                        # -- Step 1.6. Auxiliary CLS loss for this group
                        if cls_loss_weight > 0 and teacher_cls_avg is not None:
                            if isinstance(context_g, dict):
                                student_cls_g = list(context_g.values())[-1][:, :cls_tokens]
                            else:
                                student_cls_g = context_g[:, :cls_tokens]
                            cls_loss_g = F.mse_loss(student_cls_g, teacher_cls_avg)
                            dummy_loss_g = dummy_loss_g + cls_loss_weight * cls_loss_g
                            group_cls_losses.append(cls_loss_g)

                        group_dummy_losses.append(dummy_loss_g)
                        group_losses.append(loss_g)
                        group_loss_components.append(lc_g)
                        group_error_bounds.append(eb_g)
                        all_loss_async_handles.extend(ah_g)

                        if itr == 0 and g == 0:
                            logger.info(f"paired mask groups (N={N_groups}, M={M_per_group})")
                            logger.info(f"target per group...........: {targets_g.shape}")
                            if isinstance(pred_g, dict):
                                logger.info(
                                    f"predictor output per group.: {len(pred_g)} x {list(pred_g.values())[-1].shape}"
                                )
                            else:
                                logger.info(f"predictor output per group.: {pred_g.shape}")

                    # Restore closure variable
                    num_pred_masks = orig_num_pred_masks

                    # Aggregate dummy_loss for backward
                    dummy_loss = sum(group_dummy_losses) / N_groups
                    loss_async_handles = all_loss_async_handles

                    # Store group results for aggregation after async handles complete
                    _paired_group_losses = group_losses
                    _paired_group_loss_components = group_loss_components
                    _paired_group_error_bounds = group_error_bounds
                    _paired_group_cls_losses = group_cls_losses
                    # Placeholders — real values computed after async handles complete
                    loss = None
                    loss_components = None
                    error_bounds = None
                    if cls_loss_weight > 0 and teacher_cls_avg is not None:
                        cls_loss = None
                    targets = targets_g  # last group, for activation logging

                    if log_timings:
                        event_end_target_prep.record()
                        event_end_enc_fwd.record()
                        event_end_pred_fwd.record()
                        event_end_loss.record()

                else:
                    # -- Standard path (no paired groups)
                    # -- Step 1.2. Prepare targets
                    targets, targets_individual = prepare_targets(hs, masks_enc, masks_pred)
                    if itr == 0:
                        logger.info(f"target encoder reshaped....: {targets.shape}")
                        if targets_individual is not None:
                            n_ind = len(targets_individual)
                            ind_shape = targets_individual[0].shape
                            logger.info(f"individual targets.........: {n_ind} x {ind_shape}")
                    if log_timings:
                        event_end_target_prep.record()

                    # -- Step 1.3. Forward pass of context encoder
                    # For multi-mask training, repeat images K times to match mask batch size
                    imgs_enc = imgs
                    if num_enc_masks > 1 and len(masks_enc) == 1:
                        K = masks_enc[0].shape[0] // len(imgs)
                        imgs_enc = imgs.repeat_interleave(K, dim=0)

                    context = encoder_ddp(imgs_enc, masks_enc, target_names=enc_names, remove_cls_tokens=False)
                    if itr == 0:
                        if enc_names is None:
                            logger.info(f"encoder output shape.......: {context.shape}")
                        else:
                            logger.info(f"encoder keys...............: {context.keys()}")
                            logger.info(
                                f"encoder output shape.......: {len(context)} x {list(context.values())[-1].shape}"
                            )
                    if log_timings:
                        event_end_enc_fwd.record()
                    # -- Step 1.4. Forward pass of predictor (or direct matching if no predictor)
                    pred_ctx = None
                    if predictor_ddp is not None:
                        pred = predictor_ddp(context, masks_enc, masks_pred)
                        if use_context_loss:
                            pred, pred_ctx = pred
                        if itr == 0:
                            logger.info(f"predictor output shape.....: {pred.shape}")
                            if pred_ctx is not None:
                                logger.info(f"predictor context shape....: {pred_ctx.shape}")
                    else:
                        # Data2Vec 2.0 style: direct matching without predictor
                        # Use encoder output at context positions for prediction
                        pred = context
                        if itr == 0:
                            logger.info(f"direct matching mode, encoder output used as pred: {pred.shape}")
                    if log_timings:
                        event_end_pred_fwd.record()

                    # -- Step 1.5. Loss calculation
                    dummy_loss, loss, loss_components, error_bounds, loss_async_handles = loss_fn(
                        pred, targets, compute_components=decompose_loss, h_individual=targets_individual
                    )

                    # -- Step 1.5a. V-JEPA 2.1 context loss, on the predictions at the context tokens
                    if use_context_loss:
                        with torch.no_grad():
                            # Teacher targets at the context tokens, standardized as the main targets are.
                            # The context tokens are the same for every prediction mask, so prepare them once.
                            targets_ctx, _ = prepare_targets(hs, masks_enc, masks_enc)
                            ctx_weights = None
                            if context_loss_distance_weighting:
                                ctx_weights = torch.stack(
                                    [mask_distance_weights(masks_enc[0], m, encoder.grid_size[1]) for m in masks_pred]
                                )
                        ctx_loss = context_loss_fn(
                            pred_ctx.unflatten(0, (len(masks_pred), -1)), targets_ctx, ctx_weights
                        )
                        ctx_lambda = context_loss_weight_at(epoch * ipe + itr)
                        dummy_loss = dummy_loss + (ctx_lambda * context_loss_grad_scale) * ctx_loss
                        ctx_loss = ctx_loss.detach()
                        if dist.is_initialized() and world_size > 1:
                            ctx_loss = ctx_loss / world_size
                            loss_async_handles.append(dist.all_reduce(ctx_loss, async_op=True))
                        if itr == 0:
                            logger.info(f"context targets shape......: {targets_ctx.shape}")
                            logger.info(f"context loss weight........: {context_loss_weight} {context_loss_warmup}")

                    # -- Step 1.6. Auxiliary CLS loss
                    if cls_loss_weight > 0 and teacher_cls_avg is not None:
                        # Extract student CLS token(s) from encoder output (position 0)
                        if isinstance(context, dict):
                            student_cls = list(context.values())[-1][:, :cls_tokens]
                        else:
                            student_cls = context[:, :cls_tokens]
                        cls_loss = F.mse_loss(student_cls, teacher_cls_avg)
                        dummy_loss = dummy_loss + cls_loss_weight * cls_loss
                        if itr == 0:
                            logger.info(f"CLS loss weight............: {cls_loss_weight}")

                    if log_timings:
                        event_end_loss.record()

            # Step 2. Backward pass & optimizer step
            # -- Step 2.1 Backward pass
            if use_grad_scaler:
                scaler.scale(dummy_loss).backward()
            else:
                dummy_loss.backward()
            if log_timings:
                event_end_backward.record()

            # -- Step 2.2 Gradient clipping
            if use_grad_scaler:
                # Unscale gradients before clipping
                scaler.unscale_(optimizer)

            all_params = list(encoder.parameters()) + (list(predictor.parameters()) if predictor else [])

            if clip_grad_norm is not None and clip_grad_norm > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(all_params, max_norm=clip_grad_norm)
            elif clip_grad_agc is not None and clip_grad_agc > 0:
                grad_norm = adaptive_clip_grad(all_params, clip_factor=clip_grad_agc)
            elif clip_grad_autoclip is not None and clip_grad_autoclip > 0:
                grad_norm = autoclip_grad(
                    all_params,
                    grad_history,
                    percentile=clip_grad_autoclip,
                    history_size=clip_grad_autoclip_history,
                )
            else:
                grad_norm = None

            # -- Step 2.3 Optimizer step
            if use_grad_scaler:
                scaler.step(optimizer)  # skips step if gradients contain inf/nan
                scaler.update()
            else:
                optimizer.step()
            if log_timings:
                event_end_optimizer.record()
            # -- Step 2.4 Log gradient stats
            weight_stats = None
            weight_stats_teacher = None
            grad_stats = None
            t_start_log_stats = time.time()
            if log_this_step and log_weights:
                weight_stats = weight_logger(encoder.named_parameters())
                weight_stats_teacher = weight_logger(target_encoder.named_parameters())
            if log_this_step and log_gradients:
                grad_stats = grad_logger(encoder.named_parameters())
            etime_log_stats = time.time() - t_start_log_stats
            # -- Step 2.5 Clear gradients
            optimizer.zero_grad()

            # Step 3. momentum update of target encoder
            with torch.no_grad():
                ema_mom = m = momentum_scheduler.step()
                ema_bias_new = ema_bias * m
                a = m
                b = 1.0 - m
                if debias_ema:
                    a *= (1.0 - ema_bias) / (1.0 - ema_bias_new)
                    b /= 1.0 - ema_bias_new
                if ema_method == "decoupled":
                    update_ema_decoupled(online_model=encoder, ema_model=target_encoder, w_keep=a, w_update=b)
                elif ema_method == "straight":
                    for param_q, param_k in zip(encoder.parameters(), target_encoder.parameters()):
                        if not param_q.requires_grad:
                            # Skip parameter if it is frozen
                            continue
                        param_k.data.mul_(a).add_(param_q.detach().data, alpha=b)
                else:
                    raise ValueError(f"Unrecognised ema_method: {ema_method}")
                ema_bias = ema_bias_new
                if log_timings:
                    event_end_teacher_ema.record()

            if log_timings:
                torch.cuda.synchronize()
                etime_target_fwd = event_start_forward.elapsed_time(event_end_target_fwd)
                etime_target_prep = event_end_target_fwd.elapsed_time(event_end_target_prep)
                etime_enc_fwd = event_end_target_prep.elapsed_time(event_end_enc_fwd)
                etime_pred_fwd = event_end_enc_fwd.elapsed_time(event_end_pred_fwd)
                etime_loss = event_end_pred_fwd.elapsed_time(event_end_loss)
                etime_backward = event_end_loss.elapsed_time(event_end_backward)
                etime_optimizer = event_end_backward.elapsed_time(event_end_optimizer)
                etime_teacher_ema = event_end_optimizer.elapsed_time(event_end_teacher_ema)
                etime_model = event_start_forward.elapsed_time(event_end_teacher_ema)
            else:
                etime_target_fwd = -1.0
                etime_target_prep = -1.0
                etime_enc_fwd = -1.0
                etime_pred_fwd = -1.0
                etime_loss = -1.0
                etime_backward = -1.0
                etime_optimizer = -1.0
                etime_teacher_ema = -1.0
                etime_model = -1.0

            # Wait for deferred async all-reduce handles from loss computation
            # (these were overlapped with the backward pass for efficiency)
            for h in loss_async_handles:
                h.wait()

            # Aggregate paired group losses now that async handles are done
            if paired_mask_groups and len(masks_enc) > 1:
                valid_losses = [gl for gl in _paired_group_losses if gl is not None]
                if valid_losses:
                    loss = sum(float(gl) for gl in valid_losses) / len(valid_losses)
                valid_lcs = [lc for lc in _paired_group_loss_components if lc is not None]
                if valid_lcs:
                    loss_components = sum(valid_lcs) / len(valid_lcs)
                valid_ebs = [eb for eb in _paired_group_error_bounds if eb is not None]
                if valid_ebs:
                    error_bounds = (min(eb[0] for eb in valid_ebs), max(eb[1] for eb in valid_ebs))
                if _paired_group_cls_losses:
                    cls_loss = sum(float(cl) for cl in _paired_group_cls_losses) / len(_paired_group_cls_losses)

            if loss is not None:
                loss = float(loss) if not isinstance(loss, float) else loss
                loss_meter.update(loss)
            if cls_loss_weight > 0 and teacher_cls_avg is not None:
                cls_loss_meter.update(float(cls_loss))
            if use_context_loss:
                ctx_loss_meter.update(float(ctx_loss))
            time_model_meter.update(etime_model)
            time_target_fwd_meter.update(etime_target_fwd)
            time_target_prep_meter.update(etime_target_prep)
            time_enc_fwd_meter.update(etime_enc_fwd)
            time_pred_fwd_meter.update(etime_pred_fwd)
            time_loss_meter.update(etime_loss)
            time_backward_meter.update(etime_backward)
            time_optimizer_meter.update(etime_optimizer)
            time_teacher_ema_meter.update(etime_teacher_ema)
            if loss_components is not None:
                for group_target_names, group_losses in zip(target_names, loss_components):
                    for k, v in zip(group_target_names, group_losses):
                        loss_component_meters[k].update(v)

            # -- Logging
            if log_this_step or (loss is not None and (np.isnan(loss) or np.isinf(loss))):
                t_start_logging = time.time()
                csv_logger.log(epoch + 1, itr, loss, maskA_meter.val, maskB_meter.val, etime_model)
                logger.info(
                    "[%d/%d, %5d/%5d] loss: %.3f "
                    "masks: %.1f %.1f "
                    "[wd: %.2e] [lr: %.2e] "
                    "[mem: %.2e] "
                    "(%.1f ms)"
                    % (
                        epoch + 1,
                        num_epochs,
                        itr,
                        len(unsupervised_loader),
                        loss_meter.avg,
                        maskA_meter.avg,
                        maskB_meter.avg,
                        _new_wd,
                        _new_lr,
                        torch.cuda.max_memory_allocated() / 1024.0**2,
                        time_model_meter.avg,
                    )
                )

                if use_context_loss:
                    logger.info(
                        "[%d/%d, %5d/%5d] context loss: %.3f [weight: %.3f]"
                        % (epoch + 1, num_epochs, itr, len(unsupervised_loader), ctx_loss_meter.avg, ctx_lambda)
                    )

                if grad_stats is not None:
                    logger.info(
                        "[%d/%d, %5d/%5d] grad_stats: [%.2e %.2e] (%.2e, %.2e)"
                        % (
                            epoch + 1,
                            num_epochs,
                            itr,
                            len(unsupervised_loader),
                            grad_stats.first_layer,
                            grad_stats.last_layer,
                            grad_stats.min,
                            grad_stats.max,
                        )
                    )

                # Compute activation/target stats on all ranks for epoch-wise averaging
                if log_activations:
                    with torch.no_grad():
                        _target_stats = compute_activation_stats(targets)
                        for _sn, _sv in _target_stats.items():
                            _key = f"target/{_sn}"
                            if _key not in activation_stat_meters:
                                activation_stat_meters[_key] = AverageMeter()
                            activation_stat_meters[_key].update(_sv)
                        if num_target_groups == 1 and target_combine_method != "average":
                            _embed_dim = target_encoder.embed_dim
                            _block_names = target_names[0]
                            _chunks = targets.split(_embed_dim, dim=-1)
                            for _bn, _chunk in zip(_block_names, _chunks):
                                _bstats = compute_activation_stats(_chunk)
                                for _sn, _sv in _bstats.items():
                                    _key = f"target/{_sn}/{_bn}"
                                    if _key not in activation_stat_meters:
                                        activation_stat_meters[_key] = AverageMeter()
                                    activation_stat_meters[_key].update(_sv)
                        for _bn in u_target_names:
                            if _bn in hs and hs[_bn].numel() > 0:
                                _raw_stats = compute_activation_stats(hs[_bn])
                                for _sn, _sv in _raw_stats.items():
                                    _key = f"activation/{_sn}/{_bn}"
                                    if _key not in activation_stat_meters:
                                        activation_stat_meters[_key] = AverageMeter()
                                    activation_stat_meters[_key].update(_sv)

                # -- Per-rank timing: separate compute vs. communication
                # This all_gather is a collective and MUST run on all ranks
                # (not inside use_wandb which is rank-0 only).
                _timing_all = None
                if world_size > 1 and log_timings:
                    _etime_compute = event_start_forward.elapsed_time(event_end_loss)  # ms
                    _etime_iter = (time.time() - t_end_batch) * 1000  # ms
                    _timing_tensor = torch.tensor([_etime_compute, _etime_iter], device=device)
                    _timing_all = [torch.zeros(2, device=device) for _ in range(world_size)]
                    dist.all_gather(_timing_all, _timing_tensor)

                if use_wandb:
                    # Epoch progress interpolates smoothly between epochs
                    epoch_progress = epoch + (itr + 1) / ipe
                    # Throughput is the number of samples processed per second
                    batch_size_all = len(imgs) * world_size
                    throughput = batch_size_all / (time.time() - t_end_batch)
                    total_batches = epoch * ipe + itr + 1
                    n_samples_seen = total_batches * batch_size_all
                    # Record the stats
                    log_dict = {
                        "Pretraining/stepwise/epoch": epoch,
                        "Pretraining/stepwise/epoch_progress": epoch_progress,
                        "Pretraining/stepwise/n_samples_seen": n_samples_seen,
                        "Pretraining/stepwise/throughput": throughput,
                        "Pretraining/stepwise/throughput-per-gpu": throughput / world_size,
                        "Pretraining/stepwise/lr": _new_lr,
                        "Pretraining/stepwise/wd": _new_wd,
                        "Pretraining/stepwise/ema": ema_mom,
                        "Pretraining/stepwise/loss": loss,
                        "Pretraining/stepwise/mask_enc_len": maskA_meter.val,
                        "Pretraining/stepwise/mask_pred_len": maskB_meter.val,
                        "Pretraining/stepwise/duration/dataloader": etime_data,
                        "Pretraining/stepwise/duration/model": etime_model / 1000,
                        "Pretraining/stepwise/duration/target_fwd": etime_target_fwd / 1000,
                        "Pretraining/stepwise/duration/target_prep": etime_target_prep / 1000,
                        "Pretraining/stepwise/duration/target": (etime_target_fwd + etime_target_prep) / 1000,
                        "Pretraining/stepwise/duration/encoder": etime_enc_fwd / 1000,
                        "Pretraining/stepwise/duration/predictor": etime_pred_fwd / 1000,
                        "Pretraining/stepwise/duration/loss": etime_loss / 1000,
                        "Pretraining/stepwise/duration/backonly": etime_backward / 1000,
                        "Pretraining/stepwise/duration/optimizer": etime_optimizer / 1000,
                        "Pretraining/stepwise/duration/backward": (etime_backward + etime_optimizer) / 1000,
                        "Pretraining/stepwise/duration/teacher_ema": etime_teacher_ema / 1000,
                        "Pretraining/stepwise/duration/overall": time.time() - t_end_batch,
                    }
                    if weight_stats is not None:
                        log_dict["Pretraining/stepwise/weight_stats/first_layer"] = weight_stats.first_layer
                        log_dict["Pretraining/stepwise/weight_stats/last_layer"] = weight_stats.last_layer
                        log_dict["Pretraining/stepwise/weight_stats/min"] = weight_stats.min
                        log_dict["Pretraining/stepwise/weight_stats/max"] = weight_stats.max
                        log_dict["Pretraining/stepwise/weight_stats/avg"] = weight_stats.avg
                        log_dict["Pretraining/stepwise/weight_stats/std"] = weight_stats.std
                    if weight_stats_teacher is not None:
                        log_dict["Pretraining/stepwise/weight_stats_teacher/first_layer"] = (
                            weight_stats_teacher.first_layer
                        )
                        log_dict["Pretraining/stepwise/weight_stats_teacher/last_layer"] = (
                            weight_stats_teacher.last_layer
                        )
                        log_dict["Pretraining/stepwise/weight_stats_teacher/min"] = weight_stats_teacher.min
                        log_dict["Pretraining/stepwise/weight_stats_teacher/max"] = weight_stats_teacher.max
                        log_dict["Pretraining/stepwise/weight_stats_teacher/avg"] = weight_stats_teacher.avg
                        log_dict["Pretraining/stepwise/weight_stats_teacher/std"] = weight_stats_teacher.std
                    if grad_stats is not None:
                        log_dict["Pretraining/stepwise/grad_stats/first_layer"] = grad_stats.first_layer
                        log_dict["Pretraining/stepwise/grad_stats/last_layer"] = grad_stats.last_layer
                        log_dict["Pretraining/stepwise/grad_stats/min"] = grad_stats.min
                        log_dict["Pretraining/stepwise/grad_stats/max"] = grad_stats.max
                        log_dict["Pretraining/stepwise/grad_stats/avg"] = grad_stats.avg
                        log_dict["Pretraining/stepwise/grad_stats/std"] = grad_stats.std
                    if grad_norm is not None:
                        log_dict["Pretraining/stepwise/grad_norm"] = (
                            grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm
                        )
                    with torch.no_grad():
                        log_dict["Pretraining/stepwise/target/min"] = targets.min()
                        log_dict["Pretraining/stepwise/target/max"] = targets.max()
                        if log_activations:
                            for _key, _meter in activation_stat_meters.items():
                                log_dict[f"Pretraining/stepwise/{_key}"] = _meter.val
                    if error_bounds is not None:
                        log_dict["Pretraining/stepwise/error/min"] = error_bounds[0]
                        log_dict["Pretraining/stepwise/error/max"] = error_bounds[1]
                    if cls_loss_weight > 0 and cls_loss_meter.count > 0:
                        log_dict["Pretraining/stepwise/cls_loss"] = cls_loss_meter.val
                    if use_context_loss:
                        log_dict["Pretraining/stepwise/context_loss"] = ctx_loss_meter.val
                        log_dict["Pretraining/stepwise/context_loss_weight"] = ctx_lambda
                    for k in u_target_names:
                        log_dict[f"Pretraining/stepwise/{loss_name_sh}/{k}"] = loss_component_meters[k].val
                    if itr <= log_freq and in_chans <= 3:
                        try:
                            grid = torchvision.utils.make_grid(imgs_cpu[:8], normalize=True)
                            log_dict["Pretraining/stepwise/stimuli"] = wandb.Image(grid.permute(1, 2, 0).numpy())
                        except OSError:
                            logger.warning("Failed to create wandb.Image (disk full?), skipping stimuli logging")
                    # -- Node identity per step (detect migrations/requeues)
                    log_dict["Pretraining/stepwise/node/hostname"] = _hostname
                    log_dict["Pretraining/stepwise/node/slurm_job_id"] = os.environ.get("SLURM_JOB_ID", "")
                    log_dict["Pretraining/stepwise/node/slurm_cluster"] = os.environ.get("SLURM_CLUSTER_NAME", "")

                    # -- Per-rank timing: separate compute vs. communication
                    if _timing_all is not None:
                        _compute_times = [t[0].item() for t in _timing_all]
                        _iter_times = [t[1].item() for t in _timing_all]
                        log_dict["Pretraining/stepwise/duration/compute_rank_max"] = max(_compute_times) / 1000
                        log_dict["Pretraining/stepwise/duration/compute_rank_min"] = min(_compute_times) / 1000
                        log_dict["Pretraining/stepwise/duration/compute_rank_spread"] = (
                            max(_compute_times) - min(_compute_times)
                        ) / 1000
                        log_dict["Pretraining/stepwise/duration/iter_rank_max"] = max(_iter_times) / 1000
                        log_dict["Pretraining/stepwise/duration/iter_rank_min"] = min(_iter_times) / 1000
                        log_dict["Pretraining/stepwise/duration/iter_rank_spread"] = (
                            max(_iter_times) - min(_iter_times)
                        ) / 1000

                    # -- Hardware metrics (GPU clock/power/PCIe, CPU freq, CUDA memory)
                    from src.utils.diagnostics import collect_hardware_metrics

                    for _k, _v in collect_hardware_metrics().items():
                        log_dict[f"Pretraining/stepwise/{_k}"] = _v

                    # -- Data source tracking (rank-0 node only; other nodes may differ)
                    try:
                        _ds = unsupervised_loader.dataset
                        if hasattr(_ds, "dataset"):
                            _ds = _ds.dataset  # unwrap subset wrapper
                        if hasattr(_ds, "_copy_switched"):
                            log_dict["Pretraining/stepwise/data/is_local"] = int(_ds._copy_switched)
                    except Exception:
                        pass

                    etime_logging = time.time() - t_start_logging + etime_log_stats
                    time_logging_meter.update(etime_logging)
                    log_dict["Pretraining/stepwise/duration/logging"] = etime_logging
                    # Send to wandb
                    wandb.log(log_dict, step=total_batches)
                else:
                    etime_logging = time.time() - t_start_logging + etime_log_stats
                    time_logging_meter.update(etime_logging)

            if loss is not None:
                assert not np.isnan(loss), "loss is nan"

            # Record the time when we finished this batch
            t_end_batch = time.time()

        # -- Save Checkpoint after every epoch
        logger.info("avg. loss %.3f" % loss_meter.avg)
        save_checkpoint(epoch + 1)

        # Reduce per-rank meters across workers for epoch-wise averaging
        if dist.is_initialized() and world_size > 1:
            _epoch_meters = [maskA_meter, maskB_meter]
            _act_keys = sorted(activation_stat_meters.keys()) if activation_stat_meters else []
            _epoch_meters += [activation_stat_meters[k] for k in _act_keys]
            _n = len(_epoch_meters)
            _reduce_vals = torch.tensor(
                [m.sum for m in _epoch_meters] + [m.count for m in _epoch_meters],
                device=device,
            )
            dist.reduce(_reduce_vals, dst=0)
            for i, m in enumerate(_epoch_meters):
                m.sum = _reduce_vals[i].item()
                m.count = _reduce_vals[_n + i].item()
                m.avg = m.sum / m.count

        if use_wandb:
            # Throughput is the number of samples processed per second
            batch_size_all = len(imgs) * world_size
            throughput = batch_size_all * ipe / (time.time() - t_start_epoch)
            total_batches = epoch * ipe + itr + 1
            n_samples_seen = total_batches * batch_size_all
            # Record the stats
            log_dict = {
                "Pretraining/stepwise/epoch": epoch,
                "Pretraining/stepwise/epoch_progress": epoch + 1,
                "Pretraining/stepwise/n_samples_seen": n_samples_seen,
                "Pretraining/epochwise/epoch": epoch,
                "Pretraining/epochwise/n_samples_seen": n_samples_seen,
                "Pretraining/epochwise/throughput": throughput,
                "Pretraining/epochwise/throughput-per-gpu": throughput / world_size,
                "Pretraining/epochwise/loss": loss_meter.avg,
                **({"Pretraining/epochwise/cls_loss": cls_loss_meter.avg} if cls_loss_meter.count > 0 else {}),
                **({"Pretraining/epochwise/context_loss": ctx_loss_meter.avg} if ctx_loss_meter.count > 0 else {}),
                "Pretraining/epochwise/mask_enc_len": maskA_meter.avg,
                "Pretraining/epochwise/mask_pred_len": maskB_meter.avg,
                "Pretraining/epochwise/duration/dataloader": time_data_meter.sum,
                "Pretraining/epochwise/duration/model": time_model_meter.sum / 1000,
                "Pretraining/epochwise/duration/target_fwd": time_target_fwd_meter.sum / 1000,
                "Pretraining/epochwise/duration/target_prep": time_target_prep_meter.sum / 1000,
                "Pretraining/epochwise/duration/target": (time_target_fwd_meter.sum + time_target_prep_meter.sum)
                / 1000,
                "Pretraining/epochwise/duration/encoder": time_enc_fwd_meter.sum / 1000,
                "Pretraining/epochwise/duration/predictor": time_pred_fwd_meter.sum / 1000,
                "Pretraining/epochwise/duration/loss": time_loss_meter.sum / 1000,
                "Pretraining/epochwise/duration/backonly": time_backward_meter.sum / 1000,
                "Pretraining/epochwise/duration/optimizer": time_optimizer_meter.sum / 1000,
                "Pretraining/epochwise/duration/backward": (time_backward_meter.sum + time_optimizer_meter.sum) / 1000,
                "Pretraining/epochwise/duration/teacher_ema": time_teacher_ema_meter.sum / 1000,
                "Pretraining/epochwise/duration/logging": time_logging_meter.sum,
                "Pretraining/epochwise/duration/overall": time.time() - t_start_epoch,
            }
            for k in u_target_names:
                log_dict[f"Pretraining/epochwise/{loss_name_sh}/{k}"] = loss_component_meters[k].avg
            # Epoch-averaged activation/target stats
            if log_activations:
                for _key, _meter in activation_stat_meters.items():
                    log_dict[f"Pretraining/epochwise/{_key}"] = _meter.avg
            # Per-block per-component weight norms (epochwise only)
            if log_weights:
                _ws = weight_logger(encoder.named_parameters())
                for _blk_idx, _components in _ws.per_block.items():
                    for _comp_name, _norm_val in _components.items():
                        log_dict[f"Pretraining/epochwise/weight_stats/block{_blk_idx}/{_comp_name}"] = _norm_val
                _ws_t = weight_logger(target_encoder.named_parameters())
                for _blk_idx, _components in _ws_t.per_block.items():
                    for _comp_name, _norm_val in _components.items():
                        log_dict[f"Pretraining/epochwise/weight_stats_teacher/block{_blk_idx}/{_comp_name}"] = _norm_val
            # Send to wandb
            wandb.log(log_dict, step=total_batches)

        # Time elapsed since the start of the epoch
        time_epoch = time.time() - t_start_epoch

        # -- kNN probe
        if knn_enabled and (
            (epoch + 1) % knn_every_n_epochs == 0 or epoch + 1 == num_epochs or epoch + 1 in knn_epochs
        ):
            from src.knn import run_knn_probe

            t_start_eval = time.time()

            # Lazy init: create dataset and cache batches on first use
            if knn_train_loader is None:
                from src.datasets.image_dataset import make_image_dataset
                from src.knn import make_knn_dataloaders, make_knn_eval_transform

                knn_eval_transform = make_knn_eval_transform(resolution=crop_size)
                knn_eval_dataset = make_image_dataset(
                    transform=knn_eval_transform,
                    dataset_name=dataset_name,
                    root_path=root_path,
                    image_folder=image_folder,
                    training=True,
                )
                knn_train_loader, knn_test_loader, knn_train_size, knn_test_size = make_knn_dataloaders(
                    knn_eval_dataset,
                    knn_train_per_class,
                    knn_test_per_class,
                    knn_batch_size,
                    seed=knn_seed,
                    num_workers=knn_num_workers,
                    cache=knn_cache,
                )
                logger.info(f"kNN eval: {knn_train_size} train, {knn_test_size} test samples, loaders initialized")

            logger.info(f"Running kNN probe at epoch {epoch + 1}...")
            knn_return = run_knn_probe(
                target_encoder=target_encoder,
                train_loader=knn_train_loader,
                test_loader=knn_test_loader,
                train_size=knn_train_size,
                test_size=knn_test_size,
                device=device,
                nb_knn=knn_nb_knn,
                temperature=knn_temperature,
                use_bfloat16=use_bfloat16,
                return_features=fa_enabled,
            )
            if fa_enabled:
                knn_results, knn_durations, knn_train_features = knn_return
            else:
                knn_results, knn_durations = knn_return
                knn_train_features = None

            if use_wandb and knn_results is not None:
                knn_log = {
                    "Pretraining/epochwise/duration/knn/overall": knn_durations["total"],
                    "Pretraining/epochwise/duration/knn/dataloader": knn_durations["dataloader"],
                    "Pretraining/epochwise/duration/knn/encoder": knn_durations["encoder"],
                    "Pretraining/epochwise/duration/knn/classify": knn_durations["classify"],
                }
                for pool_name, pool_results in knn_results.items():
                    for k_val, metrics in pool_results.items():
                        k_str = f"k{k_val}" if isinstance(k_val, int) else k_val
                        knn_log[f"Pretraining/epochwise/knn/{pool_name}/{k_str}/top1"] = metrics["top1"]
                        knn_log[f"Pretraining/epochwise/knn/{pool_name}/{k_str}/top5"] = metrics["top5"]
                wandb.log(knn_log, step=total_batches)

            # -- Feature analysis on kNN features
            if fa_enabled and knn_train_features is not None:
                from src.feature_analysis import run_feature_analysis

                fa_log_dict, fa_duration = run_feature_analysis(knn_train_features, analyses=fa_analyses)
                del knn_train_features
                if use_wandb:
                    fa_wandb = {"Pretraining/epochwise/duration/feature_analysis": fa_duration}
                    for key, value in fa_log_dict.items():
                        fa_wandb[f"Pretraining/epochwise/feature_analysis/{key}"] = value
                    wandb.log(fa_wandb, step=total_batches)

            eval_duration = time.time() - t_start_eval

        if epoch + 1 < num_epochs and timeout is not None:
            logger.info("Checking whether there is enough time for another epoch...")
            for h in logger.handlers:
                h.flush()
            # If this isn't the last epoch, check to see if we have time to do another epoch
            # Time elapsed since the job was launched
            time_elapsed = time.time() - _GLOBAL_T0 + 5
            # timeout is in minutes, so we have to convert it to seconds
            time_remaining = (timeout - 2) * 60 - time_elapsed
            if (time_epoch + eval_duration) * 1.05 > time_remaining:
                logger.info(
                    f"Only {time_remaining / 60:.1f} minutes remaining for the job,"
                    f" but an epoch takes {time_epoch / 60:.1f} minutes."
                )
                if rank != 0:
                    pass
                elif "SLURM_JOB_ID" not in os.environ:
                    logger.info("Not running on SLURM, so can not requeue.")
                else:
                    if use_wandb:
                        wandb.mark_preempting()
                        wandb.finish(exit_code=1)
                    SLURM_JOB_ID = os.environ["SLURM_JOB_ID"]
                    logger.info(f"Requeuing job {SLURM_JOB_ID}...")
                    import subprocess

                    subprocess.run(["scontrol", "requeue", SLURM_JOB_ID], check=True)
                    epochs_remaining = num_epochs - (epoch + 1)
                    est_epoch_duration = time_epoch + eval_duration
                    new_time_min = math.ceil(est_epoch_duration * (epochs_remaining + 2) * 1.1 / 60)
                    if new_time_min < timeout:
                        logger.info(
                            f"Updating job time limit from {timeout} to {new_time_min} minutes"
                            f" (est. {est_epoch_duration / 60:.1f} min/epoch x {epochs_remaining + 2} epochs x 1.1)."
                        )
                        subprocess.run(
                            ["scontrol", "update", f"jobid={SLURM_JOB_ID}", f"TimeLimit={new_time_min}"],
                            check=True,
                        )
                    else:
                        logger.info(
                            f"Not reducing job time limit" f" (est. {new_time_min} min >= current {timeout} min)."
                        )
                    logger.info("Waiting for job to be requeued.")
                for h in logger.handlers:
                    h.flush()
                time.sleep(120)  # wait for the job to be requeued

    # Everything done; finish up
    if use_wandb:
        wandb.finish(exit_code=0)


if __name__ == "__main__":
    main()
