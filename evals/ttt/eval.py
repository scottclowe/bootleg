"""
TTT-Bootleg: Test-Time Training with Hidden Self-Distillation.

Adapts a pre-trained Bootleg encoder at test time by optimizing the SSL loss
(hidden self-distillation MSE) on each test image before classifying.

Protocol:
1. Load pretrained encoder + predictor (from pretrain checkpoint) and
   classifiers (from probe checkpoint)
2. For each test image:
   a. Teacher forward (frozen EMA encoder, no masking) to get multi-layer targets
   b. N steps of SGD on student encoder + predictor to minimize MSE between
      predicted and teacher hidden-layer representations under masking
   c. Classify with adapted encoder (all classifiers simultaneously)
   d. Reset encoder + predictor to initial weights

Since TTT uses task-agnostic SSL loss, the encoder is adapted once per image
and all classifiers evaluate simultaneously. No per-classifier cost scaling.

Reference: TTT-MAE (Gandelsman et al., NeurIPS 2022)
arXiv: 2209.07522 — https://arxiv.org/abs/2209.07522
Code:  https://github.com/yossigandelsman/test_time_training_mae

==============================================================================
Upstream hyperparameter pinboard (DO NOT trust local comments — verify upstream)
==============================================================================
Pinned to upstream commit ``81edb0768fa8233b3a9cfcf5a9190316d8084b5d`` (main).

When auditing TTT against TTT-MAE, the **README recipe** is the ground truth
for what produced the published numbers — argparse defaults differ, and the
paper text disagrees with the released code on a couple of points (noted ⚠).

Sources below cite line numbers in upstream ``main_test_time_training.py`` (argparse)
and ``README.md`` (recipe) at the pinned SHA. ``ETT`` = ``engine_test_time.py``.

Hyperparameter        | Argparse default               | README recipe              | Paper §4.1
----------------------|--------------------------------|----------------------------|-----------
``num_steps``         | ``steps_per_example=1`` L50    | ``steps_per_example 20`` L94 | 20
``ttt_batch_size``    | ``batch_size=256`` L59         | ``batch_size 128`` L93     | 128
``lr_ref`` (=blr)     | ``blr=1e-3`` -> lr=1e-3 @bs256 | ``blr=1e-2`` L96 -> lr=5e-3 @bs128 | 1e-2 -> 5e-3 @bs128
``momentum``          | ``optimizer_momentum=0.9`` L75 | inherits default           | 0.9
``weight_decay`` ⚠    | ``weight_decay=0.05`` L53      | ``weight_decay 0.2`` L64   | 0.2
``adapt_params`` ⚠    | ``finetune_mode='encoder'`` L39 | ``finetune_mode 'encoder'`` L105 | encoder+decoder+cls+mask
``optimizer_type``    | ``sgd`` L74                    | ``optimizer_type 'sgd'`` L98 | SGD
``mask_ratio`` (MAE)  | ``0.75`` L48                   | ``mask_ratio 0.75`` L95    | 0.75
``norm_pix_loss``     | False                          | ``--norm_pix_loss`` L97    | True
``head_type``         | ``vit_head`` L89               | ``head_type "vit_head"`` L100 | ViT probing (12-blk)
``classifier_depth``  | ``0`` L45                      | ``classifier_depth 12`` L99 | 12
``single_crop``       | False L92 (store_true)         | ``--single_crop`` flag L101 | True (1 crop ×128)

WD ⚠: ``ETT:65`` builds SGD without a ``weight_decay=`` kwarg, so released
runs effectively use WD=0 regardless of ``--weight_decay``; paper says 0.2.
adapt_params ⚠: ``finetune_mode=encoder`` (``ETT:39-52``) freezes ``decoder.*``
only; paper says encoder+decoder+cls+mask are all trained.

Discrepancies:
- WD: paper says 0.2; code silently uses 0 (SGD ctor at engine_test_time.py:65
  receives only ``lr=`` and ``momentum=``). We follow the code (WD=0).
- adapt_params: paper says encoder + decoder + cls + mask token; README+code use
  ``--finetune_mode encoder`` which freezes the decoder only. Paper notes the
  difference is "negligible" — we run both as a sanity check. Configs:
  ``ttt_in1k*.yaml`` (paper variant, ``adapt_params: 'all'``) and
  ``ttt_in1k*_adenc.yaml`` (released-recipe variant, ``adapt_params: 'encoder'``).
  For the I-JEPA/Bootleg path, ``encoder`` freezes the predictor by analogy.
- Classifier head: paper+code use a 12-block ViT-Base head ("ViT probing").
  We deliberately use our existing attentive probe (frozen encoder + 1 cross-
  attention block) as the closest analogue — known asymmetry, accepted.

Verification protocol when editing this file or its configs:
  1. ``gh api repos/yossigandelsman/test_time_training_mae/contents/<path>``
     to fetch the upstream source at a pinned SHA.
  2. Cross-check argparse default *and* README recipe — they often disagree.
  3. Cross-check paper §4.1 — paper text occasionally disagrees with code.
  4. Update this pinboard (and the SHA) if upstream has moved.
"""

import copy
import glob
import json
import logging
import math
import os
import time
import uuid

try:
    # Map SLURM_LOCALID -> GPU id, using modulo to fold multi-replica-per-GPU
    # tasks down onto the available physical GPUs (replicas_per_gpu > 1 in TTT).
    _local = int(os.environ["SLURM_LOCALID"])
    _gpus = int(os.environ.get("SLURM_GPUS_ON_NODE", os.environ.get("SLURM_GPUS_PER_NODE", "1")))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_local % max(_gpus, 1))
except Exception:
    pass

try:
    from src.utils.diagnostics import bind_to_gpu_numa

    bind_to_gpu_numa()
except Exception:
    pass

import random

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

from evals._common.data2vec.api import load_pretrained_decoder as load_d2v_decoder
from evals._common.data2vec.api import load_pretrained_model as load_d2v_encoder
from evals._common.data2vec.models_d2v import (
    encoder_forward_zero_masked as d2v_encoder_forward,
)
from evals._common.data2vec.models_d2v import random_masking as d2v_random_masking
from evals._common.data2vec.models_d2v import teacher_targets as d2v_teacher_targets
from evals._common.helper import init_model, relativize_pretrain_folder
from evals._common.mae.api import (
    is_crossmae_model_name,
    load_pretrained_crossmae_decoder,
)
from evals._common.mae.api import load_pretrained_decoder as load_mae_decoder
from evals._common.mae.models_crossmae import (
    crossmae_encoder_masked_forward,
)
from evals._common.mae.models_mae import (
    encoder_masked_forward as mae_encoder_masked_forward,
)
from evals._common.mae.models_mae import patchify as mae_patchify
from evals._common.mae.models_mae import random_masking as mae_random_masking
from evals._common.third_party import load_pretrained_model as load_third_party_model
from evals.robustness_eval.eval import (
    IMAGENET_A_CLASS_INDICES,
    IMAGENET_R_CLASS_INDICES,
    BuiltinClassifier,
    make_eval_transform,
)
from evals.scaffold import check_time_and_requeue, verify_checkpoint_complete
from evals.ttt.lora import (
    collect_lora_params,
    freeze_non_lora,
    inject_lora,
    reset_all_lora,
)
from evals.ttt.lora import set_active_samples as set_lora_active_samples
from src.datasets.api import IMAGENET_C_CORRUPTION_TYPES
from src.datasets.image_dataset import make_image_dataloader, make_image_dataset
from src.masks.colornoise import MaskCollator as ColorNoiseMaskCollator
from src.masks.cyclic import MaskCollator as CyclicMaskCollator
from src.masks.inverseblock import MaskCollator as InverseBlockMaskCollator
from src.masks.multiblock import MaskCollator as MBMaskCollator
from src.masks.random import MaskCollator as RandomMaskCollator
from src.masks.utils import apply_masks
from src.models import vision_transformer as vit
from src.models.classifiers import make_classifier_head
from src.models.convolutional_decoder import conv_predictor_2d
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import (
    concat_all_gather,
    init_distributed,
    trim_distributed_sampler_padding,
)
from src.utils.standardization import apply_standardization
from src.utils.tensors import repeat_interleave_batch

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)


# =========================================================================== #
# Predictor Loading
# =========================================================================== #


def load_predictor(pretrain_ckpt, encoder, device):
    """
    Reconstruct and load predictor from a pretrain checkpoint.

    Parameters
    ----------
    pretrain_ckpt : dict
        Full pretrain checkpoint dict (with "config" and "predictor" keys).
    encoder : nn.Module
        Encoder module (needed for embed_dim, grid_size, num_heads).
    device : torch.device
        Device to load predictor onto.

    Returns
    -------
    predictor : nn.Module
        Loaded predictor with weights from checkpoint.
    pretrain_config : dict
        The pretrain config from the checkpoint.
    """
    pretrain_config = pretrain_ckpt["config"]
    meta = pretrain_config["meta"]
    mask_config = pretrain_config.get("mask", {})

    # Extract predictor architecture params
    pred_depth = meta["pred_depth"]
    pred_emb_dim = meta["pred_emb_dim"]
    pred_attn_heads = meta.get("pred_attn_heads", None) or encoder.num_heads
    cls_tokens = meta.get("cls_tokens", 0)
    pred_reg_tokens = meta.get("pred_reg_tokens", meta.get("reg_tokens", 0))
    zero_init_mask_tokens = meta.get("zero_init_mask_tokens", False)
    use_rope = meta.get("use_rope", False)
    learnable_pos_emb = meta.get("learnable_pos_emb", False)
    use_sdpa = meta.get("use_sdpa", True)
    use_layer_scale = meta.get("use_layer_scale", False)
    use_layer_scale_pred = meta.get("use_layer_scale_pred", use_layer_scale)
    layer_scale_init_values = meta.get("layer_scale_init_values", 1e-5)
    pred_cross_attention = meta.get("pred_cross_attention", False)
    pred_type = meta.get("pred_type")
    if pred_type is None:
        pred_type = "cross_attention" if pred_cross_attention else "transformer"
    in_chans = meta.get("in_chans", 3)
    patch_size = mask_config.get("patch_size", 16)

    # Compute target_dim from target_names
    target_names = meta.get("targets", ["final"])
    if isinstance(target_names[0], str):
        target_names = [target_names]
    num_target_groups = len(target_names)

    target_combine_method = meta.get("target_combine_method", "concat")
    input_dim = (patch_size**2) * in_chans

    target_dim_per_group = []
    for tn_i in target_names:
        if target_combine_method == "average":
            target_dim = encoder.embed_dim
        elif target_combine_method == "concat":
            target_dim = 0
            for k in tn_i:
                if "image" in k:
                    target_dim += input_dim
                else:
                    target_dim += encoder.embed_dim
        else:
            raise ValueError(f"Unknown target_combine_method: {target_combine_method}")
        target_dim_per_group.append(target_dim)
    target_dim = max(target_dim_per_group)

    num_global_targets = meta.get("num_global_targets", 0)
    # Infer num_global_targets from target_reg_tokens if not explicit
    if num_global_targets == 0 and meta.get("target_reg_tokens", False):
        num_global_targets = cls_tokens + meta.get("reg_tokens", 0)

    # Build predictor (mirrors src.helper.init_model dispatch on pred_type)
    pred_factory_map = {
        "transformer": vit.vit_predictor,
        "cross_attention": vit.vit_predictor_cross_attention,
        "conv2d": conv_predictor_2d,
    }
    if pred_type not in pred_factory_map:
        raise ValueError(f"Unknown pred_type: {pred_type!r}. Must be one of {list(pred_factory_map.keys())}")
    pred_factory = pred_factory_map[pred_type]

    predictor_kwargs = {}
    if pred_type == "cross_attention":
        pred_self_attn = meta.get("pred_self_attn", "none")
        pred_weight_fm = meta.get("pred_weight_fm", False)
        pred_weight_fm_use_tok = meta.get("pred_weight_fm_use_tok", False)
        predictor_kwargs["self_attn"] = pred_self_attn
        if not pred_weight_fm:
            predictor_kwargs["weight_fm"] = pred_weight_fm
        else:
            predictor_kwargs["weight_fm"] = len(encoder.blocks)
            if pred_weight_fm_use_tok:
                predictor_kwargs["weight_fm"] += 1
    elif pred_type == "conv2d":
        predictor_kwargs["kernel_size"] = meta.get("pred_kernel_size", 5)
        predictor_kwargs["groups"] = meta.get("pred_groups", 16)
        predictor_kwargs["residual"] = meta.get("pred_residual", True)
        predictor_kwargs["input_dropout"] = meta.get("pred_input_dropout", 0.1)
        predictor_kwargs["mask_noise_std"] = meta.get("pred_mask_noise_std", 0.0)

    predictor = pred_factory(
        grid_size=encoder.grid_size,
        embed_dim=encoder.embed_dim,
        predictor_embed_dim=pred_emb_dim,
        depth=pred_depth,
        num_heads=pred_attn_heads,
        zero_init_mask_tokens=zero_init_mask_tokens,
        prefix_tokens=cls_tokens,
        reg_tokens=pred_reg_tokens,
        num_global_targets=num_global_targets,
        target_dim=target_dim,
        num_target_groups=num_target_groups,
        use_rope=use_rope,
        learnable_pos_emb=learnable_pos_emb,
        use_sdpa=use_sdpa,
        use_layer_scale=use_layer_scale_pred,
        layer_scale_init_values=layer_scale_init_values,
        **predictor_kwargs,
    )

    # Load weights
    predictor_state = pretrain_ckpt["predictor"]
    predictor_state = {k.replace("module.", ""): v for k, v in predictor_state.items()}
    msg = predictor.load_state_dict(predictor_state, strict=True)
    logger.info(f"Loaded predictor with msg: {msg}")

    predictor.to(device)
    return predictor, pretrain_config


# =========================================================================== #
# Mask Generation
# =========================================================================== #


def make_ttt_mask_collator(pretrain_config, crop_size, patch_size):
    """
    Create a mask collator mirroring the pretrain config's masking strategy.

    Supports every strategy used by ``src/train.py`` (multiblock, random,
    inverseblock, cyclic, colornoise) so TTT matches the pretraining loss
    exactly for MAE-style, I-JEPA-style, and Bootleg-style checkpoints.

    Parameters
    ----------
    pretrain_config : dict
        Full pretrain config dict.
    crop_size : int
        Image crop size.
    patch_size : int
        Patch size.

    Returns
    -------
    mask_collator : object
        A collator whose ``__call__(batch)`` returns
        ``(batch, masks_enc_list, masks_pred_list)``.
    """
    mask_cfg = pretrain_config["mask"]
    strategy = mask_cfg.get("strategy", "multiblock")
    input_size = (crop_size, crop_size)

    if strategy == "multiblock":
        return MBMaskCollator(
            input_size=input_size,
            patch_size=patch_size,
            pred_mask_scale=mask_cfg.get("pred_mask_scale", (0.2, 0.8)),
            enc_mask_scale=mask_cfg.get("enc_mask_scale", (0.85, 1.0)),
            aspect_ratio=mask_cfg.get("aspect_ratio", (0.3, 3.0)),
            nenc=mask_cfg.get("num_enc_masks", 1),
            npred=mask_cfg.get("num_pred_masks", 4),
            min_keep=mask_cfg.get("min_keep", 10),
            allow_overlap=mask_cfg.get("allow_overlap", False),
            alternating_orientation=mask_cfg.get("alternating_orientation", False),
            log_uniform_aspect_ratio=mask_cfg.get("log_uniform_aspect_ratio", False),
            truncation_method=mask_cfg.get("truncation_method", "last"),
            fix_size_bug=mask_cfg.get("fix_size_bug", True),
            fix_place_bug=mask_cfg.get("fix_place_bug", True),
            decorrelate_rng=mask_cfg.get("decorrelate_rng", False),
            conditional_hw=mask_cfg.get("conditional_hw", False),
            world_size=1,
            rank=0,
            seed=0,
        )
    if strategy == "random":
        return RandomMaskCollator(
            input_size=input_size,
            patch_size=patch_size,
            ratio=mask_cfg["mask_out_ratio"],
            world_size=1,
            rank=0,
            seed=0,
        )
    if strategy == "inverseblock":
        # Force num_masks=1: TTT's ttt_batch_size already controls how many mask
        # variants we want per inner step. Honoring the pretrain num_masks (e.g.
        # 16 for data2vec2) would inflate masks to (ttt_batch_size * num_masks),
        # mismatching the encoder's image batch.
        return InverseBlockMaskCollator(
            input_size=input_size,
            patch_size=patch_size,
            block_size=mask_cfg.get("block_size", 3),
            mask_ratio=mask_cfg.get("mask_ratio", 0.8),
            mask_prob_adjust=mask_cfg.get("mask_prob_adjust", 0.07),
            num_masks=1,
            world_size=1,
            rank=0,
            seed=0,
        )
    if strategy == "cyclic":
        return CyclicMaskCollator(
            input_size=input_size,
            patch_size=patch_size,
            mask_ratio=mask_cfg.get("mask_ratio", (0.7, 0.8)),
            aspect_ratio=mask_cfg.get("aspect_ratio", (0.5, 2.0)),
            log_uniform_aspect_ratio=mask_cfg.get("log_uniform_aspect_ratio", True),
            use_inverse_block=mask_cfg.get("use_inverse_block", True),
            roll=mask_cfg.get("roll", True),
            world_size=1,
            rank=0,
            seed=0,
        )
    if strategy == "colornoise":
        return ColorNoiseMaskCollator(
            color=mask_cfg.get("noise_color", "green"),
            ratio=mask_cfg["mask_out_ratio"],
            input_size=input_size,
            patch_size=patch_size,
            noise_data_path=mask_cfg.get("noise_data_path", None),
            world_size=1,
            rank=0,
            seed=0,
        )
    raise ValueError(f"Unknown mask strategy: {strategy!r}")


def resolve_ttt_loss_fn(pretrain_config):
    """
    Resolve the loss function to use for TTT from the pretrain config.

    Mirrors ``src/train.py``'s ``compute_per_target_losses`` dispatch so
    TTT-MAE (mse/l1), TTT-JEPA (smooth_l1), Bootleg (mse/smooth_l1), and any
    other pretraining loss all keep the same loss at adaptation time.

    Parameters
    ----------
    pretrain_config : dict
        Full pretrain config dict (with ``optimization.loss`` key).

    Returns
    -------
    loss_fn : callable
        ``loss_fn(pred, target)`` returning a scalar tensor.
    loss_name : str
        Canonical name (for logging).
    """
    opt_cfg = pretrain_config.get("optimization", {}) if pretrain_config else {}
    loss_name = opt_cfg.get("loss", "smooth_l1_loss")
    canonical = loss_name.replace("_no_forward", "")

    def l1_plus_l2_loss(x, y):
        return 0.5 * (F.l1_loss(x, y) + F.mse_loss(x, y))

    if canonical == "mse_loss":
        return F.mse_loss, "mse_loss"
    if canonical == "l1_loss":
        return F.l1_loss, "l1_loss"
    if canonical == "l1+l2":
        return l1_plus_l2_loss, "l1+l2"
    if hasattr(F, canonical):
        return getattr(F, canonical), canonical
    logger.warning(f"Unknown pretrain loss {loss_name!r}; falling back to mse_loss for TTT.")
    return F.mse_loss, "mse_loss"


def generate_ttt_masks(mask_collator, batch_size, device):
    """
    Generate masks for one TTT step by calling the mask collator.

    Parameters
    ----------
    mask_collator : MaskCollator
        Mask collator configured with pretrain mask params.
    batch_size : int
        Number of masked copies (inner TTT batch size).
    device : torch.device
        Device to move masks to.

    Returns
    -------
    masks_enc : list of torch.Tensor
        Encoder (context) masks. Each tensor shape (B, num_keep_enc).
    masks_pred : list of torch.Tensor
        Predictor (target) masks. Each tensor shape (B, num_keep_pred).
    """
    # Create dummy batch of zeros with the right batch size
    # The collator only uses the batch for len(batch) and default_collate
    dummy_batch = [torch.zeros(3, 1, 1) for _ in range(batch_size)]
    _, masks_enc, masks_pred = mask_collator(dummy_batch)

    # MaskCollator returns list-of-tensors: outer list over mask variants
    # (nenc/npred), each tensor shape (B, num_keep).
    masks_enc_list = [m.to(device) for m in masks_enc]
    masks_pred_list = [m.to(device) for m in masks_pred]

    return masks_enc_list, masks_pred_list


# =========================================================================== #
# Target Preparation
# =========================================================================== #


def prepare_ttt_targets(
    teacher_features,
    masks_enc,
    masks_pred,
    target_names,
    target_standardization,
    multitarget_standardization,
    target_combine_method,
    target_combine_standardization,
    num_global_targets,
    eps=1e-05,
):
    """
    Prepare targets for TTT loss computation, replicating src/train.py logic.

    Parameters
    ----------
    teacher_features : dict
        Teacher encoder outputs keyed by target name (e.g. "block0.out").
        Each value shape (B, num_patches, embed_dim).
    masks_enc : list of torch.Tensor
        Encoder masks.
    masks_pred : list of torch.Tensor
        Predictor (target) masks.
    target_names : list of list of str
        Target names grouped by target group.
    target_standardization : str
        Standardization method (e.g. "layer_norm").
    multitarget_standardization : bool
        Whether to combine first then standardize.
    target_combine_method : str
        "concat" or "average".
    target_combine_standardization : str
        Standardization after combining.
    num_global_targets : int
        Number of global (CLS+reg) target tokens.
    eps : float
        Numerical stability epsilon.

    Returns
    -------
    targets : torch.Tensor
        Target tensor ready for MSE loss.
    """
    num_pred_masks = len(masks_pred)
    num_target_groups = len(target_names)
    u_target_names = sorted({name for sublist in target_names for name in sublist})

    # Make a mutable copy of teacher features
    hs = {k: v.clone() for k, v in teacher_features.items()}

    # Separate global targets if needed
    hs_global = {}
    if num_global_targets != 0:
        for k in u_target_names:
            hs_global[k] = hs[k][:, :num_global_targets]
            hs[k] = hs[k][:, num_global_targets:]

    # Apply masks to each target group
    hs_groups = []
    for i_pred, masks_pred_i in enumerate(masks_pred):
        i_target_group = (i_pred * num_target_groups) // num_pred_masks
        group_target_names = target_names[i_target_group]
        hs_group = {}
        for k in group_target_names:
            hs_group[k] = apply_masks(hs[k], [masks_pred_i], cat_dim=None)[0]
            if num_global_targets != 0:
                hs_group[k] = torch.cat([hs_global[k], hs_group[k]], dim=-2)
        hs_groups.append(hs_group)

    hs_individual_groups = None

    if multitarget_standardization:
        if target_combine_method == "average":
            hs_individual_groups = [
                torch.stack([hs_group[k] for k in target_names[(i * num_target_groups) // num_pred_masks]], dim=0)
                for i, hs_group in enumerate(hs_groups)
            ]
            hs_groups = [h.mean(dim=0) for h in hs_individual_groups]
        else:
            hs_groups = [
                torch.cat([hs_group[k] for k in target_names[(i * num_target_groups) // num_pred_masks]], dim=-1)
                for i, hs_group in enumerate(hs_groups)
            ]
        hs_groups = apply_standardization(hs_groups, target_standardization, eps)
    else:
        for hs_group in hs_groups:
            for k in hs_group:
                [hs_group[k]] = apply_standardization([hs_group[k]], target_standardization, eps)
        if target_combine_method == "average":
            hs_individual_groups = [
                torch.stack([hs_group[k] for k in target_names[(i * num_target_groups) // num_pred_masks]], dim=0)
                for i, hs_group in enumerate(hs_groups)
            ]
            hs_groups = [h.mean(dim=0) for h in hs_individual_groups]
        else:
            hs_groups = [
                torch.cat([hs_group[k] for k in target_names[(i * num_target_groups) // num_pred_masks]], dim=-1)
                for i, hs_group in enumerate(hs_groups)
            ]

    hs_groups = apply_standardization(hs_groups, target_combine_standardization, eps)

    # Concatenate target groups to match the predictor's output layout
    # (B * num_pred_masks, Ny, D). The predictor produces this layout via
    # ``x.repeat(num_pred_masks, 1, 1)`` regardless of whether we're running
    # a single predictor mask (standard TTT-MAE) or multiple (Bootleg).
    h = torch.cat(hs_groups, dim=0)

    # Repeat targets for each encoder mask
    h = repeat_interleave_batch(h, len(h), repeat=len(masks_enc))

    return h


# =========================================================================== #
# TTT Adaptation
# =========================================================================== #


def ttt_adapt_one_image(
    img,
    label,
    student_encoder,
    predictor,
    teacher_encoder,
    classifiers,
    mask_collator,
    target_names,
    target_standardization,
    multitarget_standardization,
    target_combine_method,
    target_combine_standardization,
    num_global_targets,
    target_reg_tokens,
    ttt_config,
    amp_dtype,
    remove_final_norm,
    original_norm,
    loss_fn=F.mse_loss,
    class_indices=None,
):
    """
    Perform TTT adaptation on a single image.

    Parameters
    ----------
    img : torch.Tensor
        Single image, shape (1, C, H, W).
    label : torch.Tensor
        Ground-truth label, shape (1,).
    student_encoder : nn.Module
        Student encoder (will be modified in-place).
    predictor : nn.Module
        Predictor (will be modified in-place).
    teacher_encoder : nn.Module
        Frozen teacher encoder.
    classifiers : list of nn.Module
        Classifier heads.
    mask_collator : MaskCollator
        Mask collator for generating masks.
    target_names : list of list of str
        Target name groups.
    target_standardization : str
    multitarget_standardization : bool
    target_combine_method : str
    target_combine_standardization : str
    num_global_targets : int
    target_reg_tokens : bool
    ttt_config : dict
        TTT hyperparameters (num_steps, ttt_batch_size, lr, momentum, weight_decay, adapt_params).
    amp_dtype : torch.dtype or None
    remove_final_norm : bool
    original_norm : nn.Module
        The original LayerNorm to restore for classification when remove_final_norm is True.
    class_indices : list of int, optional
        Class indices for accuracy evaluation.

    Returns
    -------
    per_classifier_correct : list of int
        1 if correct, 0 if wrong, for each classifier (final-step accuracy).
    ttt_losses : list of float
        Loss at each TTT step.
    per_step_correct : list of list of int
        A list of length ``num_steps + 1`` where entry ``s`` is the
        per-classifier correctness list after the s-th SGD step (entry 0 =
        pre-TTT baseline, entry ``num_steps`` = final).
    """
    device = img.device
    num_steps = ttt_config.get("num_steps", 20)
    ttt_batch_size = ttt_config.get("ttt_batch_size", 16)
    lr = ttt_config.get("lr", 0.005)
    momentum = ttt_config.get("momentum", 0.9)
    weight_decay = ttt_config.get("weight_decay", 0.2)
    adapt_params = ttt_config.get("adapt_params", "all")

    if amp_dtype is None:
        amp_dtype_use = torch.float32
        use_amp = False
    else:
        amp_dtype_use = amp_dtype
        use_amp = True

    # Flatten target_names to a set for teacher forward
    u_target_names = sorted({name for sublist in target_names for name in sublist})

    # --- Step 1: Teacher forward (once, frozen, no masking) ---
    teacher_encoder.eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            teacher_feats = teacher_encoder(img, target_names=u_target_names, remove_reg_tokens=not target_reg_tokens)

    # --- Step 2: TTT optimization ---
    student_encoder.train()
    predictor.train()

    # Collect parameters to optimize
    if adapt_params == "all":
        params = list(student_encoder.parameters()) + list(predictor.parameters())
    elif adapt_params == "encoder":
        # Encoder only; predictor frozen. Mirrors upstream TTT-MAE
        # ``--finetune_mode encoder`` (engine_test_time.py:39-52), where the
        # decoder is frozen and only the encoder is adapted.
        for p in predictor.parameters():
            p.requires_grad_(False)
        params = list(student_encoder.parameters())
    elif adapt_params == "layernorm":
        # Only encoder LayerNorm params + all predictor params
        params = []
        for name, p in student_encoder.named_parameters():
            if "norm" in name and ("weight" in name or "bias" in name):
                params.append(p)
            else:
                p.requires_grad_(False)
        params += list(predictor.parameters())
    else:
        raise ValueError(f"Unknown adapt_params: {adapt_params}")

    optimizer = torch.optim.SGD(
        [p for p in params if p.requires_grad],
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )

    encoder_kwargs = {}
    if hasattr(student_encoder, "reg_tokens") and student_encoder.reg_tokens is not None:
        encoder_kwargs["remove_reg_tokens"] = False

    def _classify_now():
        """Classify ``img`` with the encoder's current state. Restores train mode."""
        student_encoder.eval()
        if remove_final_norm:
            student_encoder.norm = nn.Identity()
        try:
            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
                    features = student_encoder(img, **encoder_kwargs)
                    outputs = [c(features) for c in classifiers]
            cor = []
            for out in outputs:
                if class_indices is not None:
                    out = out[:, class_indices]
                pred_label = out.max(dim=1).indices
                cor.append(int(pred_label.eq(label).sum()))
            return cor
        finally:
            if remove_final_norm:
                student_encoder.norm = original_norm
            student_encoder.train()

    per_step_correct = [_classify_now()]

    ttt_losses = []
    for _step in range(num_steps):
        # Generate random masks for this step
        masks_enc, masks_pred = generate_ttt_masks(mask_collator, ttt_batch_size, device)

        # Expand image to batch
        imgs_batch = img.expand(ttt_batch_size, -1, -1, -1)

        # Expand teacher features to batch (memory-efficient expand)
        teacher_feats_batch = {k: v.expand(ttt_batch_size, -1, -1) for k, v in teacher_feats.items()}

        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            # Student encoder forward with masks (visible patches only)
            context = student_encoder(imgs_batch, masks_enc, target_names=None, remove_cls_tokens=False)

            # Predictor forward
            pred = predictor(context, masks_enc, masks_pred)

            # Prepare targets
            with torch.no_grad():
                targets = prepare_ttt_targets(
                    teacher_feats_batch,
                    masks_enc,
                    masks_pred,
                    target_names,
                    target_standardization,
                    multitarget_standardization,
                    target_combine_method,
                    target_combine_standardization,
                    num_global_targets,
                )

            # Pretrain-configured reconstruction loss (MSE / L1 / smooth_l1 / etc.)
            loss = loss_fn(pred, targets)

        ttt_losses.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        per_step_correct.append(_classify_now())

    per_classifier_correct = list(per_step_correct[-1])
    return per_classifier_correct, ttt_losses, per_step_correct


def ttt_adapt_batch(
    imgs,
    labels,
    student_encoder,
    predictor,
    teacher_encoder,
    classifiers,
    mask_collator,
    target_names,
    target_standardization,
    multitarget_standardization,
    target_combine_method,
    target_combine_standardization,
    num_global_targets,
    target_reg_tokens,
    ttt_config,
    amp_dtype,
    remove_final_norm,
    original_norm,
    loss_fn=F.mse_loss,
    class_indices=None,
):
    """Adapt ``S`` images simultaneously via per-sample LoRA adapters.

    The encoder + predictor must have been wrapped with
    :class:`evals.ttt.lora.BatchedLoRALinear` (via ``inject_lora``) beforehand;
    this routine only updates LoRA parameters. The main weights stay frozen
    and are shared across the batch of S samples.

    Parameters mirror :func:`ttt_adapt_one_image` except ``imgs``/``labels`` are
    batches of ``S`` samples.

    Returns
    -------
    per_classifier_correct : list of list of int
        ``per_classifier_correct[ci][si]`` is 1 if classifier ``ci`` predicted
        sample ``si`` correctly, else 0.
    ttt_losses : list of float
        Per-step aggregated loss (averaged over the S*B inner batch).
    per_step_correct : None
        Always ``None`` for the LoRA/batch path: encoder state is shared
        across all S samples via the LoRA adapter, so per-image per-step
        accuracy is not well-defined.
    """
    device = imgs.device
    num_steps = ttt_config.get("num_steps", 20)
    ttt_batch_size = ttt_config.get("ttt_batch_size", 16)
    lr = ttt_config.get("lr", 0.005)
    momentum = ttt_config.get("momentum", 0.9)
    weight_decay = ttt_config.get("weight_decay", 0.2)

    S = imgs.shape[0]
    B = ttt_batch_size

    if amp_dtype is None:
        amp_dtype_use = torch.float32
        use_amp = False
    else:
        amp_dtype_use = amp_dtype
        use_amp = True

    u_target_names = sorted({name for sublist in target_names for name in sublist})

    # Reset LoRA adapters to fresh init, broadcast active-sample count.
    reset_all_lora(student_encoder)
    reset_all_lora(predictor)
    set_lora_active_samples(student_encoder, S)
    set_lora_active_samples(predictor, S)

    # --- Teacher forward (frozen, no masks): S images in, features cached. ---
    teacher_encoder.eval()
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            teacher_feats = teacher_encoder(imgs, target_names=u_target_names, remove_reg_tokens=not target_reg_tokens)

    # --- TTT optimization on LoRA parameters only. ---
    student_encoder.train()
    predictor.train()

    lora_params = collect_lora_params(student_encoder, predictor)
    if not lora_params:
        raise RuntimeError("adapt_params='lora' but no BatchedLoRALinear modules found in student/predictor")

    optimizer = torch.optim.SGD(lora_params, lr=lr, momentum=momentum, weight_decay=weight_decay)

    ttt_losses = []
    for _step in range(num_steps):
        # Sample S*B masks independently — each sample gets B fresh masks.
        masks_enc, masks_pred = generate_ttt_masks(mask_collator, S * B, device)

        # Build image batch in sample-major order (S*B, C, H, W):
        #   [s0_mask0, s0_mask1, ..., s0_mask{B-1}, s1_mask0, ...]
        imgs_batch = imgs.repeat_interleave(B, dim=0)

        # Expand teacher features to match (S*B, N, D) with the same layout.
        teacher_feats_batch = {k: v.repeat_interleave(B, dim=0) for k, v in teacher_feats.items()}

        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            context = student_encoder(imgs_batch, masks_enc, target_names=None, remove_cls_tokens=False)
            pred = predictor(context, masks_enc, masks_pred)
            with torch.no_grad():
                targets = prepare_ttt_targets(
                    teacher_feats_batch,
                    masks_enc,
                    masks_pred,
                    target_names,
                    target_standardization,
                    multitarget_standardization,
                    target_combine_method,
                    target_combine_standardization,
                    num_global_targets,
                )
            # Scale by S so the per-sample LoRA gradient magnitude matches what
            # sample i would see in standalone single-sample TTT (where loss is
            # mean over its own B*N*D elements). Without this scaling the
            # effective per-sample LR is 1/S of the paper's default.
            loss = loss_fn(pred, targets) * S

        ttt_losses.append(loss.item() / S)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # --- Classify each adapted sample. ---
    student_encoder.eval()

    if remove_final_norm:
        student_encoder.norm = nn.Identity()

    encoder_kwargs = {}
    if hasattr(student_encoder, "reg_tokens") and student_encoder.reg_tokens is not None:
        encoder_kwargs["remove_reg_tokens"] = False

    # One forward of the original S images through the adapted encoder.
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            features = student_encoder(imgs, **encoder_kwargs)
            outputs = [c(features) for c in classifiers]

    per_classifier_correct = []
    for out in outputs:
        if class_indices is not None:
            out = out[:, class_indices]
        pred_label = out.max(dim=1).indices  # (S,)
        correct_vec = pred_label.eq(labels).to(torch.int64).tolist()
        per_classifier_correct.append(correct_vec)

    if remove_final_norm:
        student_encoder.norm = original_norm

    # LoRA/batch path doesn't support per-step recording: encoder state is
    # adapter-shared across all S samples, so per-step accuracy is not
    # well-defined per image. Return None for the third tuple entry.
    return per_classifier_correct, ttt_losses, None


# =========================================================================== #
# MAE-mode TTT (TTT-MAE: pixel reconstruction loss, single decoder)
# =========================================================================== #


def _mae_adapt_parameters(encoder, decoder, adapt_params):
    """Collect parameters to optimize for MAE-mode TTT.

    TTT-MAE adapts the encoder (and by default the decoder) via SGD on pixel
    reconstruction loss. ``adapt_params`` switch:

    - ``all``: encoder + decoder both trained (matches paper §4.1 text).
    - ``encoder``: encoder only, decoder frozen. Matches the released TTT-MAE
      recipe (``--finetune_mode encoder``, engine_test_time.py:39-52). Paper
      notes the difference vs ``all`` is "negligible".
    - ``layernorm``: encoder LayerNorm params only + full decoder.
    """
    if adapt_params == "all":
        return list(encoder.parameters()) + list(decoder.parameters())
    if adapt_params == "encoder":
        for p in decoder.parameters():
            p.requires_grad_(False)
        return list(encoder.parameters())
    if adapt_params == "layernorm":
        params = []
        for name, p in encoder.named_parameters():
            if "norm" in name and ("weight" in name or "bias" in name):
                params.append(p)
            else:
                p.requires_grad_(False)
        params += list(decoder.parameters())
        return params
    raise ValueError(f"Unknown adapt_params for MAE-mode TTT: {adapt_params}")


def _mae_pixel_loss(pred, target, mask, norm_pix_loss):
    """MAE's reconstruction loss: per-patch MSE averaged over masked patches only.

    Parameters
    ----------
    pred, target : (N, L, patch_size**2 * C)
    mask : (N, L), 1 for masked, 0 for kept.
    norm_pix_loss : bool
        Normalize each target patch to zero mean / unit variance before the MSE.
        MAE's recommended setting for better FT accuracy.
    """
    if norm_pix_loss:
        mean = target.mean(dim=-1, keepdim=True)
        var = target.var(dim=-1, keepdim=True)
        target = (target - mean) / (var + 1.0e-6) ** 0.5
    per_patch = (pred - target).pow(2).mean(dim=-1)  # (N, L)
    return (per_patch * mask).sum() / mask.sum().clamp(min=1.0)


def _mae_classify(encoder, img, classifiers, class_indices, labels, use_amp, amp_dtype):
    """Standard (unmasked) classification pass for one or more images."""
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            features = encoder(img)
            outputs = [c(features) for c in classifiers]
    per_classifier_correct = []
    per_sample = img.shape[0] > 1
    for out in outputs:
        if class_indices is not None:
            out = out[:, class_indices]
        pred_label = out.max(dim=1).indices
        if per_sample:
            correct_vec = pred_label.eq(labels).to(torch.int64).tolist()
            per_classifier_correct.append(correct_vec)
        else:
            per_classifier_correct.append(int(pred_label.eq(labels).sum()))
    return per_classifier_correct


def ttt_adapt_one_image_mae(
    img,
    label,
    student_encoder,
    decoder,
    classifiers,
    ttt_config,
    mae_config,
    amp_dtype,
    class_indices=None,
    original_norm=None,
):
    """TTT-MAE: adapt encoder (+ decoder) on a single image via pixel reconstruction.

    Mirrors :func:`ttt_adapt_one_image` but uses MAE-style random 75% masking and
    the pretrained MAE pixel decoder instead of hidden self-distillation.

    If ``original_norm`` is provided, ``student_encoder.norm`` is temporarily
    swapped to it for the classification pass (so the probe/FT classifier sees
    the feature space it was trained on) and restored for the next TTT step.
    """
    device = img.device
    num_steps = ttt_config.get("num_steps", 20)
    ttt_batch_size = ttt_config.get("ttt_batch_size", 16)
    lr = ttt_config.get("lr", 0.005)
    momentum = ttt_config.get("momentum", 0.9)
    weight_decay = ttt_config.get("weight_decay", 0.2)
    adapt_params = ttt_config.get("adapt_params", "all")

    mask_ratio = mae_config["mask_ratio"]
    norm_pix_loss = mae_config["norm_pix_loss"]
    patch_size = mae_config["patch_size"]
    num_patches = mae_config["num_patches"]

    if amp_dtype is None:
        amp_dtype_use = torch.float32
        use_amp = False
    else:
        amp_dtype_use = amp_dtype
        use_amp = True

    student_encoder.train()
    decoder.train()

    params = _mae_adapt_parameters(student_encoder, decoder, adapt_params)
    optimizer = torch.optim.SGD(
        [p for p in params if p.requires_grad], lr=lr, momentum=momentum, weight_decay=weight_decay
    )

    # Patchify target image once (no grad).
    with torch.no_grad():
        target_all = mae_patchify(img, patch_size)  # (1, L, p*p*C)
    target_all = target_all.expand(ttt_batch_size, -1, -1)

    imgs_batch = img.expand(ttt_batch_size, -1, -1, -1)

    def _classify_now():
        was_training = student_encoder.training
        student_encoder.eval()
        ttt_norm = student_encoder.norm
        if original_norm is not None:
            student_encoder.norm = original_norm
        try:
            cor = _mae_classify(student_encoder, img, classifiers, class_indices, label, use_amp, amp_dtype_use)
        finally:
            if original_norm is not None:
                student_encoder.norm = ttt_norm
            if was_training:
                student_encoder.train()
        return cor

    per_step_correct = [_classify_now()]

    ttt_losses = []
    for _step in range(num_steps):
        ids_keep, ids_restore, mask = mae_random_masking(ttt_batch_size, num_patches, mask_ratio, device)

        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            x = mae_encoder_masked_forward(student_encoder, imgs_batch, ids_keep)
            pred = decoder(x, ids_restore)
            loss = _mae_pixel_loss(pred, target_all, mask, norm_pix_loss)

        ttt_losses.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        per_step_correct.append(_classify_now())

    per_classifier_correct = list(per_step_correct[-1])
    return per_classifier_correct, ttt_losses, per_step_correct


def ttt_adapt_batch_mae(
    imgs,
    labels,
    student_encoder,
    decoder,
    classifiers,
    ttt_config,
    mae_config,
    amp_dtype,
    class_indices=None,
    original_norm=None,
):
    """TTT-MAE with per-sample LoRA adapters over ``S`` images in parallel.

    Analogue of :func:`ttt_adapt_batch` for the MAE path. The encoder and decoder
    must already have :class:`~evals.ttt.lora.BatchedLoRALinear` modules injected.

    ``original_norm`` has the same meaning as in :func:`ttt_adapt_one_image_mae`.
    """
    device = imgs.device
    num_steps = ttt_config.get("num_steps", 20)
    ttt_batch_size = ttt_config.get("ttt_batch_size", 16)
    lr = ttt_config.get("lr", 0.005)
    momentum = ttt_config.get("momentum", 0.9)
    weight_decay = ttt_config.get("weight_decay", 0.2)

    mask_ratio = mae_config["mask_ratio"]
    norm_pix_loss = mae_config["norm_pix_loss"]
    patch_size = mae_config["patch_size"]
    num_patches = mae_config["num_patches"]

    S = imgs.shape[0]
    B = ttt_batch_size

    if amp_dtype is None:
        amp_dtype_use = torch.float32
        use_amp = False
    else:
        amp_dtype_use = amp_dtype
        use_amp = True

    reset_all_lora(student_encoder)
    reset_all_lora(decoder)
    set_lora_active_samples(student_encoder, S)
    set_lora_active_samples(decoder, S)

    student_encoder.train()
    decoder.train()

    lora_params = collect_lora_params(student_encoder, decoder)
    if not lora_params:
        raise RuntimeError("adapt_params='lora' but no BatchedLoRALinear modules found in student/decoder")
    optimizer = torch.optim.SGD(lora_params, lr=lr, momentum=momentum, weight_decay=weight_decay)

    # Patchify target images once.
    with torch.no_grad():
        target_all = mae_patchify(imgs, patch_size)  # (S, L, p*p*C)
    # Sample-major layout (S*B, ...): [s0_b0, s0_b1, ..., s1_b0, ...].
    target_sb = target_all.repeat_interleave(B, dim=0)
    imgs_sb = imgs.repeat_interleave(B, dim=0)

    ttt_losses = []
    for _step in range(num_steps):
        ids_keep, ids_restore, mask = mae_random_masking(S * B, num_patches, mask_ratio, device)

        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            x = mae_encoder_masked_forward(student_encoder, imgs_sb, ids_keep)
            pred = decoder(x, ids_restore)
            # Scale by S so the per-sample LoRA gradient magnitude matches what a
            # standalone single-sample run would see. Without this scaling the
            # effective per-sample LR is 1/S (see ttt_adapt_batch for details).
            loss = _mae_pixel_loss(pred, target_sb, mask, norm_pix_loss) * S

        ttt_losses.append(loss.item() / S)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    student_encoder.eval()
    ttt_norm = student_encoder.norm
    if original_norm is not None:
        student_encoder.norm = original_norm
    try:
        per_classifier_correct = _mae_classify(
            student_encoder, imgs, classifiers, class_indices, labels, use_amp, amp_dtype_use
        )
    finally:
        if original_norm is not None:
            student_encoder.norm = ttt_norm
    return per_classifier_correct, ttt_losses, None


# =========================================================================== #
# CrossMAE-mode TTT (TTT-MAE on CrossMAE checkpoints: cross-attention decoder
# with weighted feature maps over per-block encoder outputs)
# =========================================================================== #


def _crossmae_adapt_parameters(encoder, decoder, adapt_params):
    """Same policy as :func:`_mae_adapt_parameters`: ``all``, ``encoder``, or ``layernorm``.

    The ``decoder`` here owns the WFM, per-block ``dec_norms``, mask token,
    cross-attention blocks, and pixel-prediction head — all of which are
    counted as "decoder" for these knobs.
    """
    if adapt_params == "all":
        return list(encoder.parameters()) + list(decoder.parameters())
    if adapt_params == "encoder":
        for p in decoder.parameters():
            p.requires_grad_(False)
        return list(encoder.parameters())
    if adapt_params == "layernorm":
        params = []
        for name, p in encoder.named_parameters():
            if "norm" in name and ("weight" in name or "bias" in name):
                params.append(p)
            else:
                p.requires_grad_(False)
        params += list(decoder.parameters())
        return params
    raise ValueError(f"Unknown adapt_params for CrossMAE-mode TTT: {adapt_params}")


def _crossmae_pixel_loss(pred, target_all, mask, norm_pix_loss):
    """CrossMAE reconstruction loss: per-patch MSE at masked positions.

    Unlike :func:`_mae_pixel_loss`, the prediction tensor here is already
    aligned with the masked positions (shape ``(N, L_masked, p*p*C)``); we
    gather the corresponding rows out of the full target before computing MSE.

    Parameters
    ----------
    pred : (N, L_masked, p*p*C)
        Decoder predictions at masked positions only.
    target_all : (N, L, p*p*C)
        Full patchified image (all positions).
    mask : (N, L) — 1 for masked, 0 for kept.
    norm_pix_loss : bool
        Per-patch z-score the target before MSE (MAE/CrossMAE pretrain default).
    """
    if norm_pix_loss:
        mean = target_all.mean(dim=-1, keepdim=True)
        var = target_all.var(dim=-1, keepdim=True)
        target_all = (target_all - mean) / (var + 1.0e-6) ** 0.5
    N, _, C = target_all.shape
    target = target_all[mask.bool()].reshape(N, -1, C)
    return (pred - target).pow(2).mean()


def ttt_adapt_one_image_crossmae(
    img,
    label,
    student_encoder,
    decoder,
    classifiers,
    ttt_config,
    crossmae_config,
    amp_dtype,
    class_indices=None,
    original_norm=None,
):
    """TTT-CrossMAE: per-image adaptation via CrossMAE pixel reconstruction.

    Mirrors :func:`ttt_adapt_one_image_mae` but uses CrossMAE's encoder-feature
    forward (``crossmae_encoder_masked_forward``, no final ``self.norm``) and
    cross-attention decoder. The encoder's per-block features feed the WFM
    inside the decoder, which predicts pixels at the masked positions only.

    ``original_norm`` is honoured at classification time (when the probe was
    trained against a different ``encoder.norm``); the TTT loss path always
    bypasses ``encoder.norm`` regardless.
    """
    device = img.device
    num_steps = ttt_config.get("num_steps", 20)
    ttt_batch_size = ttt_config.get("ttt_batch_size", 16)
    lr = ttt_config.get("lr", 0.005)
    momentum = ttt_config.get("momentum", 0.9)
    weight_decay = ttt_config.get("weight_decay", 0.2)
    adapt_params = ttt_config.get("adapt_params", "all")

    mask_ratio = crossmae_config["mask_ratio"]
    norm_pix_loss = crossmae_config["norm_pix_loss"]
    patch_size = crossmae_config["patch_size"]
    num_patches = crossmae_config["num_patches"]
    use_input = crossmae_config.get("use_input", True)

    if amp_dtype is None:
        amp_dtype_use = torch.float32
        use_amp = False
    else:
        amp_dtype_use = amp_dtype
        use_amp = True

    student_encoder.train()
    decoder.train()

    params = _crossmae_adapt_parameters(student_encoder, decoder, adapt_params)
    optimizer = torch.optim.SGD(
        [p for p in params if p.requires_grad], lr=lr, momentum=momentum, weight_decay=weight_decay
    )

    with torch.no_grad():
        target_all = mae_patchify(img, patch_size)  # (1, L, p*p*C)
    target_all = target_all.expand(ttt_batch_size, -1, -1)
    imgs_batch = img.expand(ttt_batch_size, -1, -1, -1)

    def _classify_now():
        was_training = student_encoder.training
        student_encoder.eval()
        ttt_norm = student_encoder.norm
        if original_norm is not None:
            student_encoder.norm = original_norm
        try:
            cor = _mae_classify(student_encoder, img, classifiers, class_indices, label, use_amp, amp_dtype_use)
        finally:
            if original_norm is not None:
                student_encoder.norm = ttt_norm
            if was_training:
                student_encoder.train()
        return cor

    per_step_correct = [_classify_now()]

    ttt_losses = []
    for _step in range(num_steps):
        ids_keep, ids_restore, mask = mae_random_masking(ttt_batch_size, num_patches, mask_ratio, device)

        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            feats = crossmae_encoder_masked_forward(student_encoder, imgs_batch, ids_keep, use_input=use_input)
            pred = decoder(feats, mask, ids_restore)
            loss = _crossmae_pixel_loss(pred, target_all, mask, norm_pix_loss)

        ttt_losses.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        per_step_correct.append(_classify_now())

    per_classifier_correct = list(per_step_correct[-1])
    return per_classifier_correct, ttt_losses, per_step_correct


def ttt_adapt_batch_crossmae(
    imgs,
    labels,
    student_encoder,
    decoder,
    classifiers,
    ttt_config,
    crossmae_config,
    amp_dtype,
    class_indices=None,
    original_norm=None,
):
    """TTT-CrossMAE with per-sample LoRA adapters over ``S`` images in parallel.

    Analogue of :func:`ttt_adapt_batch_mae` for the CrossMAE decoder path.
    """
    device = imgs.device
    num_steps = ttt_config.get("num_steps", 20)
    ttt_batch_size = ttt_config.get("ttt_batch_size", 16)
    lr = ttt_config.get("lr", 0.005)
    momentum = ttt_config.get("momentum", 0.9)
    weight_decay = ttt_config.get("weight_decay", 0.2)

    mask_ratio = crossmae_config["mask_ratio"]
    norm_pix_loss = crossmae_config["norm_pix_loss"]
    patch_size = crossmae_config["patch_size"]
    num_patches = crossmae_config["num_patches"]
    use_input = crossmae_config.get("use_input", True)

    S = imgs.shape[0]
    B = ttt_batch_size

    if amp_dtype is None:
        amp_dtype_use = torch.float32
        use_amp = False
    else:
        amp_dtype_use = amp_dtype
        use_amp = True

    reset_all_lora(student_encoder)
    reset_all_lora(decoder)
    set_lora_active_samples(student_encoder, S)
    set_lora_active_samples(decoder, S)

    student_encoder.train()
    decoder.train()

    lora_params = collect_lora_params(student_encoder, decoder)
    if not lora_params:
        raise RuntimeError("adapt_params='lora' but no BatchedLoRALinear modules found in student/decoder")
    optimizer = torch.optim.SGD(lora_params, lr=lr, momentum=momentum, weight_decay=weight_decay)

    with torch.no_grad():
        target_all = mae_patchify(imgs, patch_size)  # (S, L, p*p*C)
    target_sb = target_all.repeat_interleave(B, dim=0)
    imgs_sb = imgs.repeat_interleave(B, dim=0)

    ttt_losses = []
    for _step in range(num_steps):
        ids_keep, ids_restore, mask = mae_random_masking(S * B, num_patches, mask_ratio, device)

        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            feats = crossmae_encoder_masked_forward(student_encoder, imgs_sb, ids_keep, use_input=use_input)
            pred = decoder(feats, mask, ids_restore)
            loss = _crossmae_pixel_loss(pred, target_sb, mask, norm_pix_loss) * S

        ttt_losses.append(loss.item() / S)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    student_encoder.eval()
    ttt_norm = student_encoder.norm
    if original_norm is not None:
        student_encoder.norm = original_norm
    try:
        per_classifier_correct = _mae_classify(
            student_encoder, imgs, classifiers, class_indices, labels, use_amp, amp_dtype_use
        )
    finally:
        if original_norm is not None:
            student_encoder.norm = ttt_norm
    return per_classifier_correct, ttt_losses, None


# =========================================================================== #
# Data2Vec-mode TTT (feature-space reconstruction against a frozen EMA teacher)
# =========================================================================== #


def _d2v_adapt_parameters(encoder, decoder, adapt_params):
    """Same policy as :func:`_mae_adapt_parameters`: ``all``, ``encoder``, or ``layernorm``."""
    if adapt_params == "all":
        return list(encoder.parameters()) + list(decoder.parameters())
    if adapt_params == "encoder":
        for p in decoder.parameters():
            p.requires_grad_(False)
        return list(encoder.parameters())
    if adapt_params == "layernorm":
        params = []
        for name, p in encoder.named_parameters():
            if "norm" in name and ("weight" in name or "bias" in name):
                params.append(p)
            else:
                p.requires_grad_(False)
        params += list(decoder.parameters())
        return params
    raise ValueError(f"Unknown adapt_params for Data2Vec-mode TTT: {adapt_params}")


def _d2v_feature_loss(pred, target, mask):
    """MSE on masked positions only.

    Parameters
    ----------
    pred, target : (N, L, D)
    mask : (N, L) float 1 for masked, 0 for kept.
    """
    per_patch = (pred - target).pow(2).mean(dim=-1)  # (N, L)
    return (per_patch * mask).sum() / mask.sum().clamp(min=1.0)


def ttt_adapt_one_image_d2v(
    img,
    label,
    student_encoder,
    decoder,
    teacher_encoder,
    classifiers,
    ttt_config,
    d2v_config,
    amp_dtype,
    class_indices=None,
    original_norm=None,
):
    """TTT-Data2Vec: adapt (encoder + conv decoder) on one image via feature MSE.

    Mirrors :func:`ttt_adapt_one_image_mae` but the regression target is
    produced by the frozen EMA teacher (top-K layer average, instance-norm
    per layer, layer-norm on average) rather than pixel patches.
    """
    device = img.device
    num_steps = ttt_config.get("num_steps", 20)
    ttt_batch_size = ttt_config.get("ttt_batch_size", 16)
    lr = ttt_config.get("lr", 0.005)
    momentum = ttt_config.get("momentum", 0.9)
    weight_decay = ttt_config.get("weight_decay", 0.2)
    adapt_params = ttt_config.get("adapt_params", "all")

    mask_ratio = d2v_config["mask_ratio"]
    num_patches = d2v_config["num_patches"]
    average_top_k = d2v_config["average_top_k_layers"]
    end_of_block = d2v_config["end_of_block_targets"]

    if amp_dtype is None:
        amp_dtype_use = torch.float32
        use_amp = False
    else:
        amp_dtype_use = amp_dtype
        use_amp = True

    student_encoder.train()
    decoder.train()

    params = _d2v_adapt_parameters(student_encoder, decoder, adapt_params)
    optimizer = torch.optim.SGD(
        [p for p in params if p.requires_grad], lr=lr, momentum=momentum, weight_decay=weight_decay
    )

    imgs_batch = img.expand(ttt_batch_size, -1, -1, -1)

    # Teacher target is constant across TTT steps for this image: compute once.
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            target_all = d2v_teacher_targets(
                teacher_encoder,
                imgs_batch,
                average_top_k=average_top_k,
                end_of_block_targets=end_of_block,
            )  # (B, L, D)

    def _classify_now():
        was_training = student_encoder.training
        student_encoder.eval()
        ttt_norm = getattr(student_encoder, "norm", None)
        if original_norm is not None and ttt_norm is not None:
            student_encoder.norm = original_norm
        try:
            cor = _mae_classify(student_encoder, img, classifiers, class_indices, label, use_amp, amp_dtype_use)
        finally:
            if original_norm is not None and ttt_norm is not None:
                student_encoder.norm = ttt_norm
            if was_training:
                student_encoder.train()
        return cor

    per_step_correct = [_classify_now()]

    ttt_losses = []
    for _step in range(num_steps):
        _, _, mask = d2v_random_masking(ttt_batch_size, num_patches, mask_ratio, device)

        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            feats = d2v_encoder_forward(student_encoder, imgs_batch, mask)[:, 1:, :]  # drop CLS
            pred = decoder(feats)
            loss = _d2v_feature_loss(pred, target_all, mask)

        ttt_losses.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        per_step_correct.append(_classify_now())

    per_classifier_correct = list(per_step_correct[-1])
    return per_classifier_correct, ttt_losses, per_step_correct


def ttt_adapt_batch_d2v(
    imgs,
    labels,
    student_encoder,
    decoder,
    teacher_encoder,
    classifiers,
    ttt_config,
    d2v_config,
    amp_dtype,
    class_indices=None,
    original_norm=None,
):
    """TTT-Data2Vec with per-sample LoRA adapters over ``S`` images in parallel.

    Analogue of :func:`ttt_adapt_batch_mae` for the data2vec feature-space
    reconstruction loss.
    """
    device = imgs.device
    num_steps = ttt_config.get("num_steps", 20)
    ttt_batch_size = ttt_config.get("ttt_batch_size", 16)
    lr = ttt_config.get("lr", 0.005)
    momentum = ttt_config.get("momentum", 0.9)
    weight_decay = ttt_config.get("weight_decay", 0.2)

    mask_ratio = d2v_config["mask_ratio"]
    num_patches = d2v_config["num_patches"]
    average_top_k = d2v_config["average_top_k_layers"]
    end_of_block = d2v_config["end_of_block_targets"]

    S = imgs.shape[0]
    B = ttt_batch_size

    if amp_dtype is None:
        amp_dtype_use = torch.float32
        use_amp = False
    else:
        amp_dtype_use = amp_dtype
        use_amp = True

    reset_all_lora(student_encoder)
    reset_all_lora(decoder)
    set_lora_active_samples(student_encoder, S)
    set_lora_active_samples(decoder, S)

    student_encoder.train()
    decoder.train()

    lora_params = collect_lora_params(student_encoder, decoder)
    if not lora_params:
        raise RuntimeError("adapt_params='lora' but no BatchedLoRALinear modules found in student/decoder")
    optimizer = torch.optim.SGD(lora_params, lr=lr, momentum=momentum, weight_decay=weight_decay)

    imgs_sb = imgs.repeat_interleave(B, dim=0)

    # Teacher target: compute once per image, then expand to sample-major layout.
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            target_per_image = d2v_teacher_targets(
                teacher_encoder,
                imgs,
                average_top_k=average_top_k,
                end_of_block_targets=end_of_block,
            )  # (S, L, D)
        target_sb = target_per_image.repeat_interleave(B, dim=0)

    ttt_losses = []
    for _step in range(num_steps):
        _, _, mask = d2v_random_masking(S * B, num_patches, mask_ratio, device)

        with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
            feats = d2v_encoder_forward(student_encoder, imgs_sb, mask)[:, 1:, :]
            pred = decoder(feats)
            loss = _d2v_feature_loss(pred, target_sb, mask) * S

        ttt_losses.append(loss.item() / S)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    student_encoder.eval()
    ttt_norm = getattr(student_encoder, "norm", None)
    if original_norm is not None and ttt_norm is not None:
        student_encoder.norm = original_norm
    try:
        per_classifier_correct = _mae_classify(
            student_encoder, imgs, classifiers, class_indices, labels, use_amp, amp_dtype_use
        )
    finally:
        if original_norm is not None and ttt_norm is not None:
            student_encoder.norm = ttt_norm
    return per_classifier_correct, ttt_losses, None


# =========================================================================== #
# Baseline Evaluation
# =========================================================================== #


def evaluate_baseline(
    encoder,
    classifiers,
    classifiers_kwargs,
    device,
    dataset_name,
    root_path,
    image_folder,
    resolution,
    batch_size,
    world_size,
    rank,
    num_workers,
    amp_dtype,
    normalization=None,
    class_indices=None,
):
    """
    Evaluate baseline accuracy with frozen encoder (eval mode).

    Returns
    -------
    results : dict
        Keyed by classifier_code with {"baseline": float}.
    """
    if amp_dtype is None:
        amp_dtype_use = torch.float32
        use_amp = False
    else:
        amp_dtype_use = amp_dtype
        use_amp = True

    transform = make_eval_transform(resolution, normalization)

    _, data_loader, _ = make_image_dataloader(
        dataset_name=dataset_name,
        transform=transform,
        batch_size=batch_size,
        num_workers=num_workers,
        world_size=world_size,
        rank=rank,
        root_path=root_path,
        image_folder=image_folder,
        training=False,
        drop_last=False,
        persistent_workers=False,
    )

    encoder.eval()
    for c in classifiers:
        c.eval()

    encoder_kwargs = {}
    if hasattr(encoder, "module") and hasattr(encoder.module, "reg_tokens") or hasattr(encoder, "reg_tokens"):
        encoder_kwargs["remove_reg_tokens"] = False

    dataset_length = len(data_loader.dataset)
    running_total_samples = 0
    n_classifiers = len(classifiers)
    baseline_correct = [0] * n_classifiers
    total_seen = 0

    with torch.no_grad():
        for imgs, labels in data_loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                features = encoder(imgs, **encoder_kwargs)
                outputs = [c(features) for c in classifiers]

            for ci in range(n_classifiers):
                out = outputs[ci]
                if class_indices is not None:
                    out = out[:, class_indices]
                preds = out.max(dim=1).indices

                if world_size > 1:
                    all_preds = concat_all_gather(preds.unsqueeze(0), dim=1).squeeze(0)
                    all_labels = concat_all_gather(labels)
                else:
                    all_preds = preds
                    all_labels = labels

                real_samples = min(len(all_labels), dataset_length - running_total_samples)
                all_preds = trim_distributed_sampler_padding(all_preds, real_samples, world_size)
                lbl = trim_distributed_sampler_padding(all_labels, real_samples, world_size)
                baseline_correct[ci] += int(all_preds.eq(lbl).sum())

            running_total_samples += real_samples
            total_seen += real_samples

    results = {}
    for ci in range(n_classifiers):
        code = classifiers_kwargs[ci].get("classifier_code", f"classifier_{ci}")
        results[code] = {"baseline": 100.0 * baseline_correct[ci] / max(total_seen, 1)}
    return results


# =========================================================================== #
# Per-image results manifest (layout-independent resume)
# =========================================================================== #
#
# The TTT eval is embarrassingly parallel by image: each test image is adapted,
# classified, and discarded with no cross-image state. To make resume work
# across changing world sizes / parallelism, we store progress as a per-image
# manifest of "which dataset indices are done" rather than per-rank counters.
#
# Storage:
#   ``{progress_dir}/per_image_results__{uuid}.jsonl``  — one file per worker
#   process, exclusive writer. New uuid on every launch, so files accumulate
#   across restarts and are unioned at read time. No shared writes ever.
#
#   ``{progress_dir}/migration_credit.json``  — sidecar written once when an
#   in-flight legacy partial_state is migrated. Contributes a contiguous
#   prefix of done indices and an aggregated correct-count to the totals.
#
# Each manifest line is a JSON record:
#   ``{"idx": int, "correct": [int, ...], "loss": float|null}``
# A reader tolerates a truncated trailing line (kill mid-write loses at most
# one image, which gets re-done on the next launch).


def _image_results_glob(progress_dir):
    return sorted(glob.glob(os.path.join(progress_dir, "per_image_results__*.jsonl")))


def _load_image_results(progress_dir):
    """Read every per-worker manifest in ``progress_dir`` and return rows.

    Tolerates a truncated trailing line in any one file (a crashed writer).
    Returns a list of dicts; later callers de-dup by ``idx``.
    """
    rows = []
    for path in _image_results_glob(progress_dir):
        try:
            with open(path, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        # Last line of a crashed writer; skip silently.
                        continue
        except OSError:
            continue
    return rows


def _load_migration_credit(progress_dir):
    """Return the migration sidecar dict or ``None`` if absent."""
    path = os.path.join(progress_dir, "migration_credit.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def _write_migration_credit(progress_dir, bulk_count, bulk_correct):
    """Write the migration sidecar once, after observing legacy partial_state."""
    os.makedirs(progress_dir, exist_ok=True)
    path = os.path.join(progress_dir, "migration_credit.json")
    payload = {
        "bulk_count": int(bulk_count),
        "bulk_correct": [int(c) for c in bulk_correct],
        # ``head`` means: the bulk corresponds to dataset indices [0, bulk_count).
        # Valid for shuffle=False eval, which is what TTT uses.
        "bulk_indices_consumed_from": "head",
    }
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def _open_image_results_writer(progress_dir):
    """Create + open this worker's exclusive manifest file in append mode.

    Returns a line-buffered text file handle. The caller should ``close()``
    when done with the dataset.
    """
    os.makedirs(progress_dir, exist_ok=True)
    path = os.path.join(progress_dir, f"per_image_results__{uuid.uuid4().hex}.jsonl")
    # buffering=1 → line-buffered. Each ``write(line)`` is flushed on '\n'.
    return open(path, "a", buffering=1)


def _write_image_result(writer, idx, correct, loss, correct_per_step=None):
    """Append one record to the worker's manifest.

    ``correct`` is a list[int] (final-step per-classifier correctness).
    ``correct_per_step`` is optional; when present, it's a list of length
    ``num_steps + 1`` of per-classifier correctness lists (step 0 = pre-TTT
    baseline, step k = after the k-th SGD step).
    """
    record = {"idx": int(idx), "correct": [int(c) for c in correct]}
    if loss is not None and not (isinstance(loss, float) and math.isnan(loss)):
        record["loss"] = float(loss)
    if correct_per_step is not None:
        record["correct_per_step"] = [[int(c) for c in step] for step in correct_per_step]
    writer.write(json.dumps(record))
    writer.write("\n")
    writer.flush()


def _aggregate_results(progress_dir, n_classifiers):
    """Collapse manifest + migration credit into one total per classifier.

    Returns
    -------
    correct_per_classifier : list[int] of length ``n_classifiers``
    total_count            : int
    losses                 : list[float]   — only over rows that recorded a loss
    """
    rows = _load_image_results(progress_dir)
    seen = {}
    losses = []
    for r in rows:
        idx = r.get("idx")
        if idx is None:
            continue
        # If two workers somehow processed the same idx (e.g. resumed before the
        # done-set update), keep the first record we see — they should agree.
        if idx in seen:
            continue
        seen[idx] = r
        if "loss" in r and r["loss"] is not None:
            losses.append(float(r["loss"]))
    correct = [0] * n_classifiers
    for r in seen.values():
        c = r.get("correct", [])
        for ci in range(min(n_classifiers, len(c))):
            correct[ci] += int(c[ci])
    total = len(seen)

    credit = _load_migration_credit(progress_dir)
    if credit is not None:
        total += int(credit.get("bulk_count", 0))
        bc = credit.get("bulk_correct", [])
        for ci in range(min(n_classifiers, len(bc))):
            correct[ci] += int(bc[ci])
    return correct, total, losses


def _aggregate_per_step_results(progress_dir, n_classifiers):
    """Per-step accuracy aggregation across all rows that recorded ``correct_per_step``.

    Returns
    -------
    per_step_correct : list[list[int]] of shape ``(num_steps_plus_one, n_classifiers)``
        Sum of correctness across all per-step-recorded images. Empty list if
        no row recorded per-step correctness.
    per_step_total   : int
        Number of images contributing to the per-step counts (rows with a
        ``correct_per_step`` field).
    """
    rows = _load_image_results(progress_dir)
    seen = {}
    for r in rows:
        idx = r.get("idx")
        if idx is None:
            continue
        if idx in seen:
            continue
        seen[idx] = r
    per_step = []
    total = 0
    for r in seen.values():
        cps = r.get("correct_per_step")
        if not cps:
            continue
        if not per_step:
            per_step = [[0] * n_classifiers for _ in range(len(cps))]
        for s, step_cor in enumerate(cps):
            if s >= len(per_step):
                break
            for ci in range(min(n_classifiers, len(step_cor))):
                per_step[s][ci] += int(step_cor[ci])
        total += 1
    return per_step, total


def _done_indices(progress_dir, dataset_length):
    """Return the set of dataset indices already accounted for on disk."""
    done = set()
    for r in _load_image_results(progress_dir):
        idx = r.get("idx")
        if isinstance(idx, int) and 0 <= idx < dataset_length:
            done.add(idx)
    credit = _load_migration_credit(progress_dir)
    if credit is not None:
        bulk = int(credit.get("bulk_count", 0))
        # ``bulk_indices_consumed_from == "head"`` means [0, bulk_count).
        if credit.get("bulk_indices_consumed_from", "head") == "head":
            done.update(range(min(bulk, dataset_length)))
        else:
            raise ValueError(f"Unsupported migration mode: {credit.get('bulk_indices_consumed_from')}")
    return done


# =========================================================================== #
# TTT Dataset Evaluation
# =========================================================================== #


class _IndexedSubset(torch.utils.data.Dataset):
    """Subset wrapper that also returns each sample's original dataset index.

    Used so the TTT loop can record per-image manifest rows keyed by absolute
    dataset index regardless of how ``indices`` is sharded across processes.
    """

    def __init__(self, base, indices):
        self.base = base
        self.indices = list(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        x, y = self.base[idx]
        return x, y, idx


def _build_pending_loader(
    dataset_name,
    transform,
    batch_size,
    num_workers,
    root_path,
    image_folder,
    pending_indices,
):
    """Build a DataLoader over an explicit list of dataset indices.

    Returns ``(loader, full_dataset_length)``. Sequential, no shuffling, no
    distributed sampler — sharding has already happened upstream by slicing
    ``pending_indices`` per rank.
    """
    base = make_image_dataset(
        transform=transform,
        dataset_name=dataset_name,
        root_path=root_path,
        image_folder=image_folder,
        training=False,
    )
    indexed = _IndexedSubset(base, pending_indices)
    loader = torch.utils.data.DataLoader(
        indexed,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,
    )
    return loader, len(base)


def evaluate_ttt_dataset(
    student_encoder,
    predictor,
    teacher_encoder,
    classifiers,
    classifiers_kwargs,
    initial_encoder_state,
    initial_predictor_state,
    mask_collator,
    target_names,
    target_standardization,
    multitarget_standardization,
    target_combine_method,
    target_combine_standardization,
    num_global_targets,
    target_reg_tokens,
    ttt_config,
    device,
    dataset_name,
    root_path,
    image_folder,
    resolution,
    world_size,
    rank,
    num_workers,
    amp_dtype,
    remove_final_norm,
    original_norm,
    progress_dir,
    loss_fn=F.mse_loss,
    normalization=None,
    class_indices=None,
    progress_callback=None,
    progress_interval=50,
    mae_ctx=None,
    crossmae_ctx=None,
    d2v_ctx=None,
):
    """
    Run TTT adaptation over an entire dataset.

    Resume + multi-process parallelism are handled via the per-image manifest
    in ``progress_dir`` (see the manifest section above). Each rank/process
    reads the manifest at start to determine which dataset indices remain,
    takes its slice via ``pending[rank::world_size]``, and writes one row per
    completed image to its own exclusive ``per_image_results__{uuid}.jsonl``.
    No cross-rank communication during the loop; final accuracies are
    aggregated from disk.

    Parameters
    ----------
    progress_dir : str
        Directory holding the per-image manifest and migration sidecar. Must
        be unique per (job, dataset) so that distinct datasets don't share a
        done-set. Created on demand.
    progress_callback : callable, optional
        Called every ``progress_interval`` batches with a small state dict
        ``{time_per_batch, remaining_samples, dataset_length}``. May return
        True to signal that the caller has requested a requeue, in which
        case this function returns early with ``preempted=True``. The
        manifest on disk is up to date through the previously processed
        batch.
    progress_interval : int
        Batch-count interval between ``progress_callback`` invocations.

    Returns
    -------
    results : dict
        Keyed by classifier_code with {"ttt": float accuracy}. Partial if
        preempted (reflects the manifest at the moment of return).
    mean_ttt_loss : float
        Mean TTT loss across all images recorded in the manifest.
    preempted : bool
        True if ``progress_callback`` signalled a requeue; caller should
        propagate this upward and exit ``main`` without marking the dataset
        complete.
    """
    transform = make_eval_transform(resolution, normalization)

    use_lora = ttt_config.get("adapt_params") == "lora"
    samples_per_batch = int(ttt_config.get("samples_per_batch", 1)) if use_lora else 1
    if samples_per_batch < 1:
        raise ValueError(f"samples_per_batch must be >=1, got {samples_per_batch}")

    for c in classifiers:
        c.eval()

    n_classifiers = len(classifiers)

    # Build the full dataset once (cheap — just metadata) to learn the length,
    # then compute this rank's pending shard from the manifest.
    base_for_len = make_image_dataset(
        transform=transform,
        dataset_name=dataset_name,
        root_path=root_path,
        image_folder=image_folder,
        training=False,
    )
    dataset_length = len(base_for_len)
    del base_for_len

    done_idx = _done_indices(progress_dir, dataset_length)
    pending_all = sorted(set(range(dataset_length)) - done_idx)
    my_pending = pending_all[rank::world_size]

    logger.info(
        f"  TTT manifest: {len(done_idx)}/{dataset_length} done; "
        f"rank {rank}/{world_size} owns {len(my_pending)} of {len(pending_all)} pending"
    )

    def _current_results():
        correct, total, losses = _aggregate_results(progress_dir, n_classifiers)
        mean_loss = float(np.mean(losses)) if losses else 0.0
        per_step, ps_total = _aggregate_per_step_results(progress_dir, n_classifiers)
        out = {}
        for ci in range(n_classifiers):
            code = classifiers_kwargs[ci].get("classifier_code", f"classifier_{ci}")
            entry = {"ttt": 100.0 * correct[ci] / max(total, 1)}
            if per_step and ps_total > 0:
                entry["per_step"] = [100.0 * step_cor[ci] / ps_total for step_cor in per_step]
            out[code] = entry
        return out, mean_loss

    if not my_pending:
        # Nothing left for this rank to do; wait for any working ranks to flush
        # their last writes (otherwise the barrier at the end of the working
        # ranks' loop would deadlock), then aggregate from disk and return.
        if dist.is_initialized():
            dist.barrier()
        results, mean_ttt_loss = _current_results()
        return results, mean_ttt_loss, False

    data_loader, _ = _build_pending_loader(
        dataset_name=dataset_name,
        transform=transform,
        batch_size=samples_per_batch,
        num_workers=num_workers,
        root_path=root_path,
        image_folder=image_folder,
        pending_indices=my_pending,
    )

    # Open this worker's exclusive manifest writer.
    results_writer = _open_image_results_writer(progress_dir)
    logger.info(f"  TTT manifest writer: {results_writer.name}")

    # Log at ~20 points across this rank's pending slice, but at least as
    # often as the progress callback (so every save line is preceded by a
    # progress line with the current image count and accuracy).
    log_interval = max(1, min(len(my_pending) // 20 if len(my_pending) >= 20 else 1, progress_interval))
    t_loop_start = time.time()
    loop_batches_processed = 0
    session_seen = 0  # images this rank has processed this session
    session_correct = [0] * n_classifiers  # for the in-session log line only

    for batch_idx, (imgs, labels, idxs) in enumerate(data_loader):
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        # ``idxs`` arrives as a tensor of length S_actual.
        idxs_list = [int(i) for i in idxs.tolist()]

        if use_lora:
            # LoRA path: adapt S samples simultaneously. The encoder+predictor main
            # weights never change — ttt_adapt_batch resets LoRA adapters internally.
            if mae_ctx is not None:
                per_classifier_correct, ttt_losses, per_step_correct = ttt_adapt_batch_mae(
                    imgs=imgs,
                    labels=labels,
                    student_encoder=student_encoder,
                    decoder=predictor,
                    classifiers=classifiers,
                    ttt_config=ttt_config,
                    mae_config=mae_ctx,
                    amp_dtype=amp_dtype,
                    class_indices=class_indices,
                    original_norm=original_norm,
                )
            elif crossmae_ctx is not None:
                per_classifier_correct, ttt_losses, per_step_correct = ttt_adapt_batch_crossmae(
                    imgs=imgs,
                    labels=labels,
                    student_encoder=student_encoder,
                    decoder=predictor,
                    classifiers=classifiers,
                    ttt_config=ttt_config,
                    crossmae_config=crossmae_ctx,
                    amp_dtype=amp_dtype,
                    class_indices=class_indices,
                    original_norm=original_norm,
                )
            elif d2v_ctx is not None:
                per_classifier_correct, ttt_losses, per_step_correct = ttt_adapt_batch_d2v(
                    imgs=imgs,
                    labels=labels,
                    student_encoder=student_encoder,
                    decoder=predictor,
                    teacher_encoder=teacher_encoder,
                    classifiers=classifiers,
                    ttt_config=ttt_config,
                    d2v_config=d2v_ctx,
                    amp_dtype=amp_dtype,
                    class_indices=class_indices,
                    original_norm=original_norm,
                )
            else:
                per_classifier_correct, ttt_losses, per_step_correct = ttt_adapt_batch(
                    imgs=imgs,
                    labels=labels,
                    student_encoder=student_encoder,
                    predictor=predictor,
                    teacher_encoder=teacher_encoder,
                    classifiers=classifiers,
                    mask_collator=mask_collator,
                    target_names=target_names,
                    target_standardization=target_standardization,
                    multitarget_standardization=multitarget_standardization,
                    target_combine_method=target_combine_method,
                    target_combine_standardization=target_combine_standardization,
                    num_global_targets=num_global_targets,
                    target_reg_tokens=target_reg_tokens,
                    ttt_config=ttt_config,
                    amp_dtype=amp_dtype,
                    remove_final_norm=remove_final_norm,
                    original_norm=original_norm,
                    loss_fn=loss_fn,
                    class_indices=class_indices,
                )
            # per_classifier_correct[ci] is a list of length S_actual in LoRA mode.
        else:
            # Reset encoder + predictor to initial weights
            student_encoder.load_state_dict(initial_encoder_state, strict=True)
            predictor.load_state_dict(initial_predictor_state, strict=True)

            # Re-enable gradients (load_state_dict doesn't change requires_grad)
            student_encoder.requires_grad_(True)
            predictor.requires_grad_(True)

            # Adapt and classify
            if mae_ctx is not None:
                per_classifier_correct, ttt_losses, per_step_correct = ttt_adapt_one_image_mae(
                    img=imgs,
                    label=labels,
                    student_encoder=student_encoder,
                    decoder=predictor,
                    classifiers=classifiers,
                    ttt_config=ttt_config,
                    mae_config=mae_ctx,
                    amp_dtype=amp_dtype,
                    class_indices=class_indices,
                    original_norm=original_norm,
                )
            elif crossmae_ctx is not None:
                per_classifier_correct, ttt_losses, per_step_correct = ttt_adapt_one_image_crossmae(
                    img=imgs,
                    label=labels,
                    student_encoder=student_encoder,
                    decoder=predictor,
                    classifiers=classifiers,
                    ttt_config=ttt_config,
                    crossmae_config=crossmae_ctx,
                    amp_dtype=amp_dtype,
                    class_indices=class_indices,
                    original_norm=original_norm,
                )
            elif d2v_ctx is not None:
                per_classifier_correct, ttt_losses, per_step_correct = ttt_adapt_one_image_d2v(
                    img=imgs,
                    label=labels,
                    student_encoder=student_encoder,
                    decoder=predictor,
                    teacher_encoder=teacher_encoder,
                    classifiers=classifiers,
                    ttt_config=ttt_config,
                    d2v_config=d2v_ctx,
                    amp_dtype=amp_dtype,
                    class_indices=class_indices,
                    original_norm=original_norm,
                )
            else:
                per_classifier_correct, ttt_losses, per_step_correct = ttt_adapt_one_image(
                    img=imgs,
                    label=labels,
                    student_encoder=student_encoder,
                    predictor=predictor,
                    teacher_encoder=teacher_encoder,
                    classifiers=classifiers,
                    mask_collator=mask_collator,
                    target_names=target_names,
                    target_standardization=target_standardization,
                    multitarget_standardization=multitarget_standardization,
                    target_combine_method=target_combine_method,
                    target_combine_standardization=target_combine_standardization,
                    num_global_targets=num_global_targets,
                    target_reg_tokens=target_reg_tokens,
                    ttt_config=ttt_config,
                    amp_dtype=amp_dtype,
                    remove_final_norm=remove_final_norm,
                    original_norm=original_norm,
                    loss_fn=loss_fn,
                    class_indices=class_indices,
                )

        # Per-sample correctness, shape: list-of-classifiers × list-of-samples.
        # In the non-LoRA path each ``per_classifier_correct[ci]`` is a Python
        # int; coerce to a single-element list for uniform handling.
        per_sample_correct = []
        for ci in range(n_classifiers):
            cc = per_classifier_correct[ci]
            if isinstance(cc, (list, tuple)):
                per_sample_correct.append([int(x) for x in cc])
            else:
                per_sample_correct.append([int(cc)])

        # Per-sample loss attribution. ``ttt_losses`` is the loss timeline
        # across the inner SGD steps for THIS batch, not a per-sample value;
        # we record the final-step loss for every sample in the batch.
        if ttt_losses:
            final_loss = float(ttt_losses[-1])
        else:
            final_loss = None

        # ``per_step_correct`` is None only in the LoRA/batch path (per-image
        # per-step accuracy is not well-defined when S samples share encoder
        # state via a batched LoRA adapter); otherwise it's a list of length
        # ``num_steps + 1`` (step 0 = pre-TTT) of per-classifier correctness
        # for the single image processed this iteration.
        per_step_row = None
        if per_step_correct is not None:
            per_step_row = [[int(c) for c in step_cor] for step_cor in per_step_correct]

        # Append one manifest row per processed image.
        for s, idx_global in enumerate(idxs_list):
            row_correct = [per_sample_correct[ci][s] for ci in range(n_classifiers)]
            _write_image_result(
                results_writer,
                idx_global,
                row_correct,
                final_loss,
                correct_per_step=per_step_row,
            )
            session_seen += 1
            for ci in range(n_classifiers):
                session_correct[ci] += row_correct[ci]

        if batch_idx % log_interval == 0 and rank == 0:
            # Elapsed measures the TTT loop only — excludes baseline eval and
            # model loading (which otherwise dominate the first print).
            elapsed = time.time() - t_loop_start
            rate = elapsed / max(session_seen, 1)
            remaining = max(len(my_pending) - session_seen, 0)
            eta_s = int(rate * remaining)
            eta = f"{eta_s // 3600:d}h{(eta_s % 3600) // 60:02d}m"
            # Aggregate across all ranks/processes and the migration credit
            # for the headline number; this is the only place we touch disk
            # mid-loop, so keep it inside the rank-0 throttled block.
            agg_correct, agg_total, _ = _aggregate_results(progress_dir, n_classifiers)
            pct = 100.0 * agg_total / dataset_length if dataset_length else 0.0
            best_correct = max(agg_correct) if n_classifiers > 0 else 0
            acc_so_far = 100.0 * best_correct / max(agg_total, 1)
            logger.info(
                f"  [{pct:5.1f}%] {agg_total}/{dataset_length} images, "
                f"acc={acc_so_far:.2f}%, elapsed={elapsed:.0f}s, {rate:.2f}s/img, ETA={eta}"
            )

        loop_batches_processed += 1
        if progress_callback is not None and loop_batches_processed % progress_interval == 0:
            time_per_batch = (time.time() - t_loop_start) / loop_batches_processed
            remaining_samples_local = max(len(my_pending) - session_seen, 0)
            state = {
                "time_per_batch": time_per_batch,
                "remaining_samples": remaining_samples_local,
                "dataset_length": dataset_length,
            }
            if progress_callback(state):
                results_writer.close()
                results, mean_loss = _current_results()
                return results, mean_loss, True

    results_writer.close()
    # Sync ranks so the final aggregation sees every rank's flushed manifest.
    # Without this, an early-finishing rank could report a stale headline count
    # to wandb (the on-disk manifest is still correct).
    if dist.is_initialized():
        dist.barrier()
    results, mean_ttt_loss = _current_results()
    return results, mean_ttt_loss, False


# =========================================================================== #
# Main Entry Point
# =========================================================================== #


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
):
    # ----------------------------------------------------------------------- #
    # Load probe/fine-tuned checkpoint
    # ----------------------------------------------------------------------- #

    if pretrained_checkpoint is None:
        raise ValueError("--pretrained-checkpoint is required. Provide a path to a trained probe checkpoint.")

    # Detect direct model evaluation mode
    is_direct_model = third_party_checkpoint is not None and not os.path.isfile(pretrained_checkpoint)
    if is_direct_model:
        logger.info(f"Direct model evaluation mode: type={third_party_checkpoint}, model={pretrained_checkpoint}")

    if not is_direct_model:
        logger.info(f"Loading checkpoint from: {pretrained_checkpoint}")
        ckpt = torch.load(pretrained_checkpoint, map_location="cpu")
        ckpt_config = ckpt.get("config", {})
        ckpt_pretrain = ckpt_config.get("pretrain", {})

        if args_eval.setdefault("verify_checkpoint_complete", True):
            verify_checkpoint_complete(ckpt, pretrained_checkpoint, logger)

    if is_direct_model:
        is_finetuned = False
        ckpt = None
        ckpt_config = {}
        ckpt_pretrain = {}
        args_eval.setdefault("pretrain", {})
    else:
        is_finetuned = "encoder" in ckpt
        if is_finetuned:
            logger.info("Detected fine-tuned checkpoint (contains encoder weights)")

        # Auto-detect third-party model type from pretrain folder path
        # (applies to both fine-tuned and probe checkpoints)
        encoder_folder = relativize_pretrain_folder(ckpt_pretrain.get("folder", ""))
        from evals._common.third_party import MODEL_TYPE_ALIASES

        folder_parts = encoder_folder.split("/") if encoder_folder else []
        if folder_parts and folder_parts[0].lower() in MODEL_TYPE_ALIASES:
            detected_third_party = folder_parts[0].lower()
            if third_party_checkpoint is None:
                third_party_checkpoint = detected_third_party
                logger.info(f"Auto-detected third-party model type: {third_party_checkpoint}")
            elif third_party_checkpoint.lower() != detected_third_party:
                logger.warning(
                    f"--third-party-checkpoint={third_party_checkpoint} overrides "
                    f"auto-detected type={detected_third_party}"
                )

        if not is_finetuned:
            encoder_ckp = ckpt_pretrain.get("checkpoint", "")
            if not encoder_folder or not encoder_ckp:
                raise ValueError(
                    "Checkpoint does not contain encoder path info (corrupted or incompatible checkpoint)."
                )

        eval_checkpoint_key = args_eval.get("pretrain", {}).get("checkpoint_key")
        ckpt_checkpoint_key = ckpt_pretrain.get("checkpoint_key")
        if eval_checkpoint_key is not None and ckpt_checkpoint_key is not None:
            if eval_checkpoint_key != ckpt_checkpoint_key:
                raise ValueError(
                    f"checkpoint_key mismatch!\n"
                    f"  Eval config specifies: {eval_checkpoint_key}\n"
                    f"  Checkpoint was trained with: {ckpt_checkpoint_key}\n"
                    f"Remove checkpoint_key from eval config to inherit from checkpoint."
                )

        args_eval.setdefault("pretrain", {})
        args_eval["pretrain"]["folder"] = relativize_pretrain_folder(ckpt_pretrain.get("folder", ""))
        # For both probe and FT checkpoints we need the pretrain checkpoint path:
        # probes use it to load the encoder; FT uses it to load the TTT predictor
        # and the TTT teacher (the FT ``encoder`` itself becomes the TTT student).
        args_eval["pretrain"]["checkpoint"] = ckpt_pretrain.get("checkpoint", "")
        if not is_finetuned:
            encoder_path = f"{args_eval['pretrain']['folder']}/{args_eval['pretrain']['checkpoint']}"
            logger.info(f"Using encoder from checkpoint config: {encoder_path}")

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- PRETRAIN
    args_pretrain = args_eval["pretrain"]
    checkpoint_key = args_pretrain["checkpoint_key"] = args_pretrain.get(
        "checkpoint_key", ckpt_pretrain.get("checkpoint_key", "target_encoder")
    )
    model_name = args_pretrain.get("model_name", None)
    patch_size = args_pretrain.get("patch_size", None)
    cls_tokens = args_pretrain.get("cls_tokens", None)
    reg_tokens = args_pretrain.get("reg_tokens", None)
    pretrain_folder = args_pretrain.get("folder", "")
    ckp_fname = args_pretrain.get("checkpoint", "")
    use_sdpa = args_pretrain["use_sdpa"] = args_pretrain.get("use_sdpa", ckpt_pretrain.get("use_sdpa", True))
    eval_in_chans = args_pretrain.get("eval_in_chans", None)
    adapt_patch_embed = args_pretrain.get("adapt_patch_embed", None)
    pretrained_path = os.path.join(pretrain_folder, ckp_fname)

    # -- DATA
    args_data = args_eval["data"]
    num_workers = args_data["num_workers"]
    dataset_name = args_data["dataset_name"]
    num_classes = args_data["num_classes"]
    root_path = args_data["root_path"]
    image_folder = args_data["image_folder"] = args_data.get("image_folder", None)
    resolution = args_data["resolution"] = args_data.get("resolution", args_data.get("crop_size", 224))
    normalization = args_data["normalization"] = args_data.get("normalization", None)

    # -- TTT CONFIG
    args_ttt = args_eval.setdefault("ttt", {})
    ttt_num_steps = args_ttt["num_steps"] = args_ttt.get("num_steps", 20)
    ttt_batch_size = args_ttt["ttt_batch_size"] = args_ttt.get("ttt_batch_size", 16)
    # LR scaled by ttt_batch_size / 256 from a base reference, mirroring the
    # MAE/BEiT/DeiT/finetune convention. Upstream TTT-MAE uses blr=1e-2 at
    # bs=128, giving the recipe's effective lr of 5e-3.
    ttt_lr_ref = args_ttt["lr_ref"] = args_ttt.get("lr_ref", 0.01)
    ttt_lr = args_ttt["lr"] = ttt_lr_ref * ttt_batch_size / 256
    ttt_momentum = args_ttt["momentum"] = args_ttt.get("momentum", 0.9)
    ttt_weight_decay = args_ttt["weight_decay"] = args_ttt.get("weight_decay", 0.2)
    ttt_adapt_params = args_ttt["adapt_params"] = args_ttt.get("adapt_params", "all")
    eval_datasets = args_ttt["eval_datasets"] = args_ttt.get(
        "eval_datasets",
        ["imagenet-v2", "imagenet-r", "imagenet-sketch"],
    )
    imagenet_c_severities = args_ttt["imagenet_c_severities"] = args_ttt.get("imagenet_c_severities", [3, 5])
    imagenet_c_corruptions = args_ttt["imagenet_c_corruptions"] = args_ttt.get("imagenet_c_corruptions", None)

    # LoRA-specific knobs (only used when adapt_params == "lora").
    args_lora = args_ttt.setdefault("lora", {})
    lora_rank = args_lora["rank"] = args_lora.get("rank", 16)
    lora_alpha = args_lora["alpha"] = args_lora.get("alpha", None)
    lora_targets = args_lora["targets"] = args_lora.get("targets", ["qkv", "proj", "fc1", "fc2"])
    samples_per_batch = args_ttt["samples_per_batch"] = args_ttt.get("samples_per_batch", 8)
    if ttt_adapt_params != "lora":
        samples_per_batch = 1  # Non-LoRA paths always adapt one image at a time.
        args_ttt["samples_per_batch"] = 1

    ttt_config = {
        "num_steps": ttt_num_steps,
        "ttt_batch_size": ttt_batch_size,
        "lr": ttt_lr,
        "momentum": ttt_momentum,
        "weight_decay": ttt_weight_decay,
        "adapt_params": ttt_adapt_params,
        "samples_per_batch": samples_per_batch,
        "lora": {
            "rank": lora_rank,
            "alpha": lora_alpha,
            "targets": list(lora_targets),
        },
    }

    # -- OPTIMIZATION (only for AMP dtype and baseline batch size)
    args_opt = args_eval.setdefault("optimization", {})
    baseline_batch_size = args_opt["batch_size"] = args_opt.get("batch_size", 128)
    amp_dtype = args_opt["use_bfloat16"] = args_opt.get("use_bfloat16", None)
    if amp_dtype == "float16":
        amp_dtype = torch.float16
    elif amp_dtype:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None

    # Get classifiers config from probe checkpoint if not specified in eval config
    classifiers_kwargs = args_eval.get("classifiers", [])
    if not classifiers_kwargs:
        classifiers_kwargs = ckpt_config.get("classifiers", [])

    # -- ENCODER OVERWRITE ARGS
    args_eval.setdefault("encoder", {})
    drop_path_rate = args_eval["encoder"]["drop_path_rate"] = args_eval["encoder"].get("drop_path_rate", 0.0)
    probe_remove_final_norm = ckpt_config.get("encoder", {}).get("remove_final_norm", False)
    if "remove_final_norm" not in args_eval["encoder"] and probe_remove_final_norm:
        logger.info(f"Inherited remove_final_norm={probe_remove_final_norm} from probe config")
    remove_final_norm = args_eval["encoder"]["remove_final_norm"] = args_eval["encoder"].get(
        "remove_final_norm", probe_remove_final_norm
    )

    global_seed = args_eval["seed"] = args_eval.get("seed", 0)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    resume_checkpoint = args_eval.get("resume_checkpoint", False) or resume_preempt

    # -- LOGGING
    args_logging = args_eval.setdefault("logging", {})
    eval_tag = args_logging["tag"] = args_logging.get("tag", args_eval.get("tag", None))
    write_tag = "ttt"
    use_wandb = args_logging["use_wandb"] = args_logging.get("use_wandb", False)

    if eval_tag is not None:
        pass
    elif args_eval.get("config_file") is not None:
        config_filename = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
        eval_tag = args_logging["tag"] = config_filename

    # ----------------------------------------------------------------------- #

    try:
        mp.set_start_method("spawn")
    except Exception:
        pass

    if not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    world_size, rank = init_distributed()
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    if rank > 0:
        logger.setLevel(logging.WARNING)
        use_wandb = False
    if not classifiers_kwargs and not is_direct_model:
        raise ValueError(
            "No classifiers configuration found. Specify in eval config or ensure probe checkpoint contains config."
        )

    # Baseline batch size per GPU
    if baseline_batch_size % world_size != 0:
        raise ValueError(f"Baseline batch size {baseline_batch_size} must be divisible by world size {world_size}")
    baseline_bs_per_gpu = baseline_batch_size // world_size

    # ----------------------------------------------------------------------- #
    # Initialize encoder (4-path loading)
    # ----------------------------------------------------------------------- #

    has_predictor = False  # Track whether we can do TTT

    if is_direct_model:
        encoder, pretraining_info = load_third_party_model(
            model_type=third_party_checkpoint,
            model_name=pretrained_checkpoint,
            img_size=resolution,
            device=device,
            checkpoint_key=checkpoint_key,
            num_classes=num_classes,
        )
        if remove_final_norm:
            is_post_norm = getattr(encoder, "layer_norm_first", True) is False
            if is_post_norm:
                logger.warning("Skipping remove_final_norm for POST-norm model")
            else:
                encoder.norm = torch.nn.Identity()
    elif is_finetuned:
        ft_pretrain = ckpt_pretrain
        ft_meta = ckpt_config.get("meta", ft_pretrain)

        encoder_model_name = model_name or ft_meta.get("model_name") or ft_pretrain.get("model_name")

        if third_party_checkpoint is not None:
            # Fine-tuned third-party model: create architecture via third-party loader
            logger.info(
                f"Creating third-party encoder {encoder_model_name} (type={third_party_checkpoint}) "
                f"from fine-tuned checkpoint"
            )
            encoder, _ = load_third_party_model(
                model_type=third_party_checkpoint,
                model_name=encoder_model_name,
                img_size=resolution,
                device=device,
                checkpoint_key=checkpoint_key,
            )
            # NOTE: remove_final_norm is handled after loading the FT state dict below,
            # since the FT may have been trained with or without remove_final_norm.
        else:
            encoder_args = {
                "img_size": resolution,
                "patch_size": patch_size or ft_pretrain.get("patch_size"),
                "cls_tokens": (
                    cls_tokens
                    if cls_tokens is not None
                    else ft_meta.get("cls_tokens", ft_pretrain.get("cls_tokens", 0))
                ),
                "reg_tokens": (
                    reg_tokens
                    if reg_tokens is not None
                    else ft_meta.get("reg_tokens", ft_pretrain.get("reg_tokens", 0))
                ),
                "use_rope": ft_meta.get("use_rope", ft_pretrain.get("use_rope", False)),
                "use_layer_scale": ft_meta.get("use_layer_scale", ft_pretrain.get("use_layer_scale", False)),
                "use_sdpa": use_sdpa,
                "drop_path_rate": drop_path_rate,
            }
            if eval_in_chans is not None:
                encoder_args["in_chans"] = eval_in_chans

            logger.info(f"Creating encoder {encoder_model_name} from fine-tuned checkpoint config")
            encoder = vit.__dict__[encoder_model_name](**encoder_args)

            # Apply remove_final_norm BEFORE loading state dict so the model
            # structure matches the checkpoint (which was saved without norm params).
            if remove_final_norm:
                encoder.norm = torch.nn.Identity()

        # Load fine-tuned weights (overriding pretrained weights for third-party models)
        encoder_state_dict = ckpt["encoder"]
        encoder_state_dict = {k.replace("module.", ""): v for k, v in encoder_state_dict.items()}

        if third_party_checkpoint is not None:
            # For third-party FT models, the checkpoint may have been trained with
            # or without remove_final_norm. Match model structure to the checkpoint
            # before loading, then apply remove_final_norm afterwards if needed.
            ckpt_has_norm = "norm.weight" in encoder_state_dict
            model_has_norm = hasattr(encoder, "norm") and not isinstance(encoder.norm, torch.nn.Identity)
            if model_has_norm and not ckpt_has_norm:
                # FT was trained with remove_final_norm — remove norm from model to match
                encoder.norm = torch.nn.Identity()

        msg = encoder.load_state_dict(encoder_state_dict, strict=True)
        logger.info(f"Loaded encoder weights from fine-tuned checkpoint with msg: {msg}")

        if third_party_checkpoint is not None and remove_final_norm:
            # Apply remove_final_norm after loading for third-party FT models
            if not isinstance(encoder.norm, torch.nn.Identity):
                is_post_norm = getattr(encoder, "layer_norm_first", True) is False
                if is_post_norm:
                    logger.warning("Skipping remove_final_norm for POST-norm model")
                else:
                    encoder.norm = torch.nn.Identity()

        encoder.to(device)
        pretraining_info = {
            "epoch": ckpt.get("epoch", 0),
            "config": ckpt_config,
            "run_id": ckpt.get("run_id", None),
        }
    elif third_party_checkpoint is not None:
        encoder, pretraining_info = load_third_party_model(
            model_type=third_party_checkpoint,
            model_name=ckp_fname,
            img_size=resolution,
            device=device,
            checkpoint_key=checkpoint_key,
        )
        if remove_final_norm:
            is_post_norm = getattr(encoder, "layer_norm_first", True) is False
            if is_post_norm:
                logger.warning("Skipping remove_final_norm for POST-norm model")
            else:
                encoder.norm = torch.nn.Identity()
    else:
        encoder, pretraining_info = init_model(
            crop_size=resolution,
            device=device,
            pretrained=pretrained_path,
            model_name=model_name,
            patch_size=patch_size,
            cls_tokens=cls_tokens,
            reg_tokens=reg_tokens,
            drop_path_rate=drop_path_rate,
            remove_final_norm=remove_final_norm,
            checkpoint_key=checkpoint_key,
            use_sdpa=use_sdpa,
            in_chans=eval_in_chans,
            adapt_patch_embed=adapt_patch_embed,
        )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # Extract model info from pretraining_info
    pt_config = pretraining_info.get("config", {})
    if "meta" in pt_config:
        config_meta = pt_config["meta"]
        config_mask = pt_config.get("mask", {})
    else:
        config_meta = pt_config.get("pretrain", {})
        config_mask = config_meta

    if model_name is None:
        model_name = args_eval["pretrain"]["model_name"] = config_meta.get("model_name")
    if patch_size is None:
        patch_size = args_eval["pretrain"]["patch_size"] = config_mask.get("patch_size")
    if cls_tokens is None:
        cls_tokens = args_eval["pretrain"]["cls_tokens"] = config_meta.get("cls_tokens", 0)
    if reg_tokens is None:
        reg_tokens = args_eval["pretrain"]["reg_tokens"] = config_meta.get("reg_tokens", 0)

    # ----------------------------------------------------------------------- #
    # Load predictor (or MAE decoder) for TTT
    # ----------------------------------------------------------------------- #

    predictor = None
    pretrain_config = None
    mae_ctx = None  # If set, TTT runs TTT-MAE (pixel decoder + random mask) instead of hidden self-distillation.
    crossmae_ctx = None  # If set, TTT runs TTT-CrossMAE (cross-attn decoder + WFM over per-block encoder feats).
    d2v_ctx = None  # If set, TTT runs TTT-Data2Vec (conv decoder + feature-MSE vs frozen EMA teacher).

    # TTT-Data2Vec on a Data2Vec 2.0 checkpoint (fine-tuned OR frozen probe): the
    # public ``*_imagenet.pt`` checkpoint ships with the conv decoder AND the EMA
    # teacher in the ``_ema`` submap, so both are loaded from the same file.
    if third_party_checkpoint is not None and third_party_checkpoint.lower() in ("data2vec", "data2vec2"):
        ft_pretrain = ckpt_config.get("pretrain", {}) if ckpt_config else {}
        encoder_model_name = model_name or ft_pretrain.get("model_name") or ckp_fname or ""
        mode_tag = "FT" if is_finetuned else "probe"
        logger.info(f"Data2Vec {mode_tag} detected — loading conv decoder + EMA teacher for '{encoder_model_name}'")
        d2v_decoder, d2v_dec_cfg = load_d2v_decoder(encoder_name=encoder_model_name, img_size=resolution, device=device)
        d2v_teacher, _ = load_d2v_encoder(
            model_name=encoder_model_name,
            img_size=resolution,
            device=device,
            checkpoint_key="target_encoder",
        )
        d2v_teacher.eval()
        for p in d2v_teacher.parameters():
            p.requires_grad = False
        predictor = d2v_decoder
        has_predictor = True
        d2v_ctx = {
            "mask_ratio": args_eval.get("ttt", {}).get("data2vec", {}).get("mask_ratio", d2v_dec_cfg["mask_prob"]),
            "num_patches": d2v_dec_cfg["num_patches"],
            "patch_size": d2v_dec_cfg["patch_size"],
            "grid_size": d2v_dec_cfg["grid_size"],
            "average_top_k_layers": d2v_dec_cfg["average_top_k_layers"],
            "end_of_block_targets": d2v_dec_cfg["end_of_block_targets"],
            "teacher": d2v_teacher,
        }
        args_eval.setdefault("ttt", {}).setdefault("data2vec", {})
        args_eval["ttt"]["data2vec"]["mask_ratio"] = d2v_ctx["mask_ratio"]
        logger.info(
            f"  Data2Vec TTT config: mask_ratio={d2v_ctx['mask_ratio']}, "
            f"patch_size={d2v_ctx['patch_size']}, num_patches={d2v_ctx['num_patches']}, "
            f"average_top_k_layers={d2v_ctx['average_top_k_layers']}, "
            f"end_of_block_targets={d2v_ctx['end_of_block_targets']}"
        )
    # TTT-MAE on an MAE checkpoint (fine-tuned OR frozen probe): Meta's standard
    # pretrain URL ships without the decoder, so download the ``_full`` variant's
    # decoder instead. The ViT-B/L/H encoder sizes we care about are all resolved
    # by :func:`load_pretrained_decoder` via name normalization.
    elif third_party_checkpoint is not None and third_party_checkpoint.lower() == "mae":
        ft_pretrain = ckpt_config.get("pretrain", {}) if ckpt_config else {}
        # For FT checkpoints the pretrain.model_name is reliable; for probes the
        # encoder name lives in pretrain.checkpoint (e.g. "mae_pretrain_vit_base").
        encoder_model_name = model_name or ft_pretrain.get("model_name") or ckp_fname or ""
        mode_tag = "FT" if is_finetuned else "probe"
        if is_crossmae_model_name(encoder_model_name):
            logger.info(
                f"CrossMAE {mode_tag} detected — loading CrossMAE cross-attn decoder for "
                f"encoder '{encoder_model_name}'"
            )
            crossmae_decoder, crossmae_dec_cfg = load_pretrained_crossmae_decoder(
                encoder_name=encoder_model_name, img_size=resolution, device=device
            )
            predictor = crossmae_decoder
            has_predictor = True
            crossmae_ctx = {
                "mask_ratio": args_eval.get("ttt", {})
                .get("crossmae", {})
                .get("mask_ratio", crossmae_dec_cfg["mask_ratio"]),
                "norm_pix_loss": args_eval.get("ttt", {}).get("crossmae", {}).get("norm_pix_loss", True),
                "patch_size": crossmae_dec_cfg["patch_size"],
                "num_patches": crossmae_dec_cfg["num_patches"],
                "use_input": crossmae_dec_cfg["use_input"],
                "encoder_depth": crossmae_dec_cfg["encoder_depth"],
                "kept_mask_ratio": crossmae_dec_cfg["kept_mask_ratio"],
            }
            args_eval.setdefault("ttt", {}).setdefault("crossmae", {})
            args_eval["ttt"]["crossmae"]["mask_ratio"] = crossmae_ctx["mask_ratio"]
            args_eval["ttt"]["crossmae"]["norm_pix_loss"] = crossmae_ctx["norm_pix_loss"]
            logger.info(
                f"  CrossMAE TTT config: mask_ratio={crossmae_ctx['mask_ratio']}, "
                f"norm_pix_loss={crossmae_ctx['norm_pix_loss']}, "
                f"patch_size={crossmae_ctx['patch_size']}, "
                f"num_patches={crossmae_ctx['num_patches']}, "
                f"use_input={crossmae_ctx['use_input']}, "
                f"encoder_depth={crossmae_ctx['encoder_depth']}"
            )
        else:
            logger.info(f"MAE {mode_tag} detected — loading MAE pixel decoder for encoder '{encoder_model_name}'")
            mae_decoder, mae_dec_cfg = load_mae_decoder(
                encoder_name=encoder_model_name, img_size=resolution, device=device
            )
            predictor = mae_decoder
            has_predictor = True
            mae_ctx = {
                "mask_ratio": args_eval.get("ttt", {}).get("mae", {}).get("mask_ratio", 0.75),
                "norm_pix_loss": args_eval.get("ttt", {}).get("mae", {}).get("norm_pix_loss", True),
                "patch_size": mae_dec_cfg["patch_size"],
                "num_patches": mae_dec_cfg["num_patches"],
                "pretrain_norm": mae_dec_cfg.get("pretrain_norm"),
            }
            args_eval.setdefault("ttt", {}).setdefault("mae", {})
            args_eval["ttt"]["mae"]["mask_ratio"] = mae_ctx["mask_ratio"]
            args_eval["ttt"]["mae"]["norm_pix_loss"] = mae_ctx["norm_pix_loss"]
            logger.info(
                f"  MAE TTT config: mask_ratio={mae_ctx['mask_ratio']}, "
                f"norm_pix_loss={mae_ctx['norm_pix_loss']}, patch_size={mae_ctx['patch_size']}, "
                f"num_patches={mae_ctx['num_patches']}"
            )
    elif not is_direct_model:
        # Native I-JEPA / Bootleg path: the predictor lives in the pretrain checkpoint.
        # (Probe/FT checkpoints only store the encoder and classifier head.) For third-party
        # pretrains other than MAE/Data2Vec this will hit the "not found" branch and fail
        # at the RuntimeError below, which is the correct behaviour — TTT here needs
        # either an I-JEPA-compatible predictor or one of the MAE / Data2Vec paths above.
        if os.path.isfile(pretrained_path):
            logger.info(f"Loading pretrain checkpoint for predictor: {pretrained_path}")
            pretrain_ckpt = torch.load(pretrained_path, map_location="cpu")
            if "predictor" in pretrain_ckpt and pretrain_ckpt["predictor"] is not None:
                predictor, pretrain_config = load_predictor(pretrain_ckpt, encoder, device)
                has_predictor = True
                logger.info("Loaded predictor from pretrain checkpoint")
            else:
                logger.warning("Pretrain checkpoint has no predictor (Data2Vec mode?) — TTT will be skipped")
            del pretrain_ckpt
        else:
            logger.warning(f"Pretrain checkpoint not found at {pretrained_path} — TTT will be skipped")

    if not has_predictor:
        raise RuntimeError(
            "TTT requires a predictor (or MAE decoder), but none was loaded. "
            "This eval does not perform any adaptation without one, so running the "
            "IN-1k and shifted-set baselines here would just duplicate the frozen probe eval. "
            "Aborting before wasted compute — see earlier warnings for details."
        )

    # ----------------------------------------------------------------------- #
    # Initialize classifiers
    # ----------------------------------------------------------------------- #

    if is_direct_model:
        builtin_classifier = BuiltinClassifier(encoder)
        builtin_classifier = builtin_classifier.to(device)
        builtin_classifier.eval()
        classifiers = [builtin_classifier]
        classifier_code = f"builtin_{pretrained_checkpoint}"
        classifiers_kwargs = [
            {
                "classifier_type": "builtin",
                "classifier_type_sh": "builtin",
                "classifier_code": classifier_code,
            }
        ]
        logger.info(f"Using built-in classification head: {classifier_code}")
    else:
        classifiers = []
        classifiers_kwargs_use = []
        classifier_state_dicts = ckpt["classifiers"]

        sd_idx = 0
        for ckwargs in classifiers_kwargs:
            classifier, classifier_codes = make_classifier_head(
                classifier_type=ckwargs["classifier_type"],
                ckwargs=ckwargs,
                encoder=encoder,
                num_cls_tokens=cls_tokens,
                num_reg_tokens=reg_tokens,
                num_classes=num_classes,
            )
            if classifier is None:
                logger.info(f"Skipping classifier {ckwargs['classifier_type']} (not valid for this encoder)")
                continue

            if sd_idx >= len(classifier_state_dicts):
                raise ValueError(
                    f"More valid classifier configs than checkpoint state dicts ({len(classifier_state_dicts)}). "
                    f"Ensure the eval config matches the probe checkpoint."
                )

            classifier_type, classifier_type_sh, classifier_code = classifier_codes
            ckwargs["classifier_type"] = classifier_type
            ckwargs["classifier_type_sh"] = classifier_type_sh

            # Strip DDP "module." prefix if present
            sd = {k.replace("module.", ""): v for k, v in classifier_state_dicts[sd_idx].items()}
            classifier.load_state_dict(sd, strict=True)
            sd_idx += 1
            classifier = classifier.to(device)
            classifier.eval()
            classifiers.append(classifier)

            # Build classifier code for identification
            lr_code = f"{ckwargs.get('lr_ref', 0)}"
            if ckwargs.get("lr_start") is not None and ckwargs["lr_start"] != ckwargs.get("lr_ref"):
                lr_code = f"{ckwargs['lr_start']},{lr_code}"
            if ckwargs.get("lr_final") is not None and ckwargs["lr_final"] != ckwargs.get("lr_ref"):
                lr_code = f"{lr_code},{ckwargs['lr_final']}"
            wd_code = f"{ckwargs.get('wd_ref', 0)}"
            if ckwargs.get("start_wd") is not None and ckwargs["start_wd"] != ckwargs.get("wd_ref"):
                wd_code = f"{ckwargs['start_wd']},{wd_code}"
            if ckwargs.get("wd_final") is not None and ckwargs["wd_final"] != ckwargs.get("wd_ref"):
                wd_code = f"{wd_code},{ckwargs['wd_final']}"
            classifier_code = f"{classifier_code}_lr{lr_code}_wd{wd_code}_wu{ckwargs.get('warmup', 0)}"
            ckwargs["classifier_code"] = classifier_code
            classifiers_kwargs_use.append(ckwargs)

        classifiers_kwargs = classifiers_kwargs_use

        if sd_idx != len(classifier_state_dicts):
            raise ValueError(
                f"Mismatch between valid classifier configs ({sd_idx}) "
                f"and checkpoint state dicts ({len(classifier_state_dicts)}). "
                f"Ensure the eval config matches the probe checkpoint."
            )

        logger.info(f"Loaded {len(classifiers)} classifiers from checkpoint")

    # ----------------------------------------------------------------------- #
    # Prepare TTT components
    # ----------------------------------------------------------------------- #

    # Extract target config from pretrain config
    if pretrain_config is not None:
        meta = pretrain_config["meta"]
    elif pt_config and "meta" in pt_config:
        meta = pt_config["meta"]
    else:
        meta = {}

    target_names_raw = meta.get("targets", ["final"])
    if isinstance(target_names_raw[0], str):
        target_names = [target_names_raw]
    else:
        target_names = target_names_raw

    target_standardization = meta.get("target_standardization", "layer_norm")
    multitarget_standardization = meta.get("multitarget_standardization", True)
    target_combine_method = meta.get("target_combine_method", "concat")
    target_combine_standardization = meta.get("target_combine_standardization", "noop")
    target_reg_tokens = meta.get("target_reg_tokens", False)
    num_global_targets = meta.get("num_global_targets", 0)
    if num_global_targets == 0 and target_reg_tokens:
        num_global_targets = cls_tokens + reg_tokens

    # Create teacher encoder (deep copy of encoder, with real norm)
    teacher_encoder = None
    original_norm = None
    mask_collator_ttt = None
    initial_encoder_state = None
    initial_predictor_state = None

    if has_predictor and mae_ctx is not None:
        # TTT-MAE: no teacher encoder, no masking collator, no hidden-target
        # loss. The FT/probe encoder becomes the student; the MAE pixel decoder
        # (loaded earlier as ``predictor``) is the reconstruction head.
        logger.info("TTT-MAE init: student <- encoder, decoder <- MAE _full pretrain")
        student_encoder = copy.deepcopy(encoder)
        student_encoder.to(device)
        # Classification-time norm: whatever the probe/FT classifier was trained
        # against (may be Identity if remove_final_norm=True, or fc_norm for
        # MAE FT's global_pool='avg' recipe).
        original_norm = getattr(student_encoder, "norm", nn.Identity())
        # The MAE decoder expects features normed by the pretrain encoder's final
        # LayerNorm. If the student's norm is Identity (remove_final_norm or the
        # avg-pool FT recipe that swaps norm for fc_norm), install the pretrain
        # norm so mae_encoder_masked_forward produces decoder-compatible features.
        # ttt_adapt_*_mae swaps back to ``original_norm`` at classification time.
        mae_pretrain_norm = mae_ctx.get("pretrain_norm")
        if isinstance(original_norm, nn.Identity) and mae_pretrain_norm is not None:
            logger.info("TTT-MAE: student.norm=Identity — installing pretrain LayerNorm for TTT loss path")
            student_encoder.norm = copy.deepcopy(mae_pretrain_norm).to(device)
        mae_ctx["pretrain_norm"] = None  # drop the reference; we have it on the student now
    elif has_predictor and crossmae_ctx is not None:
        # TTT-CrossMAE: like TTT-MAE, but the loss path uses
        # ``crossmae_encoder_masked_forward`` which bypasses ``encoder.norm``
        # entirely (CrossMAE applies per-decoder-block norms inside the
        # decoder's ``dec_norms[i]`` instead). So we don't need to install a
        # pretrain LayerNorm on the student — the classification path keeps
        # using whatever ``encoder.norm`` the probe was trained against.
        logger.info("TTT-CrossMAE init: student <- encoder, decoder <- CrossMAE pretrain (cross-attn + WFM)")
        student_encoder = copy.deepcopy(encoder)
        student_encoder.to(device)
        original_norm = getattr(student_encoder, "norm", nn.Identity())
    elif has_predictor and d2v_ctx is not None:
        # TTT-Data2Vec: student from probe/FT encoder, decoder from data2vec
        # ``_full`` pretrain checkpoint (already loaded into ``predictor``), and
        # teacher is the frozen EMA encoder from ``d2v_ctx['teacher']``.
        # Data2Vec's forward path uses ``encoder.norm`` BEFORE the transformer
        # blocks (POST-norm convention), so the classification-time norm and the
        # TTT-time norm are the same object — no swap needed.
        logger.info("TTT-Data2Vec init: student <- encoder, decoder <- data2vec conv decoder, teacher <- EMA")
        student_encoder = copy.deepcopy(encoder)
        student_encoder.to(device)
        teacher_encoder = d2v_ctx["teacher"]
        # Remember the pre-block norm so classification runs through the same
        # module the probe/FT head was trained against; for data2vec this is
        # typically the real LayerNorm loaded from the checkpoint.
        original_norm = getattr(student_encoder, "norm", None)
    elif has_predictor:
        if is_finetuned:
            # TTT on a fine-tuned checkpoint: adapt the FT encoder. The
            # teacher still comes from the pretrain EMA ``target_encoder``
            # (it provides the fixed hidden-layer targets used by the Bootleg
            # loss), while the student starts from the FT encoder (the outer
            # ``encoder``). This mirrors TTT-MAE, which adapts the fine-tuned
            # model against a frozen pretrain-derived self-supervised target.
            logger.info(f"TTT init (FT): teacher <- pretrain['{checkpoint_key}'], " "student <- FT encoder")
            teacher_encoder, _ = init_model(
                crop_size=resolution,
                device=device,
                pretrained=pretrained_path,
                model_name=model_name,
                patch_size=patch_size,
                cls_tokens=cls_tokens,
                reg_tokens=reg_tokens,
                drop_path_rate=0.0,
                remove_final_norm=False,
                checkpoint_key=checkpoint_key,
                use_sdpa=use_sdpa,
                in_chans=eval_in_chans,
                adapt_patch_embed=adapt_patch_embed,
            )
            teacher_encoder.eval()
            for p in teacher_encoder.parameters():
                p.requires_grad = False

            # Deep-copy so the outer ``encoder`` used for baseline eval is
            # preserved unchanged, and per-image TTT resets restore the FT
            # state rather than the pretrain state.
            student_encoder = copy.deepcopy(encoder)
            student_encoder.to(device)

            if remove_final_norm:
                # The FT encoder has ``norm=Identity`` (MAE FT recipe). The
                # predictor and teacher features live in real-LayerNorm
                # space, so we attach a real LayerNorm to the student for
                # the TTT loss, initialized from the pretrain teacher
                # (whose norm is the one the predictor was trained against).
                # During classification the adapt loop swaps
                # ``student.norm -> Identity`` so the FT classifier sees
                # the feature space it was trained on; after classification
                # it restores ``original_norm`` (the real LayerNorm) so the
                # next image's TTT step again produces normed features.
                logger.info("FT has remove_final_norm=True; attaching pretrain LayerNorm for TTT loss.")
                student_encoder.norm = copy.deepcopy(teacher_encoder.norm)
                student_encoder.norm.to(device)
            original_norm = student_encoder.norm
        else:
            # TTT protocol mirrors TTT-MAE, which adapts the network that
            # received gradient updates during pretraining. For Bootleg/I-JEPA
            # that is the (non-EMA) student — ``checkpoint["encoder"]`` —
            # while the teacher providing targets is the EMA
            # ``checkpoint["target_encoder"]``. The outer ``encoder`` was
            # already loaded under ``checkpoint_key`` (typically
            # "target_encoder"), so we reuse it for the teacher and load the
            # student from the "encoder" key explicitly.
            student_checkpoint_key = "encoder"
            logger.info(
                f"TTT init: teacher <- checkpoint['{checkpoint_key}'], "
                f"student <- checkpoint['{student_checkpoint_key}']"
            )
            if remove_final_norm:
                # The outer ``encoder`` was loaded with norm=Identity; we
                # need both teacher and student with the real LayerNorm for
                # TTT.
                logger.info("Loading fresh teacher + student with real LayerNorm for TTT...")
                teacher_encoder, _ = init_model(
                    crop_size=resolution,
                    device=device,
                    pretrained=pretrained_path,
                    model_name=model_name,
                    patch_size=patch_size,
                    cls_tokens=cls_tokens,
                    reg_tokens=reg_tokens,
                    drop_path_rate=0.0,
                    remove_final_norm=False,  # Keep real norm
                    checkpoint_key=checkpoint_key,
                    use_sdpa=use_sdpa,
                    in_chans=eval_in_chans,
                    adapt_patch_embed=adapt_patch_embed,
                )
                teacher_encoder.eval()
                for p in teacher_encoder.parameters():
                    p.requires_grad = False

                student_encoder, _ = init_model(
                    crop_size=resolution,
                    device=device,
                    pretrained=pretrained_path,
                    model_name=model_name,
                    patch_size=patch_size,
                    cls_tokens=cls_tokens,
                    reg_tokens=reg_tokens,
                    drop_path_rate=drop_path_rate,
                    remove_final_norm=False,  # Keep real norm for TTT
                    checkpoint_key=student_checkpoint_key,
                    use_sdpa=use_sdpa,
                    in_chans=eval_in_chans,
                    adapt_patch_embed=adapt_patch_embed,
                )
                original_norm = student_encoder.norm  # The real LayerNorm
            else:
                # Outer ``encoder`` already has real norm — reuse it as
                # teacher, then load a fresh student from the "encoder" key.
                teacher_encoder = copy.deepcopy(encoder)
                teacher_encoder.eval()
                for p in teacher_encoder.parameters():
                    p.requires_grad = False

                student_encoder, _ = init_model(
                    crop_size=resolution,
                    device=device,
                    pretrained=pretrained_path,
                    model_name=model_name,
                    patch_size=patch_size,
                    cls_tokens=cls_tokens,
                    reg_tokens=reg_tokens,
                    drop_path_rate=drop_path_rate,
                    remove_final_norm=False,
                    checkpoint_key=student_checkpoint_key,
                    use_sdpa=use_sdpa,
                    in_chans=eval_in_chans,
                    adapt_patch_embed=adapt_patch_embed,
                )
                original_norm = student_encoder.norm

    if has_predictor:
        if ttt_adapt_params == "lora":
            # Inject per-sample LoRA adapters; main weights stay frozen (no state-dict reload per image).
            n_enc = inject_lora(
                student_encoder,
                num_samples=samples_per_batch,
                rank=lora_rank,
                alpha=lora_alpha,
                targets=lora_targets,
            )
            n_pred = inject_lora(
                predictor,
                num_samples=samples_per_batch,
                rank=lora_rank,
                alpha=lora_alpha,
                targets=lora_targets,
            )
            freeze_non_lora(student_encoder)
            freeze_non_lora(predictor)
            logger.info(
                f"Injected LoRA: encoder={n_enc} layers, predictor={n_pred} layers, "
                f"rank={lora_rank}, alpha={lora_alpha}, samples_per_batch={samples_per_batch}"
            )
            n_lora_params = sum(p.numel() for p in collect_lora_params(student_encoder, predictor))
            logger.info(f"  Trainable LoRA parameters: {n_lora_params:,}")
            student_encoder.to(device)
            predictor.to(device)
            initial_encoder_state = None
            initial_predictor_state = None
        else:
            initial_encoder_state = copy.deepcopy(student_encoder.state_dict())
            initial_predictor_state = copy.deepcopy(predictor.state_dict())

        # Create mask collator for TTT and resolve the pretrain-configured loss.
        # MAE-, CrossMAE-, and Data2Vec-mode TTT own their own random masking +
        # loss, so skip these.
        if mae_ctx is not None:
            mask_collator_ttt = None
            ttt_loss_fn = None
            ttt_loss_name = "mae_pixel_mse"
        elif crossmae_ctx is not None:
            mask_collator_ttt = None
            ttt_loss_fn = None
            ttt_loss_name = "crossmae_pixel_mse"
        elif d2v_ctx is not None:
            mask_collator_ttt = None
            ttt_loss_fn = None
            ttt_loss_name = "d2v_feature_mse"
        else:
            ttt_pretrain_config = pretrain_config if pretrain_config is not None else pt_config
            mask_collator_ttt = make_ttt_mask_collator(ttt_pretrain_config, resolution, patch_size)
            ttt_loss_fn, ttt_loss_name = resolve_ttt_loss_fn(ttt_pretrain_config)

        logger.info(f"TTT config: num_steps={ttt_num_steps}, ttt_batch_size={ttt_batch_size}")
        logger.info(
            f"  lr_ref={ttt_lr_ref} -> lr={ttt_lr} (= lr_ref * {ttt_batch_size}/256),"
            f" momentum={ttt_momentum}, weight_decay={ttt_weight_decay}"
        )
        logger.info(f"  adapt_params={ttt_adapt_params}")
        if ttt_adapt_params == "lora":
            logger.info(f"  lora_rank={lora_rank}, samples_per_batch={samples_per_batch}")
        if mae_ctx is not None:
            logger.info(f"  mask_strategy=mae_random (ratio={mae_ctx['mask_ratio']})")
            logger.info(f"  norm_pix_loss={mae_ctx['norm_pix_loss']}")
        elif crossmae_ctx is not None:
            logger.info(f"  mask_strategy=mae_random (ratio={crossmae_ctx['mask_ratio']})")
            logger.info(f"  norm_pix_loss={crossmae_ctx['norm_pix_loss']}")
            logger.info(f"  decoder=crossmae (use_input={crossmae_ctx['use_input']})")
        elif d2v_ctx is not None:
            logger.info(f"  mask_strategy=d2v_random (ratio={d2v_ctx['mask_ratio']})")
            logger.info(
                f"  target=teacher_top{d2v_ctx['average_top_k_layers']}" f"_instance_norm_per_layer_layer_norm_average"
            )
        else:
            logger.info(f"  target_names={target_names}")
            logger.info(f"  target_standardization={target_standardization}")
            logger.info(f"  target_combine_method={target_combine_method}")
            logger.info(f"  mask_strategy={ttt_pretrain_config['mask'].get('strategy', 'multiblock')}")
        logger.info(f"  loss={ttt_loss_name}")
    else:
        student_encoder = None

    # ----------------------------------------------------------------------- #
    # Output directory and resume checkpoint
    # ----------------------------------------------------------------------- #

    if is_direct_model:
        ckpt_folder = args_logging.get("folder", ".")
        folder = os.path.join(ckpt_folder, "ttt", pretrained_checkpoint)
    else:
        ckpt_folder = os.path.dirname(pretrained_checkpoint)
        folder = os.path.join(ckpt_folder, "ttt/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    os.makedirs(folder, exist_ok=True)

    # Config signature for invalidating cached results
    ttt_config_signature = {
        "num_steps": ttt_num_steps,
        "ttt_batch_size": ttt_batch_size,
        "lr_ref": ttt_lr_ref,
        "lr": ttt_lr,
        "momentum": ttt_momentum,
        "weight_decay": ttt_weight_decay,
        "adapt_params": ttt_adapt_params,
        "samples_per_batch": samples_per_batch,
        "lora_rank": lora_rank if ttt_adapt_params == "lora" else None,
        "lora_alpha": lora_alpha if ttt_adapt_params == "lora" else None,
        "lora_targets": sorted(lora_targets) if ttt_adapt_params == "lora" else None,
        "eval_datasets": sorted(eval_datasets),
        "imagenet_c_severities": sorted(imagenet_c_severities),
        "imagenet_c_corruptions": sorted(imagenet_c_corruptions) if imagenet_c_corruptions else None,
        "classifier_codes": sorted(ck.get("classifier_code", "") for ck in classifiers_kwargs),
        "mae_mask_ratio": mae_ctx["mask_ratio"] if mae_ctx is not None else None,
        "mae_norm_pix_loss": mae_ctx["norm_pix_loss"] if mae_ctx is not None else None,
        "crossmae_mask_ratio": crossmae_ctx["mask_ratio"] if crossmae_ctx is not None else None,
        "crossmae_norm_pix_loss": crossmae_ctx["norm_pix_loss"] if crossmae_ctx is not None else None,
        "crossmae_use_input": crossmae_ctx["use_input"] if crossmae_ctx is not None else None,
        "d2v_mask_ratio": d2v_ctx["mask_ratio"] if d2v_ctx is not None else None,
        "d2v_average_top_k_layers": d2v_ctx["average_top_k_layers"] if d2v_ctx is not None else None,
    }

    progress_checkpoint_path = os.path.join(folder, "ttt-checkpoint.pth.tar")
    saved_state = None
    if resume_checkpoint and os.path.exists(progress_checkpoint_path):
        logger.info(f"Loading progress checkpoint from {progress_checkpoint_path}")
        # weights_only=False: the progress checkpoint contains numpy scalars
        # (e.g. ``all_mean_losses`` from ``np.mean``) which PyTorch 2.6's
        # default weights-only unpickler rejects. We produced the file
        # ourselves via safe_torch_save, so arbitrary-code risk is not a
        # concern here.
        saved_state = torch.load(progress_checkpoint_path, map_location="cpu", weights_only=False)
        logger.info(f"  Completed datasets: {saved_state.get('completed_datasets', [])}")
        logger.info(f"  Completed corruptions: {len(saved_state.get('completed_corruptions', []))}")
        _pp = saved_state.get("partial_progress", {})
        if _pp:
            logger.info(f"  Partial progress for: {sorted(_pp.keys())}")

        saved_signature = saved_state.get("ttt_config_signature", None)
        if saved_signature is not None and saved_signature != ttt_config_signature:
            logger.warning(
                f"TTT config changed since checkpoint was saved. Invalidating cached results.\n"
                f"  Saved: {saved_signature}\n"
                f"  Current: {ttt_config_signature}"
            )
            saved_state = None

    def save_progress_checkpoint(state):
        if rank == 0:
            state = {**state, "run_id": wandb_run_id}
            safe_torch_save(state, progress_checkpoint_path)
            logger.info(f"Progress checkpoint saved to {progress_checkpoint_path}")

    # Initialize state
    clean_accs = saved_state.get("clean_accs", None) if saved_state else None
    ttt_results = saved_state.get("ttt_results", {}) if saved_state else {}
    completed_datasets = set(saved_state.get("completed_datasets", [])) if saved_state else set()
    completed_corruptions = set()
    if saved_state:
        completed_corruptions = {tuple(x) for x in saved_state.get("completed_corruptions", [])}
    # Per-dataset partial progress (baseline results + mid-run TTT state) for
    # intra-dataset preemption recovery. Keyed by result_key.
    partial_progress = dict(saved_state.get("partial_progress", {})) if saved_state else {}

    def snapshot_state():
        return {
            "clean_accs": clean_accs,
            "ttt_results": ttt_results,
            "completed_datasets": sorted(completed_datasets),
            "completed_corruptions": sorted(completed_corruptions),
            "partial_progress": partial_progress,
            "ttt_config_signature": ttt_config_signature,
        }

    # Synchronize all ranks before wandb.init
    if dist.is_initialized():
        dist.barrier()

    # -- wandb
    wandb_run_id = None
    if use_wandb:
        import wandb

        if is_direct_model:
            wandb_run_name = f"{eval_tag}__{pretrained_checkpoint}"
        else:
            ckpt_folder_name = os.path.basename(ckpt_folder.rstrip("/"))
            pretrain_folder_name = os.path.basename(pretrain_folder.rstrip("/"))
            wandb_run_name = f"{eval_tag}__{ckpt_folder_name}__{pretrain_folder_name}"
        # Reuse wandb run ID from progress checkpoint if available (allows
        # resuming the same wandb run across different SLURM job IDs).
        wandb_run_id = saved_state.get("run_id", None) if saved_state else None
        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "ttt", eval_tag]
        wandb.init(
            project="bootleg",
            name=wandb_run_name,
            id=wandb_run_id,
            config=dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            dir=folder,
            job_type="ttt",
            tags=tags,
            resume="allow" if resume_checkpoint else "never",
            settings=wandb.Settings(init_timeout=120),
        )
        log_gpu_diagnostics()

    def log_wandb_results(ds_name, ds_results):
        """Log results for a single dataset to wandb incrementally."""
        if not use_wandb:
            return
        log_dict = {}
        for code, metrics in ds_results.items():
            if code.startswith("_"):
                if code == "_mean_ttt_loss":
                    log_dict[f"TTT/{ds_name}/mean_loss"] = metrics
                continue
            if not isinstance(metrics, dict) or "baseline" not in metrics:
                continue
            log_dict[f"TTT/{ds_name}/{code}/baseline"] = metrics["baseline"]
            if "ttt" in metrics:
                log_dict[f"TTT/{ds_name}/{code}/ttt"] = metrics["ttt"]
                log_dict[f"TTT/{ds_name}/{code}/improvement"] = metrics["improvement"]
            # Per-step accuracy curve (step 0 = pre-TTT). Logged as flat keys
            # ``TTT/{ds}/{code}/step_{N}/top1`` so they show up as separate
            # scalar columns; downstream notebooks can build the curve from
            # these. Step 0 should match ``baseline`` (modulo any feature-space
            # mismatch in the norm-swap logic).
            per_step = metrics.get("per_step")
            if per_step:
                for step_idx, acc in enumerate(per_step):
                    log_dict[f"TTT/{ds_name}/{code}/step_{step_idx:02d}/top1"] = acc
        if log_dict:
            wandb.log(log_dict, commit=True)

    # ===================================================================== #
    # Step 1: Evaluate on clean IN-1k val (baseline)
    # ===================================================================== #

    if clean_accs is not None:
        logger.info("Skipping clean IN-1k eval (loaded from checkpoint)")
    else:
        logger.info("Evaluating baseline on clean ImageNet-1k validation set...")
        clean_results = evaluate_baseline(
            encoder=encoder,
            classifiers=classifiers,
            classifiers_kwargs=classifiers_kwargs,
            device=device,
            dataset_name=dataset_name,
            root_path=root_path,
            image_folder=image_folder,
            resolution=resolution,
            batch_size=baseline_bs_per_gpu,
            world_size=world_size,
            rank=rank,
            num_workers=num_workers,
            amp_dtype=amp_dtype,
            normalization=normalization,
        )

        clean_accs = [clean_results[ck["classifier_code"]]["baseline"] for ck in classifiers_kwargs]
        ttt_results["imagenet_clean"] = clean_results

        for ckwargs, acc in zip(classifiers_kwargs, clean_accs):
            logger.info(f"  {ckwargs['classifier_code']}: {acc:.2f}%")

        log_wandb_results("imagenet_clean", clean_results)
        save_progress_checkpoint(snapshot_state())

    # ===================================================================== #
    # Step 2: TTT evaluation on shifted test sets
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting TTT evaluation on shifted test sets")
    logger.info("=" * 60)

    def run_ttt_on_dataset(eval_ds_name, ds_dataset_name, ds_image_folder, ds_class_indices, result_key):
        """Run baseline + TTT adaptation on one dataset.

        Returns (ds_results, preempted). If preempted=True, caller must exit
        main() after persisting progress. Per-image TTT progress lives in the
        per-worker manifest under ``ttt_progress/{result_key}/``; baseline
        results live in ``partial_progress[result_key]``.
        """
        prior = partial_progress.get(result_key, {}) or {}
        cached_baseline = prior.get("baseline_results")
        cached_ttt_state = prior.get("ttt_state")

        # Per-dataset manifest dir. All ranks/workers for this dataset share
        # this dir; each writes its own UUID-named ``per_image_results__*.jsonl``.
        progress_dir = os.path.join(folder, "ttt_progress", result_key)

        # One-time migration from pre-manifest checkpoints. If a prior run was
        # preempted mid-TTT under the old per-rank-counter scheme, replay its
        # aggregated counts as a single ``migration_credit.json`` so the new
        # manifest path inherits them. Safe to retry: writes are atomic and
        # the same input produces the same file.
        if cached_ttt_state is not None and rank == 0 and not _image_results_glob(progress_dir):
            rts = cached_ttt_state.get("running_total_samples")
            tc = cached_ttt_state.get("ttt_correct")
            if rts and tc:
                _write_migration_credit(progress_dir, int(rts), [int(c) for c in tc])
                logger.info(
                    f"  Migrated legacy ttt_state for {result_key}: "
                    f"credited {int(rts)} images from prior partial run."
                )
        if dist.is_initialized():
            dist.barrier()
        # Drop the legacy field — manifest + migration credit fully replace it.
        if cached_ttt_state is not None and "ttt_state" in prior:
            partial_progress[result_key] = {k: v for k, v in prior.items() if k != "ttt_state"}

        ds_results = {}

        # Baseline pass (all classifiers at once, frozen encoder)
        if cached_baseline is not None:
            logger.info(f"  Reusing cached baseline for {eval_ds_name} from partial state")
            baseline_results = cached_baseline
        else:
            logger.info(f"  Running baseline eval on {eval_ds_name}...")
            baseline_results = evaluate_baseline(
                encoder=encoder,
                classifiers=classifiers,
                classifiers_kwargs=classifiers_kwargs,
                device=device,
                dataset_name=ds_dataset_name,
                root_path=root_path,
                image_folder=ds_image_folder,
                resolution=resolution,
                batch_size=baseline_bs_per_gpu,
                world_size=world_size,
                rank=rank,
                num_workers=num_workers,
                amp_dtype=amp_dtype,
                normalization=normalization,
                class_indices=ds_class_indices,
            )
            # Persist baseline so a mid-TTT preemption doesn't re-run it.
            partial_progress[result_key] = {"baseline_results": baseline_results}
            save_progress_checkpoint(snapshot_state())

        for code, metrics in baseline_results.items():
            ds_results[code] = {"baseline": metrics["baseline"]}

        # TTT pass (per-image adaptation)
        preempted = False
        if has_predictor:
            logger.info(f"  Running TTT adaptation on {eval_ds_name}...")

            def on_progress(ttt_state):
                # Per-image rows are written by the worker into the manifest;
                # this callback only exists so the rank-0 timeout check can
                # decide whether to requeue.
                if timeout is None:
                    return False
                time_per_batch = ttt_state.get("time_per_batch", 0.0)
                remaining_samples = ttt_state.get("remaining_samples", 0)
                remaining_batches = max(1, math.ceil(remaining_samples / max(samples_per_batch, 1)))
                return check_time_and_requeue(
                    timeout,
                    time_per_batch,
                    use_wandb,
                    rank,
                    logger,
                    steps_remaining=remaining_batches,
                )

            ttt_accs, mean_loss, preempted = evaluate_ttt_dataset(
                student_encoder=student_encoder,
                predictor=predictor,
                teacher_encoder=teacher_encoder,
                classifiers=classifiers,
                classifiers_kwargs=classifiers_kwargs,
                initial_encoder_state=initial_encoder_state,
                initial_predictor_state=initial_predictor_state,
                mask_collator=mask_collator_ttt,
                target_names=target_names,
                target_standardization=target_standardization,
                multitarget_standardization=multitarget_standardization,
                target_combine_method=target_combine_method,
                target_combine_standardization=target_combine_standardization,
                num_global_targets=num_global_targets,
                target_reg_tokens=target_reg_tokens,
                ttt_config=ttt_config,
                device=device,
                dataset_name=ds_dataset_name,
                root_path=root_path,
                image_folder=ds_image_folder,
                resolution=resolution,
                world_size=world_size,
                rank=rank,
                num_workers=num_workers,
                amp_dtype=amp_dtype,
                remove_final_norm=remove_final_norm,
                original_norm=original_norm,
                progress_dir=progress_dir,
                loss_fn=ttt_loss_fn,
                normalization=normalization,
                class_indices=ds_class_indices,
                progress_callback=on_progress,
                mae_ctx=mae_ctx,
                crossmae_ctx=crossmae_ctx,
                d2v_ctx=d2v_ctx,
            )

            if preempted:
                return ds_results, True

            ds_results["_mean_ttt_loss"] = mean_loss

            for code, metrics in ttt_accs.items():
                if code in ds_results:
                    ds_results[code]["ttt"] = metrics["ttt"]
                    ds_results[code]["improvement"] = metrics["ttt"] - ds_results[code]["baseline"]
                    if "per_step" in metrics:
                        ds_results[code]["per_step"] = metrics["per_step"]
        else:
            logger.info(f"  Skipping TTT on {eval_ds_name} (no predictor available)")

        # Log results
        for code, metrics in ds_results.items():
            if code.startswith("_"):
                continue
            baseline = metrics.get("baseline", 0)
            ttt_acc = metrics.get("ttt", None)
            improvement = metrics.get("improvement", None)
            if ttt_acc is not None:
                logger.info(f"    {code}: baseline={baseline:.2f}% ttt={ttt_acc:.2f}% (Δ={improvement:+.2f}%)")
            else:
                logger.info(f"    {code}: baseline={baseline:.2f}%")

        return ds_results, False

    # Evaluate on shifted test sets
    for eval_ds in eval_datasets:
        ds_key = eval_ds.lower().replace("-", "").replace("_", "")

        # Handle imagenet-c: expand into per-corruption/severity runs
        if ds_key == "imagenetc":
            corruptions = imagenet_c_corruptions or IMAGENET_C_CORRUPTION_TYPES
            for corruption_type in corruptions:
                for severity in imagenet_c_severities:
                    if (corruption_type, severity) in completed_corruptions:
                        logger.info(f"Skipping ImageNet-C {corruption_type} sev={severity} (loaded from checkpoint)")
                        continue

                    c_ds_key = f"imagenetc{corruption_type.replace('_', '')}{severity}"
                    logger.info(f"Evaluating TTT on ImageNet-C {corruption_type} sev={severity}...")
                    t_start_step = time.time()
                    try:
                        result_key = f"imagenet_c_{corruption_type}_{severity}"
                        c_results, c_preempted = run_ttt_on_dataset(
                            eval_ds_name=f"imagenet_c_{corruption_type}_{severity}",
                            ds_dataset_name=c_ds_key,
                            ds_image_folder=None,
                            ds_class_indices=None,
                            result_key=result_key,
                        )
                        if c_preempted:
                            return
                        ttt_results[result_key] = c_results

                        log_wandb_results(result_key, c_results)
                        completed_corruptions.add((corruption_type, severity))
                        partial_progress.pop(result_key, None)
                        save_progress_checkpoint(snapshot_state())
                        t_step = time.time() - t_start_step
                        if check_time_and_requeue(timeout, t_step, use_wandb, rank, logger):
                            return
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except Exception as e:
                        logger.warning(f"Failed to evaluate ImageNet-C {corruption_type} sev={severity}: {e}")
            continue

        class_indices = None
        if ds_key in ["imagenetr", "imagenetrendition"]:
            class_indices = IMAGENET_R_CLASS_INDICES
        elif ds_key == "imageneta":
            class_indices = IMAGENET_A_CLASS_INDICES

        if eval_ds in completed_datasets:
            logger.info(f"Skipping {eval_ds} (loaded from checkpoint)")
            continue

        logger.info(f"Evaluating TTT on {eval_ds}...")
        t_start_step = time.time()
        try:
            ds_results, preempted = run_ttt_on_dataset(
                eval_ds_name=eval_ds,
                ds_dataset_name=eval_ds,
                ds_image_folder=None,
                ds_class_indices=class_indices,
                result_key=eval_ds,
            )
            if preempted:
                return
            ttt_results[eval_ds] = ds_results

            log_wandb_results(eval_ds, ds_results)
            completed_datasets.add(eval_ds)
            partial_progress.pop(eval_ds, None)
            save_progress_checkpoint(snapshot_state())
            t_step = time.time() - t_start_step
            if check_time_and_requeue(timeout, t_step, use_wandb, rank, logger):
                return
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            logger.warning(f"Failed to evaluate {eval_ds}: {e}")

    # ===================================================================== #
    # Output results
    # ===================================================================== #

    if not ttt_results:
        raise RuntimeError("TTT evaluation produced no results. All datasets failed.")

    # Write CSV results
    if rank == 0:
        results_csv_file = os.path.join(folder, f"{write_tag}_results_r0.csv")
        with open(results_csv_file, "w") as f:
            f.write("dataset,classifier_code,baseline_acc,ttt_acc,improvement,mean_ttt_loss\n")
            for ds_name, ds_results in ttt_results.items():
                if not isinstance(ds_results, dict):
                    continue
                mean_loss = ds_results.get("_mean_ttt_loss", "")
                if mean_loss != "":
                    mean_loss = f"{mean_loss:.6f}"
                for code, metrics in ds_results.items():
                    if code.startswith("_"):
                        continue
                    if not isinstance(metrics, dict) or "baseline" not in metrics:
                        continue
                    baseline = metrics["baseline"]
                    ttt_acc = metrics.get("ttt", "")
                    improvement = metrics.get("improvement", "")
                    if ttt_acc != "":
                        ttt_acc = f"{ttt_acc:.4f}"
                    if improvement != "":
                        improvement = f"{improvement:.4f}"
                    f.write(f"{ds_name},{code},{baseline:.4f},{ttt_acc},{improvement},{mean_loss}\n")
        logger.info(f"Results written to {results_csv_file}")

        # Save full results checkpoint
        safe_torch_save(
            {"ttt_results": ttt_results, "config": args_eval},
            os.path.join(folder, "ttt_results.pth.tar"),
        )

    # Finish wandb (results were logged incrementally after each dataset)
    if use_wandb:
        wandb.finish(exit_code=0)

    # Clean up progress checkpoint on successful completion
    if rank == 0 and os.path.exists(progress_checkpoint_path):
        os.remove(progress_checkpoint_path)
        logger.info(f"Removed progress checkpoint: {progress_checkpoint_path}")

    # Print summary
    logger.info("=" * 60)
    logger.info("TTT Results Summary")
    logger.info("=" * 60)

    classifier_codes = [ck.get("classifier_code", "") for ck in classifiers_kwargs]
    for code in classifier_codes:
        baseline_vals = []
        ttt_vals = []
        for ds_name, ds_results in ttt_results.items():
            if ds_name == "imagenet_clean":
                continue
            if not isinstance(ds_results, dict):
                continue
            if code in ds_results:
                baseline_vals.append(ds_results[code]["baseline"])
                if "ttt" in ds_results[code]:
                    ttt_vals.append(ds_results[code]["ttt"])
        if baseline_vals:
            avg_baseline = np.mean(baseline_vals)
            logger.info(f"  {code}:")
            logger.info(f"    Average baseline: {avg_baseline:.2f}%")
            if ttt_vals:
                avg_ttt = np.mean(ttt_vals)
                logger.info(f"    Average TTT:      {avg_ttt:.2f}%")
                logger.info(f"    Average improvement: {avg_ttt - avg_baseline:+.2f}%")

    logger.info("TTT evaluation complete!")
