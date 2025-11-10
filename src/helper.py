# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import logging
import sys

import torch

import src.models.vision_transformer as vit
from src.utils.schedulers import CosineWDSchedule, WarmupCosineSchedule
from src.utils.tensors import trunc_normal_

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def load_checkpoint(
    device,
    r_path,
    encoder,
    predictor,
    target_encoder,
    opt,
    scaler,
    strict=True,
):
    try:
        checkpoint = torch.load(r_path, map_location=torch.device("cpu"))
        epoch = checkpoint["epoch"]
        run_id = checkpoint.get("run_id", None)

        # -- loading encoder
        pretrained_dict = checkpoint["encoder"]
        msg = encoder.load_state_dict(pretrained_dict)
        logger.info(f"loaded pretrained encoder from epoch {epoch} with msg: {msg}")

        # -- loading predictor
        pretrained_dict = checkpoint["predictor"]
        msg = predictor.load_state_dict(pretrained_dict)
        logger.info(f"loaded pretrained encoder from epoch {epoch} with msg: {msg}")

        # -- loading target_encoder
        if target_encoder is not None:
            print(list(checkpoint.keys()))
            pretrained_dict = checkpoint["target_encoder"]
            msg = target_encoder.load_state_dict(pretrained_dict)
            logger.info(f"loaded pretrained encoder from epoch {epoch} with msg: {msg}")

        # -- loading optimizer
        opt.load_state_dict(checkpoint["opt"])
        if scaler is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        logger.info(f"loaded optimizers from epoch {epoch}")
        logger.info(f"read-path: {r_path}")
        del checkpoint

    except Exception as e:
        if strict:
            raise
        logger.info(f"Encountered exception when loading checkpoint {e}")
        epoch = 0

    return encoder, predictor, target_encoder, opt, scaler, epoch, run_id


def init_model(
    device,
    patch_size=16,
    model_name="vit_base",
    crop_size=224,
    pred_depth=6,
    pred_emb_dim=384,
    pred_attn_heads=None,
    pred_cross_attention=False,
    pred_self_attn="none",
    pred_weight_fm=False,
    pred_weight_fm_use_tok=False,
    cls_tokens=0,
    reg_tokens=0,
    pred_reg_tokens=None,
    target_names=None,
    num_global_targets=0,
    zero_init_mask_tokens=False,
    use_rope=False,
    learnable_pos_emb=False,
    use_sdpa=False,
    use_layer_scale=False,
    layer_scale_init_values=1e-5,
):
    if pred_reg_tokens is None:
        pred_reg_tokens = reg_tokens
    encoder = vit.__dict__[model_name](
        img_size=(crop_size, crop_size),
        patch_size=patch_size,
        cls_tokens=cls_tokens,
        reg_tokens=reg_tokens,
        use_rope=use_rope,
        learnable_pos_emb=learnable_pos_emb,
        use_sdpa=use_sdpa,
        use_layer_scale=use_layer_scale,
        layer_scale_init_values=layer_scale_init_values,
    )

    if target_names is None:
        target_dim = encoder.embed_dim
    else:
        if isinstance(target_names[0], str):
            target_names = [target_names]
        num_target_groups = len(target_names)
        input_dim = (patch_size**2) * 3
        target_dim_per_group = []
        for tn_i in target_names:
            target_dim = 0
            for k in tn_i:
                if "image" in k:
                    target_dim += input_dim
                else:
                    target_dim += encoder.embed_dim
            target_dim_per_group.append(target_dim)
        target_dim = max(target_dim_per_group)
        if any(td != target_dim for td in target_dim_per_group):
            raise NotImplementedError("Target groups that have different dimensions are not yet supported.")

    pred_name = "vit_predictor_cross_attention" if pred_cross_attention else "vit_predictor"
    predictor_kwargs = {}
    if pred_cross_attention:
        predictor_kwargs["self_attn"] = pred_self_attn
        if not pred_weight_fm:
            predictor_kwargs["weight_fm"] = pred_weight_fm
        else:
            predictor_kwargs["weight_fm"] = len(encoder.blocks)
            if pred_weight_fm_use_tok:
                predictor_kwargs["weight_fm"] += 1
    predictor = vit.__dict__[pred_name](
        grid_size=encoder.grid_size,
        embed_dim=encoder.embed_dim,
        predictor_embed_dim=pred_emb_dim,
        depth=pred_depth,
        num_heads=pred_attn_heads or encoder.num_heads,
        zero_init_mask_tokens=zero_init_mask_tokens,
        prefix_tokens=cls_tokens,
        reg_tokens=pred_reg_tokens,
        num_global_targets=num_global_targets,
        target_dim=target_dim,
        num_target_groups=num_target_groups,
        use_rope=use_rope,
        learnable_pos_emb=learnable_pos_emb,
        use_sdpa=use_sdpa,
        use_layer_scale=use_layer_scale,
        layer_scale_init_values=layer_scale_init_values,
        **predictor_kwargs,
    )

    def init_weights(m):
        if isinstance(m, torch.nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)

    for m in encoder.modules():
        init_weights(m)

    for m in predictor.modules():
        init_weights(m)

    encoder.to(device)
    predictor.to(device)
    logger.info(encoder)
    return encoder, predictor


def init_opt(
    encoder,
    predictor,
    iterations_per_epoch,
    start_lr,
    ref_lr,
    warmup,
    num_epochs,
    opt_name="AdamW",
    opt_betas=(0.9, 0.999),
    wd=1e-6,
    final_wd=1e-6,
    final_lr=0.0,
    use_grad_scaler=False,
    ipe_scale=1.25,
    total_batch_size=2048,
):
    param_groups = [
        {"params": (p for n, p in encoder.named_parameters() if ("bias" not in n) and (len(p.shape) != 1))},
        {"params": (p for n, p in predictor.named_parameters() if ("bias" not in n) and (len(p.shape) != 1))},
        {
            "params": (p for n, p in encoder.named_parameters() if ("bias" in n) or (len(p.shape) == 1)),
            "WD_exclude": True,
            "weight_decay": 0,
        },
        {
            "params": (p for n, p in predictor.named_parameters() if ("bias" in n) or (len(p.shape) == 1)),
            "WD_exclude": True,
            "weight_decay": 0,
        },
    ]

    if opt_name != "AdamW":
        raise ValueError(f"Unsupported optimizer: {opt_name}")
    logger.info("Using AdamW")
    optimizer = torch.optim.AdamW(param_groups, betas=opt_betas)
    scheduler = WarmupCosineSchedule(
        optimizer,
        warmup_steps=int(warmup * iterations_per_epoch),
        start_lr=start_lr * total_batch_size / 2048,
        ref_lr=ref_lr * total_batch_size / 2048,
        final_lr=final_lr * total_batch_size / 2048,
        T_max=int(ipe_scale * num_epochs * iterations_per_epoch),
    )
    wd_scheduler = CosineWDSchedule(
        optimizer, ref_wd=wd, final_wd=final_wd, T_max=int(ipe_scale * num_epochs * iterations_per_epoch)
    )
    scaler = torch.amp.GradScaler("cuda") if use_grad_scaler else None
    return optimizer, scaler, scheduler, wd_scheduler
