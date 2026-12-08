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

import logging
import os
import sys

import torch

import src.models.vision_transformer as vit
from src.models.convolutional_decoder import conv_predictor_2d
from src.utils.schedulers import (
    CosineWDSchedule,
    MomentumSchedule,
    WarmupCosineSchedule,
)
from src.utils.tensors import trunc_normal_

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def as_list(value, length, name="value"):
    """
    Broadcast a scalar to a list of the given length, or validate an existing list.

    Args:
        value: A scalar to repeat, or a sequence already of the target length.
        length (int): Number of entries required.
        name (str): Name of the argument, used in the error message.

    Returns:
        list: A list of ``length`` entries.
    """
    if not isinstance(value, (list, tuple)):
        return [value] * length
    if len(value) != length:
        raise ValueError(f"{name} has {len(value)} entries, but {length} were expected.")
    return list(value)


def load_checkpoint(
    encoder,
    predictor,
    target_encoder,
    opt,
    scaler,
    r_path=None,
    checkpoint=None,
    strict=True,
):
    if r_path is None and checkpoint is None:
        raise ValueError("Either r_path or checkpoint must be provided to load a checkpoint.")
    if r_path is not None and checkpoint is not None:
        raise ValueError("Only one of r_path or checkpoint should be provided to load a checkpoint.")
    try:
        if checkpoint is None:
            logger.info(f"Loading checkpoint from {r_path}")
            checkpoint = torch.load(r_path, map_location=torch.device("cpu"))
        epoch = checkpoint["epoch"]
        run_id = checkpoint.get("run_id", None)

        # -- loading encoder
        pretrained_dict = checkpoint["encoder"]
        pretrained_dict = {k.replace("module.", ""): v for k, v in pretrained_dict.items()}
        msg = encoder.load_state_dict(pretrained_dict)
        logger.info(f"loaded pretrained encoder from epoch {epoch} with msg: {msg}")

        # -- loading predictor
        if predictor is not None:
            pretrained_dict = checkpoint["predictor"]
            pretrained_dict = {k.replace("module.", ""): v for k, v in pretrained_dict.items()}
            msg = predictor.load_state_dict(pretrained_dict)
            logger.info(f"loaded pretrained predictor from epoch {epoch} with msg: {msg}")

        # -- loading target_encoder
        if target_encoder is not None:
            pretrained_dict = checkpoint["target_encoder"]
            pretrained_dict = {k.replace("module.", ""): v for k, v in pretrained_dict.items()}
            msg = target_encoder.load_state_dict(pretrained_dict)
            logger.info(f"loaded pretrained encoder from epoch {epoch} with msg: {msg}")

        # -- loading optimizer
        opt.load_state_dict(checkpoint["opt"])
        if scaler is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        logger.info(f"loaded optimizers from epoch {epoch}")

        # -- free memory
        if r_path is not None:
            del checkpoint

    except Exception as e:
        if strict:
            raise
        logger.info(f"Encountered exception when loading checkpoint {e}")
        epoch = 0

    return encoder, predictor, target_encoder, opt, scaler, epoch, run_id


def load_pretrained(
    pretrained, encoder=None, encoder_args=None, checkpoint_key="target_encoder", adapt_patch_embed=None
):
    logger.info(f"Loading pretrained model from {pretrained}")
    ext = os.path.splitext(str(pretrained))[1].lower()
    if ext in (".yaml", ".yml", ".json", ".txt"):
        raise ValueError(
            f"Pretrained checkpoint path '{pretrained}' looks like a {ext} config file, not a checkpoint. "
            "Pass a .pth/.pth.tar checkpoint file instead."
        )
    checkpoint = torch.load(pretrained, map_location="cpu")
    pretrained_dict = checkpoint[checkpoint_key]

    if encoder is None:
        if encoder_args is None and "config" not in checkpoint:
            raise ValueError("Encoder arguments must be provided if 'config' is not in the pretrained dictionary.")
        if encoder_args is None:
            encoder_args = {}
        auto_encoder_args = {}
        if "config" in checkpoint:
            auto_encoder_args["model_name"] = checkpoint["config"]["meta"]["model_name"]
            auto_encoder_args["img_size"] = checkpoint["config"]["data"]["crop_size"]
            auto_encoder_args["patch_size"] = checkpoint["config"]["mask"]["patch_size"]
            auto_encoder_args["cls_tokens"] = checkpoint["config"]["meta"].get("cls_tokens", 0)
            auto_encoder_args["reg_tokens"] = checkpoint["config"]["meta"].get("reg_tokens", 0)
            auto_encoder_args["use_rope"] = checkpoint["config"]["meta"].get("use_rope", False)
            auto_encoder_args["use_layer_scale"] = checkpoint["config"]["meta"].get("use_layer_scale", False)
            auto_encoder_args["use_sdpa"] = checkpoint["config"]["meta"].get("use_sdpa", True)
            auto_encoder_args["in_chans"] = checkpoint["config"]["meta"].get("in_chans", 3)
            for k in auto_encoder_args:
                if k not in encoder_args or encoder_args[k] is None:
                    encoder_args[k] = auto_encoder_args[k]
                elif k not in {"img_size", "use_sdpa", "in_chans"}:
                    if encoder_args[k] != auto_encoder_args[k]:
                        raise ValueError(
                            f"Conflicting encoder architecture key found: '{k}'"
                            f" {encoder_args[k]} (ours) vs {auto_encoder_args[k]} (checkpoint)"
                        )
        model_name = encoder_args.pop("model_name")
        encoder = vit.__dict__[model_name](**encoder_args)

    pretrained_dict = {k.replace("module.", ""): v for k, v in pretrained_dict.items()}
    pretrained_dict = {k.replace("backbone.", ""): v for k, v in pretrained_dict.items()}
    # Auto-compute adapt_patch_embed from checkpoint metadata if not explicitly provided
    if adapt_patch_embed is None and "config" in checkpoint:
        ckpt_config = checkpoint["config"]
        if ckpt_config.get("data", {}).get("dataset_name", "").lower() == "galileo":
            galileo_bands = ckpt_config["data"].get("galileo_bands", "s_t_x")
            from src.datasets.galileo import get_galileo_rgb_channel_indices

            adapt_patch_embed = get_galileo_rgb_channel_indices(galileo_bands)
            if adapt_patch_embed is not None:
                logger.info(
                    f"Auto-detected adapt_patch_embed={adapt_patch_embed}"
                    f" from Galileo band preset '{galileo_bands}'"
                )

    for k, v in encoder.state_dict().items():
        if k not in pretrained_dict:
            logger.info(f'key "{k}" could not be found in loaded state dict')
        elif pretrained_dict[k].shape != v.shape:
            if k == "patch_embed.proj.weight" and adapt_patch_embed is not None:
                logger.info(f"Adapting patch embed: extracting channels {adapt_patch_embed}")
                pretrained_dict[k] = pretrained_dict[k][:, adapt_patch_embed, :, :]
            else:
                logger.info(f'key "{k}" is of different shape in model and loaded state dict')
                pretrained_dict[k] = v
    msg = encoder.load_state_dict(pretrained_dict, strict=True)
    print(encoder)
    logger.info(f"loaded pretrained model with msg: {msg}")
    logger.info(f'loaded pretrained encoder from epoch: {checkpoint["epoch"]}\n path: {pretrained}')
    pretraining_info = {
        "epoch": checkpoint["epoch"],
        "config": checkpoint.get("config", None),
        "run_id": checkpoint.get("run_id", None),
    }
    del checkpoint
    return encoder, pretraining_info


def init_model(
    device,
    patch_size=16,
    model_name="vit_base",
    crop_size=224,
    pred_depth=6,
    pred_emb_dim=384,
    pred_attn_heads=None,
    pred_cross_attention=False,
    pred_per_target=False,
    pred_type=None,
    pred_self_attn="none",
    pred_weight_fm=False,
    pred_weight_fm_use_tok=False,
    pred_kernel_size=5,
    pred_groups=16,
    pred_residual=True,
    pred_input_dropout=0.1,
    pred_mask_noise_std=0.0,
    pred_input_layers=None,
    pred_context_head=False,
    cls_tokens=0,
    reg_tokens=0,
    pred_reg_tokens=None,
    target_names=None,
    target_combine_method="concat",
    num_global_targets=0,
    zero_init_mask_tokens=False,
    use_rope=False,
    learnable_pos_emb=False,
    use_sdpa=True,
    use_layer_scale=False,
    use_layer_scale_pred=None,
    layer_scale_init_values=1e-5,
    use_predictor=True,
    in_chans=3,
):
    if pred_reg_tokens is None:
        pred_reg_tokens = reg_tokens
    if use_layer_scale_pred is None:
        use_layer_scale_pred = use_layer_scale

    encoder = vit.__dict__[model_name](
        img_size=(crop_size, crop_size),
        patch_size=patch_size,
        in_chans=in_chans,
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
        num_target_groups = 1
        # Dimension of each individual target, per target group.
        target_dims_per_group = [[target_dim]]
    else:
        if isinstance(target_names[0], str):
            target_names = [target_names]
        num_target_groups = len(target_names)
        input_dim = (patch_size**2) * in_chans
        target_dim_per_group = []
        target_dims_per_group = []
        for tn_i in target_names:
            dims_i = [input_dim if "image" in k else encoder.embed_dim for k in tn_i]
            if target_combine_method == "average":
                # When averaging, all targets must have same dim, output is single embed_dim
                has_image = any("image" in k for k in tn_i)
                if has_image:
                    raise NotImplementedError("Cannot average targets that include image patches")
                target_dim = encoder.embed_dim
            elif target_combine_method == "concat":
                # When concatenating, sum up all target dimensions
                target_dim = sum(dims_i)
            else:
                raise ValueError(f"Unknown target_combine_method: {target_combine_method}")
            target_dim_per_group.append(target_dim)
            target_dims_per_group.append(dims_i)
        target_dim = max(target_dim_per_group)
        if any(td != target_dim for td in target_dim_per_group):
            raise NotImplementedError("Target groups that have different dimensions are not yet supported.")

    if use_predictor:
        # Resolve pred_type from backward-compatible options
        if pred_type is None:
            pred_type = "cross_attention" if pred_cross_attention else "transformer"
        pred_factory_map = {
            "transformer": vit.vit_predictor,
            "cross_attention": vit.vit_predictor_cross_attention,
            "conv2d": conv_predictor_2d,
        }
        if pred_type not in pred_factory_map:
            raise ValueError(f"Unknown pred_type: {pred_type!r}. Must be one of {list(pred_factory_map.keys())}")
        pred_factory = pred_factory_map[pred_type]

        predictor_kwargs = {}
        if pred_input_layers or pred_context_head:
            if pred_type != "transformer":
                raise NotImplementedError(
                    f"pred_input_layers and pred_context_head need pred_type='transformer', not {pred_type!r}"
                )
            predictor_kwargs["input_layers"] = pred_input_layers
            predictor_kwargs["context_head"] = pred_context_head
        if pred_type == "cross_attention":
            predictor_kwargs["self_attn"] = pred_self_attn
            if not pred_weight_fm:
                predictor_kwargs["weight_fm"] = pred_weight_fm
            else:
                predictor_kwargs["weight_fm"] = len(encoder.blocks)
                if pred_weight_fm_use_tok:
                    predictor_kwargs["weight_fm"] += 1
        elif pred_type == "conv2d":
            predictor_kwargs["kernel_size"] = pred_kernel_size
            predictor_kwargs["groups"] = pred_groups
            predictor_kwargs["residual"] = pred_residual
            predictor_kwargs["input_dropout"] = pred_input_dropout

        def build_predictor(target_dim_, depth_, predictor_embed_dim_, num_heads_):
            return pred_factory(
                grid_size=encoder.grid_size,
                embed_dim=encoder.embed_dim,
                predictor_embed_dim=predictor_embed_dim_,
                depth=depth_,
                num_heads=num_heads_ or encoder.num_heads,
                zero_init_mask_tokens=zero_init_mask_tokens,
                prefix_tokens=cls_tokens,
                reg_tokens=pred_reg_tokens,
                num_global_targets=num_global_targets,
                target_dim=target_dim_,
                num_target_groups=num_target_groups,
                use_rope=use_rope,
                learnable_pos_emb=learnable_pos_emb,
                use_sdpa=use_sdpa,
                use_layer_scale=use_layer_scale_pred,
                layer_scale_init_values=layer_scale_init_values,
                mask_noise_std=pred_mask_noise_std,
                **predictor_kwargs,
            )

        if not pred_per_target:
            predictor = build_predictor(target_dim, pred_depth, pred_emb_dim, pred_attn_heads)
        else:
            # One independent predictor per target, outputs concatenated together.
            if num_target_groups != 1:
                raise NotImplementedError("pred_per_target is not supported alongside multiple target groups.")
            if target_combine_method != "concat":
                raise ValueError(
                    f"pred_per_target requires target_combine_method='concat', not {target_combine_method!r}"
                )
            target_dims = target_dims_per_group[0]
            n_pred = len(target_dims)
            # Depth/width/heads may be given as a scalar (shared) or one value per target.
            depths = as_list(pred_depth, n_pred, "pred_depth")
            emb_dims = as_list(pred_emb_dim, n_pred, "pred_emb_dim")
            attn_heads = as_list(pred_attn_heads, n_pred, "pred_attn_heads")
            predictor = vit.MultiPredictor(
                [build_predictor(*args) for args in zip(target_dims, depths, emb_dims, attn_heads)]
            )
    else:
        # Data2Vec 2.0 mode: no predictor, direct matching
        predictor = None

    def init_weights(m):
        if isinstance(m, torch.nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, torch.nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, torch.nn.Conv2d):
            trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)

    for m in encoder.modules():
        init_weights(m)

    if predictor is not None:
        for m in predictor.modules():
            init_weights(m)

    encoder.to(device)
    if predictor is not None:
        predictor.to(device)
    logger.info(encoder)
    return encoder, predictor


def init_opt(
    encoder,
    predictor,
    iterations_per_epoch,
    lr_start,
    lr_ref,
    warmup,
    num_epochs,
    opt_name="AdamW",
    opt_betas=(0.9, 0.999),
    wd_ref=1e-6,
    wd_start=None,
    wd_final=1e-6,
    lr_final=0.0,
    warmup_mode_lr="linear",
    warmup_mode_wd=None,
    ema=(0.996, 1.0),
    ema_scale_bs=False,
    ema_interpolation="linear",
    ema_warmup=None,
    use_grad_scaler=False,
    ipe_scale=1.25,
    total_batch_size=2048,
    opt_betas_scale_bs=False,
    wd_exclude_tokens=True,
):
    warmup_mode_wd = warmup_mode_lr if warmup_mode_wd is None else warmup_mode_wd
    if ema_warmup is None:
        ema_warmup = warmup

    # Potentially scale schedules by ipe_scale
    T_max = int(ipe_scale * num_epochs * iterations_per_epoch)
    warmup_steps = int(warmup * iterations_per_epoch)

    # Optimizer schedule
    # Parameter group order must be: enc_wd, pred_wd, enc_no_wd, pred_no_wd
    # This interleaved order is required for backward compatibility with checkpoints
    # Biases and 1-D params (norms) are never weight-decayed. Token params (CLS, registers, mask tokens)
    # are excluded too unless wd_exclude_tokens=False, which restores the grouping used before 2025-12-10
    # (42f3cf4), as in upstream I-JEPA: there, multi-dim tokens such as the predictor mask_token were decayed.

    def no_wd(n, p):
        return ("bias" in n) or (len(p.shape) == 1) or (wd_exclude_tokens and "token" in n)

    param_groups = [{"params": (p for n, p in encoder.named_parameters() if not no_wd(n, p))}]
    if predictor is not None:
        param_groups.append({"params": (p for n, p in predictor.named_parameters() if not no_wd(n, p))})
    param_groups.append(
        {
            "params": (p for n, p in encoder.named_parameters() if no_wd(n, p)),
            "WD_exclude": True,
            "weight_decay": 0,
        }
    )
    if predictor is not None:
        param_groups.append(
            {
                "params": (p for n, p in predictor.named_parameters() if no_wd(n, p)),
                "WD_exclude": True,
                "weight_decay": 0,
            }
        )

    if opt_name != "AdamW":
        raise ValueError(f"Unsupported optimizer: {opt_name}")
    logger.info("Using AdamW")
    if opt_betas_scale_bs:
        opt_betas = tuple(beta ** (total_batch_size / 2048) for beta in opt_betas)
    optimizer = torch.optim.AdamW(param_groups, betas=opt_betas)
    scheduler = WarmupCosineSchedule(
        optimizer,
        warmup_steps=warmup_steps,
        lr_start=lr_start * total_batch_size / 2048,
        lr_ref=lr_ref * total_batch_size / 2048,
        lr_final=lr_final * total_batch_size / 2048,
        T_max=T_max,
        warmup_mode=warmup_mode_lr,
    )

    # Weight decay schedule
    wd_scheduler = CosineWDSchedule(
        optimizer,
        wd_ref=wd_ref,
        wd_final=wd_final,
        T_max=T_max,
        wd_start=wd_start,
        warmup_steps=0 if wd_start is None else warmup_steps,
        warmup_mode=warmup_mode_wd,
    )

    # Momentum schedule
    if ema_scale_bs:
        ema = [x ** (total_batch_size / 2048) for x in ema]
    if len(ema) == 1:
        mom_start = mom_ref = mom_final = ema[0]
        mom_warmup_steps = 0
    elif len(ema) == 2:
        mom_start = None
        mom_ref, mom_final = ema
        mom_warmup_steps = 0
    elif len(ema) == 3:
        mom_start, mom_ref, mom_final = ema
        mom_warmup_steps = int(ema_warmup * iterations_per_epoch)
    else:
        raise ValueError(f"Momentum schedule (ema) needs to have 1 to 3 values, but len(ema) = {len(ema)}")
    momentum_scheduler = MomentumSchedule(
        mom_start=mom_start,
        mom_ref=mom_ref,
        mom_final=mom_final,
        T_max=T_max,
        warmup_steps=mom_warmup_steps,
        interpolation=ema_interpolation,
    )

    # Grad scaler
    scaler = torch.amp.GradScaler("cuda") if use_grad_scaler else None

    return optimizer, scaler, scheduler, wd_scheduler, momentum_scheduler
