# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright (c) Scott C. Lowe.
#
# This file is derived from https://github.com/facebookresearch/jepa
# and has been modified from the original.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os
import random
import time
from contextlib import nullcontext

_GLOBAL_T0 = time.time()

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    # -- WARNING: IF DOING DISTRIBUTED TRAINING ON A NON-SLURM CLUSTER, MAKE
    # --          SURE TO UPDATE THIS TO GET LOCAL-RANK ON NODE, OR ENSURE
    # --          THAT YOUR JOBS ARE LAUNCHED WITH ONLY 1 DEVICE VISIBLE
    # --          TO EACH PROCESS
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
except Exception:
    pass

try:
    from src.utils.diagnostics import bind_to_gpu_numa

    bind_to_gpu_numa()
except Exception:
    pass

import logging
import pprint

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torchvision
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from evals._common import lr_decay
from evals._common.helper import (
    FINAL_NORM_MARKER,
    init_model,
    keep_final_norm_for_legacy_checkpoint,
    load_checkpoint,
    remove_final_norm_,
)
from evals._common.third_party import load_pretrained_model as load_third_party_model
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import (
    AllReduce,
    concat_all_gather,
    init_distributed,
    trim_distributed_sampler_padding,
)
from src.utils.logging import AverageMeter, CSVLogger
from src.utils.schedulers import CosineWDSchedule, WarmupCosineSchedule

from .._common.utils import resample_abs_pos_embed
from . import mmseg_protocol, segmentation
from .ade20k import ADE20K_CLASSES, DEFAULT_NORMALIZATION, IGNORE_CLASS_INDEX, get_ADE
from .cityscapes import get_cityscapes
from .cocostuff import get_cocostuff

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)

LR_BASE_BATCH_SIZE = 256


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
):

    if third_party_checkpoint is not None:
        logger.info(
            f"Using third-party checkpoint override: {third_party_checkpoint} with checkpoint {pretrained_checkpoint}"
        )
        args_eval["pretrain"]["folder"] = os.path.join(str(third_party_checkpoint), pretrained_checkpoint)
        args_eval["pretrain"]["checkpoint"] = pretrained_checkpoint
    elif pretrained_checkpoint is not None:
        logger.info(f"Using pretrained checkpoint override: {pretrained_checkpoint}")
        pretrain_folder, ckp_fname = os.path.split(pretrained_checkpoint)
        args_eval["pretrain"]["folder"] = pretrain_folder
        args_eval["pretrain"]["checkpoint"] = ckp_fname

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- PRETRAIN
    args_pretrain = args_eval["pretrain"]
    checkpoint_key = args_pretrain["checkpoint_key"] = args_pretrain.get("checkpoint_key", "target_encoder")
    model_name = args_pretrain.get("model_name", None)
    patch_size = args_pretrain.get("patch_size", None)
    cls_tokens = args_pretrain.get("cls_tokens", None)
    reg_tokens = args_pretrain.get("reg_tokens", None)
    pretrain_folder = args_pretrain["folder"]
    ckp_fname = args_pretrain["checkpoint"]
    use_sdpa = args_pretrain["use_sdpa"] = args_pretrain.get("use_sdpa", True)
    pretrained_path = os.path.join(pretrain_folder, ckp_fname)

    # -- DATA
    args_data = args_eval["data"]
    num_workers = args_data["num_workers"]
    dataset_name = args_data["dataset_name"] = args_data.get("dataset_name", "ADE20k")
    if dataset_name.lower() not in ("ade20k", "cityscapes", "cocostuff"):
        raise ValueError(
            f"Only ADE20k, Cityscapes, and COCOStuff datasets are supported for semantic segmentation, "
            f"but {dataset_name} was requested."
        )
    if dataset_name.lower() == "ade20k":
        default_num_classes = 150
    elif dataset_name.lower() == "cityscapes":
        default_num_classes = 19
    elif dataset_name.lower() == "cocostuff":
        default_num_classes = 171
    num_classes = args_data["num_classes"] = args_data.get("num_classes", default_num_classes)
    resolution = args_data["resolution"] = args_data.get("resolution", args_data.get("crop_size", 512))
    encoder_resolution = args_data.get("encoder_resolution", None)
    if encoder_resolution is not None:
        assert (
            encoder_resolution % patch_size == 0
        ), f"encoder_resolution ({encoder_resolution}) must be divisible by patch_size ({patch_size})"
    persistent_workers = args_data["persistent_workers"] = args_data.get("persistent_workers", True)
    use_multi_epochs_loader = args_data["use_multi_epochs_loader"] = args_data.get("use_multi_epochs_loader", False)
    copy_data = args_data.get("copy_data", None)
    augmentation_args = {}
    augmentation_args["scale_limit"] = args_data["scale_limit"] = args_data.get("scale_limit", (0.5, 2.0))
    augmentation_args["brightness_shift"] = args_data["brightness_shift"] = args_data.get("brightness_shift", 0.125)
    augmentation_args["contrast_shift"] = args_data["contrast_shift"] = args_data.get("contrast_shift", 0.5)
    augmentation_args["saturation_shift"] = args_data["saturation_shift"] = args_data.get("saturation_shift", 0.5)
    augmentation_args["hue_shift"] = args_data["hue_shift"] = args_data.get("hue_shift", 0.07)
    augmentation_args["color_jitter_prob"] = args_data["color_jitter_prob"] = args_data.get("color_jitter_prob", 0.0)
    augmentation_args["hflip_prob"] = args_data["hflip_prob"] = args_data.get("hflip_prob", 0.5)
    augmentation_args["grid_distort_prob"] = args_data["grid_distort_prob"] = args_data.get("grid_distort_prob", 0.0)
    augmentation_args["cutout_holes"] = args_data["cutout_holes"] = args_data.get("cutout_holes", (1, 1))
    augmentation_args["cutout_prob"] = args_data["cutout_prob"] = args_data.get("cutout_prob", 0.0)
    # data.protocol: "legacy" (default; random 0.5-2x rescale of the native image + crop, centre-crop eval) or "mmseg"
    # (single resize to eval_scale x r, sliding-window eval at the original label resolution; see mmseg_protocol.py)
    protocol = args_data["protocol"] = args_data.get("protocol", "legacy")
    protocol_args = None
    slide_cfg = None
    if protocol == "mmseg":
        protocol_args = {
            "protocol": protocol,
            "eval_scale": args_data["eval_scale"],
            "scale_range": args_data.setdefault("scale_range", [0.5, 2.0]),
            "scale_sampling": args_data.setdefault("scale_sampling", "log"),
            "cat_max_ratio": args_data.setdefault("cat_max_ratio", 0.75),
        }
        slide_cfg = {
            "crop": resolution,
            "stride": args_data.setdefault("slide_stride", int(round(resolution * 2 / 3))),
            "max_windows_per_batch": args_data.setdefault("slide_max_windows", 64),
        }
    elif protocol != "legacy":
        raise ValueError(f"Unknown data.protocol {protocol!r} (expected 'legacy' or 'mmseg')")

    # -- OPTIMIZATION
    args_opt = args_eval["optimization"]
    total_batch_size = args_opt["batch_size"]
    num_epochs = args_opt["num_epochs"]
    amp_dtype = args_opt["use_bfloat16"]
    use_grad_scaler_default = False
    if amp_dtype == "float16" or amp_dtype is torch.float16:
        amp_dtype = args_opt["use_bfloat16"] = torch.float16
        use_grad_scaler_default = True
    elif amp_dtype:
        # Use bfloat16, not float16
        amp_dtype = args_opt["use_bfloat16"] = torch.bfloat16
    else:
        amp_dtype = None
    use_grad_scaler = args_opt["use_grad_scaler"] = args_opt.get("use_grad_scaler", use_grad_scaler_default)
    lr_layer_decay = args_opt["lr_layer_decay"]
    use_grad_clipping = args_opt["use_grad_clipping"] = args_opt.get("use_grad_clipping", False)
    classifiers_kwargs = args_eval["classifiers"] = args_eval.get("classifiers", args_opt.get("multihead_kwargs"))
    # lr = lr_ref * total_batch_size / lr_base_bs (MAE convention). Honour a configured base batch size; it used to be
    # overwritten with the default.
    lr_base_bs = args_opt["lr_base_bs"] = int(args_opt.get("lr_base_bs", LR_BASE_BATCH_SIZE))

    # -- ENCODER OVERWRITE ARGS
    drop_path_rate = args_eval["encoder"]["drop_path_rate"]
    remove_final_norm = args_eval["encoder"]["remove_final_norm"]

    # seed each GPU worker with the same seed, so we generate the same initial parameters (reseeded later)
    global_seed = args_eval.get("seed", 0)
    initial_seed = 0 if "inherit" in str(global_seed) else global_seed
    random.seed(initial_seed)
    np.random.seed(initial_seed)
    torch.manual_seed(initial_seed)
    torch.backends.cudnn.benchmark = True

    # -- EXPERIMENT-ID/TAG (optional)
    resume_checkpoint = args_eval.get("resume_checkpoint", False) or resume_preempt
    r_file = args_eval.get("read_checkpoint", None)

    # -- LOGGING
    args_logging = args_eval["logging"]
    eval_tag = args_logging["tag"] = args_logging.get("tag", args_eval.get("tag", None))
    write_tag = "finetune"
    use_wandb = args_logging["wandb"] = args_logging.get("use_wandb", False)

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
    if total_batch_size % world_size != 0:
        raise ValueError(f"Total batch size {total_batch_size} must be divisible by world size {world_size}")
    batch_size = total_batch_size // world_size
    args_eval["data"]["world_size"] = world_size
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    if rank > 0:
        logger.info("Reducing logging level to ERROR")
        logger.setLevel(logging.WARNING)
        use_wandb = False

    # Initialize model

    # -- pretrained encoder
    if third_party_checkpoint is not None:
        encoder, pretraining_info = load_third_party_model(
            model_type=third_party_checkpoint,
            model_name=pretrained_checkpoint,
            img_size=resolution,
            device=device,
            checkpoint_key=checkpoint_key,
        )
        # Apply remove_final_norm (same as init_model does; skips POST-norm models such as data2vec2)
        if remove_final_norm:
            remove_final_norm_(encoder)
        patch_size = encoder.patch_size
        grid_size = encoder.grid_size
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
        )
        # Interpolate pos embeddings
        patch_size = args_eval["pretrain"]["patch_size"] = encoder.patch_size
        grid_size = (resolution // patch_size, resolution // patch_size)
        encoder.pos_embed = resample_abs_pos_embed(
            posemb=encoder.pos_embed, old_size=encoder.grid_size, new_size=grid_size
        )
        encoder.grid_size = grid_size

    if model_name is None:
        model_name = args_eval["pretrain"]["model_name"] = pretraining_info["config"]["meta"]["model_name"]
    if cls_tokens is None:
        cls_tokens = args_eval["pretrain"]["cls_tokens"] = pretraining_info["config"]["meta"].get("cls_tokens", 0)
    if reg_tokens is None:
        reg_tokens = args_eval["pretrain"]["reg_tokens"] = pretraining_info["config"]["meta"].get("reg_tokens", 0)
    args_eval["pretrain"]["use_rope"] = pretraining_info["config"]["meta"].get("use_rope", False)
    args_eval["pretrain"]["use_layer_scale"] = pretraining_info["config"]["meta"].get("use_layer_scale", False)
    if "epoch" in pretraining_info:
        args_eval["pretrain"]["epoch"] = pretraining_info["epoch"]
    if pretraining_info["config"] is None:
        pass
    elif "dataset_name" in pretraining_info["config"]["data"]:
        args_eval["pretrain"]["dataset_name"] = pretraining_info["config"]["data"]["dataset_name"]
    elif pretraining_info["config"]["data"]["image_folder"] == "imagenet/":
        args_eval["pretrain"]["dataset_name"] = "ImageNet-1k"

    # Inherit seed from pretraining, if specified
    if "inherit" in str(global_seed):
        if global_seed == "inherit":
            inherit_offset = 0
        elif "inherit+" in str(global_seed):
            inherit_offset = int(str(global_seed).split("+")[-1])
        else:
            raise ValueError(f"Invalid global seed inherit value: {global_seed}")
        if (
            "config" in pretraining_info
            and "meta" in pretraining_info["config"]
            and "seed" in pretraining_info["config"]["meta"]
        ):
            pretraining_epochs_target = max(pretraining_info["config"]["optimization"].get("epochs", 2000), 2000)
            global_seed = pretraining_info["config"]["meta"]["seed"] + pretraining_epochs_target + inherit_offset
            msg = f"({pretraining_info['config']['meta']['seed']} + {pretraining_epochs_target} + {inherit_offset})"
            logger.info(f"Inheriting global seed {global_seed} {msg} from pretraining config")
        else:
            logger.warning(
                f"Global seed set to '{global_seed}' but pretraining info has no seed; defaulting to {inherit_offset}"
            )
            global_seed = inherit_offset
        random.seed(global_seed)
        np.random.seed(global_seed)
        torch.manual_seed(global_seed)

    # -- init decoder
    classifiers = []
    classifier_type = None
    classifier_type_sh = None
    classifiers_kwargs_use = []
    assert len(classifiers_kwargs) == 1

    for ckwargs in classifiers_kwargs:
        ctype = ckwargs.get("classifier_type", "MaskTransformer")
        num_prefix = cls_tokens + reg_tokens
        scale_factor = ckwargs.get("scale_factor", 1)

        if ctype == "Linear":
            classifier = segmentation.LinearSegmentationHead(
                n_cls=num_classes,
                patch_size=patch_size,
                d_encoder=encoder.embed_dim,
                num_prefix=num_prefix,
                scale_factor=scale_factor,
            )
            classifier_code = f"Lin({encoder.embed_dim})"
            ckwargs["classifier_type"] = "Lin"
            ckwargs["classifier_type_sh"] = "Lin"

        elif ctype == "MLP":
            classifier = segmentation.MLPSegmentationHead(
                n_cls=num_classes,
                patch_size=patch_size,
                d_encoder=encoder.embed_dim,
                num_prefix=num_prefix,
                scale_factor=scale_factor,
                mlp_ratio=ckwargs.get("mlp_ratio", 4.0),
            )
            classifier_code = f"MLP({encoder.embed_dim}x{classifier.hidden_dim})"
            ckwargs["classifier_type"] = "MLP"
            ckwargs["classifier_type_sh"] = "MLP"

        elif ctype == "Cosine":
            classifier = segmentation.CosineSegmentationHead(
                n_cls=num_classes,
                patch_size=patch_size,
                d_encoder=encoder.embed_dim,
                num_prefix=num_prefix,
                scale_factor=scale_factor,
            )
            classifier_code = f"Cos({encoder.embed_dim})"
            ckwargs["classifier_type"] = "Cos"
            ckwargs["classifier_type_sh"] = "Cos"

        elif ctype == "MaskTransformer":
            decoder_num_heads = ckwargs.get("decoder_num_heads", None)
            if decoder_num_heads is None:
                decoder_num_heads = encoder.num_heads
            decoder_emb_dim = ckwargs.get("decoder_emb_dim", None)
            if decoder_emb_dim is None:
                decoder_emb_dim = encoder.embed_dim
            classifier = segmentation.MaskTransformer(
                n_cls=num_classes,
                patch_size=patch_size,
                d_encoder=encoder.embed_dim,
                n_layers=ckwargs["decoder_depth"],
                num_heads=decoder_num_heads,
                d_model=decoder_emb_dim,
                mlp_ratio=ckwargs.get("decoder_mlp_ratio", 4.0),
                drop_path_rate=ckwargs["decoder_drop_path_rate"],
                dropout=ckwargs["decoder_dropout"],
                num_prefix=num_prefix,
                remove_prefix_first=ckwargs["remove_prefix_first"],
                scale_factor=scale_factor,
            )

            extra = ""
            extra += "," + ("pfx" if not ckwargs["remove_prefix_first"] else "nopfx")
            classifier_code = f"MT({ckwargs['decoder_depth']}x{decoder_emb_dim},h{decoder_num_heads}{extra})"
            ckwargs["classifier_type"] = "MT"
            ckwargs["classifier_type_sh"] = "MT"

        else:
            raise ValueError(f"Unknown classifier_type: {ctype}")

        if scale_factor > 1:
            classifier_code = f"{classifier_code}_s{scale_factor}"

        classifier = classifier.to(device)
        classifiers.append(classifier)

        lr_code = f"{ckwargs['lr_ref']}"
        if ckwargs.get("lr_start") is not None and ckwargs["lr_start"] != ckwargs["lr_ref"]:
            lr_code = f"{ckwargs['lr_start']},{lr_code}"
        if ckwargs.get("lr_final") is not None and ckwargs["lr_final"] != ckwargs["lr_ref"]:
            lr_code = f"{lr_code},{ckwargs['lr_final']}"
        wd_code = f"{ckwargs['wd_ref']}"
        if ckwargs.get("start_wd") is not None and ckwargs["start_wd"] != ckwargs["wd_ref"]:
            wd_code = f"{ckwargs['start_wd']},{wd_code}"
        if ckwargs.get("wd_final") is not None and ckwargs["wd_final"] != ckwargs["wd_ref"]:
            wd_code = f"{wd_code},{ckwargs['wd_final']}"
        classifier_code = f"{classifier_code}_lr{lr_code}_wd{wd_code}_wu{ckwargs['warmup']}"
        if ctype == "MaskTransformer":
            dpr_code = f"{ckwargs['decoder_drop_path_rate']}"
            dout_code = f"{ckwargs['decoder_dropout']}"
            classifier_code = f"{classifier_code}_dpr{dpr_code}_do{dout_code}"

        ckwargs["classifier_code"] = classifier_code

        if classifier_type is None:
            classifier_type = ckwargs["classifier_type"]
        elif classifier_type != ckwargs["classifier_type"]:
            classifier_type = "_inconsistent"

        if classifier_type_sh is None:
            classifier_type_sh = ckwargs["classifier_type_sh"]
        elif classifier_type_sh != ckwargs["classifier_type_sh"]:
            classifier_type_sh = "_inconsistent"

        classifiers_kwargs_use.append(ckwargs)

    classifiers_kwargs = classifiers_kwargs_use

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "semantic_segmentation_finetune/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
    log_file = os.path.join(folder, f"{write_tag}_r{rank}.csv")
    latest_path = os.path.join(folder, f"{write_tag}-latest.pth.tar")
    load_path = None

    possible_ckpt_paths = []
    if resume_checkpoint:
        possible_ckpt_paths.append(latest_path)
    if r_file is not None:
        r_file = os.path.join(folder, r_file)
        possible_ckpt_paths.append(r_file)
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

    # -- load checkpoint to resume (need to know start_epoch now for seeding transforms)
    start_epoch = 0
    norm_honoured = True  # saved as FINAL_NORM_MARKER; False only when resuming a legacy run
    if load_model:
        checkpoint = torch.load(load_path, map_location=torch.device("cpu"))
        start_epoch = checkpoint["epoch"]

    # -- seed each GPU worker with a different seed, to remove correlated randomness
    random.seed(global_seed + rank + start_epoch * world_size)
    np.random.seed(global_seed + rank + start_epoch * world_size)
    torch.manual_seed(global_seed + rank + start_epoch * world_size)

    # -- init data-loaders/samplers
    if dataset_name.lower() == "cityscapes":
        get_dataset_fn = get_cityscapes
    elif dataset_name.lower() == "cocostuff":
        get_dataset_fn = get_cocostuff
    else:
        get_dataset_fn = get_ADE
    train_loader = get_dataset_fn(
        is_train=True,
        img_size=resolution,
        augmentation_args=augmentation_args,
        batch_size=batch_size,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        world_size=world_size,
        rank=rank,
        use_multi_epochs_loader=use_multi_epochs_loader,
        epoch=start_epoch,
        seed=global_seed,
        copy_data=copy_data,
        protocol_args=protocol_args,
    )
    val_loader = get_dataset_fn(
        is_train=False,
        img_size=resolution,
        augmentation_args=augmentation_args,
        batch_size=1 if protocol == "mmseg" else batch_size,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        world_size=world_size,
        rank=rank,
        use_multi_epochs_loader=use_multi_epochs_loader,
        copy_data=copy_data,
        protocol_args=protocol_args,
    )
    ipe = len(train_loader)
    logger.info(f"Dataloader created... iterations per epoch: {ipe}")

    # Build optimizer with layer-wise lr decay (lrd)
    param_groups = lr_decay.param_groups_lrd(
        encoder,
        weight_decay=classifiers_kwargs[0]["wd_ref"],
        layer_decay=lr_layer_decay,
        verbose=True,
    )
    for classifier, ckwargs in zip(classifiers, classifiers_kwargs):
        param_groups += lr_decay.param_groups_lrd(
            classifier, weight_decay=ckwargs["wd_ref"], layer_decay=1.0, verbose=True
        )

    lr_start = float(classifiers_kwargs[0]["lr_start"]) * total_batch_size / lr_base_bs
    optimizer = torch.optim.AdamW(param_groups, lr=lr_start)
    optimizers = [optimizer]

    schedulers = []
    wd_schedulers = []
    scalers = [] if use_grad_scaler else None
    for ckwargs in classifiers_kwargs:
        T_max = int(float(ckwargs["ipe_scale"]) * num_epochs * ipe)
        warmup_steps = float(ckwargs["warmup"]) * ipe
        lr_start = float(ckwargs["lr_start"]) * total_batch_size / lr_base_bs
        lr_ref = float(ckwargs["lr_ref"]) * total_batch_size / lr_base_bs
        lr_final = float(ckwargs["lr_final"]) * total_batch_size / lr_base_bs
        schedulers.append(
            WarmupCosineSchedule(
                optimizer, T_max=T_max, warmup_steps=warmup_steps, lr_start=lr_start, lr_ref=lr_ref, lr_final=lr_final
            )
        )
        wd_schedulers.append(
            CosineWDSchedule(
                optimizer, T_max=T_max, wd_ref=float(ckwargs["wd_ref"]), wd_final=float(ckwargs["wd_final"])
            )
        )
        if use_grad_scaler:
            scalers.append(torch.amp.GradScaler("cuda"))

    criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_CLASS_INDEX)

    # -- make csv_logger
    if rank == 0:
        csv_logger = CSVLogger(log_file, ("%d", "epoch"), ("%.5f", "train"), ("%.5f", "val"))

    # -- load training checkpoint
    wandb_run_id = None
    if load_model:
        encoder, classifiers, optimizers, scalers, start_epoch, wandb_run_id = load_checkpoint(
            encoder=encoder,
            classifiers=classifiers,
            opt=optimizers,
            scalers=scalers,
            frozen_encoder=False,
            checkpoint=checkpoint,
        )
        # Checkpoints from before the 2026-12-05 final-norm fix were trained with the norm in place for some
        # third-party wrappers; keep it so resumed training / re-evaluation sees the same features.
        norm_honoured = not keep_final_norm_for_legacy_checkpoint(encoder, checkpoint)
        for _ in range(start_epoch * ipe):
            [s.step() for s in schedulers]
            [wds.step() for wds in wd_schedulers]

    # Use DDP
    # Sentinel files detect NCCL abort (SIGABRT) during DDP init.
    from src.slurm_node_tracker import ddp_init_sentinel

    with ddp_init_sentinel():
        encoder_ddp = DistributedDataParallel(encoder, static_graph=True, bucket_cap_mb=100)
        classifiers_ddp = [
            DistributedDataParallel(classifier, static_graph=True, bucket_cap_mb=100) for classifier in classifiers
        ]

    # -- make wandb logger
    if use_wandb:
        import wandb

        wandb_run_name = f"{eval_tag}__" + os.path.basename(pretrain_folder.strip("/"))
        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "semantic_segmentation", "semantic_segmentation_finetune", "finetune"]
        if eval_tag:
            tags.append(eval_tag[:64])

        extra_config = {"slurm_cluster": os.environ.get("SLURM_CLUSTER_NAME", "")}
        if pretraining_info is not None:
            if "run_id" in pretraining_info:
                extra_config["pretrain_id"] = pretraining_info["run_id"]
            if "epoch" in pretraining_info:
                extra_config["pretrain_epoch"] = pretraining_info["epoch"]
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, **extra_config),
            "dir": folder,
            "job_type": "finetune",
            "tags": tags,
            "settings": wandb.Settings(init_timeout=120),
        }
        if start_epoch == 0:
            wandb_args["resume"] = "never"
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
        log_gpu_diagnostics()

    def save_checkpoint(epoch):
        all_classifier_dicts = [c.state_dict() for c in classifiers]
        all_opt_dicts = [o.state_dict() for o in optimizers]

        save_dict = {
            FINAL_NORM_MARKER: norm_honoured,
            "encoder": encoder.state_dict(),
            "classifiers": all_classifier_dicts,
            "opt": all_opt_dicts,
            "scaler": None if scalers is None else [s.state_dict() for s in scalers],
            "epoch": epoch,
            "batch_size": batch_size,
            "world_size": world_size,
            "config": args_eval,
            "run_id": wandb_run_id,
        }
        if rank == 0:
            safe_torch_save(save_dict, latest_path)

    # TRAIN LOOP
    for epoch in range(start_epoch, num_epochs):
        # Initialize epoch timer
        t_start_epoch = time.time()

        logger.info("Epoch %d" % (epoch + 1))
        # -- update distributed-data-loader epoch
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        # -- seed each GPU worker's RNG with a seed based on the epoch number
        #    to ensure stability in augmentations even in the event of preemption
        random.seed(global_seed + rank + epoch * world_size)
        np.random.seed(global_seed + rank + epoch * world_size)
        torch.manual_seed(global_seed + rank + epoch * world_size)

        wandb_prefix = "SemSegFinetune"
        train_acc, _, total_batches = run_one_epoch(
            device=device,
            training=True,
            encoder=encoder_ddp,
            classifiers=classifiers_ddp,
            scalers=scalers,
            optimizers=optimizers,
            schedulers=schedulers,
            wd_schedulers=wd_schedulers,
            data_loader=train_loader,
            amp_dtype=amp_dtype,
            finetuning=True,
            criterion=criterion,
            use_grad_clipping=use_grad_clipping,
            epoch=epoch,
            num_epochs=num_epochs,
            num_class=num_classes,
            use_wandb=use_wandb,
            wandb_prefix=wandb_prefix,
            classifiers_kwargs=classifiers_kwargs,
            encoder_resolution=encoder_resolution,
        )

        val_acc, val_iou_score, _ = run_one_epoch(
            device=device,
            training=False,
            encoder=encoder_ddp,
            classifiers=classifiers_ddp,
            scalers=scalers,
            optimizers=optimizers,
            schedulers=schedulers,
            wd_schedulers=wd_schedulers,
            data_loader=val_loader,
            amp_dtype=amp_dtype,
            finetuning=True,
            criterion=criterion,
            epoch=epoch,
            num_epochs=num_epochs,
            num_class=num_classes,
            use_wandb=use_wandb,
            total_batches=total_batches,
            wandb_prefix=wandb_prefix,
            classifiers_kwargs=classifiers_kwargs,
            encoder_resolution=encoder_resolution,
            slide_cfg=slide_cfg,
        )

        logger.info(
            "[%5d] train: %.3f%% test: %.3f%% test IoU: %.3f%%" % (epoch + 1, train_acc, val_acc, val_iou_score)
        )
        if rank == 0:
            csv_logger.log(epoch + 1, train_acc, val_acc)
        save_checkpoint(epoch + 1)

        if epoch + 1 < num_epochs and timeout is not None:
            logger.info("Checking whether there is enough time for another epoch...")
            for h in logger.handlers:
                h.flush()
            # If this isn't the last epoch, check to see if we have time to do another epoch
            # Time elapsed since the start of the epoch
            time_epoch = time.time() - t_start_epoch
            # Time elapsed since the job was launched
            time_elapsed = time.time() - _GLOBAL_T0 + 5
            # timeout is in minutes, so we have to convert it to seconds
            time_remaining = (timeout - 2) * 60 - time_elapsed
            if time_epoch * 1.05 > time_remaining:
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
                    logger.info("Waiting for job to be requeued.")
                for h in logger.handlers:
                    h.flush()
                time.sleep(120)  # wait for the job to be requeued

    # If training was already complete when we loaded the checkpoint, run a
    # final validation pass so that corrected metrics get logged to wandb.
    if start_epoch >= num_epochs:
        logger.info("Training already complete. Running final validation to update metrics...")
        wandb_prefix = "SemSegFinetune"
        total_batches = num_epochs * ipe
        val_acc, val_iou_score, _ = run_one_epoch(
            device=device,
            training=False,
            encoder=encoder_ddp,
            classifiers=classifiers_ddp,
            scalers=scalers,
            optimizers=optimizers,
            schedulers=schedulers,
            wd_schedulers=wd_schedulers,
            data_loader=val_loader,
            amp_dtype=amp_dtype,
            finetuning=True,
            criterion=criterion,
            epoch=num_epochs - 1,
            num_epochs=num_epochs,
            num_class=num_classes,
            use_wandb=use_wandb,
            total_batches=total_batches,
            wandb_prefix=wandb_prefix,
            classifiers_kwargs=classifiers_kwargs,
            encoder_resolution=encoder_resolution,
            slide_cfg=slide_cfg,
        )
        logger.info("[final] test: %.3f%% test IoU: %.3f%%" % (val_acc, val_iou_score))

    # Everything done; finish up
    if use_wandb:
        wandb.finish(exit_code=0)


def run_one_epoch(
    device,
    training,
    encoder,
    classifiers,
    scalers,
    optimizers,
    schedulers,
    wd_schedulers,
    data_loader,
    amp_dtype,
    finetuning,
    criterion=None,
    use_grad_clipping=False,
    epoch=None,
    num_epochs=None,
    num_class=150,
    use_wandb=False,
    total_batches=None,
    wandb_prefix="SemSeg",
    classifiers_kwargs=None,
    encoder_resolution=None,
    slide_cfg=None,
):
    if not training and slide_cfg is not None:
        # data.protocol == "mmseg": sliding-window inference, IoU at the original label resolution
        return run_slide_val(
            device=device,
            encoder=encoder,
            classifiers=classifiers,
            data_loader=data_loader,
            amp_dtype=amp_dtype,
            criterion=criterion,
            epoch=epoch,
            num_epochs=num_epochs,
            num_class=num_class,
            use_wandb=use_wandb,
            total_batches=total_batches,
            wandb_prefix=wandb_prefix,
            classifiers_kwargs=classifiers_kwargs,
            slide_cfg=slide_cfg,
        )
    if use_wandb:
        if epoch is None:
            raise ValueError("Epoch must be provided when logging with wandb.")
        if classifiers_kwargs is None:
            raise ValueError("classifiers_kwargs must be provided when logging with wandb.")

        import wandb

        ipe = len(data_loader)

    if amp_dtype is None:
        amp_dtype = torch.float32
        use_amp = False
    else:
        use_amp = True

    encoder.train(mode=training and finetuning)
    for c in classifiers:
        c.train(mode=training)

    patch_size = None
    if hasattr(encoder, "patch_size"):
        patch_size = encoder.patch_size
    elif hasattr(encoder, "module") and hasattr(encoder.module, "patch_size"):
        patch_size = encoder.module.patch_size
    else:
        raise ValueError("Encoder does not have attribute 'patch_size'.")

    if criterion is None:
        criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_CLASS_INDEX)

    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    log_freq = 20
    partition = "train" if training else "val"
    top1_meters = [AverageMeter() for _ in classifiers]
    loss_meters = [AverageMeter() for _ in classifiers]
    iou_meters = [AverageMeter() for _ in classifiers]
    # For validation, track total samples to handle DDP padding correctly
    if not training:
        dataset_length = len(data_loader.dataset)
        running_total_samples = 0
    time_meter = AverageMeter()
    time_data = AverageMeter()
    time_enc_meter = AverageMeter()
    time_clf_meter = AverageMeter()
    time_backward_meter = AverageMeter()
    epoch_samples_seen = 0

    # Tracking mask predictions and labels for IoU calculation
    total_labelled = torch.tensor(0, dtype=torch.long, device="cpu")
    total_correct = torch.zeros(len(classifiers), dtype=torch.long, device="cpu")
    total_intersection = [torch.zeros(num_class, dtype=torch.float32, device="cpu") for _ in classifiers]
    total_union = [torch.zeros(num_class, dtype=torch.float32, device="cpu") for _ in classifiers]

    encoder_kwargs = {}
    if hasattr(encoder, "module") and hasattr(encoder.module, "reg_tokens") or hasattr(encoder, "reg_tokens"):
        encoder_kwargs["remove_reg_tokens"] = False

    inv_normalize = torchvision.transforms.Normalize(
        mean=[-m / s for m, s in zip(DEFAULT_NORMALIZATION[0], DEFAULT_NORMALIZATION[1])],
        std=[1 / s for s in DEFAULT_NORMALIZATION[1]],
    )

    # Initialize batch timer
    t_start_epoch = t_end_batch = time.time()

    for itr, data in enumerate(data_loader):

        imgs_cpu, labels_cpu = data[0], data[1]

        if itr == 0:
            logger.info(f"imgs input shape...........: {imgs_cpu.shape}")
            logger.info(f"targets shape..............: {labels_cpu.shape}")
        # Measure time taken to load the batch
        etime_data = time.time() - t_end_batch
        time_data.update(etime_data)

        if training:
            [s.step() for s in schedulers]
            [wds.step() for wds in wd_schedulers]

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            imgs, labels = imgs_cpu.to(device, non_blocking=True), labels_cpu.to(device, non_blocking=True)

            H_ori, W_ori = imgs.size(2), imgs.size(3)
            if encoder_resolution is not None and encoder_resolution != H_ori:
                imgs = F.interpolate(imgs, size=(encoder_resolution, encoder_resolution), mode="bilinear")
            imgs = segmentation.padding(imgs, patch_size)
            H, W = imgs.size(2), imgs.size(3)

            with nullcontext() if training and finetuning else torch.no_grad():
                start = torch.cuda.Event(enable_timing=True)
                encoder_end = torch.cuda.Event(enable_timing=True)
                classifier_end = torch.cuda.Event(enable_timing=True)
                start.record()
                features = encoder(imgs, **encoder_kwargs)
                encoder_end.record()
                torch.cuda.synchronize()
                if itr == 0:
                    logger.info(f"encoder output shape.......: {features.shape}")

            with nullcontext() if training else torch.no_grad():
                masks = [c(features, (H, W)) for c in classifiers]
                native_masks = masks  # head-resolution logits, for heads trained on native-resolution soft targets
                if encoder_resolution is not None and encoder_resolution != H_ori:
                    # Upsample directly to eval resolution (encoder_resolution is
                    # divisible by patch_size, so no padding was added)
                    logits = [segmentation.upsample_bilinear(m, (H_ori, W_ori)) for m in masks]
                else:
                    # Standard: upsample to padded encoder size, then crop padding
                    masks = [segmentation.upsample_bilinear(m, (H, W)) for m in masks]
                    logits = [segmentation.unpadding(m, (H_ori, W_ori)) for m in masks]
                if itr == 0:
                    logger.info(f"classifiers[0] output shape.: {logits[0].shape}")

        # classifier kwarg target_mode: "full" (default) trains on the bilinearly upsampled logits against the hard
        # full-resolution labels; "coarse" / "native" train on the head's own-resolution logits against area-averaged
        # soft targets (segmentation.native_target_loss). Validation and the metrics below always use `logits`.
        target_modes = [(k or {}).get("target_mode", "full") for k in (classifiers_kwargs or [None] * len(logits))]
        if training and any(m != "full" for m in target_modes):
            if (H, W) != (H_ori, W_ori) or (encoder_resolution is not None and encoder_resolution != H_ori):
                raise ValueError(
                    "target_mode coarse/native needs crops divisible by the patch size, at the encoder size"
                )
        losses = [
            (
                criterion(o, labels)
                if (m == "full" or not training)
                else segmentation.native_target_loss(nm, labels, m, patch_size, num_class, IGNORE_CLASS_INDEX)
            )
            for o, nm, m in zip(logits, native_masks, target_modes)
        ]
        # Training metrics (pixel accuracy, IoU, loss meters) are only for logging, and with many heads the full-
        # resolution argmax / confusion matrices / GPU syncs cost a large share of each step. Compute them on the
        # logged steps only (every log_freq-th step and the last); epoch-level train metrics are then estimated
        # from that subsample. Validation always uses every sample.
        compute_metrics = (not training) or (itr % log_freq == 0) or (itr == len(data_loader) - 1)
        with torch.no_grad():
            if not compute_metrics:
                top1_accs = iou_scores = None
            # Get predictions for each classifier
            preds_list = [o.argmax(dim=1) for o in logits] if compute_metrics else None

            if not compute_metrics:
                pass
            elif training:
                # For training: use the original per-batch accuracy with AllReduce
                valid_mask = labels != IGNORE_CLASS_INDEX
                top1_accs = []
                for pred in preds_list:
                    correct = pred.eq(labels) & valid_mask
                    denominator = valid_mask.sum()
                    if denominator > 0:
                        acc = 100.0 * correct.sum() / denominator
                    else:
                        acc = torch.tensor(0.0, device=device)
                    top1_accs.append(acc)
                top1_accs = [float(AllReduce.apply(t)) for t in top1_accs]

                # Compute and update IoU metrics
                is_labelled = (labels >= 0) & (labels < num_class)
                n_labelled = is_labelled.sum()
                dist.reduce(n_labelled, dst=0, async_op=True)
                one_t = torch.tensor(1, device=n_labelled.device)
                iou_scores = []
                for i, pred in enumerate(preds_list):
                    n_correct = ((pred == labels) & is_labelled).sum()
                    h = dist.reduce(n_correct, dst=0, async_op=True)
                    valid_preds = pred[is_labelled].long()
                    valid_labels = labels[is_labelled].long()
                    if valid_preds.numel() > 0:
                        cm_index = valid_labels * num_class + valid_preds
                        cm = torch.bincount(cm_index, minlength=num_class * num_class).reshape(num_class, num_class)
                        area_inter = cm.diag().float()
                        area_union = cm.sum(dim=0).float() + cm.sum(dim=1).float() - area_inter
                    else:
                        area_inter = torch.zeros(num_class, dtype=torch.float32, device=pred.device)
                        area_union = torch.zeros(num_class, dtype=torch.float32, device=pred.device)
                    dist.reduce(area_inter, dst=0)
                    dist.reduce(area_union, dst=0)
                    h.wait()
                    total_correct[i] += n_correct.cpu()
                    total_intersection[i] += area_inter.cpu()
                    total_union[i] += area_union.cpu()

                    iou_score = (area_inter / torch.max(one_t, area_union)).mean() * 100.0
                    iou_scores.append(iou_score)

                total_labelled += n_labelled.cpu()
            else:
                # For validation: gather predictions and labels to handle DDP padding
                preds = torch.stack(preds_list, dim=0)  # (num_classifiers, batch_size, H, W)
                if world_size == 1:
                    all_preds = preds
                    all_labels = labels
                else:
                    # Gather predictions and labels from all ranks
                    all_preds = concat_all_gather(preds, dim=1)
                    all_labels = concat_all_gather(labels)

                # Determine how many samples are real (not padding) in this batch
                real_samples = min(all_labels.shape[0], dataset_length - running_total_samples)
                all_preds = trim_distributed_sampler_padding(all_preds, real_samples, world_size, dim=1)
                all_labels = trim_distributed_sampler_padding(all_labels, real_samples, world_size)
                running_total_samples += real_samples

                # Calculate accuracy on real samples only
                valid_mask = all_labels != IGNORE_CLASS_INDEX
                top1_accs = []
                for pred in all_preds:
                    correct = pred.eq(all_labels) & valid_mask
                    denominator = valid_mask.sum()
                    if denominator > 0:
                        acc = 100.0 * correct.sum() / denominator
                    else:
                        acc = torch.tensor(0.0, device=device)
                    top1_accs.append(float(acc))

                # Compute and update IoU metrics on real samples only
                is_labelled = (all_labels >= 0) & (all_labels < num_class)
                n_labelled = is_labelled.sum()
                one_t = torch.tensor(1, device=all_labels.device)
                iou_scores = []
                for i, pred in enumerate(all_preds):
                    n_correct = ((pred == all_labels) & is_labelled).sum()
                    valid_preds = pred[is_labelled].long()
                    valid_labels = all_labels[is_labelled].long()
                    if valid_preds.numel() > 0:
                        cm_index = valid_labels * num_class + valid_preds
                        cm = torch.bincount(cm_index, minlength=num_class * num_class).reshape(num_class, num_class)
                        area_inter = cm.diag().float()
                        area_union = cm.sum(dim=0).float() + cm.sum(dim=1).float() - area_inter
                    else:
                        area_inter = torch.zeros(num_class, dtype=torch.float32, device=pred.device)
                        area_union = torch.zeros(num_class, dtype=torch.float32, device=pred.device)

                    total_correct[i] += n_correct.cpu()
                    total_intersection[i] += area_inter.cpu()
                    total_union[i] += area_union.cpu()

                    iou_score = (area_inter / torch.max(one_t, area_union)).mean() * 100.0
                    iou_scores.append(iou_score)

                total_labelled += n_labelled.cpu()

        if compute_metrics:
            for t1m, t1a in zip(top1_meters, top1_accs):
                t1m.update(t1a)
            for lm, lv in zip(loss_meters, losses):
                lm.update(float(lv))
            for ioum, iou in zip(iou_meters, iou_scores):
                ioum.update(float(iou))

        classifier_end.record()
        torch.cuda.synchronize()
        etime_enc = start.elapsed_time(encoder_end)
        etime_clf = encoder_end.elapsed_time(classifier_end)

        if training:
            if use_grad_clipping:
                if finetuning:
                    torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
                [torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0) for classifier in classifiers]
            backward_end = torch.cuda.Event(enable_timing=True)
            if scalers is not None:
                [s.scale(l).backward() for s, l in zip(scalers, losses)]
                [s.step(o) for s, o in zip(scalers, optimizers)]
                [s.update() for s in scalers]
            else:
                [loss.backward() for loss in losses]
                [o.step() for o in optimizers]
            [o.zero_grad() for o in optimizers]
            backward_end.record()
            torch.cuda.synchronize()
            time_backward_meter.update(encoder_end.elapsed_time(backward_end))
            etime = start.elapsed_time(backward_end)
        else:
            etime = start.elapsed_time(classifier_end)

        time_meter.update(etime)
        time_enc_meter.update(etime_enc)
        time_clf_meter.update(etime_clf)
        epoch_samples_seen += len(imgs) * world_size

        # -- Logging
        if (itr % log_freq == 0) or itr == len(data_loader) - 1:
            _agg_top1 = np.array([t1m.avg for t1m in top1_meters])
            _agg_loss = np.array([lm.avg for lm in loss_meters])
            _agg_iou = np.array([ioum.avg for ioum in iou_meters])
            logger.info(
                "["
                + (f"{epoch + 1}/{num_epochs}, " if epoch is not None else "")
                + f"{itr + 1:5d}/{len(data_loader):5d}]"
                + f" top1: {_agg_top1.max():7.3f} [{_agg_top1.mean():7.3f}, {_agg_top1.min():7.3f}]"
                + f" iou: {_agg_iou.max():7.3f} [{_agg_iou.mean():7.3f}, {_agg_iou.min():7.3f}]"
                + f" loss: {_agg_loss.min():.3f} [{_agg_loss.mean():.3f}, {_agg_loss.max():.3f}]"
                + f" [mem: {torch.cuda.max_memory_allocated() / 1024.**2:.2e} MB]"
                + f" [lr[0][0]: {optimizers[0].param_groups[0]['lr']:.2e}"
                + f" lr[0][-1]: {optimizers[0].param_groups[-1]['lr']:.2e}]"
                + f" [wd[0][0]: {optimizers[0].param_groups[0]['weight_decay']:.2e}]"
            )
            if use_wandb and training:
                # Epoch progress interpolates smoothly between epochs
                epoch_progress = epoch + (itr + 1) / ipe
                # Throughput is the number of samples processed per second
                batch_size_all = len(imgs) * world_size
                throughput = batch_size_all / (time.time() - t_end_batch)
                total_batches = epoch * ipe + itr + 1
                n_samples_seen = epoch * ipe * batch_size_all + epoch_samples_seen
                # Record the stats
                log_dict = {
                    f"{wandb_prefix}/stepwise/{partition}/epoch": epoch,
                    f"{wandb_prefix}/stepwise/{partition}/epoch_progress": epoch_progress,
                    f"{wandb_prefix}/stepwise/{partition}/n_samples_seen": n_samples_seen,
                    f"{wandb_prefix}/stepwise/{partition}/throughput": throughput,
                    f"{wandb_prefix}/stepwise/{partition}/duration/dataloader": etime_data,
                    f"{wandb_prefix}/stepwise/{partition}/duration/model": etime / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/encoder": etime_enc / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/classifier": etime_clf / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/backward": time_backward_meter.val / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/overall": time.time() - t_end_batch,
                }
                for ckwargs, t1m, lm, ioum, opt in zip(
                    classifiers_kwargs, top1_meters, loss_meters, iou_meters, optimizers
                ):
                    lr = max(pg["lr"] for pg in opt.param_groups)
                    wd = opt.param_groups[0]["weight_decay"]
                    maybe_code = "" if len(classifiers_kwargs) == 1 else f"/{ckwargs['classifier_code']}"
                    log_dict[f"{wandb_prefix}/stepwise/{partition}{maybe_code}/lr"] = lr
                    log_dict[f"{wandb_prefix}/stepwise/{partition}{maybe_code}/wd"] = wd
                    log_dict[f"{wandb_prefix}/stepwise/{partition}{maybe_code}/loss"] = lm.val
                    log_dict[f"{wandb_prefix}/stepwise/{partition}{maybe_code}/top1"] = t1m.val
                    log_dict[f"{wandb_prefix}/stepwise/{partition}{maybe_code}/iou"] = ioum.val
                if itr <= log_freq:
                    try:
                        grid = torchvision.utils.make_grid(imgs_cpu[:8], normalize=True)
                        log_dict[f"{wandb_prefix}/stepwise/{partition}/stimuli"] = wandb.Image(
                            grid.permute(1, 2, 0).numpy()
                        )
                    except OSError:
                        logger.warning("Failed to create wandb.Image (disk full?), skipping stimuli logging")
                # Hardware diagnostics (GPU clock/power/PCIe, CPU freq)
                from src.utils.diagnostics import collect_hardware_metrics

                for _k, _v in collect_hardware_metrics().items():
                    log_dict[f"{wandb_prefix}/stepwise/{_k}"] = _v
                # Send to wandb
                wandb.log(log_dict, step=total_batches)

            # Visualize some segmentation examples
            if use_wandb and ((training and itr <= log_freq) or itr == 0):
                try:
                    visuals = []
                    num_vis = 8  # Log 8 examples

                    # Get data
                    vis_imgs = imgs_cpu[:num_vis]
                    vis_labels = labels_cpu[:num_vis].numpy()
                    vis_preds = logits[0][:num_vis].argmax(dim=1).detach().cpu().numpy()

                    for i in range(len(vis_imgs)):
                        # Un-normalize
                        img_tensor = inv_normalize(vis_imgs[i])
                        img_np = img_tensor.permute(1, 2, 0).numpy()
                        img_np = np.clip(img_np, 0, 1)
                        img_np = (img_np * 255).astype(np.uint8)
                        # Create mask dict
                        masks_dict = {
                            "ground_truth": {"mask_data": vis_labels[i], "class_labels": ADE20K_CLASSES},
                            "prediction": {"mask_data": vis_preds[i], "class_labels": ADE20K_CLASSES},
                        }
                        caption = f"{partition}_iter_{itr}"
                        visuals.append(wandb.Image(img_np, masks=masks_dict, caption=caption))

                    # Send to wandb
                    wandb.log({f"{wandb_prefix}/stepwise/{partition}/segments": visuals}, step=total_batches)
                except OSError:
                    logger.warning("Failed to create wandb.Image (disk full?), skipping segmentation visuals")

        # Record the time when we finished this batch
        t_end_batch = time.time()

    # Overall IoU calculation for the epoch
    pixaccs = []
    iou_scores = []
    iou_excl0_scores = []
    one_t = torch.tensor(1, dtype=torch.long, device=total_labelled.device)
    for i in range(len(classifiers)):
        pixacc = 100.0 * total_correct[i].float() / torch.max(one_t, total_labelled).float()
        pixaccs.append(pixacc)
        per_class_iou = total_intersection[i].float() / torch.max(one_t, total_union[i]).float()
        iou_scores.append(per_class_iou.mean() * 100.0)
        # mIoU over classes 1..num_class-1, still divided by num_class. This is the
        # quantity that was reported before the histc(min=1) fix, which excluded
        # class 0 because the ignored-pixel mask was applied multiplicatively and
        # so mapped class-0 predictions onto the masked-out value. Logged next to
        # the corrected mIoU so that runs evaluated now stay directly comparable
        # with numbers obtained from earlier runs, whose checkpoints are gone and
        # which therefore cannot be re-scored.
        iou_excl0_scores.append(per_class_iou[1:].sum() / num_class * 100.0)

    best_iou_score = max(iou_scores)

    if use_wandb:
        # Throughput is the number of samples processed per second
        batch_size_all = len(imgs) * world_size
        throughput = epoch_samples_seen / (time.time() - t_start_epoch)
        if training:
            total_batches = epoch * ipe + itr + 1
            n_samples_seen = epoch * ipe * batch_size_all + epoch_samples_seen
        # Record the stats
        log_dict = {
            f"{wandb_prefix}/epochwise/epoch": epoch,
            f"{wandb_prefix}/epochwise/{partition}/throughput": throughput,
            f"{wandb_prefix}/epochwise/{partition}/duration/dataloader": time_data.sum,
            f"{wandb_prefix}/epochwise/{partition}/duration/model": time_meter.sum / 1000,
            f"{wandb_prefix}/epochwise/{partition}/duration/encoder": time_enc_meter.sum / 1000,
            f"{wandb_prefix}/epochwise/{partition}/duration/classifier": time_clf_meter.sum / 1000,
            f"{wandb_prefix}/epochwise/{partition}/duration/overall": time.time() - t_start_epoch,
        }
        log_dict.update(
            _epochwise_head_metrics(
                classifiers_kwargs,
                [t1m.avg for t1m in top1_meters],
                [lm.avg for lm in loss_meters],
                pixaccs,
                iou_scores,
                iou_excl0_scores,
                wandb_prefix,
                partition,
            )
        )
        if training:
            log_dict[f"{wandb_prefix}/stepwise/{partition}/epoch"] = epoch
            log_dict[f"{wandb_prefix}/stepwise/{partition}/epoch_progress"] = epoch + 1
            log_dict[f"{wandb_prefix}/stepwise/{partition}/n_samples_seen"] = n_samples_seen
            log_dict[f"{wandb_prefix}/epochwise/{partition}/n_samples_seen"] = n_samples_seen
            log_dict[f"{wandb_prefix}/epochwise/{partition}/duration/backward"] = time_backward_meter.sum / 1000
        # Send to wandb
        wandb.log(log_dict, step=total_batches)

    _agg_top1 = np.array([t1m.avg for t1m in top1_meters])
    return _agg_top1.max(), best_iou_score, total_batches


@torch.no_grad()
def run_slide_val(
    device,
    encoder,
    classifiers,
    data_loader,
    amp_dtype,
    criterion=None,
    epoch=None,
    num_epochs=None,
    num_class=150,
    use_wandb=False,
    total_batches=None,
    wandb_prefix="SemSeg",
    classifiers_kwargs=None,
    slide_cfg=None,
):
    """Validation with mmseg's sliding-window protocol (see ``mmseg_protocol``).

    ``data_loader`` yields one image per step: the image resized to the eval scale and its label at the ORIGINAL
    resolution. Every head shares one encoder pass per window batch; overlapping window logits are averaged, resized to
    the label size, and the per-class intersection / union, pixel accuracy and summed CE loss are tallied there and
    all-reduced at the end. Logs the same epochwise keys as ``run_one_epoch``.
    """
    crop, stride = int(slide_cfg["crop"]), int(slide_cfg["stride"])
    max_windows = int(slide_cfg.get("max_windows_per_batch", 64))
    use_amp = amp_dtype is not None
    encoder.eval()
    for c in classifiers:
        c.eval()
    enc = encoder.module if hasattr(encoder, "module") else encoder
    patch_size = enc.patch_size
    if crop % patch_size:
        raise ValueError(f"slide crop {crop} must be a multiple of the patch size {patch_size}")
    encoder_kwargs = {}
    if hasattr(enc, "reg_tokens"):
        encoder_kwargs["remove_reg_tokens"] = False
    if criterion is None:
        criterion = torch.nn.CrossEntropyLoss(ignore_index=IGNORE_CLASS_INDEX)
    ignore_index = getattr(criterion, "ignore_index", IGNORE_CLASS_INDEX)

    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    dataset_length = len(data_loader.dataset)
    if getattr(data_loader, "batch_size", 1) != 1:
        raise ValueError("data.protocol 'mmseg' evaluates one (variable-size) image per step: use val batch_size 1")
    n_heads = len(classifiers)
    inter = torch.zeros(n_heads, num_class, dtype=torch.float64, device=device)
    union = torch.zeros(n_heads, num_class, dtype=torch.float64, device=device)
    correct = torch.zeros(n_heads, dtype=torch.float64, device=device)
    loss_sum = torch.zeros(n_heads, dtype=torch.float64, device=device)
    labelled = torch.zeros((), dtype=torch.float64, device=device)

    def logits_fn(crops):
        h, w = crops.shape[-2:]
        if h < crop or w < crop:  # a side shorter than the window: pad (bottom/right, mean colour = 0 after norm)
            crops = F.pad(crops, (0, crop - w, 0, crop - h))
        with torch.amp.autocast("cuda", dtype=amp_dtype or torch.float32, enabled=use_amp):
            feats = encoder(crops, **encoder_kwargs)
            outs = [c(feats, (crop, crop)) for c in classifiers]
        return [F.interpolate(o.float().contiguous(), size=(crop, crop), mode="bilinear")[:, :, :h, :w] for o in outs]

    t0 = time.time()
    for itr, data in enumerate(data_loader):
        img, label = data[0].to(device, non_blocking=True), data[1].to(device, non_blocking=True).long()
        if itr == 0:
            logger.info(
                f"slide val: image {tuple(img.shape)}, label {tuple(label.shape)}, crop {crop}, stride {stride}"
            )
        is_real = itr * world_size + rank < dataset_length  # DistributedSampler pads the last round with repeats
        seg_logits = mmseg_protocol.slide_inference(img, logits_fn, num_class, crop, stride, max_windows)
        if not is_real:
            continue
        valid = (label >= 0) & (label < num_class)
        labelled += valid.sum()
        lab = label[valid]
        for i, logits in enumerate(seg_logits):
            logits = mmseg_protocol.resize_logits_to_label(logits, label.shape[-2:])
            loss_sum[i] += F.cross_entropy(logits, label, ignore_index=ignore_index, reduction="sum")
            pred = logits.argmax(dim=1)[valid]
            correct[i] += (pred == lab).sum()
            cm = torch.bincount(lab * num_class + pred, minlength=num_class * num_class).reshape(num_class, num_class)
            area_inter = cm.diag().double()
            inter[i] += area_inter
            union[i] += cm.sum(dim=0).double() + cm.sum(dim=1).double() - area_inter
        if itr % 100 == 0:
            logger.info(f"[slide val {itr + 1:5d}/{len(data_loader):5d}] {time.time() - t0:.0f}s")
    if world_size > 1:
        for t in (inter, union, correct, loss_sum, labelled):
            torch.distributed.all_reduce(t)

    denom = labelled.clamp(min=1)
    pixaccs = [float(100.0 * correct[i] / denom) for i in range(n_heads)]
    losses = [float(loss_sum[i] / denom) for i in range(n_heads)]
    per_class = inter / union.clamp(min=1)
    ious = [float(per_class[i].mean() * 100.0) for i in range(n_heads)]
    iou_excl0s = [float(per_class[i, 1:].sum() / num_class * 100.0) for i in range(n_heads)]
    logger.info(f"slide val done in {time.time() - t0:.0f}s: best iou {max(ious):.3f}, best pixacc {max(pixaccs):.3f}")
    if use_wandb:
        import wandb

        log_dict = {
            f"{wandb_prefix}/epochwise/epoch": epoch,
            f"{wandb_prefix}/epochwise/val/duration/overall": time.time() - t0,
        }
        # top1 (the per-batch pixel accuracy in run_one_epoch) is the dataset-level pixel accuracy here
        log_dict.update(
            _epochwise_head_metrics(classifiers_kwargs, pixaccs, losses, pixaccs, ious, iou_excl0s, wandb_prefix, "val")
        )
        wandb.log(log_dict, step=total_batches)
    return max(pixaccs), max(ious), total_batches


def _epochwise_head_metrics(classifiers_kwargs, top1s, losses, pixaccs, ious, iou_excl0s, wandb_prefix, partition):
    """Per-head epochwise wandb metrics plus the ``best_{classifier_type}`` rollups (and the winning head's code)."""
    log_dict = {}
    best = {}  # metric -> clf_type -> (value, code)
    higher_is_better = {"top1": True, "loss": False, "pixacc": True, "iou": True, "iou_excl0": True}
    for ckwargs, top1, loss, pixacc, iou, iou_excl0 in zip(
        classifiers_kwargs, top1s, losses, pixaccs, ious, iou_excl0s
    ):
        maybe_code = "" if len(classifiers_kwargs) == 1 else f"/{ckwargs['classifier_code']}"
        values = {"top1": top1, "loss": loss, "pixacc": pixacc, "iou": iou, "iou_excl0": iou_excl0}
        for metric, value in values.items():
            log_dict[f"{wandb_prefix}/epochwise/{partition}{maybe_code}/{metric}"] = value
            by_type = best.setdefault(metric, {})
            cur = by_type.get(ckwargs["classifier_type"])
            better = cur is None or (value > cur[0] if higher_is_better[metric] else value < cur[0])
            if better:
                by_type[ckwargs["classifier_type"]] = (value, ckwargs["classifier_code"])
    for metric, by_type in best.items():
        for clf_type, (value, code) in by_type.items():
            log_dict[f"{wandb_prefix}/epochwise/{partition}/best_{clf_type}/{metric}"] = value
            log_dict[f"{wandb_prefix}/epochwise/{partition}/best_{clf_type}/{metric}_name"] = code
    return log_dict
