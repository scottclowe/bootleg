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
import torch.multiprocessing as mp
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
from evals._common.utils import resample_abs_pos_embed
from evals.image_classification_frozen.eval import (
    MCCosineWDSchedule,
    MCWarmupCosineLRSchedule,
)
from evals.semantic_segmentation_finetune import segmentation
from evals.semantic_segmentation_finetune.ade20k import IGNORE_CLASS_INDEX, get_ADE
from evals.semantic_segmentation_finetune.cityscapes import get_cityscapes
from evals.semantic_segmentation_finetune.cocostuff import get_cocostuff
from evals.semantic_segmentation_finetune.eval import run_one_epoch
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import init_distributed
from src.utils.logging import CSVLogger

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)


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
            f"Only ADE20k, Cityscapes, and COCOStuff datasets are supported for semantic segmentation probing, "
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
    use_grad_clipping = args_opt["use_grad_clipping"] = args_opt.get("use_grad_clipping", False)
    classifiers_kwargs = args_eval["classifiers"] = args_eval.get("classifiers", args_opt.get("multihead_kwargs"))
    # Optional MAE-style batch scaling: lr = lr_ref * total_batch_size / lr_base_bs. Without lr_base_bs the configured
    # LRs are used as given (the frozen probe's historical behaviour). Until 2026-12-05 lr_base_bs was silently
    # ignored here, so runs from configs that set it trained at the unscaled LRs.
    lr_base_bs = args_opt.get("lr_base_bs")
    lr_scale = 1.0 if lr_base_bs is None else total_batch_size / float(lr_base_bs)
    if lr_base_bs is not None:
        logger.info(f"Scaling classifier LRs by total_batch_size / lr_base_bs = {total_batch_size}/{lr_base_bs}")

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
    write_tag = "segprobe"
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
    # Put encoder in evaluation mode
    encoder.eval()
    # Ensure encoder is frozen
    for p in encoder.parameters():
        p.requires_grad = False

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
        target_mode = ckwargs.get("target_mode", "full")
        if target_mode not in segmentation.TARGET_MODES:
            raise ValueError(f"target_mode must be one of {segmentation.TARGET_MODES}, got {target_mode!r}")
        if target_mode != "full":
            classifier_code = f"{classifier_code}_t{target_mode}"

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

    print(f"Using {len(classifiers)} decoders with the following types:")
    print(classifiers)

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "semantic_segmentation_frozen/")
    # Optional logging.output_root (env vars expanded, e.g. "$SCRATCH/eval_outputs") mirrors that layout under another
    # filesystem, e.g. to keep probe checkpoints off a full project space. Ignored if a variable in it is unset, so one
    # config works on clusters that do and don't define it.
    output_root = args_logging.get("output_root")
    if output_root:
        expanded = os.path.expandvars(output_root)
        if "$" in expanded:
            logger.info(f"logging.output_root {output_root!r} has an unset variable; using the pretrain folder")
        else:
            folder = os.path.join(expanded, pretrain_folder.lstrip("/"), "semantic_segmentation_frozen/")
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

    # -- optimizers and schedulers
    optimizers, scalers, schedulers, wd_schedulers = init_opt(
        classifiers=classifiers,
        opt_kwargs=classifiers_kwargs,
        iterations_per_epoch=ipe,
        num_epochs=num_epochs,
        use_grad_scaler=use_grad_scaler,
        lr_scale=lr_scale,
    )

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
            frozen_encoder=True,
            checkpoint=checkpoint,
        )
        # Checkpoints from before the 2026-12-05 final-norm fix were trained with the norm in place for some
        # third-party wrappers; keep it so resumed training / re-evaluation sees the same features.
        norm_honoured = not keep_final_norm_for_legacy_checkpoint(encoder, checkpoint)
        for _ in range(start_epoch * ipe):
            [s.step() for s in schedulers]
            [wds.step() for wds in wd_schedulers]

    # Use DDP
    # Don't need to use DDP for encoder because it is frozen
    # Add DDP wrapper for all classifier heads
    # Sentinel files detect NCCL abort (SIGABRT) during DDP init.
    from src.slurm_node_tracker import ddp_init_sentinel

    with ddp_init_sentinel():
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
        tags = ["eval", "semantic_segmentation", "semantic_segmentation_frozen", "probe"]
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
            "job_type": "SemSegprobe",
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
            # The encoder is frozen and reloaded from its pretrained weights on resume, so it is not saved (it made each
            # ViT-L checkpoint ~1.2 GB larger). Older checkpoints that contain it still load.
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

        wandb_prefix = "SemSegProbe"
        train_acc, _, total_batches = run_one_epoch(
            device=device,
            training=True,
            encoder=encoder,
            classifiers=classifiers_ddp,
            scalers=scalers,
            optimizers=optimizers,
            schedulers=schedulers,
            wd_schedulers=wd_schedulers,
            data_loader=train_loader,
            amp_dtype=amp_dtype,
            finetuning=False,
            criterion=criterion,
            use_grad_clipping=use_grad_clipping,
            epoch=epoch,
            num_epochs=num_epochs,
            num_class=num_classes,
            use_wandb=use_wandb,
            wandb_prefix=wandb_prefix,
            classifiers_kwargs=classifiers_kwargs,
        )

        val_acc, val_iou_score, _ = run_one_epoch(
            device=device,
            training=False,
            encoder=encoder,
            classifiers=classifiers_ddp,
            scalers=scalers,
            optimizers=optimizers,
            schedulers=schedulers,
            wd_schedulers=wd_schedulers,
            data_loader=val_loader,
            amp_dtype=amp_dtype,
            finetuning=False,
            criterion=criterion,
            epoch=epoch,
            num_epochs=num_epochs,
            num_class=num_classes,
            use_wandb=use_wandb,
            total_batches=total_batches,
            wandb_prefix=wandb_prefix,
            classifiers_kwargs=classifiers_kwargs,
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
        wandb_prefix = "SemSegProbe"
        total_batches = num_epochs * ipe
        val_acc, val_iou_score, _ = run_one_epoch(
            device=device,
            training=False,
            encoder=encoder,
            classifiers=classifiers_ddp,
            scalers=scalers,
            optimizers=optimizers,
            schedulers=schedulers,
            wd_schedulers=wd_schedulers,
            data_loader=val_loader,
            amp_dtype=amp_dtype,
            finetuning=False,
            criterion=criterion,
            epoch=num_epochs - 1,
            num_epochs=num_epochs,
            num_class=num_classes,
            use_wandb=use_wandb,
            total_batches=total_batches,
            wandb_prefix=wandb_prefix,
            classifiers_kwargs=classifiers_kwargs,
            slide_cfg=slide_cfg,
        )
        logger.info("[final] test: %.3f%% test IoU: %.3f%%" % (val_acc, val_iou_score))

    # Everything done; finish up
    if use_wandb:
        wandb.finish(exit_code=0)


def init_opt(classifiers, iterations_per_epoch, opt_kwargs, num_epochs, use_grad_scaler=False, lr_scale=1.0):
    optimizers, schedulers, wd_schedulers, scalers = [], [], [], []
    if not use_grad_scaler:
        scalers = None
    for c, kwargs in zip(classifiers, opt_kwargs):
        param_groups = lr_decay.param_groups_lrd(c, weight_decay=kwargs["wd_ref"], layer_decay=1.0)
        for pg in param_groups:
            pg["mc_warmup_steps"] = int(float(kwargs.get("warmup")) * iterations_per_epoch)
            pg["mc_lr_start"] = float(kwargs.get("lr_start")) * lr_scale
            pg["mc_lr_ref"] = float(kwargs.get("lr_ref")) * lr_scale
            pg["mc_lr_final"] = float(kwargs.get("lr_final")) * lr_scale
            pg["mc_wd_ref"] = float(kwargs.get("wd_ref"))
            pg["mc_wd_final"] = float(kwargs.get("wd_final"))
        ipe_scale = float(kwargs.get("ipe_scale", 1.0))
        logger.info("Using AdamW")
        optimizers.append(torch.optim.AdamW(param_groups))
        schedulers.append(
            MCWarmupCosineLRSchedule(optimizers[-1], T_max=int(ipe_scale * num_epochs * iterations_per_epoch))
        )
        wd_schedulers.append(
            MCCosineWDSchedule(optimizers[-1], T_max=int(ipe_scale * num_epochs * iterations_per_epoch))
        )
        if use_grad_scaler:
            scalers.append(torch.amp.GradScaler("cuda"))
    return optimizers, scalers, schedulers, wd_schedulers
