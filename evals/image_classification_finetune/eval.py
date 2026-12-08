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
import math
import pprint
import random

import numpy as np
import torch
import torch.multiprocessing as mp
from timm.data.mixup import Mixup
from timm.loss import LabelSmoothingCrossEntropy, SoftTargetCrossEntropy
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
from evals.image_classification_frozen.eval import make_dataloader, run_one_epoch
from src.models.classifiers import make_classifier_head
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import init_distributed
from src.utils.logging import CSVLogger
from src.utils.schedulers import CosineWDSchedule, WarmupCosineSchedule

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)

DEFAULT_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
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
    eval_in_chans = args_pretrain.get("eval_in_chans", None)
    adapt_patch_embed = args_pretrain.get("adapt_patch_embed", None)
    pretrained_path = os.path.join(pretrain_folder, ckp_fname)

    # -- DATA
    args_data = args_eval["data"]
    num_workers = args_data["num_workers"]
    dataset_name = args_data["dataset_name"]
    num_classes = args_data["num_classes"]
    root_path = args_data["root_path"]
    image_folder = args_data.get("image_folder", None)
    resolution = args_data["resolution"] = args_data.get("resolution", args_data.get("crop_size", 224))
    crop_scale = args_data["crop_scale"] = args_data.get("crop_scale", (0.08, 1.0))
    auto_augment = args_data["auto_augment"] = args_data.get("auto_augment", False)
    interpolation = args_data["interpolation"] = args_data.get("interpolation", "bilinear")
    re_prob = args_data["re_prob"] = args_data.get("re_prob", 0.0)
    normalization = args_data["normalization"] = args_data.get("normalization", None)
    persistent_workers = args_data["persistent_workers"] = args_data.get("persistent_workers", True)
    use_multi_epochs_loader = args_data["use_multi_epochs_loader"] = args_data.get("use_multi_epochs_loader", False)
    subset_file = args_data.get("subset_file", None)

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
    label_smoothing = args_opt["label_smoothing"]
    mixup = args_opt["mixup"]
    cutmix = args_opt["cutmix"]
    classifiers_kwargs = args_eval["classifiers"] = args_eval.get("classifiers", args_opt.get("multihead_kwargs"))
    lr_base_batch_size = args_opt.get("lr_base_bs", LR_BASE_BATCH_SIZE)

    # -- LORA
    lora_config = args_eval.get("lora", None)
    use_lora = lora_config is not None and lora_config.get("enabled", True)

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

    # -- apply LoRA if configured
    if use_lora:
        from src.models.lora import apply_lora_to_model, freeze_base_model

        lora_info = apply_lora_to_model(encoder, lora_config)
        freeze_base_model(encoder, train_norm=lora_config.get("train_norm", True))
        logger.info(
            f"LoRA applied: {lora_info['num_lora_params']:,} LoRA params across "
            f"{len(lora_info['replaced_modules'])} modules (rank={lora_info['rank']}, alpha={lora_info['alpha']})"
        )

    if model_name is None:
        model_name = args_eval["pretrain"]["model_name"] = pretraining_info["config"]["meta"]["model_name"]
    if patch_size is None:
        patch_size = args_eval["pretrain"]["patch_size"] = pretraining_info["config"]["mask"]["patch_size"]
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

    # -- init classifier
    classifiers = []
    classifier_type = None
    classifier_type_sh = None
    classifiers_kwargs_use = []
    assert len(classifiers_kwargs) == 1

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
            logging.warning(f"Skipping classifier {ckwargs['classifier_type']} that is invalid for this encoder")
            continue

        classifier_type, classifier_type_sh, classifier_code = classifier_codes
        ckwargs["classifier_type"] = classifier_type
        ckwargs["classifier_type_sh"] = classifier_type_sh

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

    if not classifiers:
        raise RuntimeError(
            "No valid classifiers could be created for this encoder."
            " Check that the classifier_type in your config is compatible with"
            " the encoder architecture (e.g., 'cls' requires an encoder with CLS tokens)."
        )

    print(f"Using {len(classifiers)} classifiers with the following types:")
    print(classifiers)

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "image_classification_finetune/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
    log_file = os.path.join(folder, f"{write_tag}_r{rank}.csv")
    latest_path = os.path.join(folder, f"{write_tag}-latest.pth.tar")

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
    #    to ensure variability in augmentations in the event of resumption from preemption
    random.seed(global_seed + rank + start_epoch * world_size)
    np.random.seed(global_seed + rank + start_epoch * world_size)
    torch.manual_seed(global_seed + rank + start_epoch * world_size)

    # -- init data-loaders/samplers
    train_loader = make_dataloader(
        dataset_name=dataset_name,
        root_path=root_path,
        resolution=resolution,
        crop_scale=crop_scale,
        auto_augment=auto_augment,
        interpolation=interpolation,
        re_prob=re_prob,
        image_folder=image_folder,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        training=True,
        subset_file=subset_file,
        normalization=normalization,
        use_multi_epochs_loader=use_multi_epochs_loader,
        epoch=start_epoch,
        seed=global_seed,
    )
    val_loader = make_dataloader(
        dataset_name=dataset_name,
        root_path=root_path,
        resolution=resolution,
        image_folder=image_folder,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        training=False,
        normalization=normalization,
        use_multi_epochs_loader=use_multi_epochs_loader,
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

    lr_start = float(classifiers_kwargs[0]["lr_start"]) * total_batch_size / lr_base_batch_size
    optimizer = torch.optim.AdamW(param_groups, lr=lr_start)
    optimizers = [optimizer]

    schedulers = []
    wd_schedulers = []
    scalers = [] if use_grad_scaler else None
    for ckwargs in classifiers_kwargs:
        T_max = int(float(ckwargs["ipe_scale"]) * num_epochs * ipe)
        warmup_steps = float(ckwargs["warmup"]) * ipe
        lr_start = float(ckwargs["lr_start"]) * total_batch_size / lr_base_batch_size
        lr_ref = float(ckwargs["lr_ref"]) * total_batch_size / lr_base_batch_size
        lr_final = float(ckwargs["lr_final"]) * total_batch_size / lr_base_batch_size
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

    # Mixup
    mixup_fn = None
    mixup_active = mixup > 0 or cutmix > 0.0
    if mixup_active:
        print("Mixup is activated!")
        mixup_fn = Mixup(
            mixup_alpha=mixup,
            cutmix_alpha=cutmix,
            prob=1.0,
            switch_prob=0.5,
            mode="batch",
            label_smoothing=label_smoothing,
            num_classes=num_classes,
        )

    if mixup_fn is not None:
        # smoothing is handled with mixup label transform
        criterion = SoftTargetCrossEntropy()
    elif label_smoothing > 0.0:
        criterion = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
    else:
        criterion = torch.nn.CrossEntropyLoss()

    # -- make csv_logger
    if rank == 0:
        csv_logger = CSVLogger(log_file, ("%d", "epoch"), ("%.5f", "train"), ("%.5f", "val"))

    # -- load training checkpoint
    wandb_run_id = None
    if load_model:
        if use_lora and checkpoint.get("lora", False):
            from src.models.lora import load_lora_state_dict

            load_lora_state_dict(encoder, checkpoint["encoder"])
            [c.load_state_dict(pd, strict=True) for c, pd in zip(classifiers, checkpoint["classifiers"])]
            [o.load_state_dict(c) for o, c in zip(optimizers, checkpoint["opt"])]
            if scalers is not None and checkpoint.get("scaler") is not None:
                [s.load_state_dict(c) for s, c in zip(scalers, checkpoint["scaler"])]
            start_epoch = checkpoint["epoch"]
            wandb_run_id = checkpoint.get("run_id", None)
            logger.info(f"Loaded LoRA checkpoint from epoch {start_epoch}")
        else:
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
        # Ensure model is on the correct device after loading CPU-mapped checkpoint
        encoder.to(device)
        for classifier in classifiers:
            classifier.to(device)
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
        tags = ["eval", "image_classification", "image_classification_finetune", "finetune", eval_tag]
        if use_lora:
            tags.append("lora")
        if classifier_type != "_inconsistent":
            tags.append(f"{classifier_type}_finetune")
        if classifier_type_sh != "_inconsistent":
            tags.append(f"{classifier_type_sh}_finetune")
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

        if use_lora:
            from src.models.lora import get_lora_state_dict

            encoder_sd = get_lora_state_dict(encoder)
        else:
            encoder_sd = encoder.state_dict()

        save_dict = {
            FINAL_NORM_MARKER: norm_honoured,
            "encoder": encoder_sd,
            "classifiers": all_classifier_dicts,
            "opt": all_opt_dicts,
            "scaler": None if scalers is None else [s.state_dict() for s in scalers],
            "epoch": epoch,
            "batch_size": batch_size,
            "world_size": world_size,
            "config": args_eval,
            "run_id": wandb_run_id,
        }
        if use_lora:
            save_dict["lora"] = True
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

        train_acc, total_batches, _ = run_one_epoch(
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
            mixup_fn=mixup_fn,
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            wandb_prefix="Finetune",
            classifiers_kwargs=classifiers_kwargs,
        )

        val_acc, _, _ = run_one_epoch(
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
            finetuning=False,
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            total_batches=total_batches,
            wandb_prefix="Finetune",
            classifiers_kwargs=classifiers_kwargs,
        )

        logger.info("[%5d] train: %.3f%% test: %.3f%%" % (epoch + 1, train_acc, val_acc))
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
                    epochs_remaining = num_epochs - (epoch + 1)
                    new_time_min = math.ceil(time_epoch * (epochs_remaining + 2) * 1.1 / 60)
                    if new_time_min < timeout:
                        logger.info(
                            f"Updating job time limit from {timeout} to {new_time_min} minutes"
                            f" (est. {time_epoch / 60:.1f} min/epoch x {epochs_remaining + 2} epochs x 1.1)."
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
