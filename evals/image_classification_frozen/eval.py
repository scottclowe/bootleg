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
import warnings
from contextlib import nullcontext

import numpy as np
import torch
import torch.multiprocessing as mp
import torchvision.transforms as transforms
import torchvision.utils
from timm.data import create_transform as timm_make_transforms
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
from src.datasets.image_dataset import make_image_dataloader
from src.models.classifiers import make_classifier_head
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import (
    AllReduce,
    concat_all_gather,
    init_distributed,
    trim_distributed_sampler_padding,
)
from src.utils.logging import AverageMeter, CSVLogger

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)

DEFAULT_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
    vtab_dataset=None,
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

    # -- Handle VTAB dataset override from CLI
    if vtab_dataset is not None:
        dataset_name = f"vtab/{vtab_dataset}"
        args_data["dataset_name"] = dataset_name
    is_vtab = dataset_name.startswith("vtab/")
    vtab_task_name = dataset_name.split("/", 1)[1] if is_vtab else None

    if is_vtab:
        from evals._common.vtab import VTAB_TASKS

        if vtab_task_name not in VTAB_TASKS:
            raise ValueError(f"Unknown VTAB task: {vtab_task_name}. Available: {list(VTAB_TASKS.keys())}")
        num_classes = VTAB_TASKS[vtab_task_name]["num_classes"]
        args_data["num_classes"] = num_classes
        # VTAB uses root_path to locate canonical preprocessed data
        args_data.setdefault("root_path", "")
        # Standard VTAB-1k protocol: no augmentation (resize only, no hflip).
        # YAML config can override with data.hflip: true if desired.
        vtab_hflip = args_data.get("hflip", False)
        args_data["hflip"] = vtab_hflip
    else:
        num_classes = args_data["num_classes"]

    root_path = args_data.get("root_path", "")
    image_folder = args_data.get("image_folder", None)
    resolution = args_data["resolution"] = args_data.get("resolution", args_data.get("crop_size", 224))
    crop_scale = args_data["crop_scale"] = args_data.get("crop_scale", (0.08, 1.0))
    auto_augment = args_data["auto_augment"] = args_data.get("auto_augment", False)
    interpolation = args_data["interpolation"] = args_data.get("interpolation", "bilinear")
    re_prob = args_data["re_prob"] = args_data.get("re_prob", 0.0)
    normalization = args_data["normalization"] = args_data.get("normalization", None)
    persistent_workers = args_data["persistent_workers"] = args_data.get("persistent_workers", True)
    use_multi_epochs_loader = args_data["use_multi_epochs_loader"] = args_data.get("use_multi_epochs_loader", False)
    random_rotation_90 = args_data["random_rotation_90"] = args_data.get("random_rotation_90", False)
    copy_data = args_data.get("copy_data", None)
    subset_file = args_data.get("subset_file", None)
    dataloader_timeout = args_data.get("timeout", 300)

    # -- OPTIMIZATION
    args_opt = args_eval["optimization"]
    total_batch_size = args_opt["batch_size"]
    num_epochs = args_opt["num_epochs"]
    use_bfloat16 = args_opt["use_bfloat16"]
    use_grad_scaler_default = False
    if use_bfloat16 == "bfloat16" or use_bfloat16 is torch.bfloat16:
        # Do actually use bfloat16
        amp_dtype = args_opt["use_bfloat16"] = torch.bfloat16
    elif use_bfloat16 == "float16" or use_bfloat16 is torch.float16:
        # Use float16, to match V-JEPA-2 implementation.
        # https://github.com/facebookresearch/vjepa2/blob/c2963a4/evals/image_classification_frozen/eval.py#L286
        amp_dtype = args_opt["use_bfloat16"] = torch.float16
        use_grad_scaler_default = True
    elif use_bfloat16:
        msg = (
            "Defaulting to using AMP with float16 for legacy reasons."
            " Set use_bfloat16 to 'bfloat16' to actually train using bfloat16 precision."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)
        # Use float16 instead of bfloat16, to match V-JEPA-2 implementation.
        # https://github.com/facebookresearch/vjepa2/blob/c2963a4/evals/image_classification_frozen/eval.py#L286
        amp_dtype = args_opt["use_bfloat16"] = torch.float16
        use_grad_scaler_default = True
    else:
        amp_dtype = None
    use_grad_scaler = args_opt["use_grad_scaler"] = args_opt.get("use_grad_scaler", use_grad_scaler_default)
    label_smoothing = args_opt["label_smoothing"] = args_opt.get("label_smoothing", 0.0)
    mixup = args_opt["mixup"] = args_opt.get("mixup", 0.0)
    cutmix = args_opt["cutmix"] = args_opt.get("cutmix", 0.0)
    classifiers_kwargs = args_eval["classifiers"] = args_eval.get("classifiers", args_opt.get("multihead_kwargs"))
    cleanup = args_eval.get("cleanup", False)

    # -- ENCODER OVERWRITE ARGS
    # Ensure encoder section exists (use defaults if not specified in config)
    args_eval.setdefault("encoder", {})
    drop_path_rate = args_eval["encoder"]["drop_path_rate"] = args_eval["encoder"].get("drop_path_rate", 0.0)
    remove_final_norm = args_eval["encoder"]["remove_final_norm"] = args_eval["encoder"].get("remove_final_norm", False)
    use_block = args_eval["encoder"].get("use_block", None)
    if use_block is not None:
        use_block = args_eval["encoder"]["use_block"] = int(use_block)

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
    write_tag = "probe"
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
    if use_block is not None:
        if not hasattr(encoder, "blocks"):
            raise ValueError(f"encoder.use_block={use_block} requested, but encoder has no .blocks attribute")
        n_total = len(encoder.blocks)
        if use_block < 0 or use_block >= n_total:
            raise ValueError(
                f"encoder.use_block={use_block} is out of range; encoder has {n_total} blocks"
                f" (valid: 0..{n_total - 1})"
            )
        if use_block != n_total - 1 and not remove_final_norm:
            raise ValueError(
                f"encoder.use_block={use_block} selects an interior block (final block is {n_total - 1}),"
                " but encoder.remove_final_norm is false. The pretrained final LayerNorm would be applied"
                " to an interior representation it was not trained for. Set encoder.remove_final_norm: true"
                " to probe interior blocks."
            )
        logger.info(
            f"Truncating encoder to use output of block {use_block}"
            f" (dropping blocks {use_block + 1}..{n_total - 1} of {n_total})"
        )
        encoder.blocks = torch.nn.ModuleList(list(encoder.blocks)[: use_block + 1])
    encoder.eval()
    # Ensure encoder is frozen
    for p in encoder.parameters():
        p.requires_grad = False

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
    folder = os.path.join(pretrain_folder, "image_classification_frozen/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if is_vtab:
        folder = os.path.join(folder, vtab_task_name)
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
    vtab_test_dataset = None  # Only set for VTAB phase 2
    if is_vtab:
        from evals._common.vtab import load_vtab_task

        # Canonical VTAB-1k preprocessed data at {root_path}/vtab-1k/
        vtab_data_path = os.path.join(os.path.expanduser(root_path), "vtab-1k")
        vtab_train_ds, vtab_val_ds, vtab_test_ds, _ = load_vtab_task(
            vtab_task_name,
            transform=None,
            vtab_data_path=vtab_data_path,
            copy_data=copy_data,
        )
        vtab_test_dataset = vtab_test_ds  # Save for phase 2

        train_loader = _make_vtab_dataloader(
            dataset=vtab_train_ds,
            transform=_make_vtab_transform(
                resolution, normalization, interpolation=interpolation, training=True, hflip=vtab_hflip
            ),
            batch_size=batch_size,
            world_size=world_size,
            rank=rank,
            num_workers=num_workers,
            training=True,
            seed=global_seed,
            epoch=start_epoch,
            persistent_workers=persistent_workers,
            use_multi_epochs_loader=use_multi_epochs_loader,
        )
        val_loader = _make_vtab_dataloader(
            dataset=vtab_val_ds,
            transform=_make_vtab_transform(resolution, normalization, interpolation=interpolation, training=False),
            batch_size=batch_size,
            world_size=world_size,
            rank=rank,
            num_workers=num_workers,
            training=False,
            seed=global_seed,
            persistent_workers=persistent_workers,
            use_multi_epochs_loader=use_multi_epochs_loader,
        )
    else:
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
            random_rotation_90=random_rotation_90,
            copy_data=copy_data,
            timeout=dataloader_timeout,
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
            copy_data=copy_data,
            timeout=dataloader_timeout,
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
    )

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
        _, classifiers, optimizers, scalers, start_epoch, wandb_run_id = load_checkpoint(
            encoder=None,
            classifiers=classifiers,
            opt=optimizers,
            scalers=scalers,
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

        if is_vtab:
            wandb_run_name = f"{eval_tag}_{vtab_task_name}__" + os.path.basename(pretrain_folder.strip("/"))
        else:
            wandb_run_name = f"{eval_tag}__" + os.path.basename(pretrain_folder.strip("/"))
        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "image_classification_frozen", "probe", f"{len(classifiers)}probe", eval_tag]
        if is_vtab:
            tags.extend(["vtab", vtab_task_name])
        if classifier_type != "_inconsistent":
            tags.append(f"{classifier_type}_probe")
        if classifier_type_sh != "_inconsistent":
            tags.append(f"{classifier_type_sh}_probe")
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
            "job_type": "probe",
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

    def save_checkpoint(epoch, best_val_per_clf=None):
        if not resume_checkpoint:
            return
        if is_vtab:
            logger.warning("Skipping checkpointing for VTAB datasets")
            return
        all_classifier_dicts = [c.state_dict() for c in classifiers]
        all_opt_dicts = [o.state_dict() for o in optimizers]

        save_dict = {
            FINAL_NORM_MARKER: norm_honoured,
            "classifiers": all_classifier_dicts,
            "opt": all_opt_dicts,
            "scaler": None if scalers is None else [s.state_dict() for s in scalers],
            "epoch": epoch,
            "batch_size": batch_size,
            "world_size": world_size,
            "config": args_eval,
            "run_id": wandb_run_id,
        }
        if best_val_per_clf is not None:
            save_dict["best_val_per_classifier"] = best_val_per_clf.tolist()
        if rank == 0:
            safe_torch_save(save_dict, latest_path)

    # TRAIN LOOP
    best_val_per_classifier = np.full(len(classifiers), -1.0)
    if load_model and "best_val_per_classifier" in checkpoint:
        saved_bvpc = np.array(checkpoint["best_val_per_classifier"])
        if len(saved_bvpc) == len(classifiers):
            best_val_per_classifier = saved_bvpc
            logger.info(f"Restored best_val_per_classifier from checkpoint (max={saved_bvpc.max():.2f}%)")
        else:
            logger.warning(
                f"best_val_per_classifier length mismatch: checkpoint has {len(saved_bvpc)}, "
                f"but there are {len(classifiers)} classifiers. Ignoring saved values."
            )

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
            mixup_fn=mixup_fn,
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            classifiers_kwargs=classifiers_kwargs,
        )

        val_acc, _, val_per_classifier = run_one_epoch(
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
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            total_batches=total_batches,
            classifiers_kwargs=classifiers_kwargs,
        )

        best_val_per_classifier = np.maximum(best_val_per_classifier, val_per_classifier)

        logger.info("[%5d] train: %.3f%% test: %.3f%%" % (epoch + 1, train_acc, val_acc))
        if rank == 0:
            csv_logger.log(epoch + 1, train_acc, val_acc)
        save_checkpoint(epoch + 1, best_val_per_classifier)

        if epoch + 1 < num_epochs:
            from evals.scaffold import check_time_and_requeue

            time_epoch = time.time() - t_start_epoch
            has_checkpoint = resume_checkpoint and not is_vtab
            if has_checkpoint:
                preempted = check_time_and_requeue(
                    timeout=timeout,
                    time_step=time_epoch,
                    use_wandb=use_wandb,
                    rank=rank,
                    logger=logger,
                    steps_remaining=num_epochs - (epoch + 1),
                )
            else:
                total_epochs = num_epochs * (2 if is_vtab else 1)
                preempted = check_time_and_requeue(
                    timeout=timeout,
                    time_step=time_epoch,
                    use_wandb=use_wandb,
                    rank=rank,
                    logger=logger,
                    total_steps_from_scratch=total_epochs,
                    steps_completed=epoch + 1,
                )
            if preempted:
                return

    # ------------------------------------------------------------------- #
    # VTAB Phase 2: Retrain best hparams on train+val, evaluate on test
    # ------------------------------------------------------------------- #
    if is_vtab and vtab_test_dataset is not None:
        phase2_latest_path = os.path.join(folder, "probe2-latest.pth.tar")
        phase2_checkpoint = None
        if resume_checkpoint and os.path.exists(phase2_latest_path):
            phase2_checkpoint = torch.load(phase2_latest_path, map_location=torch.device("cpu"))
            logger.info(f"Found phase 2 checkpoint at {phase2_latest_path} (epoch {phase2_checkpoint['epoch']})")
        preempted = _run_vtab_phase2(
            encoder=encoder,
            classifiers_kwargs=classifiers_kwargs,
            best_val_per_classifier=best_val_per_classifier,
            vtab_train_ds=vtab_train_ds,
            vtab_val_ds=vtab_val_ds,
            vtab_test_ds=vtab_test_dataset,
            cls_tokens=cls_tokens,
            reg_tokens=reg_tokens,
            num_classes=num_classes,
            resolution=resolution,
            normalization=normalization,
            interpolation=interpolation,
            device=device,
            amp_dtype=amp_dtype,
            batch_size=batch_size,
            num_workers=num_workers,
            num_epochs=num_epochs,
            use_grad_scaler=use_grad_scaler,
            world_size=world_size,
            rank=rank,
            global_seed=global_seed,
            use_wandb=use_wandb,
            total_batches=total_batches,
            persistent_workers=persistent_workers,
            use_multi_epochs_loader=use_multi_epochs_loader,
            hflip=vtab_hflip,
            criterion=criterion,
            mixup_fn=mixup_fn,
            timeout=timeout,
            folder=folder,
            phase2_checkpoint=phase2_checkpoint,
            resume_checkpoint=resume_checkpoint,
            cleanup=cleanup,
        )
        if preempted:
            return

    # Clean up checkpoint file on successful completion
    if cleanup and rank == 0:
        path = latest_path
        if os.path.exists(path):
            os.remove(path)
            logger.info(f"Cleanup: removed {path}")
        # Remove folder if empty
        try:
            os.rmdir(folder)
            logger.info(f"Cleanup: removed empty directory {folder}")
        except OSError:
            pass  # Directory not empty, that's fine

    # Everything done; finish up
    if use_wandb:
        wandb.finish(exit_code=0)


def grad_sync_context(module, sync):
    """Context that suppresses DDP gradient all-reduce on non-final micro-batches.

    Returns ``nullcontext()`` when the all-reduce should happen (the last
    micro-batch of an accumulation window, or a non-DDP module). It also declines
    to use ``no_sync()`` on a ``static_graph=True`` module: static graph records
    the backward graph on the first iteration and enqueues its all-reduce through
    ``DDPSink`` regardless of ``require_backward_grad_sync``, so ``no_sync()``
    would be quietly ignored there. Syncing every micro-batch is still *correct*
    for accumulation -- all-reduce (mean over ranks) and accumulation (sum over
    micro-batches) commute -- it just costs extra communication.
    """
    if sync:
        return nullcontext()
    no_sync = getattr(module, "no_sync", None)
    if no_sync is None or getattr(module, "static_graph", False):
        return nullcontext()
    return no_sync()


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
    mixup_fn=None,
    epoch=None,
    num_epochs=None,
    use_wandb=False,
    total_batches=None,
    wandb_prefix="Probe",
    classifiers_kwargs=None,
    partition_override=None,
    accum_steps=1,
):
    """Run one train or validation epoch over ``data_loader``.

    ``accum_steps > 1`` turns each batch of ``data_loader`` into a *micro*-batch:
    gradients are accumulated over ``accum_steps`` of them before the optimizers
    step, so the effective batch size is ``accum_steps x len(imgs) x world_size``
    while peak memory is set by the micro-batch alone. Each micro-batch loss is
    divided by ``accum_steps`` so the accumulated gradient equals the mean over
    the effective batch. The schedulers step once per *optimizer* step, so their
    ``iterations_per_epoch`` must be the number of optimizer steps per epoch
    (``ceil(len(data_loader) / accum_steps)``), not ``len(data_loader)``.

    For frozen probes this is exact: the heads see the same samples with the same
    weights, and the gradient of a linear head is a sum over samples. The one
    exception is heads with a BatchNorm: its statistics are computed per
    micro-batch, not over the effective batch, so ``bn`` heads are only
    approximately unchanged by accumulation (callers should warn).
    """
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

    accum_steps = max(1, int(accum_steps))
    if accum_steps > 1:
        if not training:
            accum_steps = 1  # nothing to accumulate; validation is already micro-batched
        elif finetuning:
            raise NotImplementedError(
                "accum_steps > 1 is only implemented for frozen probes (finetuning=False):"
                " the fine-tuning path back-propagates every classifier through one shared"
                " encoder graph, whose DDP all-reduce would also need deferring."
            )

    encoder.train(mode=training and finetuning)
    for c in classifiers:
        c.train(mode=training)

    if criterion is None:
        criterion = torch.nn.CrossEntropyLoss()

    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    log_freq = 20
    partition = partition_override if partition_override is not None else ("train" if training else "val")
    top1_meters = [AverageMeter() for _ in classifiers]
    loss_meters = [AverageMeter() for _ in classifiers]
    # For validation, track total correct predictions to handle DDP padding correctly
    if not training and mixup_fn is None:
        dataset_length = len(data_loader.dataset)
        running_total_samples = 0
    time_meter = AverageMeter()
    time_data = AverageMeter()
    time_enc_meter = AverageMeter()
    time_clf_meter = AverageMeter()
    time_backward_meter = AverageMeter()
    epoch_samples_seen = 0

    encoder_kwargs = {}
    if hasattr(encoder, "module") and hasattr(encoder.module, "reg_tokens") or hasattr(encoder, "reg_tokens"):
        encoder_kwargs["remove_reg_tokens"] = False

    # Initialize batch timer
    t_start_epoch = t_end_batch = time.time()

    logger.info(f"Batches in data_loader: {len(data_loader)}")
    for itr, data in enumerate(data_loader):

        imgs_cpu, labels_cpu = data[0], data[1]

        if itr == 0:
            logger.info(f"imgs input shape...........: {imgs_cpu.shape}")
            logger.info(f"targets shape..............: {getattr(labels_cpu, 'shape', len(labels_cpu))}")

        # Measure time taken to load the batch
        etime_data = time.time() - t_end_batch
        time_data.update(etime_data)

        # With accumulation, the LR/WD schedules advance once per optimizer step
        # (start of an accumulation window), and the optimizers step at the end of
        # one -- including a short final window when the epoch does not divide evenly.
        is_accum_start = itr % accum_steps == 0
        is_optim_step = ((itr + 1) % accum_steps == 0) or (itr == len(data_loader) - 1)

        if training and is_accum_start:
            [s.step() for s in schedulers]
            [wds.step() for wds in wd_schedulers]

        start = torch.cuda.Event(enable_timing=True)
        encoder_end = torch.cuda.Event(enable_timing=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            imgs, labels = imgs_cpu.to(device, non_blocking=True), labels_cpu.to(device, non_blocking=True)
            if mixup_fn is not None:
                imgs, labels = mixup_fn(imgs, labels)

            with nullcontext() if training and finetuning else torch.no_grad():
                start.record()
                features = encoder(imgs, **encoder_kwargs)
                encoder_end.record()
                torch.cuda.synchronize()
                if itr == 0:
                    logger.info(f"encoder output shape.......: {features.shape}")

        if training and not finetuning:
            # Interleave classifier forward/backward to reduce peak GPU memory.
            # Only one classifier's computation graph is alive at a time,
            # instead of holding all N classifiers' autograd graphs simultaneously.
            losses = []
            preds = [] if mixup_fn is None else None
            for idx, c in enumerate(classifiers):
                with grad_sync_context(c, sync=is_optim_step):
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        o = c(features)
                    if itr == 0 and idx == 0:
                        logger.info(f"classifiers[0] output shape.: {o.shape}")
                    loss = criterion(o, labels)
                    if preds is not None:
                        preds.append(o.detach().max(dim=1).indices)
                    losses.append(loss.detach())
                    # Divide so the accumulated gradient is the mean over the
                    # effective batch, not its sum (a no-op when accum_steps == 1).
                    if scalers is not None:
                        scalers[idx].scale(loss / accum_steps).backward()
                    else:
                        (loss / accum_steps).backward()
                if is_optim_step:
                    if scalers is not None:
                        scalers[idx].step(optimizers[idx])
                        scalers[idx].update()
                    else:
                        optimizers[idx].step()
                    optimizers[idx].zero_grad()

            if preds is not None:
                top1_accs = [100.0 * p.eq(labels).sum() / len(imgs) for p in preds]
                top1_accs = [float(AllReduce.apply(t)) for t in top1_accs]
                for t1m, t1a in zip(top1_meters, top1_accs):
                    t1m.update(t1a)

        else:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                with nullcontext() if training else torch.no_grad():
                    outputs = [c(features) for c in classifiers]
                    if itr == 0:
                        logger.info(f"classifiers[0] output shape.: {outputs[0].shape}")

            losses = [criterion(o, labels) for o in outputs]
            if mixup_fn is None:
                preds = [o.max(dim=1).indices for o in outputs]

                if training:
                    # Fine-tuning path
                    top1_accs = [100.0 * p.eq(labels).sum() / len(imgs) for p in preds]
                    top1_accs = [float(AllReduce.apply(t)) for t in top1_accs]
                    for t1m, t1a in zip(top1_meters, top1_accs):
                        t1m.update(t1a)
                else:
                    preds = torch.stack(preds, dim=0)  # (num_classifiers, batch_size)
                    # For validation: gather predictions and labels to rank 0 to handle DDP padding
                    if world_size == 1:
                        all_preds = preds
                        all_labels = labels
                    else:
                        # Gather predictions and labels from all ranks to rank 0
                        all_preds = concat_all_gather(preds, dim=1)
                        all_labels = concat_all_gather(labels)

                    # Determine how many samples are real (not padding) in this batch
                    real_samples = min(len(all_labels), dataset_length - running_total_samples)
                    all_preds = trim_distributed_sampler_padding(all_preds, real_samples, world_size, dim=1)
                    all_labels = trim_distributed_sampler_padding(all_labels, real_samples, world_size)

                    # Update running totals
                    running_total_samples += real_samples

                    # Update meters for logging (using batch accuracy for display)
                    for t1m, p in zip(top1_meters, all_preds):
                        batch_acc = 100.0 * p.eq(all_labels).sum() / len(p)
                        t1m.update(float(batch_acc), n=len(p))

            if training:
                # Fine-tuning backward
                if scalers is not None:
                    [s.scale(l).backward() for s, l in zip(scalers, losses)]
                    [s.step(o) for s, o in zip(scalers, optimizers)]
                    [s.update() for s in scalers]
                else:
                    [loss.backward() for loss in losses]
                    [o.step() for o in optimizers]
                [o.zero_grad() for o in optimizers]

        for lm, lv in zip(loss_meters, losses):
            lm.update(float(lv))

        step_end = torch.cuda.Event(enable_timing=True)
        step_end.record()
        torch.cuda.synchronize()
        etime_enc = start.elapsed_time(encoder_end)
        etime_clf = encoder_end.elapsed_time(step_end)

        if training:
            time_backward_meter.update(etime_clf / 1000)
            etime = start.elapsed_time(step_end)
        else:
            etime = start.elapsed_time(step_end)

        time_meter.update(etime)
        time_enc_meter.update(etime_enc)
        time_clf_meter.update(etime_clf)
        epoch_samples_seen += len(imgs) * world_size

        # -- Logging
        if (itr % log_freq == 0) or itr == len(data_loader) - 1:
            _agg_top1 = np.array([t1m.avg for t1m in top1_meters])
            _agg_loss = np.array([lm.avg for lm in loss_meters])
            logger.info(
                "["
                + (f"{epoch + 1}/{num_epochs}, " if epoch is not None else "")
                + f"{itr + 1:5d}/{len(data_loader):5d}]"
                + f" top1: {_agg_top1.max():7.3f} [{_agg_top1.mean():7.3f}, {_agg_top1.min():7.3f}]"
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
                for ckwargs, t1m, lm, opt in zip(classifiers_kwargs, top1_meters, loss_meters, optimizers):
                    lr = max(pg["lr"] for pg in opt.param_groups)
                    wd = opt.param_groups[0]["weight_decay"]
                    maybe_code = "" if len(classifiers_kwargs) == 1 else f"/{ckwargs['classifier_code']}"
                    log_dict[f"{wandb_prefix}/stepwise/{partition}{maybe_code}/lr"] = lr
                    log_dict[f"{wandb_prefix}/stepwise/{partition}{maybe_code}/wd"] = wd
                    log_dict[f"{wandb_prefix}/stepwise/{partition}{maybe_code}/loss"] = lm.val
                    if mixup_fn is None:
                        log_dict[f"{wandb_prefix}/stepwise/{partition}{maybe_code}/top1"] = t1m.val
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

        # Record the time when we finished this batch
        t_end_batch = time.time()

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
        top1_by_type = {}
        name_top1_by_type = {}
        loss_by_type = {}
        name_loss_by_type = {}
        for ckwargs, t1m, lm in zip(classifiers_kwargs, top1_meters, loss_meters):
            maybe_code = "" if len(classifiers_kwargs) == 1 else f"/{ckwargs['classifier_code']}"
            if mixup_fn is None:
                log_dict[f"{wandb_prefix}/epochwise/{partition}{maybe_code}/top1"] = t1m.avg
            log_dict[f"{wandb_prefix}/epochwise/{partition}{maybe_code}/loss"] = lm.avg
            clf_type = ckwargs["classifier_type"]
            if clf_type not in top1_by_type:
                top1_by_type[clf_type] = t1m.avg
                name_top1_by_type[clf_type] = ckwargs["classifier_code"]
                loss_by_type[clf_type] = lm.avg
                name_loss_by_type[clf_type] = ckwargs["classifier_code"]
            else:
                if t1m.avg > top1_by_type[clf_type]:
                    top1_by_type[clf_type] = t1m.avg
                    name_top1_by_type[clf_type] = ckwargs["classifier_code"]
                if lm.avg < loss_by_type[clf_type]:
                    loss_by_type[clf_type] = lm.avg
                    name_loss_by_type[clf_type] = ckwargs["classifier_code"]
        for clf_type, top1 in top1_by_type.items():
            log_dict[f"{wandb_prefix}/epochwise/{partition}/best_{clf_type}/top1"] = top1
            log_dict[f"{wandb_prefix}/epochwise/{partition}/best_{clf_type}/top1_name"] = name_top1_by_type[clf_type]
        for clf_type, loss in loss_by_type.items():
            log_dict[f"{wandb_prefix}/epochwise/{partition}/best_{clf_type}/loss"] = loss
            log_dict[f"{wandb_prefix}/epochwise/{partition}/best_{clf_type}/loss_name"] = name_loss_by_type[clf_type]
        if training:
            log_dict[f"{wandb_prefix}/stepwise/{partition}/epoch"] = epoch
            log_dict[f"{wandb_prefix}/stepwise/{partition}/epoch_progress"] = epoch + 1
            log_dict[f"{wandb_prefix}/stepwise/{partition}/n_samples_seen"] = n_samples_seen
            log_dict[f"{wandb_prefix}/epochwise/{partition}/n_samples_seen"] = n_samples_seen
            log_dict[f"{wandb_prefix}/epochwise/{partition}/duration/backward"] = time_backward_meter.sum / 1000
        # Send to wandb
        wandb.log(log_dict, step=total_batches)

    _agg_top1 = np.array([t1m.avg for t1m in top1_meters])
    return _agg_top1.max(), total_batches, _agg_top1


def make_dataloader(
    dataset_name,
    root_path,
    image_folder,
    batch_size,
    world_size,
    rank,
    num_workers=8,
    resolution=224,
    crop_scale=(0.08, 1.0),
    auto_augment="original",
    interpolation="bicubic",
    re_prob=0.25,
    training=False,
    subset_file=None,
    normalization=None,
    persistent_workers=True,
    use_multi_epochs_loader=False,
    epoch=None,
    seed=0,
    random_rotation_90=False,
    copy_data=None,
    timeout=300,
):
    if normalization is None:
        normalization = DEFAULT_NORMALIZATION

    if training:
        logger.info("implementing auto-augment strategy")
        transform = timm_make_transforms(
            input_size=resolution,
            is_training=training,
            scale=crop_scale,
            auto_augment=auto_augment,
            interpolation=interpolation,
            re_prob=re_prob,
            re_mode="pixel",
            re_count=1,
            mean=normalization[0],
            std=normalization[1],
        )
    else:
        transform = transforms.Compose(
            [
                transforms.Resize(size=int(np.round(resolution * 256 / 224))),
                transforms.CenterCrop(size=resolution),
                transforms.ToTensor(),
                transforms.Normalize(normalization[0], normalization[1]),
            ]
        )

    if training and random_rotation_90:
        transform = transforms.Compose(
            [
                transform,
                transforms.RandomChoice(
                    [
                        torch.nn.Identity(),
                        transforms.Lambda(lambda x: torch.rot90(x, 1, [1, 2])),
                        transforms.Lambda(lambda x: torch.rot90(x, 2, [1, 2])),
                        transforms.Lambda(lambda x: torch.rot90(x, 3, [1, 2])),
                    ]
                ),
            ]
        )

    _, data_loader, sampler = make_image_dataloader(
        dataset_name=dataset_name,
        transform=transform,
        batch_size=batch_size,
        num_workers=num_workers,
        world_size=world_size,
        rank=rank,
        root_path=root_path,
        image_folder=image_folder,
        training=training,
        copy_data=copy_data,
        drop_last=None,
        subset_file=subset_file,
        persistent_workers=persistent_workers,
        use_multi_epochs_loader=use_multi_epochs_loader,
        epoch=epoch,
        seed=seed,
        timeout=timeout,
    )
    return data_loader


# ----------------------------------------------------------------------- #
# VTAB helpers
# ----------------------------------------------------------------------- #


class _TransformWrapper(torch.utils.data.Dataset):
    """Wraps a dataset to apply a transform to the first element (image)."""

    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label = self.dataset[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def _make_vtab_transform(resolution, normalization, interpolation="bicubic", training=False, hflip=False):
    """Create a transform for VTAB tasks following standard protocol.

    Standard VTAB preprocessing: direct resize to target resolution (no crop),
    same transform for train and test, with optional hflip for train.
    """
    from timm.data.transforms import str_to_interp_mode

    if normalization is None:
        normalization = DEFAULT_NORMALIZATION
    interp_mode = str_to_interp_mode(interpolation)
    t = [
        transforms.Resize(size=(resolution, resolution), interpolation=interp_mode),
    ]
    if training and hflip:
        t.append(transforms.RandomHorizontalFlip())
    t.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(normalization[0], normalization[1]),
        ]
    )
    return transforms.Compose(t)


def _make_vtab_dataloader(
    dataset,
    transform,
    batch_size,
    world_size,
    rank,
    num_workers,
    training,
    seed=0,
    epoch=None,
    persistent_workers=True,
    use_multi_epochs_loader=False,
):
    """Create a DataLoader for a VTAB dataset with the given transform."""
    from src.datasets.image_dataset import worker_seed_fn

    wrapped = _TransformWrapper(dataset, transform)
    sampler = torch.utils.data.distributed.DistributedSampler(
        wrapped,
        num_replicas=world_size,
        rank=rank,
        shuffle=training,
        seed=seed,
        drop_last=training,
    )
    if epoch is not None:
        sampler.set_epoch(epoch)

    loader_kwargs = {}
    if not use_multi_epochs_loader:
        loader_class = torch.utils.data.DataLoader
    elif use_multi_epochs_loader == "ddp":
        from src.utils.samplers import MultiEpochsDataLoaderDDP

        loader_class = MultiEpochsDataLoaderDDP
        loader_kwargs.update(
            seed=seed,
            epoch=epoch if epoch is not None else 0,
        )
    else:
        from timm.data.loader import MultiEpochsDataLoader

        loader_class = MultiEpochsDataLoader

    return loader_class(
        wrapped,
        sampler=sampler,
        batch_size=batch_size,
        drop_last=training,
        pin_memory=True,
        num_workers=num_workers,
        persistent_workers=persistent_workers and num_workers > 0,
        worker_init_fn=worker_seed_fn,
        **loader_kwargs,
    )


def _run_vtab_phase2(
    encoder,
    classifiers_kwargs,
    best_val_per_classifier,
    vtab_train_ds,
    vtab_val_ds,
    vtab_test_ds,
    cls_tokens,
    reg_tokens,
    num_classes,
    resolution,
    normalization,
    device,
    amp_dtype,
    batch_size,
    num_workers,
    num_epochs,
    use_grad_scaler,
    world_size,
    rank,
    global_seed,
    use_wandb,
    total_batches,
    persistent_workers=True,
    use_multi_epochs_loader=False,
    interpolation="bicubic",
    hflip=False,
    criterion=None,
    mixup_fn=None,
    timeout=None,
    folder=None,
    phase2_checkpoint=None,
    resume_checkpoint=False,
    cleanup=False,
):
    """VTAB Phase 2: retrain best hparams per classifier type on train+val, evaluate on test.

    Returns True if preempted, False otherwise.
    """
    from evals.scaffold import check_time_and_requeue

    logger.info("=" * 70)
    logger.info("VTAB Phase 2: Retraining best hparams on train+val, evaluating on test")
    logger.info("=" * 70)

    # Determine best classifier per type from phase 1 val accuracies
    best_per_type = {}  # classifier_type -> (val_acc, ckwargs_index)
    for i, ckwargs in enumerate(classifiers_kwargs):
        clf_type = ckwargs["classifier_type"]
        val_acc = best_val_per_classifier[i]
        if clf_type not in best_per_type or val_acc > best_per_type[clf_type][0]:
            best_per_type[clf_type] = (val_acc, i)

    phase2_kwargs = []
    for clf_type, (val_acc, idx) in best_per_type.items():
        ckwargs = dict(classifiers_kwargs[idx])  # Copy to avoid mutating the original
        logger.info(f"  Best {clf_type}: {ckwargs['classifier_code']} (val={val_acc:.2f}%)")
        phase2_kwargs.append(ckwargs)

    if not phase2_kwargs:
        logger.warning("No classifiers to retrain in phase 2")
        return False

    # Create fresh classifiers with best hparams
    phase2_classifiers = []
    phase2_kwargs_use = []
    for ckwargs in phase2_kwargs:
        classifier, classifier_codes = make_classifier_head(
            classifier_type=ckwargs["classifier_type"],
            ckwargs=dict(ckwargs),
            encoder=encoder,
            num_cls_tokens=cls_tokens,
            num_reg_tokens=reg_tokens,
            num_classes=num_classes,
        )
        if classifier is None:
            continue
        classifier = classifier.to(device)
        phase2_classifiers.append(classifier)
        phase2_kwargs_use.append(ckwargs)

    # Simplify classifier_code to just the type name for cleaner wandb keys,
    # and record the winning phase 1 code for traceability
    for ckwargs in phase2_kwargs_use:
        ckwargs["phase1_best_code"] = ckwargs["classifier_code"]
        ckwargs["classifier_code"] = ckwargs["classifier_type"]

    # Create train+val combined dataloader
    trainval_ds = torch.utils.data.ConcatDataset([vtab_train_ds, vtab_val_ds])
    train_transform = _make_vtab_transform(
        resolution, normalization, interpolation=interpolation, training=True, hflip=hflip
    )
    test_transform = _make_vtab_transform(resolution, normalization, interpolation=interpolation, training=False)

    trainval_loader = _make_vtab_dataloader(
        dataset=trainval_ds,
        transform=train_transform,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        training=True,
        seed=global_seed,
        persistent_workers=persistent_workers,
        use_multi_epochs_loader=use_multi_epochs_loader,
    )
    test_loader = _make_vtab_dataloader(
        dataset=vtab_test_ds,
        transform=test_transform,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        training=False,
        seed=global_seed,
        persistent_workers=persistent_workers,
        use_multi_epochs_loader=use_multi_epochs_loader,
    )

    ipe2 = len(trainval_loader)
    logger.info(f"Phase 2 dataloaders: train+val={len(trainval_ds)} samples, test={len(vtab_test_ds)} samples")
    logger.info(f"Phase 2 iterations per epoch: {ipe2}")

    # Init optimizers and schedulers for phase 2
    phase2_optimizers, phase2_scalers, phase2_schedulers, phase2_wd_schedulers = init_opt(
        classifiers=phase2_classifiers,
        opt_kwargs=phase2_kwargs_use,
        iterations_per_epoch=ipe2,
        num_epochs=num_epochs,
        use_grad_scaler=use_grad_scaler,
    )

    if criterion is None:
        criterion = torch.nn.CrossEntropyLoss()

    # Checkpoint path for phase 2
    phase2_latest_path = os.path.join(folder, "probe2-latest.pth.tar") if folder else None

    # Resume from phase 2 checkpoint if available
    start_epoch = 0
    if phase2_checkpoint is not None:
        start_epoch = phase2_checkpoint["epoch"]
        for i, c in enumerate(phase2_classifiers):
            sd = {k.replace("module.", ""): v for k, v in phase2_checkpoint["classifiers"][i].items()}
            c.load_state_dict(sd)
        for i, o in enumerate(phase2_optimizers):
            o.load_state_dict(phase2_checkpoint["opt"][i])
        if phase2_scalers is not None and phase2_checkpoint.get("scaler") is not None:
            for i, s in enumerate(phase2_scalers):
                s.load_state_dict(phase2_checkpoint["scaler"][i])
        # Advance schedulers to the correct step
        for _ in range(start_epoch * ipe2):
            [s.step() for s in phase2_schedulers]
            [wds.step() for wds in phase2_wd_schedulers]
        if "total_batches" in phase2_checkpoint:
            total_batches = phase2_checkpoint["total_batches"]
        logger.info(f"Resumed phase 2 from epoch {start_epoch}")

    # DDP wrappers
    from src.slurm_node_tracker import ddp_init_sentinel

    with ddp_init_sentinel():
        phase2_ddp = [DistributedDataParallel(c, static_graph=True, bucket_cap_mb=100) for c in phase2_classifiers]

    # Phase 2 training loop
    for epoch in range(start_epoch, num_epochs):
        t_start_epoch = time.time()

        if hasattr(trainval_loader.sampler, "set_epoch"):
            trainval_loader.sampler.set_epoch(epoch)
        random.seed(global_seed + rank + epoch * world_size)
        np.random.seed(global_seed + rank + epoch * world_size)
        torch.manual_seed(global_seed + rank + epoch * world_size)

        train_acc, total_batches, _ = run_one_epoch(
            device=device,
            training=True,
            encoder=encoder,
            classifiers=phase2_ddp,
            scalers=phase2_scalers,
            optimizers=phase2_optimizers,
            schedulers=phase2_schedulers,
            wd_schedulers=phase2_wd_schedulers,
            data_loader=trainval_loader,
            amp_dtype=amp_dtype,
            finetuning=False,
            criterion=criterion,
            mixup_fn=mixup_fn,
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            classifiers_kwargs=phase2_kwargs_use,
            wandb_prefix="Probe",
            partition_override="train+val",
        )

        if epoch + 1 == num_epochs:
            # Only evaluate on the test set at the final epoch
            test_acc, _, _ = run_one_epoch(
                device=device,
                training=False,
                encoder=encoder,
                classifiers=phase2_ddp,
                scalers=phase2_scalers,
                optimizers=phase2_optimizers,
                schedulers=phase2_schedulers,
                wd_schedulers=phase2_wd_schedulers,
                data_loader=test_loader,
                amp_dtype=amp_dtype,
                finetuning=False,
                epoch=epoch,
                num_epochs=num_epochs,
                use_wandb=use_wandb,
                total_batches=total_batches,
                classifiers_kwargs=phase2_kwargs_use,
                wandb_prefix="Probe",
                partition_override="test",
            )
            logger.info(f"[Phase2 {epoch + 1:3d}] train+val: {train_acc:.3f}% test: {test_acc:.3f}%")
        else:
            logger.info(f"[Phase2 {epoch + 1:3d}] train+val: {train_acc:.3f}%")

        # Save phase 2 checkpoint
        if resume_checkpoint and rank == 0 and phase2_latest_path is not None:
            logger.warning("Skipping checkpointing for VTAB datasets")
        elif False:
            save_dict = {
                "classifiers": [c.state_dict() for c in phase2_classifiers],
                "opt": [o.state_dict() for o in phase2_optimizers],
                "scaler": None if phase2_scalers is None else [s.state_dict() for s in phase2_scalers],
                "epoch": epoch + 1,
                "total_batches": total_batches,
                "phase2_kwargs": phase2_kwargs_use,
            }
            safe_torch_save(save_dict, phase2_latest_path)

        # Check wall-time for preemption
        # Phase 2 is VTAB-only and never saves checkpoints, so always use
        # the no-checkpoint requeue path (request time for full restart).
        if epoch + 1 < num_epochs:
            time_epoch = time.time() - t_start_epoch
            preempted = check_time_and_requeue(
                timeout=timeout,
                time_step=time_epoch,
                use_wandb=use_wandb,
                rank=rank,
                logger=logger,
                total_steps_from_scratch=2 * num_epochs,
                steps_completed=num_epochs + (epoch + 1),
            )
            if preempted:
                return True

    # Log phase 1 winning hparams to wandb summary for traceability
    if use_wandb:
        import wandb

        for ckwargs in phase2_kwargs_use:
            clf_type = ckwargs["classifier_type"]
            wandb.run.summary[f"Probe/phase2/best_{clf_type}/phase1_best_code"] = ckwargs["phase1_best_code"]

    # Clean up phase 2 checkpoint on successful completion
    if cleanup and rank == 0 and phase2_latest_path is not None and os.path.exists(phase2_latest_path):
        os.remove(phase2_latest_path)
        logger.info(f"Cleanup: removed phase 2 checkpoint: {phase2_latest_path}")

    # Cleanup
    del phase2_classifiers, phase2_ddp, phase2_optimizers, phase2_schedulers, phase2_wd_schedulers, phase2_scalers
    torch.cuda.empty_cache()

    return False


def init_opt(classifiers, iterations_per_epoch, opt_kwargs, num_epochs, use_grad_scaler=False):
    optimizers, schedulers, wd_schedulers, scalers = [], [], [], []
    if not use_grad_scaler:
        scalers = None
    for c, kwargs in zip(classifiers, opt_kwargs):
        param_groups = lr_decay.param_groups_lrd(c, weight_decay=kwargs["wd_ref"], layer_decay=1.0)
        for pg in param_groups:
            pg["mc_warmup_steps"] = int(float(kwargs.get("warmup")) * iterations_per_epoch)
            pg["mc_lr_start"] = float(kwargs.get("lr_start"))
            pg["mc_lr_ref"] = float(kwargs.get("lr_ref"))
            pg["mc_lr_final"] = float(kwargs.get("lr_final"))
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


class MCWarmupCosineLRSchedule(object):

    def __init__(self, optimizer, T_max, last_epoch=-1):
        self.optimizer = optimizer
        self.T_max = T_max
        self._step = 0.0

    def step(self):
        self._step += 1
        for group in self.optimizer.param_groups:
            lr_ref = group["mc_lr_ref"]
            lr_final = group["mc_lr_final"]
            lr_start = group["mc_lr_start"]
            warmup_steps = group["mc_warmup_steps"]
            T_max = self.T_max
            if self._step < warmup_steps:
                progress = float(self._step) / float(max(1, warmup_steps))
                new_lr = lr_start + progress * (lr_ref - lr_start)
            else:
                # -- progress after warmup
                progress = float(self._step - warmup_steps) / float(max(1, T_max - warmup_steps))
                new_lr = max(
                    lr_final,
                    lr_final + (lr_ref - lr_final) * 0.5 * (1.0 + math.cos(math.pi * progress)),
                )
            group["lr"] = new_lr


class MCCosineWDSchedule(object):

    def __init__(self, optimizer, T_max):
        self.optimizer = optimizer
        self.T_max = T_max
        self._step = 0.0

    def step(self):
        self._step += 1
        progress = self._step / self.T_max

        for group in self.optimizer.param_groups:
            wd_ref = group["mc_wd_ref"]
            wd_final = group["mc_wd_final"]
            new_wd = wd_final + (wd_ref - wd_final) * 0.5 * (1.0 + math.cos(math.pi * progress))
            if wd_final <= wd_ref:
                new_wd = max(wd_final, new_wd)
            else:
                new_wd = min(wd_final, new_wd)
            if group.get("WD_exclude", False):
                group["weight_decay"] = 0.0
            else:
                group["weight_decay"] = new_wd
