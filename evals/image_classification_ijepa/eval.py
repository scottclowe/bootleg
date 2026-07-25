# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

"""I-JEPA-faithful ImageNet-1k linear evaluation.

Reproduces the linear-evaluation protocol described in I-JEPA (Assran et al.,
CVPR 2023, Appendix A.2 "Linear evaluation" and "ImageNet evaluations"):

- Frozen encoder; features are the **average-pooled patch tokens** (CLS/register
  tokens, if present, are dropped before pooling).
- Two readout representations are swept and the best is reported:
    1. ``last``  — average-pooled patch tokens of the last layer.
    2. ``cat4``  — concatenation of the average-pooled patch tokens of the last
                   4 transformer blocks.
- Two heads per representation: a bare linear layer, or a linear layer preceded
  by a (non-affine) BatchNorm. Best of the two is reported.
- **LARS** optimizer, large batch (default 16384), **50 epochs**, with a
  **step-wise LR schedule** that divides the LR by 10 every 15 epochs.
- The reference-LR / weight-decay grid is swept in parallel as independent heads
  (paper default: LR in {0.01, 0.05, 0.001}, WD in {0.0005, 0.0}).
- Minimal augmentation (random-resize-crop + horizontal flip), no mixup/cutmix,
  no label smoothing, no random erasing.

This is intentionally distinct from ``image_classification_frozen`` (which uses
AdamW + cosine and also offers attentive-pooling probes). Use this module when
you want numbers directly comparable to I-JEPA's Table 1/3 linear-eval results.

Because I-JEPA sweeps many (representation x head x LR x WD) configurations and
reports the best, so does this module: every combination is trained as an
independent head over a single shared (frozen) encoder forward pass, and the
best top-1 per head-type and overall is logged.
"""

import os
import time

_GLOBAL_T0 = time.time()

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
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
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torchvision import transforms

from evals._common.helper import init_model

# Reuse the frozen-probe training loop verbatim so that DDP-correct validation
# accounting, timing and wandb logging all behave identically to the rest of the
# eval suite. The dataloaders, however, are built locally with I-JEPA's minimal
# augmentation (random-resized-crop + horizontal flip only -- no color jitter,
# auto-augment, mixup or random erasing), so make_image_dataloader is used
# directly rather than the frozen probe's timm-based make_dataloader.
from evals.image_classification_frozen.eval import DEFAULT_NORMALIZATION, run_one_epoch
from evals.image_classification_ijepa.lars import LARS
from src.datasets.image_dataset import make_image_dataloader
from src.utils.checkpoint import safe_torch_save
from src.utils.distributed import init_distributed
from src.utils.logging import CSVLogger

_INTERPOLATION_MODES = {
    "bilinear": transforms.InterpolationMode.BILINEAR,
    "bicubic": transforms.InterpolationMode.BICUBIC,
    "nearest": transforms.InterpolationMode.NEAREST,
    "lanczos": transforms.InterpolationMode.LANCZOS,
}


def _build_transforms(resolution, crop_scale, interpolation, normalization):
    """I-JEPA linear-eval transforms: RRC + hflip (train), resize + center-crop (val)."""
    if normalization is None:
        normalization = DEFAULT_NORMALIZATION
    interp = _INTERPOLATION_MODES.get(interpolation, transforms.InterpolationMode.BILINEAR)
    mean, std = normalization
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(resolution, scale=tuple(crop_scale), interpolation=interp),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize(size=int(np.round(resolution * 256 / 224)), interpolation=interp),
            transforms.CenterCrop(size=resolution),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_transform, val_transform


logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)


# ----------------------------------------------------------------------- #
# Encoder wrapper: expose both readout representations as one tensor
# ----------------------------------------------------------------------- #


class MultiRepEncoder(nn.Module):
    """Wraps a frozen ViT and returns both readout representations at once.

    ``forward`` runs a single ``forward_layers`` pass and returns a tensor of
    shape ``(B, N, embed_dim + 4 * embed_dim)`` where token dimension ``N`` still
    includes any prefix (CLS/register) tokens. The first ``embed_dim`` channels
    are the last-layer representation (``final``); the remaining ``4 * embed_dim``
    channels are the concatenation of the last four block outputs. Each head
    slices out the channels it needs, so the elaborate ``run_one_epoch`` loop can
    treat the encoder output as a single opaque tensor.
    """

    def __init__(self, encoder, last4_keys):
        super().__init__()
        self.encoder = encoder
        self.last4_keys = list(last4_keys)
        self.needed = set(self.last4_keys) | {"final"}

    def forward(self, imgs, **kwargs):  # kwargs (e.g. remove_reg_tokens) ignored
        reps = self.encoder.forward_layers(imgs, layers=self.needed)
        last = reps["final"]
        cat4 = torch.cat([reps[k] for k in self.last4_keys], dim=-1)
        return torch.cat([last, cat4], dim=-1)


# ----------------------------------------------------------------------- #
# Linear-probe head: slice channels -> drop prefix tokens -> avg-pool -> (BN) -> linear
# ----------------------------------------------------------------------- #


class IJEPALinearProbe(nn.Module):
    def __init__(self, in_dim, num_classes, prefix_tokens, use_bn, feat_slice):
        super().__init__()
        self.start, self.end = feat_slice
        self.prefix_tokens = prefix_tokens
        self.bn = nn.BatchNorm1d(in_dim, affine=False) if use_bn else nn.Identity()
        self.fc = nn.Linear(in_dim, num_classes)
        nn.init.trunc_normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, feats):
        x = feats[..., self.start : self.end]  # (B, N, in_dim)
        x = x[:, self.prefix_tokens :]  # drop CLS + register tokens
        x = x.mean(dim=1)  # average-pool over patch tokens -> (B, in_dim)
        x = self.bn(x)
        return self.fc(x)


# ----------------------------------------------------------------------- #
# Optimizer + schedulers (LARS + step-wise LR decay, constant WD)
# ----------------------------------------------------------------------- #


class StepLRSchedule:
    """LR = base_lr * gamma ** floor(epoch / step_size), with optional linear warmup.

    Matches I-JEPA's "learning rate with a step-wise decay, dividing it by a
    factor of 10 every 15 epochs". ``step()`` is called once per iteration.
    """

    def __init__(self, optimizer, base_lr, iters_per_epoch, step_size=15, gamma=0.1, warmup_epochs=0):
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.ipe = max(1, int(iters_per_epoch))
        self.step_size = float(step_size)
        self.gamma = float(gamma)
        self.warmup_epochs = float(warmup_epochs)
        self._step = 0

    def step(self):
        self._step += 1
        epoch = self._step / self.ipe
        if self.warmup_epochs > 0 and epoch < self.warmup_epochs:
            lr = self.base_lr * (epoch / self.warmup_epochs)
        else:
            lr = self.base_lr * (self.gamma ** math.floor(epoch / self.step_size))
        for g in self.optimizer.param_groups:
            g["lr"] = lr
        return lr


class NoOpSchedule:
    """Placeholder WD scheduler; LARS uses the constant WD set at construction."""

    def step(self):
        return None


def init_opt(
    heads,
    kwargs_list,
    iterations_per_epoch,
    num_epochs,
    step_size,
    gamma,
    warmup_epochs,
    momentum,
    trust_coefficient,
):
    optimizers, schedulers, wd_schedulers = [], [], []
    for head, kw in zip(heads, kwargs_list):
        opt = LARS(
            head.parameters(),
            lr=kw["base_lr"],
            weight_decay=kw["wd"],
            momentum=momentum,
            trust_coefficient=trust_coefficient,
        )
        optimizers.append(opt)
        schedulers.append(
            StepLRSchedule(
                opt,
                base_lr=kw["base_lr"],
                iters_per_epoch=iterations_per_epoch,
                step_size=step_size,
                gamma=gamma,
                warmup_epochs=warmup_epochs,
            )
        )
        wd_schedulers.append(NoOpSchedule())
    # scalers = None: LARS runs in bf16 autocast without a grad scaler.
    return optimizers, None, schedulers, wd_schedulers


# ----------------------------------------------------------------------- #
# Head construction (representation x head-norm x LR x WD grid)
# ----------------------------------------------------------------------- #


def build_heads(encoder, prefix_tokens, num_classes, representations, head_norms, base_lrs, weight_decays, device):
    """Build one IJEPALinearProbe per (representation, head-norm, base_lr, wd)."""
    embed_dim = encoder.embed_dim
    # Channel layout of MultiRepEncoder output: [ last(D) | cat4(4D) ].
    slices = {"last": (0, embed_dim), "cat4": (embed_dim, embed_dim + 4 * embed_dim)}
    in_dims = {"last": embed_dim, "cat4": 4 * embed_dim}

    heads, kwargs_list = [], []
    for rep in representations:
        if rep not in slices:
            raise ValueError(f"Unknown representation '{rep}'. Choose from {list(slices)}.")
        for norm in head_norms:
            use_bn = norm in ("bn", "batchnorm", True)
            for base_lr in base_lrs:
                for wd in weight_decays:
                    head = IJEPALinearProbe(
                        in_dim=in_dims[rep],
                        num_classes=num_classes,
                        prefix_tokens=prefix_tokens,
                        use_bn=use_bn,
                        feat_slice=slices[rep],
                    )
                    head = nn.SyncBatchNorm.convert_sync_batchnorm(head)
                    heads.append(head.to(device))
                    clf_type = f"{rep}_{'bn' if use_bn else 'lin'}"
                    kwargs_list.append(
                        {
                            "classifier_type": clf_type,
                            "classifier_type_sh": clf_type,
                            "classifier_code": f"{clf_type}_lr{base_lr}_wd{wd}",
                            "base_lr": float(base_lr),
                            "wd": float(wd),
                        }
                    )
    return heads, kwargs_list


# ----------------------------------------------------------------------- #
# Main
# ----------------------------------------------------------------------- #


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
    vtab_dataset=None,
):
    if pretrained_checkpoint is not None:
        logger.info(f"Using pretrained checkpoint override: {pretrained_checkpoint}")
        pretrain_folder, ckp_fname = os.path.split(pretrained_checkpoint)
        args_eval["pretrain"]["folder"] = pretrain_folder
        args_eval["pretrain"]["checkpoint"] = ckp_fname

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
    dataset_name = args_data["dataset_name"]
    num_classes = args_data["num_classes"]
    root_path = args_data.get("root_path", "")
    image_folder = args_data.get("image_folder", None)
    resolution = args_data.get("resolution", args_data.get("crop_size", 224))
    crop_scale = args_data.get("crop_scale", (0.08, 1.0))
    interpolation = args_data.get("interpolation", "bilinear")
    normalization = args_data.get("normalization", None)
    persistent_workers = args_data.get("persistent_workers", True)
    subset_file = args_data.get("subset_file", None)
    copy_data = args_data.get("copy_data", None)
    dataloader_timeout = args_data.get("timeout", 300)

    # -- OPTIMIZATION
    args_opt = args_eval["optimization"]
    total_batch_size = args_opt["batch_size"]
    num_epochs = args_opt["num_epochs"]
    use_bfloat16 = args_opt.get("use_bfloat16", "bfloat16")
    step_size = args_opt.get("lr_step_size", 15)
    gamma = args_opt.get("lr_gamma", 0.1)
    warmup_epochs = args_opt.get("warmup_epochs", 0)
    momentum = args_opt.get("momentum", 0.9)
    trust_coefficient = args_opt.get("trust_coefficient", 0.001)
    if use_bfloat16 in ("bfloat16", torch.bfloat16):
        amp_dtype = torch.bfloat16
    elif use_bfloat16 in ("float16", torch.float16):
        amp_dtype = torch.float16
    elif use_bfloat16:
        amp_dtype = torch.float16
    else:
        amp_dtype = None

    # -- PROBE SWEEP GRID (I-JEPA Appendix A.2 defaults)
    args_probe = args_eval.get("probe", {})
    base_lrs = args_probe.get("base_lrs", [0.01, 0.05, 0.001])
    weight_decays = args_probe.get("weight_decays", [0.0005, 0.0])
    representations = args_probe.get("representations", ["last", "cat4"])
    head_norms = args_probe.get("head_norms", ["none", "bn"])

    # -- ENCODER OVERWRITE ARGS
    args_eval.setdefault("encoder", {})
    drop_path_rate = args_eval["encoder"].get("drop_path_rate", 0.0)
    remove_final_norm = args_eval["encoder"].get("remove_final_norm", False)

    global_seed = args_eval.get("seed", 0)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    resume_checkpoint = args_eval.get("resume_checkpoint", False) or resume_preempt

    # -- LOGGING
    args_logging = args_eval["logging"]
    eval_tag = args_logging.get("tag", args_eval.get("tag", None))
    write_tag = "probe"
    use_wandb = args_logging.get("use_wandb", False)
    if eval_tag is None and args_eval.get("config_file") is not None:
        eval_tag = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
    args_logging["tag"] = eval_tag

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
        logger.setLevel(logging.WARNING)
        use_wandb = False

    # -- pretrained encoder (native models only; needs forward_layers)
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
    if not hasattr(encoder, "forward_layers"):
        raise ValueError(
            "image_classification_ijepa requires a native VisionTransformer encoder exposing"
            " forward_layers() (for the concat-last-4 readout). Third-party encoders are not supported."
        )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    if model_name is None:
        model_name = pretraining_info["config"]["meta"]["model_name"]
    num_cls_tokens = getattr(encoder, "num_cls_tokens", 0)
    num_reg_tokens = getattr(encoder, "num_reg_tokens", 0)
    prefix_tokens = num_cls_tokens + num_reg_tokens
    depth = len(encoder.blocks)
    if depth < 4:
        raise ValueError(f"Encoder must have >=4 blocks for the concat-last-4 readout; got {depth}.")
    last4_keys = [f"block{i}.out" for i in range(depth - 4, depth)]
    logger.info(f"Readout: last-layer 'final' + concat of {last4_keys}; prefix_tokens={prefix_tokens}")

    # -- wrap encoder so run_one_epoch sees one tensor with both representations
    wrapped_encoder = MultiRepEncoder(encoder, last4_keys).to(device)
    wrapped_encoder.eval()

    # -- build sweep heads
    heads, classifiers_kwargs = build_heads(
        encoder=encoder,
        prefix_tokens=prefix_tokens,
        num_classes=num_classes,
        representations=representations,
        head_norms=head_norms,
        base_lrs=base_lrs,
        weight_decays=weight_decays,
        device=device,
    )
    logger.info(f"Built {len(heads)} probe heads across {len(representations)} representation(s).")

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "image_classification_ijepa/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    os.makedirs(folder, exist_ok=True)
    log_file = os.path.join(folder, f"{write_tag}_r{rank}.csv")
    latest_path = os.path.join(folder, f"{write_tag}-latest.pth.tar")

    # -- data loaders (I-JEPA linear eval: RRC + hflip on train, resize+crop on val)
    train_transform, val_transform = _build_transforms(resolution, crop_scale, interpolation, normalization)
    _, train_loader, _ = make_image_dataloader(
        transform=train_transform,
        batch_size=batch_size,
        dataset_name=dataset_name,
        root_path=root_path,
        image_folder=image_folder,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        training=True,
        subset_file=subset_file,
        epoch=0,
        seed=global_seed,
        copy_data=copy_data,
        timeout=dataloader_timeout,
    )
    _, val_loader, _ = make_image_dataloader(
        transform=val_transform,
        batch_size=batch_size,
        dataset_name=dataset_name,
        root_path=root_path,
        image_folder=image_folder,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        training=False,
        copy_data=copy_data,
        timeout=dataloader_timeout,
    )
    ipe = len(train_loader)
    logger.info(f"Dataloader created... iterations per epoch: {ipe}")

    # -- optimizers and schedulers
    optimizers, scalers, schedulers, wd_schedulers = init_opt(
        heads=heads,
        kwargs_list=classifiers_kwargs,
        iterations_per_epoch=ipe,
        num_epochs=num_epochs,
        step_size=step_size,
        gamma=gamma,
        warmup_epochs=warmup_epochs,
        momentum=momentum,
        trust_coefficient=trust_coefficient,
    )

    criterion = torch.nn.CrossEntropyLoss()

    if rank == 0:
        csv_logger = CSVLogger(log_file, ("%d", "epoch"), ("%.5f", "train"), ("%.5f", "val"))

    # -- resume
    start_epoch = 0
    wandb_run_id = None
    best_val_per_classifier = np.full(len(heads), -1.0)
    if os.path.exists(latest_path):
        logger.info(f"Loading checkpoint from {latest_path}")
        checkpoint = torch.load(latest_path, map_location="cpu")
        start_epoch = checkpoint["epoch"]
        for h, sd in zip(heads, checkpoint["classifiers"]):
            h.load_state_dict(sd)
        for o, sd in zip(optimizers, checkpoint["opt"]):
            o.load_state_dict(sd)
        wandb_run_id = checkpoint.get("run_id", None)
        if "best_val_per_classifier" in checkpoint and len(checkpoint["best_val_per_classifier"]) == len(heads):
            best_val_per_classifier = np.array(checkpoint["best_val_per_classifier"])
        for _ in range(start_epoch * ipe):
            for s in schedulers:
                s.step()
            for wds in wd_schedulers:
                wds.step()

    # -- DDP wrap classifier heads (encoder is frozen, so it is not wrapped)
    from src.slurm_node_tracker import ddp_init_sentinel

    with ddp_init_sentinel():
        heads_ddp = [DistributedDataParallel(h, static_graph=True, bucket_cap_mb=100) for h in heads]

    # -- wandb
    if use_wandb:
        import wandb

        wandb_run_name = f"{eval_tag}__" + os.path.basename(pretrain_folder.strip("/"))
        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "image_classification_ijepa", "probe", "linear", "ijepa_linprobe", eval_tag]
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            "dir": folder,
            "job_type": "probe",
            "tags": tags,
            "settings": wandb.Settings(init_timeout=120),
        }
        if start_epoch == 0:
            wandb_args["resume"] = "never"
        elif wandb_run_id is not None:
            wandb_args["resume"] = "must"
        try:
            wandb.init(**wandb_args)
        except Exception as e:
            logger.info(f"Failed to initialize wandb: {e}")
            wandb_args["resume"] = "allow"
            wandb.init(**wandb_args)

    def save_checkpoint(epoch, best):
        if not resume_checkpoint or rank != 0:
            return
        save_dict = {
            "classifiers": [h.state_dict() for h in heads],
            "opt": [o.state_dict() for o in optimizers],
            "epoch": epoch,
            "batch_size": batch_size,
            "world_size": world_size,
            "config": args_eval,
            "run_id": wandb_run_id,
            "best_val_per_classifier": best.tolist(),
            "classifiers_kwargs": classifiers_kwargs,
        }
        safe_torch_save(save_dict, latest_path)

    # -- TRAIN LOOP
    total_batches = None
    for epoch in range(start_epoch, num_epochs):
        t_start_epoch = time.time()
        logger.info("Epoch %d" % (epoch + 1))
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        random.seed(global_seed + rank + epoch * world_size)
        np.random.seed(global_seed + rank + epoch * world_size)
        torch.manual_seed(global_seed + rank + epoch * world_size)

        train_acc, total_batches, _ = run_one_epoch(
            device=device,
            training=True,
            encoder=wrapped_encoder,
            classifiers=heads_ddp,
            scalers=scalers,
            optimizers=optimizers,
            schedulers=schedulers,
            wd_schedulers=wd_schedulers,
            data_loader=train_loader,
            amp_dtype=amp_dtype,
            finetuning=False,
            criterion=criterion,
            mixup_fn=None,
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            wandb_prefix="IJProbe",
            classifiers_kwargs=classifiers_kwargs,
        )

        val_acc, _, val_per_classifier = run_one_epoch(
            device=device,
            training=False,
            encoder=wrapped_encoder,
            classifiers=heads_ddp,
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
            wandb_prefix="IJProbe",
            classifiers_kwargs=classifiers_kwargs,
        )

        best_val_per_classifier = np.maximum(best_val_per_classifier, val_per_classifier)
        logger.info(
            "[%5d] train: %.3f%% test: %.3f%% (best: %.3f%%)"
            % (epoch + 1, train_acc, val_acc, best_val_per_classifier.max())
        )
        if rank == 0:
            csv_logger.log(epoch + 1, train_acc, val_acc)
        save_checkpoint(epoch + 1, best_val_per_classifier)

        if epoch + 1 < num_epochs and resume_checkpoint:
            from evals.scaffold import check_time_and_requeue

            preempted = check_time_and_requeue(
                timeout=timeout,
                time_step=time.time() - t_start_epoch,
                use_wandb=use_wandb,
                rank=rank,
                logger=logger,
                steps_remaining=num_epochs - (epoch + 1),
            )
            if preempted:
                return

    logger.info(f"Best val top-1 across all heads: {best_val_per_classifier.max():.3f}%")
    if use_wandb:
        import wandb

        wandb.finish(exit_code=0)
