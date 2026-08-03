# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

"""I-JEPA-faithful ImageNet-1k linear evaluation.

Reproduces the linear-evaluation protocol described in I-JEPA (Assran et al.,
CVPR 2023, Appendix A.2 "Linear evaluation" and "ImageNet evaluations"):

- Frozen encoder; the paper's readout is the **average-pooled patch tokens**
  (CLS/register tokens, if present, are dropped before pooling).
- Two readout representations are swept and the best is reported:
    1. ``last``  — the output of the **last transformer block**, i.e. taken
                   *before* the pretrained final LayerNorm.
    2. ``cat4``  — concatenation of the outputs of the last 4 transformer
                   blocks (``last`` is exactly its final quarter).
  Both are pre-final-norm, matching the MAE/BEiT frozen-eval convention used by
  the rest of this repo's evals: cut the pretrained final LayerNorm and let the
  probe learn a fresh one (the ``bn`` head below). ``encoder.remove_final_norm``
  is therefore a no-op here and is ignored.
- Two heads per representation: a bare linear layer, or a linear layer preceded
  by a (non-affine) BatchNorm. Best of the two is reported.
- Readouts (``probe.readouts``): ``avg`` (paper) and/or ``cls``. ``cls`` is
  swept alongside ``avg`` for every CLS-bearing encoder, as in this repo's other
  frozen probes, so both numbers can be reported; it is dropped automatically
  for encoders without a CLS token.
- **LARS** optimizer, large batch (default 16384), **50 epochs**, with a
  **step-wise LR schedule** that divides the LR by 10 every 15 epochs.
- The reference-LR / weight-decay grid is swept in parallel as independent heads
  (paper default: LR in {0.01, 0.05, 0.001}, WD in {0.0005, 0.0}).
- ``optimization.lr_scaling`` controls how those *reference* LRs become
  *effective* LRs: ``none`` uses them verbatim, ``linear`` applies MAE's
  ``lr = ref_lr * total_batch_size / lr_ref_batch_size`` (x64 at batch 16384
  against the default reference batch of 256). The paper says "reference
  learning rate", which is VISSL/MAE ``blr`` terminology and so implies
  ``linear``, but it never states the rule explicitly -- hence the switch.
- Minimal augmentation (random-resize-crop + horizontal flip), no mixup/cutmix,
  no label smoothing, no random erasing.
- ``optimization.accum_steps`` (equivalently ``optimization.micro_batch_size``)
  splits the per-GPU batch into micro-batches and accumulates gradients over
  them, so a ViT-H -- especially at 448px -- fits without changing the effective
  batch of 16384 or the LR scaling derived from it. Accumulation is exact for the
  ``lin`` heads; the ``bn`` heads normalize over the micro-batch instead of the
  effective batch, which the run warns about.

This is intentionally distinct from ``image_classification_frozen`` (which uses
AdamW + cosine and also offers attentive-pooling probes). Use this module when
you want numbers directly comparable to I-JEPA's Table 1/3 linear-eval results.

Because I-JEPA sweeps many (readout x representation x head x LR x WD)
configurations and reports the best, so does this module: every combination is
trained as an independent head over a single shared (frozen) encoder forward
pass, and the best top-1 per head-type is logged each epoch. Note that the
reported number is the **final epoch's** best-over-heads value (that is what
lands in the wandb run summary); the max-over-epochs tracked internally is a
console/checkpoint diagnostic only and is never logged.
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
from evals._common.third_party import load_pretrained_model as load_third_party_model

# Reuse the frozen-probe training loop verbatim so that DDP-correct validation
# accounting, timing and wandb logging all behave identically to the rest of the
# eval suite. The dataloaders, however, are built locally with I-JEPA's minimal
# augmentation (random-resized-crop + horizontal flip only -- no color jitter,
# auto-augment, mixup or random erasing), so make_image_dataloader is used
# directly rather than the frozen probe's timm-based make_dataloader.
from evals.image_classification_frozen.eval import DEFAULT_NORMALIZATION, run_one_epoch
from evals.image_classification_ijepa.lars import LARS
from src.datasets.image_dataset import make_image_dataloader
from src.knn import _extract_layers_with_hooks, _resolve_forward_layers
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


def _encoder_geometry(encoder):
    """Return ``(depth, num_cls_tokens, num_reg_tokens)`` for native or third-party ViTs.

    Native ViTs and the timm/torchvision wrappers declare ``num_cls_tokens`` /
    ``num_reg_tokens`` directly. Bare third-party modules (the ``mae``,
    ``data2vec`` and ``dinov2`` paths return timm-style ``VisionTransformer``
    objects) do not, so fall back to timm's ``num_prefix_tokens`` -- getting this
    wrong would silently average the CLS token into the ``avg`` readout and drop
    the ``cls`` readout entirely.
    """
    inner = getattr(encoder, "model", encoder)
    blocks = getattr(encoder, "blocks", None)
    if blocks is None:
        blocks = getattr(inner, "blocks", None)
    if blocks is None:
        raise ValueError(
            f"Cannot determine encoder depth: {type(encoder).__name__} exposes no .blocks"
            " (needed to name the last four block outputs for the concat-last-4 readout)."
        )
    # DINOv2 nests blocks as ModuleList[ModuleList[Block]]; flatten to count.
    try:
        first = blocks[0]
    except (IndexError, TypeError):
        first = None
    if isinstance(first, (nn.ModuleList, nn.Sequential)):
        depth = sum(len(chunk) for chunk in blocks)
    else:
        depth = len(blocks)

    if hasattr(encoder, "num_cls_tokens") or hasattr(inner, "num_cls_tokens"):
        src = encoder if hasattr(encoder, "num_cls_tokens") else inner
        return depth, getattr(src, "num_cls_tokens", 0), getattr(src, "num_reg_tokens", 0)

    # timm convention: num_prefix_tokens = cls + registers, with cls first.
    n_prefix = getattr(inner, "num_prefix_tokens", None)
    if n_prefix is None:
        n_prefix = 1 if getattr(inner, "cls_token", None) is not None else 0
    n_cls = 1 if getattr(inner, "cls_token", None) is not None else 0
    logger.info(
        f"Encoder {type(encoder).__name__} does not declare num_cls_tokens;"
        f" inferred from timm attributes: prefix={n_prefix}, cls={n_cls}"
    )
    return depth, n_cls, max(0, n_prefix - n_cls)


class MultiRepEncoder(nn.Module):
    """Wraps a frozen ViT and returns both readout representations at once.

    ``forward`` runs a single ``forward_layers`` pass and returns a tensor of
    shape ``(B, N, 4 * embed_dim)`` where token dimension ``N`` still includes
    any prefix (CLS/register) tokens: the concatenation of the outputs of the
    last four transformer blocks, oldest first. The ``cat4`` representation is
    the whole tensor; the ``last`` representation is its final ``embed_dim``
    channels (the last block's output). Both are taken *before* the pretrained
    final LayerNorm -- the MAE frozen-eval convention -- so the encoder's own
    ``norm`` never enters the readout. Each head slices out the channels it
    needs, so the elaborate ``run_one_epoch`` loop can treat the encoder output
    as a single opaque tensor.

    Native encoders and the timm/torchvision wrappers expose ``forward_layers``;
    third-party paths that return a bare module (``mae``, ``data2vec``,
    ``dinov2``) are handled by the shared forward-hook fallback, which yields the
    same full ``(B, N, D)`` tensors per block.
    """

    def __init__(self, encoder, last4_keys):
        super().__init__()
        self.encoder = encoder
        self.last4_keys = list(last4_keys)
        self.needed = set(self.last4_keys)
        self.forward_layers_fn = _resolve_forward_layers(encoder)

    def forward(self, imgs, **kwargs):  # kwargs (e.g. remove_reg_tokens) ignored
        if self.forward_layers_fn is not None:
            reps = self.forward_layers_fn(imgs, layers=self.needed)
        else:
            reps = _extract_layers_with_hooks(self.encoder, imgs, self.needed)
        missing = [k for k in self.last4_keys if k not in reps]
        if missing:
            raise RuntimeError(
                f"Encoder {type(self.encoder).__name__} did not return block outputs {missing};"
                f" got {sorted(reps)}. The concat-last-4 readout needs all four."
            )
        return torch.cat([reps[k] for k in self.last4_keys], dim=-1)


# ----------------------------------------------------------------------- #
# Linear-probe head: slice channels -> pool tokens -> (BN) -> linear
# ----------------------------------------------------------------------- #


class IJEPALinearProbe(nn.Module):
    """Slice a representation out of the packed encoder output, pool, classify.

    ``readout='avg'`` drops the prefix (CLS + register) tokens and averages over
    patch tokens, which is I-JEPA's protocol. ``readout='cls'`` instead takes the
    CLS token(s) and flattens them, mirroring ``src.models.classifiers.
    CLSClassifier`` so the number is comparable with this repo's other probes.
    """

    def __init__(self, in_dim, num_classes, prefix_tokens, cls_tokens, readout, use_bn, feat_slice):
        super().__init__()
        if readout not in ("avg", "cls"):
            raise ValueError(f"Unknown readout '{readout}'. Choose from ('avg', 'cls').")
        if readout == "cls" and cls_tokens < 1:
            raise ValueError("readout='cls' requires an encoder with at least one CLS token.")
        self.start, self.end = feat_slice
        self.prefix_tokens = prefix_tokens
        self.cls_tokens = cls_tokens
        self.readout = readout
        pool_dim = in_dim * cls_tokens if readout == "cls" else in_dim
        self.bn = nn.BatchNorm1d(pool_dim, affine=False) if use_bn else nn.Identity()
        self.fc = nn.Linear(pool_dim, num_classes)
        nn.init.trunc_normal_(self.fc.weight, std=0.01)
        nn.init.zeros_(self.fc.bias)

    def forward(self, feats):
        x = feats[..., self.start : self.end]  # (B, N, in_dim)
        if self.readout == "cls":
            x = x[:, : self.cls_tokens].flatten(1)  # -> (B, cls_tokens * in_dim)
        else:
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
            lr=kw["lr"],
            weight_decay=kw["wd"],
            momentum=momentum,
            trust_coefficient=trust_coefficient,
        )
        optimizers.append(opt)
        schedulers.append(
            StepLRSchedule(
                opt,
                base_lr=kw["lr"],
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


def resolve_lr_scale(lr_scaling, total_batch_size, lr_ref_batch_size):
    """Map the ``lr_scaling`` config value to a multiplier on the reference LRs.

    ``none``/``False``/``None`` -> 1.0 (reference LRs used verbatim).
    ``linear``                  -> ``total_batch_size / lr_ref_batch_size``, the
                                   MAE/VISSL ``blr`` convention that I-JEPA's
                                   "reference learning rate" wording implies.
    A number                    -> used directly as the multiplier.
    """
    if lr_scaling is None or lr_scaling is False or (isinstance(lr_scaling, str) and lr_scaling.lower() == "none"):
        return 1.0
    if isinstance(lr_scaling, str) and lr_scaling.lower() == "linear":
        if lr_ref_batch_size <= 0:
            raise ValueError(f"lr_ref_batch_size must be positive; got {lr_ref_batch_size}")
        return float(total_batch_size) / float(lr_ref_batch_size)
    if isinstance(lr_scaling, (int, float)):
        return float(lr_scaling)
    raise ValueError(f"Unknown lr_scaling '{lr_scaling}'. Choose from ('none', 'linear') or give a number.")


def resolve_accum_steps(accum_steps, micro_batch_size, batch_size_per_gpu):
    """Resolve ``(accum_steps, micro_batch_size)`` from the two equivalent knobs.

    The protocol pins the *effective* batch at 16384, which at eight GPUs is 2048
    images per GPU through the encoder -- too much for a ViT-H, and much too much
    at 448px. Gradient accumulation splits that per-GPU batch into ``accum_steps``
    micro-batches, leaving the effective batch (and therefore the LR scaling) alone.

    Either knob may be given, and they mean the same thing from opposite ends:
    ``optimization.accum_steps`` is MAE's ``accum_iter``, while
    ``optimization.micro_batch_size`` names the per-GPU batch that actually has to
    fit in memory and so is portable across world sizes (``accum_steps`` is not:
    the per-GPU batch it has to divide changes with the number of GPUs).
    """
    if micro_batch_size is not None:
        micro_batch_size = int(micro_batch_size)
        if micro_batch_size < 1:
            raise ValueError(f"optimization.micro_batch_size must be >= 1; got {micro_batch_size}")
        if batch_size_per_gpu % micro_batch_size != 0:
            raise ValueError(
                f"optimization.micro_batch_size ({micro_batch_size}) must divide the per-GPU batch "
                f"({batch_size_per_gpu} = batch_size / world_size)."
            )
        derived = batch_size_per_gpu // micro_batch_size
        if accum_steps is not None and int(accum_steps) != derived:
            raise ValueError(
                f"optimization.accum_steps ({accum_steps}) and optimization.micro_batch_size "
                f"({micro_batch_size}) disagree: the per-GPU batch of {batch_size_per_gpu} implies "
                f"accum_steps={derived}. Set one or the other, not both."
            )
        return derived, micro_batch_size

    accum_steps = 1 if accum_steps is None else int(accum_steps)
    if accum_steps < 1:
        raise ValueError(f"optimization.accum_steps must be >= 1; got {accum_steps}")
    if batch_size_per_gpu % accum_steps != 0:
        raise ValueError(
            f"optimization.accum_steps ({accum_steps}) must divide the per-GPU batch "
            f"({batch_size_per_gpu} = batch_size / world_size)."
        )
    return accum_steps, batch_size_per_gpu // accum_steps


def build_heads(
    encoder,
    prefix_tokens,
    cls_tokens,
    num_classes,
    readouts,
    representations,
    head_norms,
    base_lrs,
    weight_decays,
    lr_scale,
    device,
):
    """Build one IJEPALinearProbe per (readout, representation, head-norm, base_lr, wd)."""
    embed_dim = encoder.embed_dim
    # Channel layout of MultiRepEncoder output: the last four block outputs,
    # oldest first, so `last` is the final quarter of `cat4`.
    slices = {"cat4": (0, 4 * embed_dim), "last": (3 * embed_dim, 4 * embed_dim)}
    in_dims = {"cat4": 4 * embed_dim, "last": embed_dim}

    heads, kwargs_list = [], []
    for readout in readouts:
        if readout == "cls" and cls_tokens < 1:
            raise ValueError("readout='cls' requested but the encoder has no CLS token.")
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
                            cls_tokens=cls_tokens,
                            readout=readout,
                            use_bn=use_bn,
                            feat_slice=slices[rep],
                        )
                        head = nn.SyncBatchNorm.convert_sync_batchnorm(head)
                        heads.append(head.to(device))
                        clf_type = f"{readout}_{rep}_{'bn' if use_bn else 'lin'}"
                        kwargs_list.append(
                            {
                                "classifier_type": clf_type,
                                "classifier_type_sh": clf_type,
                                # Code carries the *reference* LR so head codes line
                                # up across the scaled and unscaled sweeps.
                                "classifier_code": f"{clf_type}_lr{base_lr}_wd{wd}",
                                "base_lr": float(base_lr),
                                "lr": float(base_lr) * lr_scale,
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
    if third_party_checkpoint is not None:
        logger.info(f"Using third-party checkpoint: {third_party_checkpoint}")
        args_eval["pretrain"]["folder"] = os.path.join(str(third_party_checkpoint), pretrained_checkpoint or "")
        args_eval["pretrain"]["checkpoint"] = pretrained_checkpoint or ""
    elif pretrained_checkpoint is not None:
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
    pretrained_path = os.path.join(pretrain_folder, ckp_fname) if pretrain_folder and ckp_fname else None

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
    # Gradient accumulation: split the per-GPU batch without touching the
    # effective batch (and hence without touching the LR scaling). See
    # resolve_accum_steps for how the two knobs relate.
    cfg_accum_steps = args_opt.get("accum_steps", None)
    cfg_micro_batch_size = args_opt.get("micro_batch_size", None)
    use_bfloat16 = args_opt.get("use_bfloat16", "bfloat16")
    step_size = args_opt.get("lr_step_size", 15)
    gamma = args_opt.get("lr_gamma", 0.1)
    warmup_epochs = args_opt.get("warmup_epochs", 0)
    momentum = args_opt.get("momentum", 0.9)
    trust_coefficient = args_opt.get("trust_coefficient", 0.001)
    # How the reference LRs become effective LRs. I-JEPA says "reference learning
    # rate" (VISSL/MAE blr terminology, which implies linear batch scaling) but
    # never writes the rule down, so both readings are runnable.
    lr_scaling = args_opt.get("lr_scaling", "none")
    lr_ref_batch_size = args_opt.get("lr_ref_batch_size", 256)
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
    # "avg" is I-JEPA's protocol; "cls" is swept alongside it whenever the
    # encoder has a CLS token, matching this repo's other frozen probes.
    readouts = args_probe.get("readouts", ["avg", "cls"])

    # -- ENCODER OVERWRITE ARGS
    args_eval.setdefault("encoder", {})
    drop_path_rate = args_eval["encoder"].get("drop_path_rate", 0.0)
    if args_eval["encoder"].get("remove_final_norm", False):
        logger.warning(
            "encoder.remove_final_norm has no effect in image_classification_ijepa:"
            " both readouts are block outputs taken before the final LayerNorm."
        )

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
    accum_steps, micro_batch_size = resolve_accum_steps(cfg_accum_steps, cfg_micro_batch_size, batch_size)
    args_opt["accum_steps"] = accum_steps
    args_opt["micro_batch_size"] = micro_batch_size
    args_eval["data"]["world_size"] = world_size
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    logger.info(
        f"Batch: {total_batch_size} total = {world_size} rank(s) x {accum_steps} accum step(s)"
        f" x {micro_batch_size} images"
    )
    if rank > 0:
        logger.setLevel(logging.WARNING)
        use_wandb = False

    # -- pretrained encoder (native or third-party; see _encoder_geometry)
    if third_party_checkpoint is not None:
        encoder, pretraining_info = load_third_party_model(
            model_type=third_party_checkpoint,
            model_name=pretrained_checkpoint or ckp_fname,
            img_size=resolution,
            device=device,
            checkpoint_key=checkpoint_key,
        )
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
            remove_final_norm=False,  # readouts are pre-norm block outputs; see module docstring
            checkpoint_key=checkpoint_key,
            use_sdpa=use_sdpa,
        )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    if model_name is None:
        model_name = pretraining_info.get("config", {}).get("meta", {}).get("model_name", "vit_base")
    depth, num_cls_tokens, num_reg_tokens = _encoder_geometry(encoder)
    prefix_tokens = num_cls_tokens + num_reg_tokens
    if depth < 4:
        raise ValueError(f"Encoder must have >=4 blocks for the concat-last-4 readout; got {depth}.")
    last4_keys = [f"block{i}.out" for i in range(depth - 4, depth)]
    logger.info(
        f"Readout blocks (pre-final-norm): {last4_keys}; 'last' = {last4_keys[-1]};"
        f" prefix_tokens={prefix_tokens} (cls={num_cls_tokens}, reg={num_reg_tokens})"
    )

    # -- drop the CLS readout for encoders that have no CLS token
    if "cls" in readouts and num_cls_tokens < 1:
        logger.info("Encoder has no CLS token; dropping the 'cls' readout from the sweep.")
        readouts = [r for r in readouts if r != "cls"]
    if not readouts:
        raise ValueError("No usable readouts left; set probe.readouts to include 'avg'.")

    # -- wrap encoder so run_one_epoch sees one tensor with both representations
    wrapped_encoder = MultiRepEncoder(encoder, last4_keys).to(device)
    wrapped_encoder.eval()

    # -- reference LR -> effective LR
    lr_scale = resolve_lr_scale(lr_scaling, total_batch_size, lr_ref_batch_size)
    logger.info(
        f"LR scaling '{lr_scaling}' (ref batch {lr_ref_batch_size}, total batch {total_batch_size})"
        f" -> x{lr_scale:g}: " + ", ".join(f"{lr:g}->{lr * lr_scale:g}" for lr in base_lrs)
    )

    # -- build sweep heads
    heads, classifiers_kwargs = build_heads(
        encoder=encoder,
        prefix_tokens=prefix_tokens,
        cls_tokens=num_cls_tokens,
        num_classes=num_classes,
        readouts=readouts,
        representations=representations,
        head_norms=head_norms,
        base_lrs=base_lrs,
        weight_decays=weight_decays,
        lr_scale=lr_scale,
        device=device,
    )
    logger.info(
        f"Built {len(heads)} probe heads: readouts={readouts} x representations={representations}"
        f" x head_norms={head_norms} x {len(base_lrs)} LR(s) x {len(weight_decays)} WD(s)."
    )
    if accum_steps > 1 and any(norm in ("bn", "batchnorm", True) for norm in head_norms):
        logger.warning(
            f"accum_steps={accum_steps}: the 'bn' heads normalize over the {micro_batch_size * world_size}-image"
            f" micro-batch (SyncBatchNorm across ranks), not the {total_batch_size}-image effective batch."
            " The 'lin' heads are unaffected -- accumulation is exact for them."
        )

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
        batch_size=micro_batch_size,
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
        batch_size=micro_batch_size,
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
    # The LR schedule is expressed in epochs, so it must advance per *optimizer*
    # step; a short trailing accumulation window still steps, hence the ceil.
    steps_per_epoch = math.ceil(ipe / accum_steps)
    logger.info(f"Dataloader created... micro-batches per epoch: {ipe}; optimizer steps per epoch: {steps_per_epoch}")

    # -- optimizers and schedulers
    optimizers, scalers, schedulers, wd_schedulers = init_opt(
        heads=heads,
        kwargs_list=classifiers_kwargs,
        iterations_per_epoch=steps_per_epoch,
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
        # The sweep grid is part of the run's identity: a checkpoint written with a
        # different grid must not be zip()-truncated onto the current heads.
        ckp_codes = [kw["classifier_code"] for kw in checkpoint.get("classifiers_kwargs", [])]
        cur_codes = [kw["classifier_code"] for kw in classifiers_kwargs]
        if ckp_codes and ckp_codes != cur_codes:
            raise ValueError(
                f"Checkpoint {latest_path} was written with a different probe grid "
                f"({len(ckp_codes)} heads) than the current config ({len(cur_codes)} heads). "
                "Delete it or use a different logging.tag."
            )
        if len(checkpoint["classifiers"]) != len(heads):
            raise ValueError(
                f"Checkpoint {latest_path} holds {len(checkpoint['classifiers'])} heads "
                f"but the current config builds {len(heads)}."
            )
        start_epoch = checkpoint["epoch"]
        for h, sd in zip(heads, checkpoint["classifiers"]):
            h.load_state_dict(sd)
        for o, sd in zip(optimizers, checkpoint["opt"]):
            o.load_state_dict(sd)
        wandb_run_id = checkpoint.get("run_id", None)
        if "best_val_per_classifier" in checkpoint and len(checkpoint["best_val_per_classifier"]) == len(heads):
            best_val_per_classifier = np.array(checkpoint["best_val_per_classifier"])
        for _ in range(start_epoch * steps_per_epoch):
            for s in schedulers:
                s.step()
            for wds in wd_schedulers:
                wds.step()

    # -- DDP wrap classifier heads (encoder is frozen, so it is not wrapped)
    from src.slurm_node_tracker import ddp_init_sentinel

    # static_graph=True is incompatible with no_sync(): it records the backward
    # graph on the first iteration and enqueues that all-reduce unconditionally,
    # so accumulation would sync every micro-batch anyway (see grad_sync_context).
    # Give it up when accumulating and get one all-reduce per optimizer step instead.
    with ddp_init_sentinel():
        heads_ddp = [DistributedDataParallel(h, static_graph=accum_steps == 1, bucket_cap_mb=100) for h in heads]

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
            "micro_batch_size": micro_batch_size,
            "accum_steps": accum_steps,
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
            accum_steps=accum_steps,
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
