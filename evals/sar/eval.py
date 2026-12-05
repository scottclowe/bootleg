"""
SAR: Sharpness-Aware Reliable Entropy Minimization for test-time adaptation.

Implements SAR (Niu et al., ICLR 2023 Oral) which adapts encoder LayerNorm
parameters at test time using entropy minimization with sharpness-aware
optimization and reliable sample filtering.

Protocol:
1. Load a pretrained encoder + classifier(s) from a probe checkpoint
2. Evaluate baseline accuracy (frozen encoder, eval mode) on each shifted set
3. For each selected classifier, run SAR online adaptation over the shifted set:
   a. Set encoder to train mode, enable grad on non-skipped LN params
   b. For each batch: forward -> filter reliable samples (entropy < margin) ->
      SAM two-step optimization -> model recovery if EMA collapses
   c. Report baseline and SAR-adapted accuracy

Since SAR modifies the encoder's LayerNorm parameters, each classifier requires
its own independent SAR run. With best_head_only=True (default), only the
IN-1k-best head per classifier type is adapted (~5 runs per dataset).

Reference: https://openreview.net/forum?id=WOux8JCZC_
SAR code: https://github.com/mr-eggplant/SAR
"""

import copy
import logging
import math
import os
import time

try:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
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

from evals._common.helper import (
    init_model,
    keep_final_norm_for_legacy_checkpoint,
    relativize_pretrain_folder,
    remove_final_norm_,
)
from evals._common.third_party import load_pretrained_model as load_third_party_model
from evals.robustness_eval.eval import (
    IMAGENET_A_CLASS_INDICES,
    IMAGENET_R_CLASS_INDICES,
    BuiltinClassifier,
    make_eval_transform,
)
from evals.scaffold import check_time_and_requeue, verify_checkpoint_complete
from src.datasets.api import IMAGENET_C_CORRUPTION_TYPES
from src.datasets.image_dataset import make_image_dataloader
from src.models.classifiers import make_classifier_head
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import (
    concat_all_gather,
    init_distributed,
    trim_distributed_sampler_padding,
)

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)


REF_BSZ = REF_BATCH_SIZE = 64


# =========================================================================== #
# SAM Optimizer
# =========================================================================== #


class SAM(torch.optim.Optimizer):
    """
    Sharpness-Aware Minimization (SAM) optimizer.

    Wraps a base optimizer (SGD) with a two-step update:
    1. first_step: perturb params toward local max (epsilon neighborhood)
    2. second_step: restore original params and apply base optimizer step

    Reference: https://arxiv.org/abs/2010.01412

    Parameters
    ----------
    params : iterable
        Parameters to optimize.
    base_optimizer : torch.optim.Optimizer class
        Base optimizer class (default: SGD).
    rho : float
        Perturbation radius for SAM.
    **kwargs
        Keyword arguments passed to the base optimizer.
    """

    def __init__(self, params, base_optimizer=torch.optim.SGD, rho=0.05, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        defaults = dict(rho=rho, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self):
        """Perturb parameters toward the local maximum: w + eps."""
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                e_w = p.grad * scale
                p.add_(e_w)  # climb to the local maximum
                self.state[p]["e_w"] = e_w

    @torch.no_grad()
    def second_step(self):
        """Restore original parameters and apply base optimizer step."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.sub_(self.state[p]["e_w"])  # restore to original
        self.base_optimizer.step()

    @torch.no_grad()
    def _grad_norm(self):
        # Shared device across all params for efficiency
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack(
                [
                    p.grad.norm(p=2).to(shared_device)
                    for group in self.param_groups
                    for p in group["params"]
                    if p.grad is not None
                ]
            ),
            p=2,
        )
        return norm

    def zero_grad(self, set_to_none=False):
        self.base_optimizer.zero_grad(set_to_none=set_to_none)


# =========================================================================== #
# SAR Utilities
# =========================================================================== #


def softmax_entropy(logits):
    """Compute entropy of softmax distribution: H = -sum(p * log(p))."""
    return -(logits.softmax(dim=1) * logits.log_softmax(dim=1)).sum(dim=1)


def update_ema(ema, new_data, decay=0.9):
    """Exponential moving average update."""
    if ema is None:
        return new_data
    return ema * decay + new_data * (1.0 - decay)


def collect_sar_params(encoder, skip_last_n_blocks=3, skip_final_norm=True):
    """
    Collect LayerNorm affine parameters for SAR adaptation.

    Parameters
    ----------
    encoder : nn.Module
        ViT encoder with .blocks (ModuleList of Block) and .norm (final LN).
    skip_last_n_blocks : int
        Number of final transformer blocks to exclude from adaptation.
    skip_final_norm : bool
        Whether to exclude the final norm layer from adaptation.

    Returns
    -------
    params : list of (param, name)
        Tuples of (parameter tensor, qualified name) for LN affine params.
    """
    # Unwrap DDP if needed
    enc = encoder.module if hasattr(encoder, "module") else encoder

    params = []
    num_blocks = len(enc.blocks)
    adapt_blocks = num_blocks - skip_last_n_blocks

    for i in range(adapt_blocks):
        block = enc.blocks[i]
        # Check both naming conventions: norm1/norm2 (timm/native) and ln_1/ln_2 (torchvision)
        for ln_name in ["norm1", "norm2", "ln_1", "ln_2"]:
            ln = getattr(block, ln_name, None)
            if ln is None:
                continue
            for pname in ["weight", "bias"]:
                p = getattr(ln, pname, None)
                if p is not None:
                    params.append((p, f"blocks.{i}.{ln_name}.{pname}"))

    if not skip_final_norm and hasattr(enc, "norm") and not isinstance(enc.norm, nn.Identity):
        for pname in ["weight", "bias"]:
            p = getattr(enc.norm, pname, None)
            if p is not None:
                params.append((p, f"norm.{pname}"))

    return params


def configure_encoder_for_sar(encoder, skip_last_n_blocks=3, skip_final_norm=True):
    """
    Configure encoder for SAR adaptation.

    Sets encoder to train mode, freezes all parameters, then enables grad
    on LayerNorm affine params in non-skipped blocks.

    Parameters
    ----------
    encoder : nn.Module
        ViT encoder.
    skip_last_n_blocks : int
        Number of final transformer blocks to exclude.
    skip_final_norm : bool
        Whether to exclude the final norm layer.
    """
    encoder.train()
    encoder.requires_grad_(False)

    sar_params = collect_sar_params(encoder, skip_last_n_blocks, skip_final_norm)
    for p, _name in sar_params:
        p.requires_grad_(True)

    return sar_params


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


def forward_and_adapt_sar(
    imgs,
    encoder,
    classifier,
    optimizer,
    margin,
    reset_constant,
    ema_loss,
    ema_decay,
    initial_state,
    amp_dtype,
    encoder_kwargs,
):
    """
    One SAR adaptation step on a batch.

    Parameters
    ----------
    imgs : torch.Tensor
        Input images [B, C, H, W].
    encoder : nn.Module
        ViT encoder (in train mode with LN params enabled).
    classifier : nn.Module
        Classifier head (frozen, eval mode).
    optimizer : SAM
        SAM optimizer wrapping LN params.
    margin : float
        Entropy threshold E_0 for reliable sample selection.
    reset_constant : float
        EMA threshold for model recovery.
    ema_loss : float or None
        Current EMA of filtered loss.
    ema_decay : float
        EMA decay factor.
    initial_state : dict
        Initial encoder state dict for model recovery.
    amp_dtype : torch.dtype or None
        AMP dtype (e.g. torch.bfloat16).
    encoder_kwargs : dict
        Extra kwargs for encoder forward.

    Returns
    -------
    original_outputs : torch.Tensor
        Logits from the FIRST forward pass (before adaptation).
    ema_loss : float or None
        Updated EMA of loss.
    did_reset : bool
        Whether model recovery was triggered.
    """
    if amp_dtype is None:
        amp_dtype_use = torch.float32
        use_amp = False
    else:
        amp_dtype_use = amp_dtype
        use_amp = True

    did_reset = False

    # Step 1: First forward pass (compute original outputs for evaluation)
    with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
        features = encoder(imgs, **encoder_kwargs)
        logits = classifier(features)

    # Save original outputs (detached, for accuracy evaluation)
    original_outputs = logits.detach().clone()

    # Step 2: Compute entropy and filter reliable samples
    entropies = softmax_entropy(logits)
    reliable_mask = entropies < margin

    if reliable_mask.sum() == 0:
        # No reliable samples — skip adaptation
        return original_outputs, ema_loss, did_reset

    # Step 3: Compute filtered loss
    filtered_loss = entropies[reliable_mask].mean()

    # Step 4: First backward + SAM first_step (perturb toward local max)
    optimizer.zero_grad()
    filtered_loss.backward()
    optimizer.first_step()

    # Step 5: Second forward pass with perturbed weights
    with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
        features_second = encoder(imgs, **encoder_kwargs)
        logits_second = classifier(features_second)

    # Step 6: Filter again (same reliable mask + additional margin filter)
    entropies_second = softmax_entropy(logits_second)
    reliable_mask_second = reliable_mask & (entropies_second < margin)

    if reliable_mask_second.sum() == 0:
        # No reliable samples in second pass — restore params and skip
        optimizer.second_step()
        return original_outputs, ema_loss, did_reset

    # Step 7: Second backward + SAM second_step (restore and apply SGD)
    filtered_loss_second = entropies_second[reliable_mask_second].mean()
    optimizer.zero_grad()
    filtered_loss_second.backward()
    optimizer.second_step()

    # Step 8: Update EMA of loss
    ema_loss = update_ema(ema_loss, filtered_loss_second.item(), decay=ema_decay)

    # Step 9: Model recovery if EMA drops below threshold
    if ema_loss is not None and ema_loss < reset_constant:
        logger.info(f"  Model recovery triggered (EMA={ema_loss:.4f} < {reset_constant})")
        enc = encoder.module if hasattr(encoder, "module") else encoder
        enc.load_state_dict(initial_state, strict=True)
        ema_loss = None
        did_reset = True

    return original_outputs, ema_loss, did_reset


def run_sar_adaptation(
    encoder,
    classifier,
    optimizer,
    data_loader,
    device,
    margin,
    reset_constant,
    ema_decay,
    initial_state,
    amp_dtype,
    world_size,
    rank,
    class_indices=None,
):
    """
    Run full SAR online adaptation over a dataset.

    Parameters
    ----------
    encoder : nn.Module
        ViT encoder (configured for SAR).
    classifier : nn.Module
        Classifier head (frozen, eval mode).
    optimizer : SAM
        SAM optimizer for LN params.
    data_loader : DataLoader
        Test set data loader.
    device : torch.device
        Device for computation.
    margin : float
        Entropy threshold for reliable samples.
    reset_constant : float
        EMA threshold for model recovery.
    ema_decay : float
        EMA decay factor.
    initial_state : dict
        Initial encoder state dict for model recovery.
    amp_dtype : torch.dtype or None
        AMP dtype.
    world_size : int
        Number of distributed processes.
    rank : int
        Current process rank.
    class_indices : list of int, optional
        Class indices for accuracy evaluation (e.g. ImageNet-R 200 classes).
        Entropy is always computed on ALL logits.

    Returns
    -------
    accuracy : float
        Top-1 accuracy (%) on the dataset with SAR adaptation.
    num_resets : int
        Number of model recovery events.
    """
    encoder_kwargs = {}
    enc = encoder.module if hasattr(encoder, "module") else encoder
    if hasattr(enc, "reg_tokens"):
        encoder_kwargs["remove_reg_tokens"] = False

    dataset_length = len(data_loader.dataset)
    running_total_samples = 0
    total_correct = 0
    total_seen = 0
    ema_loss = None
    num_resets = 0

    for imgs, labels in data_loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        original_outputs, ema_loss, did_reset = forward_and_adapt_sar(
            imgs=imgs,
            encoder=encoder,
            classifier=classifier,
            optimizer=optimizer,
            margin=margin,
            reset_constant=reset_constant,
            ema_loss=ema_loss,
            ema_decay=ema_decay,
            initial_state=initial_state,
            amp_dtype=amp_dtype,
            encoder_kwargs=encoder_kwargs,
        )
        if did_reset:
            num_resets += 1

        # Evaluate accuracy using original (pre-adaptation) outputs
        out = original_outputs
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
        total_correct += int(all_preds.eq(lbl).sum())
        running_total_samples += real_samples
        total_seen += real_samples

    accuracy = 100.0 * total_correct / max(total_seen, 1)
    return accuracy, num_resets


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
        raise ValueError(
            "--pretrained-checkpoint is required. Provide a path to a trained probe or fine-tuned checkpoint."
        )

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
        if not is_finetuned:
            args_eval["pretrain"]["checkpoint"] = ckpt_pretrain.get("checkpoint", "")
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

    # -- SAR CONFIG
    args_sar = args_eval.setdefault("sar", {})
    sar_lr = args_sar["lr"] = args_sar.get("lr", 0.0001)
    sar_momentum = args_sar["momentum"] = args_sar.get("momentum", 0.9)
    sar_rho = args_sar["rho"] = args_sar.get("rho", 0.05)
    margin_coeff = args_sar["margin_coeff"] = args_sar.get("margin_coeff", 0.4)
    margin = margin_coeff * math.log(num_classes)
    reset_constant = args_sar["reset_constant"] = args_sar.get("reset_constant", 0.2)
    ema_decay = args_sar["ema_decay"] = args_sar.get("ema_decay", 0.9)
    skip_last_n_blocks = args_sar["skip_last_n_blocks"] = args_sar.get("skip_last_n_blocks", 3)
    skip_final_norm = args_sar["skip_final_norm"] = args_sar.get("skip_final_norm", True)
    best_head_only = args_sar["best_head_only"] = args_sar.get("best_head_only", True)
    eval_datasets = args_sar["eval_datasets"] = args_sar.get(
        "eval_datasets",
        ["imagenet-v2", "imagenet-r", "imagenet-sketch"],
    )
    imagenet_c_severities = args_sar["imagenet_c_severities"] = args_sar.get("imagenet_c_severities", [3, 5])
    imagenet_c_corruptions = args_sar["imagenet_c_corruptions"] = args_sar.get("imagenet_c_corruptions", None)
    classifier_types = args_sar["classifier_types"] = args_sar.get("classifier_types", None)

    # -- OPTIMIZATION (only for AMP dtype and batch size)
    args_opt = args_eval.setdefault("optimization", {})
    total_batch_size = args_opt["batch_size"] = args_opt.get("batch_size", 128)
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
    write_tag = "sar"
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
    if total_batch_size % world_size != 0:
        raise ValueError(f"Total batch size {total_batch_size} must be divisible by world size {world_size}")
    batch_size = total_batch_size // world_size
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    if rank > 0:
        logger.setLevel(logging.WARNING)
        use_wandb = False
    if not classifiers_kwargs and not is_direct_model:
        raise ValueError(
            "No classifiers configuration found. Specify in eval config or ensure probe checkpoint contains config."
        )

    # ----------------------------------------------------------------------- #
    # Initialize encoder (4-path loading)
    # ----------------------------------------------------------------------- #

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
            # The built-in head was trained on the model's own normalised output; removing the norm would break it.
            # (Before 2026-12-05 the wrappers silently ignored the removal, so this keeps the old behaviour.)
            logger.warning("Ignoring remove_final_norm for a direct model: its built-in head needs the final norm")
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
            from src.models import vision_transformer as vit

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
                remove_final_norm_(encoder)

        # Load fine-tuned weights (overriding pretrained weights for third-party models)
        encoder_state_dict = ckpt["encoder"]
        encoder_state_dict = {k.replace("module.", ""): v for k, v in encoder_state_dict.items()}

        if third_party_checkpoint is not None:
            # For third-party FT models, the checkpoint may have been trained with
            # or without remove_final_norm. Match model structure to the checkpoint
            # before loading, then apply remove_final_norm afterwards if needed.
            # A registered ``norm`` shows up in the state dict; the DINOv2 / Franca / CAPI wrappers alias it without
            # registering it, so for those the fine-tune's own config is the only record.
            if "norm" in encoder._modules:
                ft_removed_norm = "norm.weight" not in encoder_state_dict
            else:
                ft_removed_norm = bool(ckpt_config.get("encoder", {}).get("remove_final_norm", False))
            if ft_removed_norm:
                # FT was trained with remove_final_norm — remove norm from model to match
                remove_final_norm_(encoder)

        msg = encoder.load_state_dict(encoder_state_dict, strict=True)
        logger.info(f"Loaded encoder weights from fine-tuned checkpoint with msg: {msg}")

        if third_party_checkpoint is not None:
            if remove_final_norm:
                # Apply remove_final_norm after loading for third-party FT models
                remove_final_norm_(encoder)
            # A fine-tune from before the 2026-12-05 fix was trained with the norm in place (the wrapper ignored its
            # removal); keep it so the features match.
            keep_final_norm_for_legacy_checkpoint(encoder, ckpt)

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
            remove_final_norm_(encoder)
            # Probe heads trained before the 2026-12-05 fix saw normalised features (the wrapper ignored the removal)
            keep_final_norm_for_legacy_checkpoint(encoder, ckpt)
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

    # Log SAR configuration
    sar_lr_scaled = sar_lr * total_batch_size / REF_BATCH_SIZE
    enc = encoder.module if hasattr(encoder, "module") else encoder
    num_blocks = len(enc.blocks) if hasattr(enc, "blocks") else 0
    logger.info("SAR config:")
    logger.info(f"  lr={sar_lr_scaled} ({sar_lr} per {REF_BSZ}), rho={sar_rho},")
    logger.info(f"  margin={margin:.4f} (coeff={margin_coeff})")
    logger.info(f"  reset_constant={reset_constant}, ema_decay={ema_decay}")
    logger.info(f"  skip_last_n_blocks={skip_last_n_blocks}/{num_blocks}, skip_final_norm={skip_final_norm}")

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

            # Filter by classifier type if specified
            if classifier_types is not None and classifier_type not in classifier_types:
                logger.info(f"Filtering out classifier type '{classifier_type}' (not in classifier_types)")
                sd_idx += 1
                continue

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
    # Output directory and resume checkpoint
    # ----------------------------------------------------------------------- #

    if is_direct_model:
        ckpt_folder = args_logging.get("folder", ".")
        folder = os.path.join(ckpt_folder, "sar", pretrained_checkpoint)
    else:
        ckpt_folder = os.path.dirname(pretrained_checkpoint)
        folder = os.path.join(ckpt_folder, "sar/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    os.makedirs(folder, exist_ok=True)

    # Config signature for invalidating cached results
    sar_config_signature = {
        "lr": sar_lr_scaled,
        "momentum": sar_momentum,
        "rho": sar_rho,
        "margin_coeff": margin_coeff,
        "reset_constant": reset_constant,
        "ema_decay": ema_decay,
        "skip_last_n_blocks": skip_last_n_blocks,
        "skip_final_norm": skip_final_norm,
        "batch_size": total_batch_size,
        "eval_datasets": sorted(eval_datasets),
        "imagenet_c_severities": sorted(imagenet_c_severities),
        "imagenet_c_corruptions": sorted(imagenet_c_corruptions) if imagenet_c_corruptions else None,
        "best_head_only": best_head_only,
        "classifier_types": sorted(classifier_types) if classifier_types else None,
        "classifier_codes": sorted(ck.get("classifier_code", "") for ck in classifiers_kwargs),
    }

    progress_checkpoint_path = os.path.join(folder, "sar-checkpoint.pth.tar")
    saved_state = None
    if resume_checkpoint and os.path.exists(progress_checkpoint_path):
        logger.info(f"Loading progress checkpoint from {progress_checkpoint_path}")
        saved_state = torch.load(progress_checkpoint_path, map_location="cpu")
        logger.info(f"  Completed datasets: {saved_state.get('completed_datasets', [])}")
        logger.info(f"  Completed corruptions: {len(saved_state.get('completed_corruptions', []))}")

        # Invalidate checkpoint if config has changed
        saved_signature = saved_state.get("sar_config_signature", None)
        if saved_signature is not None and saved_signature != sar_config_signature:
            logger.warning(
                f"SAR config changed since checkpoint was saved. Invalidating cached results.\n"
                f"  Saved: {saved_signature}\n"
                f"  Current: {sar_config_signature}"
            )
            saved_state = None

    def save_progress_checkpoint(state):
        if rank == 0:
            state = {**state, "run_id": wandb_run_id}
            safe_torch_save(state, progress_checkpoint_path)
            logger.info(f"Progress checkpoint saved to {progress_checkpoint_path}")

    # Initialize state
    clean_accs = saved_state.get("clean_accs", None) if saved_state else None
    in1k_best_per_type = saved_state.get("in1k_best_per_type", None) if saved_state else None
    sar_results = saved_state.get("sar_results", {}) if saved_state else {}
    completed_datasets = set(saved_state.get("completed_datasets", [])) if saved_state else set()
    completed_corruptions = set()
    if saved_state:
        completed_corruptions = {tuple(x) for x in saved_state.get("completed_corruptions", [])}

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
        tags = ["eval", "sar", eval_tag]
        wandb.init(
            project="bootleg",
            name=wandb_run_name,
            id=wandb_run_id,
            config=dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            dir=folder,
            job_type="sar",
            tags=tags,
            resume="allow" if resume_checkpoint else "never",
            settings=wandb.Settings(init_timeout=120),
        )
        log_gpu_diagnostics()

    # ===================================================================== #
    # Step 1: Evaluate on clean IN-1k val to find best head per type
    # ===================================================================== #

    if clean_accs is not None:
        logger.info("Skipping clean IN-1k eval (loaded from checkpoint)")
    else:
        logger.info("Evaluating on clean ImageNet-1k validation set...")
        clean_results = evaluate_baseline(
            encoder=encoder,
            classifiers=classifiers,
            classifiers_kwargs=classifiers_kwargs,
            device=device,
            dataset_name=dataset_name,
            root_path=root_path,
            image_folder=image_folder,
            resolution=resolution,
            batch_size=batch_size,
            world_size=world_size,
            rank=rank,
            num_workers=num_workers,
            amp_dtype=amp_dtype,
            normalization=normalization,
        )

        clean_accs = [clean_results[ck["classifier_code"]]["baseline"] for ck in classifiers_kwargs]

        in1k_best_per_type = {}
        for idx, (ckwargs, acc) in enumerate(zip(classifiers_kwargs, clean_accs)):
            ctype = ckwargs["classifier_type"]
            if ctype not in in1k_best_per_type or acc > in1k_best_per_type[ctype][0]:
                in1k_best_per_type[ctype] = (acc, idx, ckwargs["classifier_code"])

        sar_results["imagenet_clean"] = clean_results

        save_progress_checkpoint(
            {
                "clean_accs": clean_accs,
                "in1k_best_per_type": in1k_best_per_type,
                "sar_results": sar_results,
                "completed_datasets": sorted(completed_datasets),
                "completed_corruptions": sorted(completed_corruptions),
                "sar_config_signature": sar_config_signature,
            }
        )

    logger.info("IN-1k best heads per type:")
    for ctype, (acc, _idx, code) in in1k_best_per_type.items():
        logger.info(f"  {ctype}: {acc:.2f}% ({code})")

    # -- Optionally reduce to only the IN-1k-best head per type
    if best_head_only:
        best_indices = sorted({idx for _, idx, _ in in1k_best_per_type.values()})
        logger.info(f"best_head_only=True: using {len(best_indices)} heads (of {len(classifiers)}) for SAR adaptation")
        sar_classifiers = [classifiers[i] for i in best_indices]
        sar_classifiers_kwargs = [classifiers_kwargs[i] for i in best_indices]
    else:
        sar_classifiers = classifiers
        sar_classifiers_kwargs = classifiers_kwargs

    # Save initial encoder state for resetting between SAR runs (and model recovery)
    enc = encoder.module if hasattr(encoder, "module") else encoder
    initial_encoder_state = copy.deepcopy(enc.state_dict())

    # ===================================================================== #
    # Step 2: SAR evaluation on shifted test sets
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting SAR evaluation on shifted test sets")
    logger.info("=" * 60)

    def run_sar_on_dataset(
        eval_ds_name,
        ds_dataset_name,
        ds_image_folder,
        ds_class_indices,
        result_key,
    ):
        """
        Run baseline + per-classifier SAR adaptation on one dataset.

        Returns dict keyed by classifier_code with {baseline, sar, improvement}.
        """
        transform = make_eval_transform(resolution, normalization)

        _, data_loader, _ = make_image_dataloader(
            dataset_name=ds_dataset_name,
            transform=transform,
            batch_size=batch_size,
            num_workers=num_workers,
            world_size=world_size,
            rank=rank,
            root_path=root_path,
            image_folder=ds_image_folder,
            training=False,
            drop_last=False,
            persistent_workers=False,
        )

        ds_results = {}

        # Baseline pass (all classifiers at once, frozen encoder)
        logger.info(f"  Running baseline eval on {eval_ds_name}...")
        enc_inner = encoder.module if hasattr(encoder, "module") else encoder
        enc_inner.load_state_dict(initial_encoder_state, strict=True)
        baseline_results = evaluate_baseline(
            encoder=encoder,
            classifiers=sar_classifiers,
            classifiers_kwargs=sar_classifiers_kwargs,
            device=device,
            dataset_name=ds_dataset_name,
            root_path=root_path,
            image_folder=ds_image_folder,
            resolution=resolution,
            batch_size=batch_size,
            world_size=world_size,
            rank=rank,
            num_workers=num_workers,
            amp_dtype=amp_dtype,
            normalization=normalization,
            class_indices=ds_class_indices,
        )

        # Per-classifier SAR runs
        for ci, ckwargs in enumerate(sar_classifiers_kwargs):
            code = ckwargs.get("classifier_code", f"classifier_{ci}")
            baseline_acc = baseline_results[code]["baseline"]

            logger.info(f"  SAR adaptation: {code} on {eval_ds_name} (baseline={baseline_acc:.2f}%)...")

            # Reset encoder to initial state
            enc_inner.load_state_dict(initial_encoder_state, strict=True)

            # Configure encoder for SAR
            sar_params = configure_encoder_for_sar(encoder, skip_last_n_blocks, skip_final_norm)
            if not sar_params:
                logger.warning(f"  No SAR params found for {code}, skipping SAR adaptation")
                ds_results[code] = {"baseline": baseline_acc}
                continue

            logger.info(f"    Adapting {len(sar_params)} LN params")

            # Create SAM optimizer
            optimizer = SAM(
                [p for p, _name in sar_params],
                base_optimizer=torch.optim.SGD,
                rho=sar_rho,
                lr=sar_lr_scaled,
                momentum=sar_momentum,
            )

            # Save state for model recovery (after configure, with grad enabled)
            recovery_state = copy.deepcopy(enc_inner.state_dict())

            # Run SAR over entire dataset
            sar_acc, num_resets = run_sar_adaptation(
                encoder=encoder,
                classifier=sar_classifiers[ci],
                optimizer=optimizer,
                data_loader=data_loader,
                device=device,
                margin=margin,
                reset_constant=reset_constant,
                ema_decay=ema_decay,
                initial_state=recovery_state,
                amp_dtype=amp_dtype,
                world_size=world_size,
                rank=rank,
                class_indices=ds_class_indices,
            )

            improvement = sar_acc - baseline_acc
            logger.info(
                f"    {code}: baseline={baseline_acc:.2f}% sar={sar_acc:.2f}% "
                f"(Δ={improvement:+.2f}%, resets={num_resets})"
            )

            ds_results[code] = {
                "baseline": baseline_acc,
                "sar": sar_acc,
                "improvement": improvement,
                "num_resets": num_resets,
            }

        return ds_results

    def log_wandb_results(ds_name, ds_results):
        """Log results for a single dataset to wandb incrementally."""
        if not use_wandb:
            return
        log_dict = {}
        for code, metrics in ds_results.items():
            if not isinstance(metrics, dict) or "baseline" not in metrics:
                continue
            log_dict[f"SAR/{ds_name}/{code}/baseline"] = metrics["baseline"]
            if "sar" in metrics:
                log_dict[f"SAR/{ds_name}/{code}/sar"] = metrics["sar"]
                log_dict[f"SAR/{ds_name}/{code}/improvement"] = metrics["improvement"]
        if log_dict:
            wandb.log(log_dict, commit=True)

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
                    logger.info(f"Evaluating SAR on ImageNet-C {corruption_type} sev={severity}...")
                    t_start_step = time.time()
                    try:
                        c_results = run_sar_on_dataset(
                            eval_ds_name=f"imagenet_c_{corruption_type}_{severity}",
                            ds_dataset_name=c_ds_key,
                            ds_image_folder=None,
                            ds_class_indices=None,
                            result_key=f"imagenet_c_{corruption_type}_{severity}",
                        )
                        result_key = f"imagenet_c_{corruption_type}_{severity}"
                        sar_results[result_key] = c_results

                        log_wandb_results(result_key, c_results)
                        completed_corruptions.add((corruption_type, severity))
                        save_progress_checkpoint(
                            {
                                "clean_accs": clean_accs,
                                "in1k_best_per_type": in1k_best_per_type,
                                "sar_results": sar_results,
                                "completed_datasets": sorted(completed_datasets),
                                "completed_corruptions": sorted(completed_corruptions),
                                "sar_config_signature": sar_config_signature,
                            }
                        )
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

        logger.info(f"Evaluating SAR on {eval_ds}...")
        t_start_step = time.time()
        try:
            ds_results = run_sar_on_dataset(
                eval_ds_name=eval_ds,
                ds_dataset_name=eval_ds,
                ds_image_folder=None,
                ds_class_indices=class_indices,
                result_key=eval_ds,
            )
            sar_results[eval_ds] = ds_results

            log_wandb_results(eval_ds, ds_results)
            completed_datasets.add(eval_ds)
            save_progress_checkpoint(
                {
                    "clean_accs": clean_accs,
                    "in1k_best_per_type": in1k_best_per_type,
                    "sar_results": sar_results,
                    "completed_datasets": sorted(completed_datasets),
                    "completed_corruptions": sorted(completed_corruptions),
                    "sar_config_signature": sar_config_signature,
                }
            )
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

    if not sar_results:
        raise RuntimeError("SAR evaluation produced no results. All datasets failed.")

    # Write CSV results
    if rank == 0:
        results_csv_file = os.path.join(folder, f"{write_tag}_results_r0.csv")
        with open(results_csv_file, "w") as f:
            f.write("dataset,classifier_code,baseline_acc,sar_acc,improvement,num_resets\n")
            for ds_name, ds_results in sar_results.items():
                if not isinstance(ds_results, dict):
                    continue
                for code, metrics in ds_results.items():
                    if not isinstance(metrics, dict) or "baseline" not in metrics:
                        continue
                    baseline = metrics["baseline"]
                    sar_acc = metrics.get("sar", "")
                    improvement = metrics.get("improvement", "")
                    num_resets = metrics.get("num_resets", "")
                    if sar_acc != "":
                        sar_acc = f"{sar_acc:.4f}"
                    if improvement != "":
                        improvement = f"{improvement:.4f}"
                    f.write(f"{ds_name},{code},{baseline:.4f},{sar_acc},{improvement},{num_resets}\n")
        logger.info(f"Results written to {results_csv_file}")

        # Save full results checkpoint
        safe_torch_save(
            {"sar_results": sar_results, "config": args_eval},
            os.path.join(folder, "sar_results.pth.tar"),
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
    logger.info("SAR Results Summary")
    logger.info("=" * 60)

    classifier_codes = [ck.get("classifier_code", "") for ck in sar_classifiers_kwargs]
    for code in classifier_codes:
        baseline_vals = []
        sar_vals = []
        for ds_name, ds_results in sar_results.items():
            if ds_name == "imagenet_clean":
                continue
            if not isinstance(ds_results, dict):
                continue
            if code in ds_results:
                baseline_vals.append(ds_results[code]["baseline"])
                if "sar" in ds_results[code]:
                    sar_vals.append(ds_results[code]["sar"])
        if baseline_vals:
            avg_baseline = np.mean(baseline_vals)
            logger.info(f"  {code}:")
            logger.info(f"    Average baseline: {avg_baseline:.2f}%")
            if sar_vals:
                avg_sar = np.mean(sar_vals)
                logger.info(f"    Average SAR:      {avg_sar:.2f}%")
                logger.info(f"    Average improvement: {avg_sar - avg_baseline:+.2f}%")

    logger.info("SAR evaluation complete!")
