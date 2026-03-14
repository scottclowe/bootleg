"""
Reconstruction Quality Evaluation (RAE protocol).

Trains a lightweight ViT decoder on ImageNet-1k train set to reconstruct
images from a frozen encoder's patch tokens, then evaluates reconstruction
quality on the validation set.

Metrics: rFID, PSNR, SSIM, LPIPS.

Published baselines (ViT-B/16):
  MAE:    rFID ≈ 0.16
  DINOv2: rFID ≈ 0.49
"""

import math
import os
import pickle
import time

_GLOBAL_T0 = time.time()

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
import pprint
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from torchvision import transforms

from evals._common.helper import init_model
from evals._common.third_party import load_pretrained_model as load_third_party_model
from evals.reconstruction_eval.decoder import ViTDecoder
from src.datasets.image_dataset import make_image_dataloader
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import init_distributed
from src.utils.logging import AverageMeter

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)

# ImageNet normalization constants
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def denormalize(x, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """
    Denormalize a batch of images from ImageNet normalization to [0, 1].

    Parameters
    ----------
    x : torch.Tensor
        Shape (B, 3, H, W), normalized with ImageNet stats.

    Returns
    -------
    torch.Tensor
        Shape (B, 3, H, W) in [0, 1] range, clamped.
    """
    mean = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x * std + mean).clamp(0, 1)


def make_train_transform(resolution, normalization=None):
    """Training transform: random resized crop + horizontal flip + normalize."""
    if normalization is None:
        normalization = (IMAGENET_MEAN, IMAGENET_STD)
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                resolution, scale=(0.2, 1.0), interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(normalization[0], normalization[1]),
        ]
    )


def make_eval_transform(resolution, normalization=None):
    """Eval transform: resize + center crop + normalize."""
    if normalization is None:
        normalization = (IMAGENET_MEAN, IMAGENET_STD)
    return transforms.Compose(
        [
            transforms.Resize(
                size=int(np.round(resolution * 256 / 224)), interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.CenterCrop(size=resolution),
            transforms.ToTensor(),
            transforms.Normalize(normalization[0], normalization[1]),
        ]
    )


def extract_patch_tokens(encoder, images, device, amp_dtype=None):
    """
    Extract patch tokens from the frozen encoder, stripping prefix tokens.

    Parameters
    ----------
    encoder : nn.Module
        Frozen encoder with ``num_prefix_tokens`` attribute.
    images : torch.Tensor
        Batch of images, shape (B, 3, H, W).
    device : torch.device
    amp_dtype : torch.dtype or None
        AMP dtype for autocast.

    Returns
    -------
    torch.Tensor
        Patch tokens, shape (B, N_patches, embed_dim).
    """
    images = images.to(device, non_blocking=True)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            # forward_features keeps all tokens (CLS, registers, patches)
            features = encoder.forward_features(images)
    # Strip CLS and register tokens
    num_prefix = getattr(encoder, "num_prefix_tokens", 0)
    patch_tokens = features[:, num_prefix:]
    return patch_tokens.float()


@torch.no_grad()
def compute_metrics(
    encoder,
    decoder,
    data_loader,
    device,
    normalization=None,
    amp_dtype=None,
    lpips_net="alex",
):
    """
    Compute reconstruction quality metrics on the full dataset.

    Returns dict with rFID, PSNR, SSIM, LPIPS.
    """
    from torchmetrics.image import (
        PeakSignalNoiseRatio,
        StructuralSimilarityIndexMeasure,
    )
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    if normalization is None:
        normalization = (IMAGENET_MEAN, IMAGENET_STD)

    decoder.eval()

    # Initialize metrics
    fid = FrechetInceptionDistance(feature=2048, normalize=True).to(device)
    psnr = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type=lpips_net, normalize=True).to(device)

    for images, _ in data_loader:
        images = images.to(device, non_blocking=True)

        # Extract patch tokens from frozen encoder
        patch_tokens = extract_patch_tokens(encoder, images, device, amp_dtype=amp_dtype)

        # Reconstruct
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            recon = decoder(patch_tokens)

        # Denormalize both to [0, 1] for metrics
        images_01 = denormalize(images, *normalization)
        recon_01 = denormalize(recon.float(), *normalization)

        # FID: expects [0, 1] float when normalize=True
        fid.update(images_01, real=True)
        fid.update(recon_01, real=False)

        # PSNR and SSIM: [0, 1] range
        psnr.update(recon_01, images_01)
        ssim.update(recon_01, images_01)

        # LPIPS: expects [0, 1] when normalize=True
        lpips.update(recon_01, images_01)

    results = {
        "rfid": fid.compute().item(),
        "psnr": psnr.compute().item(),
        "ssim": ssim.compute().item(),
        "lpips": lpips.compute().item(),
    }
    return results


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
):
    """
    Main entry point for reconstruction quality evaluation.

    Trains a ViT decoder to reconstruct images from frozen encoder patch
    tokens, then evaluates reconstruction quality.
    """
    # ----------------------------------------------------------------------- #
    #  PARSE CONFIG
    # ----------------------------------------------------------------------- #

    # Handle checkpoint overrides
    if third_party_checkpoint is not None:
        logger.info(f"Using third-party checkpoint: {third_party_checkpoint}")
        args_eval.setdefault("pretrain", {})
        args_eval["pretrain"]["folder"] = str(third_party_checkpoint)
        args_eval["pretrain"]["checkpoint"] = pretrained_checkpoint or ""
    elif pretrained_checkpoint is not None:
        logger.info(f"Using pretrained checkpoint: {pretrained_checkpoint}")
        pretrain_folder, ckp_fname = os.path.split(pretrained_checkpoint)
        args_eval.setdefault("pretrain", {})
        args_eval["pretrain"]["folder"] = pretrain_folder
        args_eval["pretrain"]["checkpoint"] = ckp_fname

    # -- PRETRAIN
    args_pretrain = args_eval.get("pretrain", {})
    checkpoint_key = args_pretrain.get("checkpoint_key", "target_encoder")
    model_name = args_pretrain.get("model_name", None)
    patch_size = args_pretrain.get("patch_size", None)
    cls_tokens = args_pretrain.get("cls_tokens", None)
    reg_tokens = args_pretrain.get("reg_tokens", None)
    pretrain_folder = args_pretrain.get("folder", "")
    ckp_fname = args_pretrain.get("checkpoint", "")
    use_sdpa = args_pretrain.get("use_sdpa", True)
    pretrained_path = os.path.join(pretrain_folder, ckp_fname) if pretrain_folder and ckp_fname else None

    # -- DATA
    args_data = args_eval.get("data", {})
    num_workers = args_data.get("num_workers", 8)
    root_path = args_data.get("root_path", "~/datasets/")
    image_folder = args_data.get("image_folder", "imagenet/")
    resolution = args_data.get("resolution", 224)
    normalization = args_data.get("normalization", None)

    # -- RECONSTRUCTION CONFIG
    args_recon = args_eval.get("reconstruction", {})
    decoder_embed_dim = args_recon.get("decoder_embed_dim", 512)
    decoder_depth = args_recon.get("decoder_depth", 6)
    decoder_num_heads = args_recon.get("decoder_num_heads", 16)
    decoder_mlp_ratio = args_recon.get("decoder_mlp_ratio", 4.0)
    alpha_mse = args_recon.get("alpha_mse", 1.0)
    beta_lpips = args_recon.get("beta_lpips", 0.1)
    lpips_net = args_recon.get("lpips_net", "alex")

    # -- OPTIMIZATION
    args_opt = args_eval.get("optimization", {})
    total_batch_size = args_opt.get("batch_size", 256)
    num_epochs = args_opt.get("num_epochs", 30)
    lr = args_opt.get("lr", 1e-4)
    weight_decay = args_opt.get("weight_decay", 0.05)
    warmup_epochs = args_opt.get("warmup_epochs", 5)
    amp_dtype = args_opt.get("use_bfloat16", None)
    if amp_dtype == "float16":
        amp_dtype = torch.float16
    elif amp_dtype:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None

    # -- ENCODER OVERWRITE ARGS
    args_encoder = args_eval.get("encoder", {})
    drop_path_rate = args_encoder.get("drop_path_rate", 0.0)

    # -- LOGGING
    args_logging = args_eval.get("logging", {})
    eval_tag = args_logging.get("tag", args_eval.get("tag", None))
    use_wandb = args_logging.get("use_wandb", False)
    write_tag = args_logging.get("write_tag", "decoder")
    log_freq = args_logging.get("log_freq", 50)

    if eval_tag is None and args_eval.get("config_file") is not None:
        config_filename = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
        eval_tag = args_logging["tag"] = config_filename

    # Random seed
    global_seed = args_eval.get("seed", 0)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    # ----------------------------------------------------------------------- #
    #  DISTRIBUTED SETUP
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
    if world_size > 1 and not dist.is_initialized():
        raise RuntimeError(
            "DDP requested (world_size > 1) but torch.distributed is not initialized. "
            "Run with torchrun or set up distributed manually."
        )
    if total_batch_size % world_size != 0:
        raise ValueError(f"Total batch size {total_batch_size} must be divisible by world size {world_size}")
    batch_size = total_batch_size // world_size
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    if rank > 0:
        logger.setLevel(logging.WARNING)
        use_wandb = False

    # ----------------------------------------------------------------------- #
    #  LOAD ENCODER
    # ----------------------------------------------------------------------- #

    if third_party_checkpoint is not None:
        if third_party_checkpoint.lower() == "supervised":
            from evals._common.supervised import (
                load_pretrained_model as load_supervised_model,
            )

            encoder, pretraining_info = load_supervised_model(
                model_name=pretrained_checkpoint or "vit_base_patch16_224.augreg_in21k_ft_in1k",
                img_size=resolution,
                drop_path=drop_path_rate,
                device=device,
            )
        else:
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
            checkpoint_key=checkpoint_key,
            use_sdpa=use_sdpa,
        )

    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # Infer model properties
    encoder_embed_dim = encoder.embed_dim
    if patch_size is None:
        patch_size = pretraining_info.get("config", {}).get("mask", {}).get("patch_size", 16)
        if patch_size is None:
            patch_size = getattr(encoder, "patch_size", 16)

    logger.info(f"Encoder: embed_dim={encoder_embed_dim}, patch_size={patch_size}")
    logger.info(f"Encoder prefix tokens: {getattr(encoder, 'num_prefix_tokens', 0)}")

    # ----------------------------------------------------------------------- #
    #  OUTPUT FOLDER & CHECKPOINT PATHS
    # ----------------------------------------------------------------------- #

    folder = os.path.join(pretrain_folder, "reconstruction_eval/") if pretrain_folder else "reconstruction_eval/"
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

    latest_path = os.path.join(folder, f"{write_tag}-latest.pth.tar")

    # ----------------------------------------------------------------------- #
    #  RESUME CHECKPOINT
    # ----------------------------------------------------------------------- #

    resume_checkpoint = args_eval.get("resume_checkpoint", False) or resume_preempt
    load_path = None
    if resume_checkpoint and os.path.exists(latest_path):
        load_path = latest_path

    start_epoch = 0
    wandb_run_id = None
    if load_path is not None:
        logger.info(f"Resuming from checkpoint: {load_path}")
        checkpoint = torch.load(load_path, map_location="cpu")
        start_epoch = checkpoint["epoch"]
        wandb_run_id = checkpoint.get("run_id", None)
        logger.info(f"Resuming from epoch {start_epoch}")

    # ----------------------------------------------------------------------- #
    #  BUILD DECODER
    # ----------------------------------------------------------------------- #

    decoder = ViTDecoder(
        encoder_embed_dim=encoder_embed_dim,
        decoder_embed_dim=decoder_embed_dim,
        depth=decoder_depth,
        num_heads=decoder_num_heads,
        mlp_ratio=decoder_mlp_ratio,
        patch_size=patch_size,
        img_size=resolution,
        use_sdpa=use_sdpa,
    ).to(device)

    decoder_params = sum(p.numel() for p in decoder.parameters())
    logger.info(f"Decoder: {decoder_params / 1e6:.1f}M parameters")

    # Optimizer
    optimizer = torch.optim.AdamW(
        decoder.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    # Load decoder state if resuming
    if load_path is not None:
        decoder_sd = {k.replace("module.", ""): v for k, v in checkpoint["decoder"].items()}
        decoder.load_state_dict(decoder_sd, strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        if checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        del checkpoint

    # DDP wrapper
    # Sentinel files detect NCCL abort (SIGABRT) during DDP init.
    from src.slurm_node_tracker import ddp_init_sentinel

    if world_size > 1:
        with ddp_init_sentinel():
            decoder_ddp = DistributedDataParallel(decoder, static_graph=True)
    else:
        decoder_ddp = decoder

    # ----------------------------------------------------------------------- #
    #  PERCEPTUAL LOSS
    # ----------------------------------------------------------------------- #

    perceptual_loss_fn = None
    if beta_lpips > 0:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

        perceptual_loss_fn = LearnedPerceptualImagePatchSimilarity(net_type=lpips_net, normalize=True).to(device)
        perceptual_loss_fn.eval()
        for p in perceptual_loss_fn.parameters():
            p.requires_grad = False

    mse_loss_fn = nn.MSELoss()

    # ----------------------------------------------------------------------- #
    #  DATA LOADERS
    # ----------------------------------------------------------------------- #

    norm_for_transforms = (IMAGENET_MEAN, IMAGENET_STD) if normalization is None else normalization
    train_transform = make_train_transform(resolution, norm_for_transforms)
    val_transform = make_eval_transform(resolution, norm_for_transforms)

    _, train_loader, train_sampler = make_image_dataloader(
        dataset_name="ImageNet1k",
        transform=train_transform,
        batch_size=batch_size,
        num_workers=num_workers,
        world_size=world_size,
        rank=rank,
        root_path=root_path,
        image_folder=image_folder,
        training=True,
        persistent_workers=True,
    )

    _, val_loader, _ = make_image_dataloader(
        dataset_name="ImageNet1k",
        transform=val_transform,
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

    # ----------------------------------------------------------------------- #
    #  LR SCHEDULE (cosine with warmup)
    # ----------------------------------------------------------------------- #

    steps_per_epoch = len(train_loader)
    total_steps = num_epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch

    def get_lr(step):
        if step < warmup_steps:
            return lr * step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    # ----------------------------------------------------------------------- #
    #  WANDB INIT
    # ----------------------------------------------------------------------- #

    if dist.is_initialized():
        dist.barrier()

    if use_wandb:
        import wandb

        pretrain_folder_name = os.path.basename(pretrain_folder.rstrip("/")) if pretrain_folder else ""
        ckp_stem = os.path.splitext(os.path.splitext(ckp_fname)[0])[0] if ckp_fname else ""
        pretrain_id = pretrain_folder_name
        if not pretrain_id:
            pretrain_id = ckp_stem
        elif ckp_stem and len(ckp_stem) > len(pretrain_id) and ckp_stem.startswith(pretrain_id):
            pretrain_id = ckp_stem
        if eval_tag and pretrain_id:
            wandb_run_name = f"{eval_tag}__{pretrain_id}"
        else:
            wandb_run_name = eval_tag or "reconstruction_eval"

        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id

        tags = ["eval", "reconstruction", eval_tag] if eval_tag else ["eval", "reconstruction"]
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            "dir": folder,
            "job_type": "reconstruction",
            "tags": tags,
            "resume": "never" if start_epoch == 0 else "must",
            "settings": wandb.Settings(init_timeout=120),
        }
        wandb.init(**wandb_args)
        log_gpu_diagnostics()

    # ----------------------------------------------------------------------- #
    #  SAVE CHECKPOINT HELPER
    # ----------------------------------------------------------------------- #

    def save_checkpoint(epoch):
        save_dict = {
            "decoder": decoder.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict() if amp_dtype == torch.float16 else None,
            "epoch": epoch,
            "batch_size": total_batch_size,
            "world_size": world_size,
            "config": args_eval,
            "run_id": wandb_run_id,
        }
        if rank == 0:
            safe_torch_save(save_dict, latest_path)

    # ----------------------------------------------------------------------- #
    #  TRAINING LOOP
    # ----------------------------------------------------------------------- #

    logger.info("=" * 60)
    logger.info(f"Starting reconstruction decoder training (epochs {start_epoch + 1}-{num_epochs})")
    logger.info(f"  Loss: {alpha_mse}*MSE + {beta_lpips}*LPIPS({lpips_net})")
    logger.info(f"  Batch size: {total_batch_size} (per-GPU: {batch_size})")
    logger.info(f"  LR: {lr}, warmup: {warmup_epochs} epochs")
    logger.info("=" * 60)

    global_step = start_epoch * steps_per_epoch

    for epoch in range(start_epoch, num_epochs):
        t_epoch_start = time.time()

        logger.info(f"Epoch {epoch + 1}/{num_epochs}")

        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        random.seed(global_seed + rank + epoch * world_size)
        np.random.seed(global_seed + rank + epoch * world_size)
        torch.manual_seed(global_seed + rank + epoch * world_size)

        decoder_ddp.train()
        loss_meter = AverageMeter()
        mse_meter = AverageMeter()
        perc_meter = AverageMeter()

        for batch_idx, (images, _) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            bsz = images.shape[0]

            # Update LR
            current_lr = get_lr(global_step)
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

            # Extract features from frozen encoder
            patch_tokens = extract_patch_tokens(encoder, images, device, amp_dtype=amp_dtype)

            # Forward through decoder
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
                recon = decoder_ddp(patch_tokens)

                # MSE loss in normalized space
                mse = mse_loss_fn(recon, images)
                loss = alpha_mse * mse

                # Perceptual loss (LPIPS)
                if perceptual_loss_fn is not None and beta_lpips > 0:
                    recon_01 = denormalize(recon.float(), *norm_for_transforms)
                    images_01 = denormalize(images, *norm_for_transforms)
                    perc_loss = perceptual_loss_fn(recon_01, images_01)
                    loss = loss + beta_lpips * perc_loss
                else:
                    perc_loss = torch.tensor(0.0)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            loss_meter.update(loss.item(), bsz)
            mse_meter.update(mse.item(), bsz)
            perc_meter.update(perc_loss.item(), bsz)
            global_step += 1

            if batch_idx % log_freq == 0:
                logger.info(
                    f"  [{batch_idx}/{steps_per_epoch}] "
                    f"loss={loss.item():.4f} mse={mse.item():.4f} perc={perc_loss.item():.4f} "
                    f"lr={current_lr:.2e}"
                )
                if use_wandb:
                    import wandb

                    wandb.log(
                        {
                            "Reconstruction/train/loss": loss.item(),
                            "Reconstruction/train/mse_loss": mse.item(),
                            "Reconstruction/train/perceptual_loss": perc_loss.item(),
                            "Reconstruction/train/lr": current_lr,
                        },
                        step=global_step,
                    )

        t_epoch = time.time() - t_epoch_start
        logger.info(
            f"Epoch {epoch + 1} done in {t_epoch / 60:.1f} min. "
            f"Avg loss={loss_meter.avg:.4f} mse={mse_meter.avg:.4f} perc={perc_meter.avg:.4f}"
        )

        if use_wandb:
            import wandb

            wandb.log(
                {
                    "Reconstruction/train/epoch_loss": loss_meter.avg,
                    "Reconstruction/train/epoch_mse": mse_meter.avg,
                    "Reconstruction/train/epoch_perceptual": perc_meter.avg,
                },
                step=global_step,
            )

        # Save checkpoint
        save_checkpoint(epoch + 1)

        # Check for SLURM requeue
        if epoch + 1 < num_epochs and timeout is not None:
            time_elapsed = time.time() - _GLOBAL_T0 + 5
            time_remaining = (timeout - 2) * 60 - time_elapsed
            if t_epoch * 1.05 > time_remaining:
                logger.info(
                    f"Only {time_remaining / 60:.1f} min remaining, " f"epoch takes {t_epoch / 60:.1f} min. Requeuing."
                )
                if rank == 0 and "SLURM_JOB_ID" in os.environ:
                    if use_wandb:
                        wandb.mark_preempting()
                        wandb.finish(exit_code=1)
                    import subprocess

                    slurm_job_id = os.environ["SLURM_JOB_ID"]
                    subprocess.run(["scontrol", "requeue", slurm_job_id], check=True)
                    epochs_remaining = num_epochs - (epoch + 1)
                    new_time_min = math.ceil(t_epoch * (epochs_remaining + 2) * 1.1 / 60)
                    if new_time_min < timeout:
                        logger.info(f"Updating time limit to {new_time_min} min.")
                        subprocess.run(
                            ["scontrol", "update", f"jobid={slurm_job_id}", f"TimeLimit={new_time_min}"],
                            check=True,
                        )
                for h in logger.handlers:
                    h.flush()
                time.sleep(120)
                return

    # ----------------------------------------------------------------------- #
    #  EVALUATION
    # ----------------------------------------------------------------------- #

    logger.info("=" * 60)
    logger.info("Computing reconstruction metrics on validation set...")
    logger.info("=" * 60)

    t_eval_start = time.time()
    results = compute_metrics(
        encoder=encoder,
        decoder=decoder,
        data_loader=val_loader,
        device=device,
        normalization=norm_for_transforms,
        amp_dtype=amp_dtype,
        lpips_net=lpips_net,
    )
    t_eval = time.time() - t_eval_start

    logger.info(f"Evaluation completed in {t_eval / 60:.1f} min")
    logger.info("Results:")
    for k, v in results.items():
        logger.info(f"  {k}: {v:.4f}")

    # Log to wandb
    if use_wandb:
        import wandb

        wandb_results = {f"Reconstruction/val/{k}": v for k, v in results.items()}
        wandb.log(wandb_results, step=global_step)
        wandb.summary.update(wandb_results)

    # Save results
    if rank == 0:
        results_path = os.path.join(folder, "reconstruction_results.pkl")
        with open(results_path, "wb") as f:
            pickle.dump(results, f)
        logger.info(f"Results saved to {results_path}")

    if use_wandb:
        import wandb

        wandb.finish(exit_code=0)

    return results
