import json
import logging
import os
import pprint
import random
import time

import numpy as np
import torch
import torch.multiprocessing as mp
import torchvision.transforms as transforms

from evals._common.helper import init_model
from evals._common.third_party import load_pretrained_model as load_third_party_model
from evals.scaffold import check_time_and_requeue
from src.datasets.image_dataset import make_image_dataloader
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import init_distributed
from src.utils.standardization import apply_standardization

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
) -> dict:
    """
    Main entry point for embedding correlation evaluation.

    Computes:
    1. Spatial correlation: Correlation as a function of spatial distance (delta_x, delta_y)
       between patch tokens within the same layer
    2. Layer correlation: Correlation between different hidden layers at the same spatial position

    Args:
        args_eval: Configuration dictionary
        resume_preempt: Whether resuming from preemption
        timeout: Job timeout in minutes
        pretrained_checkpoint: Path to pretrained checkpoint (overrides config)
        third_party_checkpoint: Third-party checkpoint type

    Returns:
        Dictionary containing correlation matrices and summary statistics
    """
    t_start = time.time()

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
    num_workers = args_data["num_workers"] = args_data.get("num_workers", 8)
    root_path = args_data["root_path"]
    image_folder = args_data.get("image_folder", "imagenet/")
    resolution = args_data["resolution"] = args_data.get("resolution", 224)
    batch_size = args_data["batch_size"] = args_data.get("batch_size", 64)
    num_samples = args_data["num_samples"] = args_data.get("num_samples", 10000)
    normalization = args_data["normalization"] = args_data.get("normalization", None)
    persistent_workers = args_data["persistent_workers"] = args_data.get("persistent_workers", True)

    # -- CORRELATION
    args_corr = args_eval["correlation"] = args_eval.get("correlation", {})
    target_layers = args_corr["target_layers"] = args_corr.get(
        "target_layers",
        ["block0.out", "block3.out", "block6.out", "block9.out", "block11.out", "final"],
    )
    standardization = args_corr["standardization"] = args_corr.get("standardization", "layer_norm")
    include_prefix_tokens = args_corr["include_prefix_tokens"] = args_corr.get("include_prefix_tokens", False)
    save_matrices = args_corr["save_matrices"] = args_corr.get("save_matrices", True)

    # -- OPTIMIZATION
    args_opt = args_eval["optimization"] = args_eval.get("optimization", {})
    use_bfloat16 = args_opt["use_bfloat16"] = args_opt.get("use_bfloat16", True)
    if use_bfloat16:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None

    # -- LOGGING
    args_logging = args_eval["logging"] = args_eval.get("logging", {})
    eval_tag = args_logging["tag"] = args_logging.get("tag", None)
    use_wandb = args_logging["use_wandb"] = args_logging.get("use_wandb", False)

    # Auto-generate tag from config filename if not specified
    if eval_tag is None and args_eval.get("config_file") is not None:
        config_filename = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
        eval_tag = args_logging["tag"] = config_filename

    # Seed
    global_seed = args_eval.get("seed", 0)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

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
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    if rank > 0:
        logger.setLevel(logging.WARNING)
        use_wandb = False

    # ----------------------------------------------------------------------- #
    # Initialize model
    # ----------------------------------------------------------------------- #

    if third_party_checkpoint is not None:
        encoder, pretraining_info = load_third_party_model(
            model_type=third_party_checkpoint,
            model_name=pretrained_checkpoint,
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
            checkpoint_key=checkpoint_key,
            use_sdpa=use_sdpa,
        )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # Update config from checkpoint if not specified
    if model_name is None:
        model_name = args_eval["pretrain"]["model_name"] = pretraining_info["config"]["meta"]["model_name"]
    if patch_size is None:
        patch_size = args_eval["pretrain"]["patch_size"] = pretraining_info["config"]["mask"]["patch_size"]
    if cls_tokens is None:
        cls_tokens = args_eval["pretrain"]["cls_tokens"] = pretraining_info["config"]["meta"].get("cls_tokens", 0)
    if reg_tokens is None:
        reg_tokens = args_eval["pretrain"]["reg_tokens"] = pretraining_info["config"]["meta"].get("reg_tokens", 0)

    num_prefix_tokens = cls_tokens + reg_tokens

    # Compute grid size
    grid_size = resolution // patch_size
    num_patches = grid_size * grid_size
    logger.info(f"Grid size: {grid_size}x{grid_size}, num_patches: {num_patches}")

    # ----------------------------------------------------------------------- #
    # Setup output directory
    # ----------------------------------------------------------------------- #

    folder = os.path.join(pretrain_folder, "embedding_correlation/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if rank == 0:
        os.makedirs(folder, exist_ok=True)

    # ----------------------------------------------------------------------- #
    # Checkpoint for resuming after preemption
    # ----------------------------------------------------------------------- #

    progress_checkpoint_path = os.path.join(folder, "embedding_correlation-checkpoint.pth.tar")
    resume_checkpoint = resume_preempt or args_eval.get("resume_checkpoint", False)
    # Config keys that affect per-layer results; if any change, cached results are stale.
    config_signature = {
        "target_layers": sorted(target_layers),
        "standardization": standardization,
        "include_prefix_tokens": include_prefix_tokens,
        "num_samples": num_samples,
    }

    saved_state = None
    if resume_checkpoint and os.path.exists(progress_checkpoint_path):
        logger.info(f"Loading progress checkpoint from {progress_checkpoint_path}")
        saved_state = torch.load(progress_checkpoint_path, map_location="cpu")
        logger.info(f"  Completed spatial layers: {saved_state.get('completed_spatial_layers', [])}")

        # Invalidate checkpoint if config has changed
        saved_signature = saved_state.get("config_signature", None)
        if saved_signature is not None and saved_signature != config_signature:
            logger.warning(
                f"Config changed since checkpoint was saved. Invalidating cached results.\n"
                f"  Saved: {saved_signature}\n"
                f"  Current: {config_signature}"
            )
            saved_state = None

    prior_spatial = saved_state.get("spatial_correlations", {}) if saved_state else {}
    prior_completed_spatial = set(saved_state.get("completed_spatial_layers", [])) if saved_state else set()

    def save_progress(spatial_results, completed_spatial_set):
        if rank == 0:
            safe_torch_save(
                {
                    "spatial_correlations": spatial_results,
                    "completed_spatial_layers": sorted(completed_spatial_set),
                    "config_signature": config_signature,
                },
                progress_checkpoint_path,
            )
            logger.info(f"Progress checkpoint saved to {progress_checkpoint_path}")

    # ----------------------------------------------------------------------- #
    # Initialize wandb
    # ----------------------------------------------------------------------- #

    if use_wandb:
        import wandb

        wandb_run_name = f"{eval_tag}__" + os.path.basename(pretrain_folder.strip("/"))
        wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
        if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
            wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "embedding_correlation", eval_tag] if eval_tag else ["eval", "embedding_correlation"]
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
            "job_type": "embedding_correlation",
            "tags": tags,
            "resume": "allow" if resume_preempt else "never",
            "settings": wandb.Settings(init_timeout=120),
        }
        try:
            wandb.init(**wandb_args)
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
            use_wandb = False
        if use_wandb:
            log_gpu_diagnostics()

    # ----------------------------------------------------------------------- #
    # Create dataloader
    # ----------------------------------------------------------------------- #

    dataloader = make_dataloader(
        root_path=root_path,
        image_folder=image_folder,
        resolution=resolution,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        normalization=normalization,
        persistent_workers=persistent_workers,
    )

    # ----------------------------------------------------------------------- #
    # Extract embeddings
    # ----------------------------------------------------------------------- #

    logger.info(f"Extracting embeddings from {len(target_layers)} layers...")
    embeddings = extract_embeddings(
        encoder=encoder,
        dataloader=dataloader,
        target_layers=target_layers,
        device=device,
        amp_dtype=amp_dtype,
        num_samples=num_samples,
        include_prefix_tokens=include_prefix_tokens,
        num_prefix_tokens=num_prefix_tokens,
        standardization=standardization,
    )

    # ----------------------------------------------------------------------- #
    # Compute correlations
    # ----------------------------------------------------------------------- #

    logger.info("Computing spatial correlations...")
    spatial_correlations = dict(prior_spatial)
    preempted = False
    for layer_idx, layer_name in enumerate(target_layers):
        if layer_name in prior_completed_spatial:
            logger.info(f"  Spatial correlation for layer {layer_idx + 1}/{len(target_layers)}: {layer_name} (cached)")
            continue
        logger.info(f"  Spatial correlation for layer {layer_idx + 1}/{len(target_layers)}: {layer_name}")
        t_layer_start = time.time()
        emb = embeddings[layer_name]  # (num_samples, num_tokens, embed_dim)
        spatial_corr = compute_spatial_correlation(emb, grid_size)
        spatial_correlations[layer_name] = spatial_corr
        t_layer = time.time() - t_layer_start

        # Save progress and check requeue
        prior_completed_spatial.add(layer_name)
        save_progress(spatial_correlations, prior_completed_spatial)
        steps_remaining = len(target_layers) - layer_idx - 1
        if check_time_and_requeue(timeout, t_layer, use_wandb, rank, logger, steps_remaining=steps_remaining):
            preempted = True
            break

    if preempted:
        return {}

    logger.info("Computing layer correlations...")
    layer_correlations = compute_layer_correlation(embeddings, target_layers)

    # ----------------------------------------------------------------------- #
    # Verification
    # ----------------------------------------------------------------------- #

    H = W = grid_size
    for layer_name, spatial_corr in spatial_correlations.items():
        # Self-correlation check: center of the matrix should be 1.0
        center_val = spatial_corr[H - 1, W - 1].item()
        if not np.isclose(center_val, 1.0, atol=1e-5):
            logger.warning(f"Layer {layer_name}: center correlation is {center_val}, expected 1.0")

        # Range check
        min_val, max_val = spatial_corr.min().item(), spatial_corr.max().item()
        if min_val < -1.0 - 1e-5 or max_val > 1.0 + 1e-5:
            logger.warning(f"Layer {layer_name}: correlation out of range [{min_val}, {max_val}]")

    # Layer diagonal check
    diag = torch.diag(layer_correlations)
    if not torch.allclose(diag, torch.ones_like(diag), atol=1e-5):
        logger.warning(f"Layer correlation diagonal is not all 1.0: {diag}")

    # ----------------------------------------------------------------------- #
    # Compute summary statistics
    # ----------------------------------------------------------------------- #

    results = {
        "spatial_correlations": spatial_correlations,
        "layer_correlations": layer_correlations,
        "target_layers": target_layers,
        "grid_size": grid_size,
        "num_samples": embeddings[target_layers[0]].shape[0],
    }

    summary_stats = {}
    for layer_name, spatial_corr in spatial_correlations.items():
        # Mean correlation across all distances
        summary_stats[f"spatial/{layer_name}/mean"] = spatial_corr.mean().item()

        # Mean for adjacent patches (|delta| <= 1)
        center_h, center_w = H - 1, W - 1
        neighbor_mask = torch.zeros_like(spatial_corr, dtype=torch.bool)
        for dh in range(-1, 2):
            for dw in range(-1, 2):
                if 0 <= center_h + dh < spatial_corr.shape[0] and 0 <= center_w + dw < spatial_corr.shape[1]:
                    neighbor_mask[center_h + dh, center_w + dw] = True
        summary_stats[f"spatial/{layer_name}/neighbor_mean"] = spatial_corr[neighbor_mask].mean().item()

    # Mean off-diagonal layer correlation
    n_layers = layer_correlations.shape[0]
    off_diag_mask = ~torch.eye(n_layers, dtype=torch.bool)
    summary_stats["layer/mean"] = layer_correlations[off_diag_mask].mean().item()

    summary_stats["summary/num_samples"] = results["num_samples"]
    summary_stats["summary/processing_time"] = time.time() - t_start

    results["summary_stats"] = summary_stats

    # ----------------------------------------------------------------------- #
    # Logging to wandb
    # ----------------------------------------------------------------------- #

    if use_wandb:
        log_to_wandb(
            spatial_correlations=spatial_correlations,
            layer_correlations=layer_correlations,
            target_layers=target_layers,
            summary_stats=summary_stats,
            grid_size=grid_size,
        )

    # ----------------------------------------------------------------------- #
    # Save results
    # ----------------------------------------------------------------------- #

    if rank == 0 and save_matrices:
        # Save as npz
        npz_path = os.path.join(folder, "results.npz")
        save_dict = {
            "layer_correlations": layer_correlations.cpu().numpy(),
            "target_layers": target_layers,
            "grid_size": grid_size,
            "num_samples": results["num_samples"],
        }
        for layer_name, spatial_corr in spatial_correlations.items():
            save_dict[f"spatial_{layer_name.replace('.', '_')}"] = spatial_corr.cpu().numpy()
        np.savez(npz_path, **save_dict)
        logger.info(f"Saved correlation matrices to {npz_path}")

        # Save summary as json
        json_path = os.path.join(folder, "results.json")
        json_dict = {
            "summary_stats": summary_stats,
            "config": args_eval,
        }
        with open(json_path, "w") as f:
            json.dump(json_dict, f, indent=2)
        logger.info(f"Saved summary to {json_path}")

    # Clean up progress checkpoint on successful completion
    if rank == 0 and os.path.exists(progress_checkpoint_path):
        os.remove(progress_checkpoint_path)
        logger.info(f"Removed progress checkpoint: {progress_checkpoint_path}")

    # Finish wandb
    if use_wandb:
        import wandb

        wandb.finish(exit_code=0)

    return results


def extract_embeddings(
    encoder,
    dataloader,
    target_layers,
    device,
    amp_dtype,
    num_samples,
    include_prefix_tokens,
    num_prefix_tokens,
    standardization,
):
    """
    Extract embeddings from the encoder for all target layers.

    Args:
        encoder: Vision transformer encoder
        dataloader: DataLoader for images
        target_layers: List of layer names to extract
        device: Device to run on
        amp_dtype: AMP dtype for mixed precision
        num_samples: Maximum number of samples to process (None for all)
        include_prefix_tokens: Whether to include CLS/register tokens
        num_prefix_tokens: Number of prefix tokens (CLS + register)
        standardization: Standardization method to apply

    Returns:
        Dictionary mapping layer names to tensors of shape (num_samples, num_tokens, embed_dim)
    """
    embeddings = {layer: [] for layer in target_layers}
    samples_collected = 0

    use_amp = amp_dtype is not None
    if not use_amp:
        amp_dtype = torch.float32

    encoder_kwargs = {}
    if hasattr(encoder, "reg_tokens") or (hasattr(encoder, "module") and hasattr(encoder.module, "reg_tokens")):
        encoder_kwargs["remove_reg_tokens"] = False
        encoder_kwargs["remove_cls_tokens"] = False

    with torch.no_grad():
        for batch_idx, data in enumerate(dataloader):
            if num_samples is not None and samples_collected >= num_samples:
                break

            imgs = data[0].to(device, non_blocking=True)
            batch_size = imgs.shape[0]

            # Limit to remaining samples needed
            if num_samples is not None:
                remaining = num_samples - samples_collected
                if batch_size > remaining:
                    imgs = imgs[:remaining]
                    batch_size = remaining

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                # Use forward_targets to get intermediate layer outputs
                outputs = encoder.forward_targets(
                    imgs,
                    target_names=set(target_layers),
                    **encoder_kwargs,
                )

            for layer_name in target_layers:
                emb = outputs[layer_name]  # (batch, num_tokens, embed_dim)

                # Remove prefix tokens if requested
                if not include_prefix_tokens and num_prefix_tokens > 0:
                    emb = emb[:, num_prefix_tokens:]

                # Apply standardization
                [emb] = apply_standardization([emb], standardization)

                embeddings[layer_name].append(emb.cpu())

            samples_collected += batch_size

            if batch_idx % 50 == 0:
                logger.info(f"Processed {samples_collected} samples...")

    # Concatenate all batches
    for layer_name in target_layers:
        embeddings[layer_name] = torch.cat(embeddings[layer_name], dim=0)

    logger.info(f"Extracted embeddings for {samples_collected} samples")
    return embeddings


def compute_spatial_correlation(embeddings, grid_size):
    """
    Compute spatial correlation matrix as a function of (delta_row, delta_col).

    For each pair of spatial positions, compute the average Pearson correlation
    between their embedding vectors across all samples.

    Args:
        embeddings: Tensor of shape (num_samples, num_tokens, embed_dim)
        grid_size: Size of the spatial grid (H=W=grid_size)

    Returns:
        Tensor of shape (2*H-1, 2*W-1) where entry [i,j] is the average correlation
        for delta_row = i - (H-1), delta_col = j - (W-1)
    """
    num_samples, num_tokens, embed_dim = embeddings.shape
    H = W = grid_size
    assert num_tokens == H * W, f"Expected {H*W} tokens, got {num_tokens}"

    # Reshape to (num_samples, H, W, embed_dim)
    emb = embeddings.view(num_samples, H, W, embed_dim)

    # Output correlation matrix
    corr_matrix = torch.zeros(2 * H - 1, 2 * W - 1, dtype=torch.float32)
    count_matrix = torch.zeros(2 * H - 1, 2 * W - 1, dtype=torch.int64)

    # For each delta, compute average correlation
    total_steps = (2 * H - 1) * (2 * W - 1)
    step = 0
    for dr in range(-(H - 1), H):
        for dc in range(-(W - 1), W):
            step += 1
            if step % 100 == 0 or step == total_steps:
                logger.info(f"    Spatial correlation step {step}/{total_steps}")

            # Determine valid ranges
            r1_start = max(0, -dr)
            r1_end = min(H, H - dr)
            c1_start = max(0, -dc)
            c1_end = min(W, W - dc)

            r2_start = max(0, dr)
            r2_end = min(H, H + dr)
            c2_start = max(0, dc)
            c2_end = min(W, W + dc)

            # Extract patches at relative positions
            emb1 = emb[:, r1_start:r1_end, c1_start:c1_end, :]  # (N, h, w, D)
            emb2 = emb[:, r2_start:r2_end, c2_start:c2_end, :]  # (N, h, w, D)

            # Flatten spatial dims
            emb1 = emb1.reshape(-1, embed_dim)  # (N*h*w, D)
            emb2 = emb2.reshape(-1, embed_dim)  # (N*h*w, D)

            # Compute Pearson correlation
            corr = pearson_correlation_batch(emb1, emb2)

            # Store in output matrix
            idx_r = dr + (H - 1)
            idx_c = dc + (W - 1)
            corr_matrix[idx_r, idx_c] = corr.mean().item()
            count_matrix[idx_r, idx_c] = emb1.shape[0]

    return corr_matrix


def compute_layer_correlation(embeddings, layer_names):
    """
    Compute correlation matrix between different layers at the same spatial position.

    For each pair of layers, compute the average Pearson correlation between
    their embedding vectors at corresponding positions across all samples.

    Args:
        embeddings: Dictionary mapping layer names to tensors of shape
                   (num_samples, num_tokens, embed_dim)
        layer_names: List of layer names in order

    Returns:
        Tensor of shape (num_layers, num_layers) containing pairwise correlations
    """
    num_layers = len(layer_names)
    corr_matrix = torch.zeros(num_layers, num_layers, dtype=torch.float32)

    for i, name_i in enumerate(layer_names):
        logger.info(f"  Layer correlation {i + 1}/{num_layers}: {name_i}")
        emb_i = embeddings[name_i].reshape(-1, embeddings[name_i].shape[-1])  # (N*T, D_i)

        for j, name_j in enumerate(layer_names):
            if j < i:
                # Matrix is symmetric
                corr_matrix[i, j] = corr_matrix[j, i]
            else:
                emb_j = embeddings[name_j].reshape(-1, embeddings[name_j].shape[-1])  # (N*T, D_j)

                # If dimensions differ, use the minimum
                min_dim = min(emb_i.shape[-1], emb_j.shape[-1])
                corr = pearson_correlation_batch(emb_i[..., :min_dim], emb_j[..., :min_dim])
                corr_matrix[i, j] = corr.mean().item()

    return corr_matrix


def pearson_correlation_batch(x, y):
    """
    Compute Pearson correlation between corresponding vectors in x and y.

    Args:
        x: Tensor of shape (N, D)
        y: Tensor of shape (N, D)

    Returns:
        Tensor of shape (N,) containing correlations
    """
    # Center the vectors
    x_centered = x - x.mean(dim=-1, keepdim=True)
    y_centered = y - y.mean(dim=-1, keepdim=True)

    # Compute correlation
    numerator = (x_centered * y_centered).sum(dim=-1)
    x_std = torch.sqrt((x_centered**2).sum(dim=-1) + 1e-8)
    y_std = torch.sqrt((y_centered**2).sum(dim=-1) + 1e-8)

    corr = numerator / (x_std * y_std + 1e-8)
    return corr


def log_to_wandb(spatial_correlations, layer_correlations, target_layers, summary_stats, grid_size):
    """Log correlation matrices and statistics to wandb."""
    import matplotlib.pyplot as plt
    import wandb

    H = grid_size  # H = W for square grid
    deltas = list(range(-(H - 1), H))

    # Log spatial correlation for each layer
    for layer_name, matrix in spatial_correlations.items():
        matrix_np = matrix.cpu().numpy()

        # Log as wandb.Table
        table_data = [[deltas[i]] + matrix_np[i].tolist() for i in range(len(deltas))]
        table = wandb.Table(columns=["delta_row"] + [f"dc={d}" for d in deltas], data=table_data)
        wandb.log({f"EmbCorr/spatial/{layer_name}/table": table})

        # Log as heatmap image
        fig, ax = plt.subplots(figsize=(10, 10))
        im = ax.imshow(matrix_np, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xlabel("delta_col")
        ax.set_ylabel("delta_row")
        ax.set_xticks(range(0, len(deltas), max(1, len(deltas) // 10)))
        ax.set_xticklabels([deltas[i] for i in range(0, len(deltas), max(1, len(deltas) // 10))])
        ax.set_yticks(range(0, len(deltas), max(1, len(deltas) // 10)))
        ax.set_yticklabels([deltas[i] for i in range(0, len(deltas), max(1, len(deltas) // 10))])
        ax.set_title(f"Spatial Correlation: {layer_name}")
        plt.colorbar(im)
        plt.tight_layout()
        try:
            wandb.log({f"EmbCorr/spatial/{layer_name}/heatmap": wandb.Image(fig)})
        except OSError:
            logger.warning(f"Failed to log spatial heatmap for {layer_name} (disk full?)")
        plt.close(fig)

    # Log layer correlation matrix
    layer_corr_np = layer_correlations.cpu().numpy()

    # Table
    table_data = [[target_layers[i]] + layer_corr_np[i].tolist() for i in range(len(target_layers))]
    table = wandb.Table(columns=["layer"] + target_layers, data=table_data)
    wandb.log({"EmbCorr/layer/table": table})

    # Heatmap
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(layer_corr_np, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(target_layers)))
    ax.set_yticks(range(len(target_layers)))
    ax.set_xticklabels(target_layers, rotation=45, ha="right")
    ax.set_yticklabels(target_layers)
    ax.set_title("Layer Correlation Matrix")
    plt.colorbar(im)
    plt.tight_layout()
    try:
        wandb.log({"EmbCorr/layer/heatmap": wandb.Image(fig)})
    except OSError:
        logger.warning("Failed to log layer correlation heatmap (disk full?)")
    plt.close(fig)

    # Log summary statistics
    for key, value in summary_stats.items():
        wandb.log({f"EmbCorr/{key}": value})


def make_dataloader(
    root_path,
    image_folder,
    resolution,
    batch_size,
    world_size,
    rank,
    num_workers=8,
    normalization=None,
    persistent_workers=True,
):
    """Create a dataloader for extracting embeddings."""
    if normalization is None:
        normalization = DEFAULT_NORMALIZATION

    transform = transforms.Compose(
        [
            transforms.Resize(size=int(np.round(resolution * 256 / 224))),
            transforms.CenterCrop(size=resolution),
            transforms.ToTensor(),
            transforms.Normalize(normalization[0], normalization[1]),
        ]
    )

    _, data_loader, _ = make_image_dataloader(
        dataset_name="ImageNet-1k",
        transform=transform,
        batch_size=batch_size,
        num_workers=num_workers,
        world_size=world_size,
        rank=rank,
        root_path=root_path,
        image_folder=image_folder,
        training=False,
        drop_last=False,
        persistent_workers=persistent_workers,
    )
    return data_loader
