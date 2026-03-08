"""
CKA (Centered Kernel Alignment) evaluation.

Computes linear CKA between representations from different hidden layers
of the encoder, producing a layer-vs-layer similarity matrix. This is
useful for understanding how hidden self-distillation (Bootleg) reshapes
the representation geometry compared to I-JEPA or MAE.

Follows the feature-extraction-only eval pattern (like embedding_correlation):
no probe classifiers, just encoder -> features -> CKA matrix.
"""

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
from src.datasets.image_dataset import make_image_dataloader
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
    Main entry point for CKA evaluation.

    Computes linear CKA between all pairs of hidden layers, producing
    a symmetric similarity matrix.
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

    # -- CKA
    args_cka = args_eval["cka"] = args_eval.get("cka", {})
    target_layers = args_cka["target_layers"] = args_cka.get(
        "target_layers",
        ["block0.out", "block3.out", "block6.out", "block9.out", "block11.out", "final"],
    )
    standardization = args_cka["standardization"] = args_cka.get("standardization", "noop")
    include_prefix_tokens = args_cka["include_prefix_tokens"] = args_cka.get("include_prefix_tokens", False)
    save_matrices = args_cka["save_matrices"] = args_cka.get("save_matrices", True)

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

    grid_size = resolution // patch_size
    num_patches = grid_size * grid_size
    logger.info(f"Grid size: {grid_size}x{grid_size}, num_patches: {num_patches}")

    # ----------------------------------------------------------------------- #
    # Setup output directory
    # ----------------------------------------------------------------------- #

    folder = os.path.join(pretrain_folder, "cka/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if rank == 0:
        os.makedirs(folder, exist_ok=True)

    # ----------------------------------------------------------------------- #
    # Initialize wandb
    # ----------------------------------------------------------------------- #

    if use_wandb:
        import wandb

        wandb_run_name = f"{eval_tag}__" + os.path.basename(pretrain_folder.strip("/"))
        wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
        if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
            wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "cka", eval_tag] if eval_tag else ["eval", "cka"]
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
            "job_type": "cka",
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
    # Compute CKA matrix
    # ----------------------------------------------------------------------- #

    logger.info("Computing CKA matrix...")
    cka_matrix = compute_cka_matrix(embeddings, target_layers)

    # ----------------------------------------------------------------------- #
    # Verification
    # ----------------------------------------------------------------------- #

    diag = torch.diag(cka_matrix)
    if not torch.allclose(diag, torch.ones_like(diag), atol=1e-4):
        logger.warning(f"CKA diagonal is not all 1.0: {diag}")

    min_val, max_val = cka_matrix.min().item(), cka_matrix.max().item()
    if min_val < -1e-5 or max_val > 1.0 + 1e-5:
        logger.warning(f"CKA values out of expected range [0, 1]: [{min_val}, {max_val}]")

    # ----------------------------------------------------------------------- #
    # Compute summary statistics
    # ----------------------------------------------------------------------- #

    results = {
        "cka_matrix": cka_matrix,
        "target_layers": target_layers,
        "num_samples": embeddings[target_layers[0]].shape[0],
    }

    summary_stats = {}
    n_layers = len(target_layers)
    off_diag_mask = ~torch.eye(n_layers, dtype=torch.bool)
    summary_stats["mean_off_diagonal"] = cka_matrix[off_diag_mask].mean().item()

    # Adjacent layer similarity (average CKA between consecutive layers)
    if n_layers > 1:
        adjacent_cka = [cka_matrix[i, i + 1].item() for i in range(n_layers - 1)]
        summary_stats["mean_adjacent"] = sum(adjacent_cka) / len(adjacent_cka)

    # First-last similarity
    summary_stats["first_last"] = cka_matrix[0, -1].item()

    summary_stats["num_samples"] = results["num_samples"]
    summary_stats["processing_time"] = time.time() - t_start

    results["summary_stats"] = summary_stats

    # ----------------------------------------------------------------------- #
    # Logging to wandb
    # ----------------------------------------------------------------------- #

    if use_wandb:
        log_to_wandb(
            cka_matrix=cka_matrix,
            target_layers=target_layers,
            summary_stats=summary_stats,
        )

    # ----------------------------------------------------------------------- #
    # Save results
    # ----------------------------------------------------------------------- #

    if rank == 0 and save_matrices:
        npz_path = os.path.join(folder, "results.npz")
        save_dict = {
            "cka_matrix": cka_matrix.cpu().numpy(),
            "target_layers": target_layers,
            "num_samples": results["num_samples"],
        }
        np.savez(npz_path, **save_dict)
        logger.info(f"Saved CKA matrix to {npz_path}")

        json_path = os.path.join(folder, "results.json")
        json_dict = {
            "summary_stats": summary_stats,
            "config": args_eval,
        }
        with open(json_path, "w") as f:
            json.dump(json_dict, f, indent=2)
        logger.info(f"Saved summary to {json_path}")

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

            if num_samples is not None:
                remaining = num_samples - samples_collected
                if batch_size > remaining:
                    imgs = imgs[:remaining]
                    batch_size = remaining

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                outputs = encoder.forward_targets(
                    imgs,
                    target_names=set(target_layers),
                    **encoder_kwargs,
                )

            for layer_name in target_layers:
                emb = outputs[layer_name]

                if not include_prefix_tokens and num_prefix_tokens > 0:
                    emb = emb[:, num_prefix_tokens:]

                [emb] = apply_standardization([emb], standardization)

                embeddings[layer_name].append(emb.cpu())

            samples_collected += batch_size

            if batch_idx % 50 == 0:
                logger.info(f"Processed {samples_collected} samples...")

    for layer_name in target_layers:
        embeddings[layer_name] = torch.cat(embeddings[layer_name], dim=0)

    logger.info(f"Extracted embeddings for {samples_collected} samples")
    return embeddings


def linear_cka(X, Y):
    """
    Compute linear CKA between two representation matrices.

    Args:
        X: Tensor of shape (N, D1) - N samples, D1 features
        Y: Tensor of shape (N, D2) - N samples, D2 features

    Returns:
        Scalar CKA value in [0, 1]
    """
    # Center the representations
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)

    # Compute CKA = ||Y^T X||_F^2 / (||X^T X||_F * ||Y^T Y||_F)
    # Use the trick: ||Y^T X||_F^2 = trace((X^T X)(Y^T Y))
    # which avoids materializing the full N x N kernel matrices

    XtX = X.T @ X  # (D1, D1)
    YtY = Y.T @ Y  # (D2, D2)
    YtX = Y.T @ X  # (D2, D1)

    hsic_xy = (YtX * YtX).sum()  # ||Y^T X||_F^2
    hsic_xx = (XtX * XtX).sum()  # ||X^T X||_F^2
    hsic_yy = (YtY * YtY).sum()  # ||Y^T Y||_F^2

    cka = hsic_xy / (torch.sqrt(hsic_xx * hsic_yy) + 1e-10)
    return cka.item()


def compute_cka_matrix(embeddings, layer_names):
    """
    Compute CKA matrix between all pairs of layers.

    Args:
        embeddings: Dictionary mapping layer names to tensors of shape
                   (num_samples, num_tokens, embed_dim)
        layer_names: List of layer names in order

    Returns:
        Tensor of shape (num_layers, num_layers) containing pairwise CKA values
    """
    num_layers = len(layer_names)
    cka_matrix = torch.zeros(num_layers, num_layers, dtype=torch.float32)

    # Flatten each layer's embeddings to (N * T, D)
    flat = {}
    for name in layer_names:
        emb = embeddings[name]
        flat[name] = emb.reshape(-1, emb.shape[-1]).float()

    for i, name_i in enumerate(layer_names):
        logger.info(f"  CKA row {i + 1}/{num_layers}: {name_i}")
        for j, name_j in enumerate(layer_names):
            if j < i:
                cka_matrix[i, j] = cka_matrix[j, i]
            else:
                cka_matrix[i, j] = linear_cka(flat[name_i], flat[name_j])

    return cka_matrix


def log_to_wandb(cka_matrix, target_layers, summary_stats):
    """Log CKA matrix and statistics to wandb."""
    import matplotlib.pyplot as plt
    import wandb

    cka_np = cka_matrix.cpu().numpy()

    # Table
    table_data = [[target_layers[i]] + cka_np[i].tolist() for i in range(len(target_layers))]
    table = wandb.Table(columns=["layer"] + target_layers, data=table_data)
    wandb.log({"CKA/matrix/table": table})

    # Heatmap
    fig, ax = plt.subplots(figsize=(8, 8))
    im = ax.imshow(cka_np, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(target_layers)))
    ax.set_yticks(range(len(target_layers)))
    ax.set_xticklabels(target_layers, rotation=45, ha="right")
    ax.set_yticklabels(target_layers)
    ax.set_title("Linear CKA")
    plt.colorbar(im)
    plt.tight_layout()
    try:
        wandb.log({"CKA/matrix/heatmap": wandb.Image(fig)})
    except OSError:
        logger.warning("Failed to log CKA heatmap (disk full?)")
    plt.close(fig)

    # Summary statistics
    for key, value in summary_stats.items():
        wandb.log({f"CKA/{key}": value})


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
