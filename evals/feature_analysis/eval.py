"""
Feature Space Analysis Evaluation.

Extracts encoder features and computes geometric/statistical analyses of the
ID feature space to investigate OOD detection behavior differences across
self-supervised methods.

Analyses are ID-only (no OOD datasets needed). For OOD score distributions,
see the OOD detection eval which saves histograms and distribution stats.

Reuses model loading and feature extraction from OOD detection eval.
"""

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

from evals._common.helper import init_model
from evals._common.third_party import load_pretrained_model as load_third_party_model
from evals.ood_detection.eval import make_eval_transform
from evals.ood_detection.feature_extraction import extract_features_single_layer
from src.datasets.image_dataset import make_image_dataloader
from src.feature_analysis import (
    compute_class_separation_analysis,
    compute_feature_norm_analysis,
    compute_hubness_analysis,
    compute_mahalanobis_diagnostics,
    compute_svd_analysis,
)
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import init_distributed

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)

ALL_ANALYSES = [
    "svd",
    "hubness",
    "class_separation",
    "feature_norms",
    "mahalanobis",
]


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
):
    """
    Main entry point for feature space analysis evaluation.
    """
    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # Handle checkpoint overrides
    if third_party_checkpoint is not None:
        logger.info(f"Using third-party checkpoint: {third_party_checkpoint}")
        args_eval.setdefault("pretrain", {})
        args_eval["pretrain"]["folder"] = os.path.join(str(third_party_checkpoint), pretrained_checkpoint or "")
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
    num_workers = args_data.get("num_workers", 16)
    root_path = args_data.get("root_path", "~/datasets/")
    image_folder = args_data.get("image_folder", "imagenet/")
    resolution = args_data.get("resolution", 224)
    normalization = args_data.get("normalization", None)

    # -- FEATURE ANALYSIS CONFIG
    args_fa = args_eval.get("feature_analysis", {})
    analyses = args_fa.get("analyses", ALL_ANALYSES)
    knn_k_values = args_fa.get("knn_k_values", [1, 10, 50, 100])
    if isinstance(knn_k_values, int):
        knn_k_values = [knn_k_values]
    id_subset_size = args_fa.get("id_subset_size", 50000)
    histogram_bins = args_fa.get("histogram_bins", 200)

    # -- OPTIMIZATION (for AMP and batch size)
    args_opt = args_eval.get("optimization", {})
    total_batch_size = args_opt.get("batch_size", 512)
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

    # -- Initialize encoder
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
    if model_name is None:
        model_name = pretraining_info.get("config", {}).get("meta", {}).get("model_name", "vit_base")
    if patch_size is None:
        patch_size = pretraining_info.get("config", {}).get("mask", {}).get("patch_size", 16)

    # Infer architecture tag for results
    model_type_tag = third_party_checkpoint or "bootleg"
    if model_type_tag == "supervised":
        model_type_tag = "supervised"
    arch_tag = model_name
    dataset_name = pretraining_info.get("config", {}).get("data", {}).get("dataset_name", "imagenet")

    # -- Create data loaders
    transform = make_eval_transform(resolution, normalization)

    # ID training data
    _, id_loader, _ = make_image_dataloader(
        dataset_name="ImageNet1k",
        transform=transform,
        batch_size=batch_size,
        num_workers=num_workers,
        world_size=world_size,
        rank=rank,
        root_path=root_path,
        image_folder=image_folder,
        training=True,
        drop_last=False,
        persistent_workers=False,
    )

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "feature_analysis/") if pretrain_folder else "feature_analysis/"
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

    # Synchronize all ranks before wandb.init
    if dist.is_initialized():
        dist.barrier()

    # -- wandb
    if use_wandb:
        import wandb

        pretrain_folder_name = os.path.basename(pretrain_folder.rstrip("/")) if pretrain_folder else ""
        # Default to folder name (the pretrain config name).
        # For third-party models, folder may be just the model type (e.g., "mae")
        # while checkpoint is more specific (e.g., "mae_pretrain_vit_base").
        ckp_stem = os.path.splitext(os.path.splitext(ckp_fname)[0])[0] if ckp_fname else ""
        pretrain_id = pretrain_folder_name
        if not pretrain_id:
            pretrain_id = ckp_stem
        elif ckp_stem and len(ckp_stem) > len(pretrain_id) and ckp_stem.startswith(pretrain_id):
            pretrain_id = ckp_stem
        if eval_tag and pretrain_id:
            wandb_run_name = f"{eval_tag}__{pretrain_id}"
        else:
            wandb_run_name = eval_tag or "feature_analysis"
        wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
        if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
            wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "feature_analysis", eval_tag] if eval_tag else ["eval", "feature_analysis"]
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            "dir": folder,
            "job_type": "feature_analysis",
            "tags": tags,
            "resume": "never",
            "settings": wandb.Settings(init_timeout=120),
        }
        wandb.init(**wandb_args)
        log_gpu_diagnostics()

    # ===================================================================== #
    # FEATURE EXTRACTION
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting feature space analysis")
    logger.info(f"Analyses: {analyses}")
    logger.info("=" * 60)

    # Extract ID features (final layer only)
    logger.info("Extracting ID features...")
    t0 = time.time()
    id_features, id_labels = extract_features_single_layer(
        encoder=encoder,
        dataloader=id_loader,
        device=device,
        amp_dtype=amp_dtype,
        max_samples=id_subset_size,
        world_size=world_size,
        rank=rank,
    )
    logger.info(f"ID features: shape={id_features.shape}, extracted in {time.time() - t0:.1f}s")

    # ===================================================================== #
    # RUN ANALYSES
    # ===================================================================== #

    results = {
        "model_name": model_name,
        "model_type": model_type_tag,
        "arch": arch_tag,
        "dataset": dataset_name,
        "feature_dim": id_features.shape[1],
        "num_id_samples": id_features.shape[0],
    }
    log_dict = {}
    timings = {}

    # 1. SVD analysis
    if "svd" in analyses:
        logger.info("-" * 40)
        logger.info("Running SVD analysis...")
        t0 = time.time()
        results["svd"] = compute_svd_analysis(id_features=id_features, normalize=True)
        timings["svd"] = time.time() - t0

        log_dict["svd/effective_rank"] = results["svd"]["effective_rank"]
        log_dict["svd/effective_rank_ratio"] = results["svd"]["effective_rank"] / id_features.shape[1]
        # Variance concentration
        cumvar = np.cumsum(results["svd"]["explained_variance_ratio"])
        for pct in [0.5, 0.9, 0.95, 0.99]:
            idx = int(np.searchsorted(cumvar, pct)) + 1
            log_dict[f"svd/components_for_{int(pct * 100)}pct_var"] = idx

    # 2. Hubness analysis (performs its own ID self-search kNN)
    if "hubness" in analyses:
        logger.info("-" * 40)
        logger.info("Running hubness analysis...")
        t0 = time.time()
        results["hubness"] = compute_hubness_analysis(
            id_features=id_features,
            k_values=knn_k_values,
            normalize=True,
            histogram_bins=histogram_bins,
        )
        timings["hubness"] = time.time() - t0

        for k in knn_k_values:
            log_dict[f"hubness/k{k}/skewness"] = results["hubness"][k]["skewness"]
            log_dict[f"hubness/k{k}/max_count"] = results["hubness"][k]["max_count"]
            log_dict[f"hubness/k{k}/mean_count"] = results["hubness"][k]["mean_count"]
            log_dict[f"hubness/k{k}/std_count"] = results["hubness"][k]["std_count"]

    # 3. Class separation analysis
    if "class_separation" in analyses:
        logger.info("-" * 40)
        logger.info("Running class separation analysis...")
        t0 = time.time()
        results["class_separation"] = compute_class_separation_analysis(
            id_features=id_features,
            id_labels=id_labels,
            normalize=True,
        )
        timings["class_separation"] = time.time() - t0

        log_dict["class_sep/mean_within_cosine_dist"] = results["class_separation"]["mean_within_cosine_dist"]
        log_dict["class_sep/mean_between_cosine_dist"] = results["class_separation"]["mean_between_cosine_dist"]
        log_dict["class_sep/fisher_ratio"] = results["class_separation"]["fisher_ratio"]

    # 4. Feature norm analysis
    if "feature_norms" in analyses:
        logger.info("-" * 40)
        logger.info("Running feature norm analysis...")
        t0 = time.time()
        results["feature_norms"] = compute_feature_norm_analysis(
            id_features=id_features,
            histogram_bins=histogram_bins,
        )
        timings["feature_norms"] = time.time() - t0

        log_dict["feature_norms/mean"] = results["feature_norms"]["mean"]
        log_dict["feature_norms/std"] = results["feature_norms"]["std"]
        log_dict["feature_norms/min"] = results["feature_norms"]["min"]
        log_dict["feature_norms/max"] = results["feature_norms"]["max"]
        log_dict["feature_norms/cv"] = results["feature_norms"]["std"] / results["feature_norms"]["mean"]
        log_dict["feature_norms/uniformity"] = results["feature_norms"]["uniformity"]

    # 5. Mahalanobis diagnostics
    if "mahalanobis" in analyses:
        logger.info("-" * 40)
        logger.info("Running Mahalanobis diagnostics...")
        t0 = time.time()
        results["mahalanobis"] = compute_mahalanobis_diagnostics(
            id_features=id_features,
            id_labels=id_labels,
            normalize=True,
            regularization=1e-5,
        )
        timings["mahalanobis"] = time.time() - t0

        log_dict["mahalanobis/condition_number_raw"] = results["mahalanobis"]["condition_number_raw"]
        log_dict["mahalanobis/condition_number_reg"] = results["mahalanobis"]["condition_number_regularized"]
        log_dict["mahalanobis/effective_rank_cov"] = results["mahalanobis"]["effective_rank_cov"]
        log_dict["mahalanobis/n_near_zero_eig"] = results["mahalanobis"]["n_near_zero_eigenvalues"]

    results["timings"] = timings

    # ===================================================================== #
    # Save results
    # ===================================================================== #

    if rank == 0:
        # Save pickle
        pickle_path = os.path.join(folder, "feature_analysis_results.pkl")
        with open(pickle_path, "wb") as f:
            pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"Results saved to {pickle_path}")

        # Print summary
        logger.info("=" * 60)
        logger.info("Feature Analysis Summary")
        logger.info("=" * 60)
        logger.info(f"Model: {model_name} ({model_type_tag})")
        logger.info(f"Feature dim: {id_features.shape[1]}")
        logger.info(f"ID samples: {id_features.shape[0]}")

        if "svd" in results:
            logger.info(f"SVD effective rank: {results['svd']['effective_rank']:.1f}/{id_features.shape[1]}")

        if "hubness" in results:
            for k in knn_k_values:
                logger.info(f"Hubness skewness (k={k}): {results['hubness'][k]['skewness']:.3f}")

        if "class_separation" in results:
            cs = results["class_separation"]
            logger.info(f"Fisher ratio: {cs['fisher_ratio']:.3f}")
            logger.info(f"  Within-class cosine dist: {cs['mean_within_cosine_dist']:.4f}")
            logger.info(f"  Between-class cosine dist: {cs['mean_between_cosine_dist']:.4f}")

        if "feature_norms" in results:
            fn = results["feature_norms"]
            logger.info(f"Feature norms: mean={fn['mean']:.4f}, std={fn['std']:.4f}")
            logger.info(f"Uniformity: {fn['uniformity']:.4f}")

        if "mahalanobis" in results:
            maha = results["mahalanobis"]
            logger.info(f"Covariance condition number (raw): {maha['condition_number_raw']:.2e}")
            logger.info(f"Covariance condition number (reg): {maha['condition_number_regularized']:.2e}")
            logger.info(f"Covariance effective rank: {maha['effective_rank_cov']:.1f}/{id_features.shape[1]}")

        logger.info(f"\nTimings: {timings}")

    # Log to wandb
    if use_wandb:
        # Filter out inf/nan values
        clean_log = {}
        for k, v in log_dict.items():
            if isinstance(v, float) and (np.isinf(v) or np.isnan(v)):
                continue
            clean_log[k] = v

        # Use wandb.summary for single-shot eval (no step dimension)
        wandb.summary.update(clean_log)

        # Also log as a single step for table/chart compatibility
        wandb.log(clean_log)
        wandb.finish(exit_code=0)

    logger.info("Feature analysis evaluation complete!")

    return results
