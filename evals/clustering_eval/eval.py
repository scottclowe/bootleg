"""
Clustering Evaluation.

Extracts features from a pretrained encoder, clusters them, and computes
Adjusted Mutual Information (AMI) against various label types.

Supports:
- ImageNet-R: object class, rendition type, and joint (class x rendition) labels
- IN-9: multiple background variants, with background gap metric
- Any ImageFolder dataset: object class labels
"""

import os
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
from evals.scaffold import check_time_and_requeue
from src.datasets.image_dataset import make_image_dataloader
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import init_distributed

from .clustering import cluster_and_evaluate

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)


def _parse_imagenet_r_labels(dataset):
    """
    Parse rendition type and joint labels from ImageNet-R file paths.

    ImageNet-R filenames encode rendition type, e.g.:
    ``imagenet-r/n01443537/art_001.jpg`` -> rendition = "art"
    ``imagenet-r/n01443537/cartoon_002.jpg`` -> rendition = "cartoon"

    Some filenames may not have a clear rendition prefix (e.g. just digits).
    These are assigned to an "other" rendition type.

    Parameters
    ----------
    dataset : torchvision.datasets.ImageFolder
        The ImageNet-R dataset.

    Returns
    -------
    dict
        {"class": np.ndarray, "rendition": np.ndarray, "joint": np.ndarray}
        with integer labels for each sample.
    """
    class_labels = np.array([s[1] for s in dataset.samples])

    # Parse rendition types from filenames
    rendition_strings = []
    for path, _ in dataset.samples:
        fname = os.path.basename(path)
        name_no_ext = os.path.splitext(fname)[0]
        # Strip trailing digits and underscores to get rendition prefix
        # e.g. "cartoon_002" -> "cartoon", "art_001" -> "art"
        parts = name_no_ext.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            rendition = parts[0]
        else:
            # Try to extract alphabetic prefix
            prefix = ""
            for ch in name_no_ext:
                if ch.isalpha() or ch == "_":
                    prefix += ch
                else:
                    break
            rendition = prefix.rstrip("_") if prefix else "other"
        rendition_strings.append(rendition)

    # Map rendition strings to integer labels
    unique_renditions = sorted(set(rendition_strings))
    rendition_to_idx = {r: i for i, r in enumerate(unique_renditions)}
    rendition_labels = np.array([rendition_to_idx[r] for r in rendition_strings])

    logger.info(f"ImageNet-R: {len(unique_renditions)} rendition types: {unique_renditions}")

    # Joint labels: unique (class, rendition) pairs
    joint_pairs = list(zip(class_labels.tolist(), rendition_labels.tolist()))
    unique_joints = sorted(set(joint_pairs))
    joint_to_idx = {j: i for i, j in enumerate(unique_joints)}
    joint_labels = np.array([joint_to_idx[j] for j in joint_pairs])

    logger.info(f"ImageNet-R: {len(unique_joints)} joint (class, rendition) combinations")

    return {
        "class": class_labels,
        "rendition": rendition_labels,
        "joint": joint_labels,
    }


def _save_clustering_labels(folder, dataset_name, method, label_name, pred_labels):
    """Save predicted cluster labels to a .npy file."""
    ds_key = dataset_name.lower().replace("-", "_").replace(" ", "_")
    fname = f"labels_{ds_key}_{method}_{label_name}.npy"
    fpath = os.path.join(folder, fname)
    np.save(fpath, pred_labels)
    logger.info(f"Cluster labels saved to {fpath}")


def _save_clustering_features(features_path, save_dict):
    """Save extracted features and labels to disk."""
    os.makedirs(os.path.dirname(features_path), exist_ok=True)
    safe_torch_save(save_dict, features_path)
    logger.info(f"Features saved to {features_path}")


def _load_clustering_features(features_path):
    """Load pre-extracted features and labels from disk."""
    logger.info(f"Loading features from {features_path}")
    data = torch.load(features_path, map_location="cpu", weights_only=False)
    logger.info(f"Features loaded from {features_path}")
    return data


def _get_available_cpus():
    """Get number of available CPUs from OS affinity (respects SLURM cgroups)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        # sched_getaffinity is Linux-only
        return os.cpu_count() or 1


def _cluster_one_dataset(ds_name, entry, folder, cluster_kwargs):
    """Run cluster_and_evaluate for one dataset and save predicted labels."""
    f = entry["features"]
    features_np = f.numpy() if isinstance(f, torch.Tensor) else f
    labels_dict = entry["labels_dict"]
    results, pred_labels_dict = cluster_and_evaluate(
        features=features_np,
        labels_dict=labels_dict,
        **cluster_kwargs,
    )
    for method, label_map in pred_labels_dict.items():
        for label_name, pred_labels in label_map.items():
            _save_clustering_labels(folder, ds_name, method, label_name, pred_labels)
    return results


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
):
    """Main entry point for clustering evaluation."""
    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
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
    dataset_name = args_data.get("dataset_name", "ImageNet-R")
    image_folder = args_data.get("image_folder", None)
    resolution = args_data.get("resolution", 224)
    batch_size = args_data.get("batch_size", 128)
    normalization = args_data.get("normalization", None)
    copy_data = args_data.get("copy_data", None)

    # -- CLUSTERING CONFIG
    args_clustering = args_eval.get("clustering", {})
    pca_dim = args_clustering.get("pca_dim", 200)
    umap_dim = args_clustering.get("umap_dim", 50)
    umap_n_neighbors = args_clustering.get("umap_n_neighbors", 30)
    n_clusters = args_clustering.get("n_clusters", None)
    methods = args_clustering.get("methods", ["kmeans", "agglomerative"])
    multi_datasets = args_clustering.get("datasets", None)
    extract_features_only = args_clustering.get("extract_features_only", False)
    n_workers = args_clustering.get("n_workers", 0)
    if n_workers <= 0:
        n_workers = _get_available_cpus()

    # -- ENCODER OVERWRITE ARGS
    args_encoder = args_eval.get("encoder", {})
    drop_path_rate = args_encoder.get("drop_path_rate", 0.0)

    # -- LOGGING
    args_logging = args_eval.get("logging", {})
    eval_tag = args_logging.get("tag", args_eval.get("tag", None))
    use_wandb = args_logging.get("use_wandb", False) or args_logging.get("wandb", False)
    if extract_features_only:
        use_wandb = False

    if eval_tag is None and args_eval.get("config_file") is not None:
        config_filename = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
        eval_tag = args_logging["tag"] = config_filename

    # -- AMP
    args_opt = args_eval.get("optimization", {})
    amp_dtype = args_opt.get("use_bfloat16", None)
    if amp_dtype == "float16":
        amp_dtype = torch.float16
    elif amp_dtype:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None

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
    if rank > 0:
        logger.setLevel(logging.WARNING)
        use_wandb = False

    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")

    # -- Compute features cache path
    base_folder = os.path.join(pretrain_folder, "clustering_eval/") if pretrain_folder else "clustering_eval/"
    if multi_datasets is not None:
        ds_key = "multi_" + "_".join(sorted(multi_datasets))
    else:
        ds_key = dataset_name.lower().replace("-", "_").replace(" ", "_")
    features_fname = f"features_{ds_key}.pt"
    features_path = os.path.join(base_folder, features_fname)
    logger.info(f"Features path: {features_path}")

    skip_model_loading = os.path.exists(features_path) and not extract_features_only

    # -- Initialize encoder
    if skip_model_loading:
        logger.info(f"Skipping model loading — will load features from {features_path}")
        encoder = None
    elif third_party_checkpoint is not None:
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

    if encoder is not None:
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False

    # -- Create eval transform
    transform = make_eval_transform(resolution, normalization)

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "clustering_eval/") if pretrain_folder else "clustering_eval/"
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

    # -- Checkpoint for resuming after preemption
    progress_checkpoint_path = os.path.join(folder, "clustering-checkpoint.pth.tar")
    resume_checkpoint = resume_preempt or args_eval.get("resume_checkpoint", False)
    clustering_config_signature = {
        "pca_dim": pca_dim,
        "umap_dim": umap_dim,
        "umap_n_neighbors": umap_n_neighbors,
        "n_clusters": n_clusters,
        "methods": sorted(methods),
    }
    saved_state = None
    if resume_checkpoint and os.path.exists(progress_checkpoint_path):
        logger.info(f"Loading progress checkpoint from {progress_checkpoint_path}")
        saved_state = torch.load(progress_checkpoint_path, map_location="cpu", weights_only=False)
        logger.info(f"  Completed datasets: {saved_state.get('completed_datasets', [])}")
        # Invalidate if clustering config changed
        saved_signature = saved_state.get("clustering_config_signature")
        if saved_signature is not None and saved_signature != clustering_config_signature:
            logger.warning(
                "Clustering config changed since checkpoint was saved. Invalidating cached results.\n"
                f"  Saved: {saved_signature}\n"
                f"  Current: {clustering_config_signature}"
            )
            saved_state = None

    # Synchronize before wandb.init
    if dist.is_initialized():
        dist.barrier()

    # -- wandb
    wandb_run_id = None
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
            wandb_run_name = eval_tag or "clustering_eval"
        # Reuse wandb run ID from progress checkpoint if available (allows
        # resuming the same wandb run across different SLURM job IDs).
        wandb_run_id = saved_state.get("run_id", None) if saved_state else None
        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "clustering", eval_tag] if eval_tag else ["eval", "clustering"]
        wandb.init(
            project="bootleg",
            name=wandb_run_name,
            id=wandb_run_id,
            config=dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            dir=folder,
            job_type="clustering",
            tags=tags,
            resume="allow" if resume_checkpoint else "never",
            settings=wandb.Settings(init_timeout=120),
        )
        log_gpu_diagnostics()

    # -- Helper closures for incremental saving / logging
    def save_progress_checkpoint():
        if rank == 0:
            state = {
                "all_results": all_results,
                "completed_datasets": sorted(completed_datasets),
                "clustering_config_signature": clustering_config_signature,
                "run_id": wandb_run_id,
            }
            safe_torch_save(state, progress_checkpoint_path)
            logger.info(f"Progress checkpoint saved to {progress_checkpoint_path}")

    def log_wandb_dataset(ds_name, ds_results):
        """Push results for one dataset to wandb."""
        if not use_wandb:
            return
        log_dict = {}
        for method, metrics in ds_results.items():
            for metric_name, value in metrics.items():
                if ds_name.startswith("_"):
                    log_dict[f"clustering/{method}/{metric_name}"] = value
                elif multi_datasets is not None:
                    log_dict[f"clustering/{method}/{ds_name}/{metric_name}"] = value
                else:
                    log_dict[f"clustering/{method}/{metric_name}"] = value
        if log_dict:
            wandb.log(log_dict, commit=True)

    # ===================================================================== #
    # CLUSTERING EVALUATION
    # ===================================================================== #

    # Initialize state from checkpoint or fresh
    all_results = saved_state.get("all_results", {}) if saved_state else {}
    completed_datasets = set(saved_state.get("completed_datasets", [])) if saved_state else set()

    if multi_datasets is not None:
        # -- IN-9 multi-dataset mode: iterate over variants
        logger.info(f"Multi-dataset mode: {multi_datasets}")

        if skip_model_loading:
            # -- Load pre-extracted features from disk
            cached = _load_clustering_features(features_path)
            if cached.get("pretrained_path") and pretrained_path and cached["pretrained_path"] != pretrained_path:
                logger.warning(
                    f"Features were extracted from '{cached['pretrained_path']}',"
                    f" current config specifies '{pretrained_path}'."
                )
            all_ds_data = cached["datasets"]
            missing = [ds for ds in multi_datasets if ds not in all_ds_data]
            if missing:
                raise RuntimeError(f"Features file missing datasets: {missing}. Re-extract.")
        else:
            # -- Extract features (and optionally cluster)
            all_ds_data = {}
            for ds_name in multi_datasets:
                logger.info(f"\n{'=' * 60}")
                logger.info(f"Processing dataset: {ds_name}")
                logger.info(f"{'=' * 60}")

                _, data_loader, _ = make_image_dataloader(
                    dataset_name=ds_name,
                    transform=transform,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    world_size=world_size,
                    rank=rank,
                    root_path=root_path,
                    image_folder=image_folder,
                    copy_data=copy_data,
                    training=False,
                    drop_last=False,
                    persistent_workers=False,
                )

                features, labels = extract_features_single_layer(
                    encoder=encoder,
                    dataloader=data_loader,
                    device=device,
                    amp_dtype=amp_dtype,
                    world_size=world_size,
                    rank=rank,
                )

                if rank == 0:
                    labels_dict = {"class": labels.numpy()}
                    all_ds_data[ds_name] = {"features": features, "labels_dict": labels_dict}

            if extract_features_only:
                if rank == 0:
                    _save_clustering_features(
                        features_path,
                        {
                            "datasets": all_ds_data,
                            "multi_datasets": multi_datasets,
                            "pretrained_path": pretrained_path,
                        },
                    )
                logger.info("Feature extraction complete (extract_only mode).")
                return

        # -- Cluster all datasets sequentially (each uses all CPUs internally)
        if rank == 0:
            cluster_kwargs = {
                "pca_dim": pca_dim,
                "umap_dim": umap_dim,
                "umap_n_neighbors": umap_n_neighbors,
                "n_clusters": n_clusters,
                "methods": methods,
                "n_workers": n_workers,
            }
            for ds_name in multi_datasets:
                if ds_name in completed_datasets:
                    logger.info(f"Skipping {ds_name} (loaded from checkpoint)")
                    continue
                t_start_ds = time.time()
                all_results[ds_name] = _cluster_one_dataset(
                    ds_name,
                    all_ds_data[ds_name],
                    folder,
                    cluster_kwargs,
                )
                completed_datasets.add(ds_name)
                log_wandb_dataset(ds_name, all_results[ds_name])
                save_progress_checkpoint()
                t_ds = time.time() - t_start_ds
                remaining = sum(1 for d in multi_datasets if d not in completed_datasets)
                if check_time_and_requeue(
                    timeout,
                    t_ds,
                    use_wandb,
                    rank,
                    logger,
                    t0=_GLOBAL_T0,
                    steps_remaining=remaining,
                ):
                    return

        # Compute background gap: mixed_same - mixed_rand
        if rank == 0:
            for method in methods:
                mixed_same_ami = None
                mixed_rand_ami = None
                for ds_name, results in all_results.items():
                    u_name = ds_name.lower().replace("-", "").replace("_", "")
                    if "mixedsame" in u_name and method in results:
                        mixed_same_ami = results[method].get("class_ami")
                    elif "mixedrand" in u_name and method in results:
                        mixed_rand_ami = results[method].get("class_ami")
                if mixed_same_ami is not None and mixed_rand_ami is not None:
                    gap = mixed_same_ami - mixed_rand_ami
                    all_results.setdefault("_summary", {})[method] = {"background_gap": gap}
                    logger.info(f"Background gap ({method}): {gap:.4f}")
            if "_summary" in all_results:
                log_wandb_dataset("_summary", all_results["_summary"])

    else:
        # -- Single dataset mode (e.g., ImageNet-R)
        logger.info(f"Single dataset mode: {dataset_name}")

        if skip_model_loading:
            # -- Load pre-extracted features from disk
            cached = _load_clustering_features(features_path)
            if cached.get("pretrained_path") and pretrained_path and cached["pretrained_path"] != pretrained_path:
                logger.warning(
                    f"Features were extracted from '{cached['pretrained_path']}',"
                    f" current config specifies '{pretrained_path}'."
                )
            if rank == 0:
                f = cached["features"]
                features_np = f.numpy() if isinstance(f, torch.Tensor) else f
                labels_dict = cached["labels_dict"]
        else:
            # -- Extract features from encoder
            _, data_loader, _ = make_image_dataloader(
                dataset_name=dataset_name,
                transform=transform,
                batch_size=batch_size,
                num_workers=num_workers,
                world_size=world_size,
                rank=rank,
                root_path=root_path,
                image_folder=image_folder,
                copy_data=copy_data,
                training=False,
                drop_last=False,
                persistent_workers=False,
            )

            features, labels = extract_features_single_layer(
                encoder=encoder,
                dataloader=data_loader,
                device=device,
                amp_dtype=amp_dtype,
                world_size=world_size,
                rank=rank,
            )

            if rank == 0:
                # Determine label types based on dataset
                u_dataset_name = dataset_name.lower().replace("-", "")
                if u_dataset_name in {"imagenetr", "imagenetrendition"}:
                    # Parse multi-label from file paths
                    labels_dict = _parse_imagenet_r_labels(data_loader.dataset)
                else:
                    labels_dict = {"class": labels.numpy()}

            if extract_features_only:
                if rank == 0:
                    _save_clustering_features(
                        features_path,
                        {
                            "features": features,
                            "labels_dict": labels_dict,
                            "dataset_name": dataset_name,
                            "pretrained_path": pretrained_path,
                        },
                    )
                logger.info("Feature extraction complete (extract_only mode).")
                return

            if rank == 0:
                features_np = features.numpy()

        if rank == 0:
            if dataset_name in completed_datasets:
                logger.info(f"Skipping {dataset_name} (loaded from checkpoint)")
            else:
                results, pred_labels_dict = cluster_and_evaluate(
                    features=features_np,
                    labels_dict=labels_dict,
                    pca_dim=pca_dim,
                    umap_dim=umap_dim,
                    umap_n_neighbors=umap_n_neighbors,
                    n_clusters=n_clusters,
                    methods=methods,
                    n_workers=n_workers,
                )
                all_results[dataset_name] = results
                for method, label_map in pred_labels_dict.items():
                    for label_name, pred_labels in label_map.items():
                        _save_clustering_labels(folder, dataset_name, method, label_name, pred_labels)
                completed_datasets.add(dataset_name)
                log_wandb_dataset(dataset_name, all_results[dataset_name])
                save_progress_checkpoint()

    # ===================================================================== #
    # Output results
    # ===================================================================== #

    if rank == 0:
        logger.info("\n" + "=" * 80)
        logger.info("Clustering Results")
        logger.info("=" * 80)
        for ds_name, ds_results in all_results.items():
            if ds_name.startswith("_"):
                continue
            logger.info(f"\n{ds_name}:")
            for method, metrics in ds_results.items():
                for metric_name, value in metrics.items():
                    logger.info(f"  {method}/{metric_name}: {value:.4f}")

    # Write CSV
    if rank == 0:
        csv_file = os.path.join(folder, "clustering_results.csv")
        with open(csv_file, "w") as f:
            f.write("dataset,method,metric,value\n")
            for ds_name, ds_results in all_results.items():
                for method, metrics in ds_results.items():
                    for metric_name, value in metrics.items():
                        f.write(f"{ds_name},{method},{metric_name},{value:.6f}\n")
        logger.info(f"Results written to {csv_file}")

    if use_wandb:
        wandb.finish(exit_code=0)

    logger.info("Clustering evaluation complete!")
    return all_results
