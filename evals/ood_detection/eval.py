"""
OOD (Out-of-Distribution) Detection Evaluation.

Evaluates encoder representations for OOD detection using:
- Mahalanobis++ distance
- Deep k-NN
- Energy score (requires classifier probe)

Compares Bootleg, I-JEPA, MAE, and supervised ViT models on standard OOD benchmarks.
"""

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

import logging
import pickle
import pprint
import random
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torchvision.datasets as tv_datasets
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset

from evals._common.helper import init_model
from evals.scaffold import check_time_and_requeue


class FlatImageFolder(Dataset):
    """Dataset for loading images from a flat folder (no class subfolders).

    Used for OOD datasets like OpenImagesO where all images are in a single folder
    without class organization. Returns dummy label 0 for all samples.
    """

    IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".ppm", ".bmp", ".pgm", ".tif", ".tiff", ".webp")

    def __init__(self, root: str, transform=None):
        self.root = root
        self.transform = transform
        self.samples = []

        for fname in sorted(os.listdir(root)):
            if fname.lower().endswith(self.IMG_EXTENSIONS):
                self.samples.append(os.path.join(root, fname))

        if len(self.samples) == 0:
            raise RuntimeError(f"Found 0 images in {root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, 0  # Dummy label for OOD samples


from evals._common.third_party import load_pretrained_model as load_third_party_model
from src.datasets.image_dataset import make_image_dataloader
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import init_distributed

from .feature_extraction import (
    extract_features_multilayer,
    extract_features_single_layer,
    get_layer_names_for_model,
)
from .metrics import compute_ood_metrics
from .ood_methods import EnergyDetector, KNNDetector, MahalanobisDetector

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)

DEFAULT_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

# OOD dataset configurations
# Download datasets from OpenOOD: https://github.com/Jingkang50/OpenOOD
OOD_DATASETS = {
    # Near-OOD (semantic shift, similar to ImageNet)
    "ssb_hard": {
        "folder": "ssb_hard",
        "category": "near_ood",
        "description": "SSB-hard (Semantic Shift Benchmark - hard split)",
    },
    "ninco": {
        "folder": "NINCO",
        "category": "near_ood",
        "description": "NINCO (No ImageNet Class Objects)",
    },
    # Far-OOD (different domain)
    "inat_ood": {
        "folder": "iNaturalistOOD",
        "category": "far_ood",
        "description": "iNaturalist OOD subset (10k plant species)",
    },
    "dtd": {
        "folder": "dtd/images",
        "category": "far_ood",
        "description": "Describable Textures Dataset",
    },
    "openimage_o": {
        "folder": "OpenImagesO/images",
        "category": "far_ood",
        "description": "OpenImage-O (curated OOD from OpenImages)",
    },
    # Covariate shift (same semantic classes, different conditions)
    "imagenet_a": {
        "folder": "imagenet-a",
        "category": "covariate_shift",
        "description": "ImageNet-A (natural adversarial examples)",
    },
    "imagenet_o": {
        "folder": "imagenet-o",
        "category": "covariate_shift",
        "description": "ImageNet-O (anomalies of unforeseen classes)",
    },
    "imagenet_r": {
        "folder": "imagenet-r",
        "category": "covariate_shift",
        "description": "ImageNet-R (rendition shift)",
    },
    "imagenet_v2": {
        "folder": "imagenetv2/imagenetv2-matched-frequency-format-val",
        "category": "covariate_shift",
        "description": "ImageNet-V2 (reproduction shift)",
    },
    "imagenet_sketch": {
        "folder": "imagenet-sketch",
        "category": "covariate_shift",
        "description": "ImageNet-Sketch (sketch domain)",
    },
    "imagenet_es": {
        "folder": "imagenet-es/es-test",
        "category": "covariate_shift",
        "description": "ImageNet-ES (real camera environmental/sensor shifts, CVPR 2024)",
    },
    "imagenet_es_auto": {
        "folder": "imagenet-es/es-test/auto_exposure",
        "category": "covariate_shift",
        "description": "ImageNet-ES auto-exposure subset",
    },
    "imagenet_es_param": {
        "folder": "imagenet-es/es-test/param_control",
        "category": "covariate_shift",
        "description": "ImageNet-ES parameter-control subset",
    },
}


def make_eval_transform(resolution, normalization=None):
    """Create evaluation transform (resize + center crop + normalize)."""
    if normalization is None:
        normalization = DEFAULT_NORMALIZATION
    return transforms.Compose(
        [
            transforms.Resize(size=int(np.round(resolution * 256 / 224))),
            transforms.CenterCrop(size=resolution),
            transforms.ToTensor(),
            transforms.Normalize(normalization[0], normalization[1]),
        ]
    )


def load_ood_dataset(
    dataset_name: str,
    root_path: str,
    transform,
    batch_size: int,
    num_workers: int,
    world_size: int = 1,
    rank: int = 0,
) -> torch.utils.data.DataLoader:
    """
    Load an OOD dataset with distributed sampling support.

    Parameters
    ----------
    dataset_name : str
        Name of OOD dataset (key in OOD_DATASETS).
    root_path : str
        Root path for datasets.
    transform : callable
        Image transform.
    batch_size : int
        Batch size per GPU.
    num_workers : int
        Number of data loader workers.
    world_size : int, default=1
        Number of distributed processes.
    rank : int, default=0
        Rank of current process.

    Returns
    -------
    torch.utils.data.DataLoader
        Data loader for OOD dataset.
    """
    if dataset_name not in OOD_DATASETS:
        raise ValueError(f"Unknown OOD dataset: {dataset_name}. Available: {list(OOD_DATASETS.keys())}")

    config = OOD_DATASETS[dataset_name]
    root_path = os.path.expanduser(root_path)
    folder = os.path.join(root_path, config["folder"])

    if not os.path.exists(folder):
        raise FileNotFoundError(f"OOD dataset folder not found: {folder}")

    # Try ImageFolder first (expects class subfolders), fall back to FlatImageFolder
    try:
        dataset = tv_datasets.ImageFolder(folder, transform=transform)
        if len(dataset) == 0:
            raise RuntimeError("ImageFolder found 0 samples")
        logger.info(f"Loaded OOD dataset '{dataset_name}' with {len(dataset)} samples from {folder}")
    except (FileNotFoundError, RuntimeError) as e:
        # Flat folder structure (no class subfolders) - use FlatImageFolder
        logger.info(f"ImageFolder failed ({e}), trying flat folder structure")
        dataset = FlatImageFolder(folder, transform=transform)
        logger.info(f"Loaded OOD dataset '{dataset_name}' (flat) with {len(dataset)} samples from {folder}")

    sampler = torch.utils.data.distributed.DistributedSampler(
        dataset=dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    return loader


def _score_distribution_stats(scores, histogram_bins=200):
    """Compute distribution statistics for OOD scores.

    Parameters
    ----------
    scores : np.ndarray
        Score array of shape (N,).
    histogram_bins : int
        Number of histogram bins.

    Returns
    -------
    dict
        mean, std, percentiles, histogram (counts, edges).
    """
    try:
        hist_counts, hist_edges = np.histogram(scores, bins=histogram_bins)
    except ValueError:
        # Degenerate distribution — data range too narrow for requested bin count.
        # Use unique values as bin edges, which always works regardless of range.
        unique_vals = np.unique(scores)
        if len(unique_vals) <= 1:
            hist_counts = np.array([len(scores)])
            hist_edges = np.array([unique_vals[0], unique_vals[0]]) if len(unique_vals) == 1 else np.array([0.0, 0.0])
        else:
            hist_counts, hist_edges = np.histogram(scores, bins=unique_vals)
    return {
        "mean": float(np.mean(scores)),
        "std": float(np.std(scores)),
        "percentiles": {p: float(np.percentile(scores, p)) for p in [5, 25, 50, 75, 95]},
        "histogram": (hist_counts, hist_edges),
    }


def evaluate_ood_detection(
    encoder: torch.nn.Module,
    id_loader: torch.utils.data.DataLoader,
    ood_loaders: Dict[str, torch.utils.data.DataLoader],
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    methods: List[str],
    layers: List[str],
    knn_k_values: Optional[List[int]] = None,
    id_max_samples: int = 50000,
    classifier: Optional[torch.nn.Module] = None,
    world_size: int = 1,
    rank: int = 0,
    prior_results: Optional[Dict] = None,
    completed_datasets: Optional[set] = None,
    save_callback=None,
    requeue_check=None,
    histogram_bins: int = 200,
) -> Dict:
    """
    Run OOD detection evaluation.

    Parameters
    ----------
    encoder : nn.Module
        Vision transformer encoder.
    id_loader : DataLoader
        In-distribution training data loader (should use DistributedSampler).
    ood_loaders : dict
        Mapping from OOD dataset name to data loader.
    device : torch.device
        Device to use.
    amp_dtype : torch.dtype, optional
        Mixed precision dtype.
    methods : list of str
        OOD detection methods to use.
    layers : list of str
        Layer names for feature extraction.
    knn_k_values : list of int
        k values for k-NN method.
    id_max_samples : int
        Maximum ID samples to use for fitting.
    classifier : nn.Module, optional
        Classifier for energy score.
    world_size : int, default=1
        Number of distributed processes.
    rank : int, default=0
        Rank of current process.
    prior_results : dict, optional
        Previously computed results from a checkpoint, to be merged into output.
    completed_datasets : set, optional
        Set of OOD dataset names already evaluated (to skip on resume).
    save_callback : callable, optional
        Called with (results_dict, completed_datasets_set) after each OOD dataset.
    requeue_check : callable, optional
        Called with (time_step) after each dataset. Returns True if requeue was triggered.
    histogram_bins : int, default=200
        Number of bins for score distribution histograms.

    Returns
    -------
    dict
        Results dictionary with metrics per dataset/layer/method.
    """
    if knn_k_values is None:
        knn_k_values = [50]

    results = dict(prior_results) if prior_results else {}
    if completed_datasets is None:
        completed_datasets = set()

    # Extract ID features for all layers
    logger.info(f"Extracting ID features from {len(layers)} layers...")
    logger.info(f"Layers: {layers}")

    # Check if we need multi-layer extraction
    use_multilayer = len(layers) > 1 or (len(layers) == 1 and layers[0] != "final")

    if use_multilayer and hasattr(encoder, "forward_layers"):
        id_features_by_layer = extract_features_multilayer(
            encoder=encoder,
            dataloader=id_loader,
            layers=layers,
            device=device,
            amp_dtype=amp_dtype,
            max_samples=id_max_samples,
            world_size=world_size,
            rank=rank,
        )
    else:
        # Single layer extraction
        features, labels = extract_features_single_layer(
            encoder=encoder,
            dataloader=id_loader,
            device=device,
            amp_dtype=amp_dtype,
            max_samples=id_max_samples,
            world_size=world_size,
            rank=rank,
        )
        id_features_by_layer = {"final": (features, labels)}
        if "final" not in layers:
            layers = ["final"]

    # Fit detectors for each layer
    detectors_by_layer = {}
    for layer in layers:
        if layer not in id_features_by_layer:
            logger.warning(f"Layer '{layer}' not found in extracted features, skipping")
            continue

        features, labels = id_features_by_layer[layer]
        logger.info(f"Fitting detectors on layer '{layer}' with {len(features)} samples, dim={features.shape[1]}")

        layer_detectors = {}

        if "mahalanobis" in methods:
            detector = MahalanobisDetector(normalize=True)
            detector.fit(features, labels)
            layer_detectors["mahalanobis"] = detector

        if "knn" in methods:
            for k in knn_k_values:
                detector = KNNDetector(k=k, normalize=True, use_faiss=True)
                detector.fit(features)
                layer_detectors[f"knn_k{k}"] = detector

        detectors_by_layer[layer] = layer_detectors

    # Energy detector (doesn't need per-layer fitting)
    energy_detector = None
    if "energy" in methods and classifier is not None:
        energy_detector = EnergyDetector(temperature=1.0)
        logger.info("Energy detector initialized (uses classifier logits)")
    elif "energy" in methods:
        logger.warning("Energy method requested but no classifier provided, skipping")

    # Evaluate on each OOD dataset
    for ood_name, ood_loader in ood_loaders.items():
        if ood_name in completed_datasets:
            logger.info(f"Skipping OOD dataset {ood_name} (loaded from checkpoint)")
            continue
        t_start_step = time.time()
        logger.info(f"Evaluating on OOD dataset: {ood_name}")
        results[ood_name] = {}

        # Extract OOD features
        if use_multilayer and hasattr(encoder, "forward_layers"):
            ood_features_by_layer = extract_features_multilayer(
                encoder=encoder,
                dataloader=ood_loader,
                layers=layers,
                device=device,
                amp_dtype=amp_dtype,
                world_size=world_size,
                rank=rank,
            )
        else:
            features, labels = extract_features_single_layer(
                encoder=encoder,
                dataloader=ood_loader,
                device=device,
                amp_dtype=amp_dtype,
                world_size=world_size,
                rank=rank,
            )
            ood_features_by_layer = {"final": (features, labels)}

        # Compute OOD scores for each layer and method
        for layer in layers:
            if layer not in id_features_by_layer or layer not in ood_features_by_layer:
                continue

            id_features, id_labels = id_features_by_layer[layer]
            ood_features, _ = ood_features_by_layer[layer]

            results[ood_name][layer] = {}

            for method_name, detector in detectors_by_layer.get(layer, {}).items():
                id_scores = detector.score(id_features).numpy()
                ood_scores = detector.score(ood_features).numpy()

                metrics = compute_ood_metrics(id_scores, ood_scores)
                metrics["id_score_dist"] = _score_distribution_stats(id_scores, histogram_bins)
                metrics["ood_score_dist"] = _score_distribution_stats(ood_scores, histogram_bins)
                results[ood_name][layer][method_name] = metrics

                logger.info(f"  {layer}/{method_name}: AUROC={metrics['auroc']:.4f}, " f"FPR95={metrics['fpr95']:.4f}")

        # Energy score (uses final layer + classifier)
        if energy_detector is not None:
            # Need to run classifier on features
            # This requires re-extracting with classifier
            logger.info("  Computing energy scores...")
            # TODO: Implement energy score with classifier inference

        completed_datasets.add(ood_name)
        if save_callback is not None:
            save_callback(results, completed_datasets)
        if requeue_check is not None:
            t_step = time.time() - t_start_step
            if requeue_check(t_step):
                break

    return results


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
):
    """
    Main entry point for OOD detection evaluation.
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
    args_pretrain = args_eval.setdefault("pretrain", {})
    checkpoint_key = args_pretrain["checkpoint_key"] = args_pretrain.get("checkpoint_key", "target_encoder")
    model_name = args_pretrain.get("model_name", None)
    patch_size = args_pretrain.get("patch_size", None)
    cls_tokens = args_pretrain.get("cls_tokens", None)
    reg_tokens = args_pretrain.get("reg_tokens", None)
    pretrain_folder = args_pretrain.get("folder", "")
    ckp_fname = args_pretrain.get("checkpoint", "")
    use_sdpa = args_pretrain["use_sdpa"] = args_pretrain.get("use_sdpa", True)
    pretrained_path = os.path.join(pretrain_folder, ckp_fname) if pretrain_folder and ckp_fname else None

    # -- DATA
    args_data = args_eval.setdefault("data", {})
    num_workers = args_data["num_workers"] = args_data.get("num_workers", 16)
    root_path = args_data["root_path"] = args_data.get("root_path", "~/datasets/")
    image_folder = args_data["image_folder"] = args_data.get("image_folder", "imagenet/")
    resolution = args_data["resolution"] = args_data.get("resolution", 224)
    normalization = args_data["normalization"] = args_data.get("normalization", None)

    # -- OOD DETECTION CONFIG
    args_ood = args_eval.setdefault("ood_detection", {})
    id_subset_size = args_ood["id_subset_size"] = args_ood.get("id_subset_size", 50000)
    methods = args_ood["methods"] = args_ood.get("methods", ["mahalanobis", "knn"])
    knn_k_values = args_ood["knn_k"] = args_ood.get("knn_k", [10, 50, 100])
    if isinstance(knn_k_values, int):
        knn_k_values = args_ood["knn_k"] = [knn_k_values]
    args_ood.setdefault("layers", {})
    layer_selection = args_ood["layers"]["selection"] = args_ood["layers"].get("selection", "quartiles")
    histogram_bins = args_ood["histogram_bins"] = args_ood.get("histogram_bins", 200)

    # OOD datasets to evaluate
    near_ood = args_ood["near_ood_datasets"] = args_ood.get("near_ood_datasets", [])
    far_ood = args_ood["far_ood_datasets"] = args_ood.get("far_ood_datasets", [])
    covariate_shift = args_ood["covariate_shift_datasets"] = args_ood.get("covariate_shift_datasets", [])

    # Build list of OOD datasets
    ood_datasets = list(near_ood) + list(far_ood) + list(covariate_shift)

    if not ood_datasets:
        # Default OOD datasets
        ood_datasets = ["inat_ood", "dtd"]
        logger.info(f"No OOD datasets specified, using defaults: {ood_datasets}")

    # -- OPTIMIZATION (for AMP and batch size)
    args_opt = args_eval.setdefault("optimization", {})
    total_batch_size = args_opt["batch_size"] = args_opt.get("batch_size", 512)
    amp_dtype = args_opt["use_bfloat16"] = args_opt.get("use_bfloat16", None)
    if amp_dtype == "float16":
        amp_dtype = torch.float16
    elif amp_dtype:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None

    # -- ENCODER OVERWRITE ARGS
    args_encoder = args_eval.setdefault("encoder", {})
    drop_path_rate = args_encoder["drop_path_rate"] = args_encoder.get("drop_path_rate", 0.0)

    # -- LOGGING
    args_logging = args_eval.setdefault("logging", {})
    eval_tag = args_logging["tag"] = args_logging.get("tag", args_eval.get("tag", None))
    use_wandb = args_logging["use_wandb"] = args_logging.get("use_wandb", False)

    if eval_tag is None and args_eval.get("config_file") is not None:
        config_filename = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
        eval_tag = args_logging["tag"] = config_filename

    # Random seed
    global_seed = args_eval["seed"] = args_eval.get("seed", 0)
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

    # Get layers for multi-layer extraction
    layers = get_layer_names_for_model(encoder, selection=layer_selection)
    logger.info(f"Extracting features from layers: {layers}")

    # -- Create data loaders
    transform = make_eval_transform(resolution, normalization)

    # ID training data (ImageNet train subset)
    # Use training=True for shuffle (random subset selection) but drop_last=False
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

    # OOD data loaders
    ood_loaders = {}
    for ood_name in ood_datasets:
        try:
            ood_loader = load_ood_dataset(
                dataset_name=ood_name,
                root_path=root_path,
                transform=transform,
                batch_size=batch_size,
                num_workers=num_workers,
                world_size=world_size,
                rank=rank,
            )
            ood_loaders[ood_name] = ood_loader
        except FileNotFoundError as e:
            # Missing datasets are skipped with a warning (user may not have all datasets)
            logger.warning(f"Skipping OOD dataset '{ood_name}': {e}")

    if not ood_loaders:
        raise RuntimeError("No OOD datasets could be loaded. Check dataset paths.")

    # -- Energy score requires a classifier (not yet implemented)
    classifier = None
    if "energy" in methods:
        logger.warning("Energy method requires classifier - not yet implemented, skipping")

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "ood_detection/") if pretrain_folder else "ood_detection/"
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

    # -- Checkpoint for resuming after preemption
    progress_checkpoint_path = os.path.join(folder, "ood_detection-checkpoint.pth.tar")
    resume_checkpoint = resume_preempt or args_eval.get("resume_checkpoint", False)
    # Config keys that affect per-dataset results; if any change, cached results are stale.
    ood_config_signature = {
        "methods": sorted(methods),
        "knn_k": sorted(knn_k_values),
        "layers_selection": layer_selection,
        "histogram_bins": histogram_bins,
    }

    saved_state = None
    if resume_checkpoint and os.path.exists(progress_checkpoint_path):
        logger.info(f"Loading progress checkpoint from {progress_checkpoint_path}")
        saved_state = torch.load(progress_checkpoint_path, map_location="cpu")
        logger.info(f"  Completed datasets: {saved_state.get('completed_datasets', [])}")

        # Invalidate checkpoint if OOD config has changed
        saved_signature = saved_state.get("ood_config_signature", None)
        if saved_signature is not None and saved_signature != ood_config_signature:
            logger.warning(
                f"OOD config changed since checkpoint was saved. Invalidating cached results.\n"
                f"  Saved: {saved_signature}\n"
                f"  Current: {ood_config_signature}"
            )
            saved_state = None

    prior_results = saved_state.get("results", {}) if saved_state else {}
    prior_completed = set(saved_state.get("completed_datasets", [])) if saved_state else set()

    def save_ood_progress(results_dict, completed_set):
        if rank == 0:
            safe_torch_save(
                {
                    "results": results_dict,
                    "completed_datasets": sorted(completed_set),
                    "ood_config_signature": ood_config_signature,
                },
                progress_checkpoint_path,
            )
            logger.info(f"Progress checkpoint saved to {progress_checkpoint_path}")

    # Synchronize all ranks before wandb.init to prevent timeout issues.
    # wandb.init can block for a long time on rank 0, causing other ranks to timeout
    # when they try collective operations.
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
            wandb_run_name = eval_tag or "ood_detection"
        wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
        if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
            wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "ood_detection", eval_tag] if eval_tag else ["eval", "ood_detection"]
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            "dir": folder,
            "job_type": "ood_detection",
            "tags": tags,
            "resume": "allow" if resume_checkpoint else "never",
            "settings": wandb.Settings(init_timeout=120),
        }
        wandb.init(**wandb_args)
        log_gpu_diagnostics()

    # ===================================================================== #
    # OOD DETECTION EVALUATION
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting OOD detection evaluation")
    logger.info("=" * 60)

    def _requeue_check(time_step):
        return check_time_and_requeue(timeout, time_step, use_wandb, rank, logger)

    results = evaluate_ood_detection(
        encoder=encoder,
        id_loader=id_loader,
        ood_loaders=ood_loaders,
        device=device,
        amp_dtype=amp_dtype,
        methods=methods,
        layers=layers,
        knn_k_values=knn_k_values,
        id_max_samples=id_subset_size,
        classifier=classifier,
        world_size=world_size,
        rank=rank,
        prior_results=prior_results,
        completed_datasets=prior_completed,
        save_callback=save_ood_progress,
        requeue_check=_requeue_check,
        histogram_bins=histogram_bins,
    )

    # ===================================================================== #
    # Output results
    # ===================================================================== #

    # Print summary table
    if rank == 0:
        logger.info("=" * 100)
        logger.info("OOD Detection Results")
        logger.info("=" * 100)

        for ood_name, ood_results in results.items():
            logger.info(f"\n{ood_name}:")
            for layer, layer_results in ood_results.items():
                for method, metrics in layer_results.items():
                    logger.info(
                        f"  {layer}/{method}: "
                        f"AUROC={metrics['auroc']:.4f}, "
                        f"FPR95={metrics['fpr95']:.4f}, "
                        f"AUPR_out={metrics['aupr_out']:.4f}, "
                        f"AUPR_in={metrics['aupr_in']:.4f}"
                    )

    # Write CSV results
    if rank == 0:
        csv_file = os.path.join(folder, "ood_detection_results.csv")
        with open(csv_file, "w") as f:
            f.write("ood_dataset,layer,method,auroc,fpr95,aupr_out,aupr_in\n")
            for ood_name, ood_results in results.items():
                for layer, layer_results in ood_results.items():
                    for method, metrics in layer_results.items():
                        f.write(
                            f"{ood_name},{layer},{method},"
                            f"{metrics['auroc']:.6f},{metrics['fpr95']:.6f},"
                            f"{metrics['aupr_out']:.6f},{metrics['aupr_in']:.6f}\n"
                        )
        logger.info(f"Results written to {csv_file}")

    # Save full results (including score distribution histograms) to pickle
    if rank == 0:
        pickle_path = os.path.join(folder, "ood_detection_results.pkl")
        with open(pickle_path, "wb") as f:
            pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
        logger.info(f"Full results (with histograms) saved to {pickle_path}")

    # Log to wandb
    if use_wandb:
        log_dict = {}
        for ood_name, ood_results in results.items():
            for layer, layer_results in ood_results.items():
                for method, metrics in layer_results.items():
                    prefix = f"OOD/{ood_name}/{layer}/{method}"
                    log_dict[f"{prefix}/auroc"] = metrics["auroc"]
                    log_dict[f"{prefix}/fpr95"] = metrics["fpr95"]
                    log_dict[f"{prefix}/aupr_out"] = metrics["aupr_out"]
                    log_dict[f"{prefix}/aupr_in"] = metrics["aupr_in"]

                    # Score distribution summaries
                    for split in ("id", "ood"):
                        score_dist = metrics.get(f"{split}_score_dist")
                        if score_dist is None:
                            continue
                        log_dict[f"{prefix}/{split}_score/mean"] = score_dist["mean"]
                        log_dict[f"{prefix}/{split}_score/std"] = score_dist["std"]
                        for p, pval in score_dist["percentiles"].items():
                            log_dict[f"{prefix}/{split}_score/p{p}"] = pval

                    # Score gap: difference in mean scores (higher = better separation)
                    id_sdist = metrics.get("id_score_dist")
                    ood_sdist = metrics.get("ood_score_dist")
                    if id_sdist and ood_sdist:
                        log_dict[f"{prefix}/score_mean_gap"] = ood_sdist["mean"] - id_sdist["mean"]

        # Compute summary metrics (mean across OOD datasets)
        for layer in layers:
            method_keys = [m for m in methods if m != "knn"]
            method_keys.extend(f"knn_k{k}" for k in knn_k_values)
            for method_key in method_keys:
                aurocs = []
                fpr95s = []
                for _ood_name, ood_results in results.items():
                    if layer in ood_results and method_key in ood_results[layer]:
                        aurocs.append(ood_results[layer][method_key]["auroc"])
                        fpr95s.append(ood_results[layer][method_key]["fpr95"])
                if aurocs:
                    log_dict[f"OOD/summary/{layer}/{method_key}/mean_auroc"] = np.mean(aurocs)
                    log_dict[f"OOD/summary/{layer}/{method_key}/mean_fpr95"] = np.mean(fpr95s)

        wandb.log(log_dict)
        wandb.finish(exit_code=0)

    # Clean up progress checkpoint on successful completion
    if rank == 0 and os.path.exists(progress_checkpoint_path):
        os.remove(progress_checkpoint_path)
        logger.info(f"Removed progress checkpoint: {progress_checkpoint_path}")

    logger.info("OOD detection evaluation complete!")

    return results
