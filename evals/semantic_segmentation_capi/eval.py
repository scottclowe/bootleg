# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modifications copyright (c) Scott C. Lowe.
#
# This source code is licensed under the Apache License, Version 2.0.
# See https://github.com/facebookresearch/capi/blob/main/LICENSE for details.
#
# Semantic segmentation evaluation using CAPI methodology:
# - kNN classifier on frozen patch features
# - Logistic regression (logreg) classifier on frozen patch features
# Adapted from: https://github.com/facebookresearch/capi/blob/main/eval_segmentation.py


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

import gc
import itertools
import logging
from collections.abc import Iterable, Sequence
from functools import reduce
from typing import Any, Literal

import numpy as np
import sklearn.metrics
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import Tensor, nn

from evals._common.helper import init_model, remove_final_norm_
from evals._common.third_party import load_pretrained_model as load_third_party_model
from evals._common.utils import resample_abs_pos_embed
from evals.ood_detection.feature_extraction import get_layer_names_for_model
from evals.semantic_segmentation_finetune.ade20k import IGNORE_CLASS_INDEX, get_ADE
from evals.semantic_segmentation_finetune.cityscapes import get_cityscapes
from evals.semantic_segmentation_finetune.cocostuff import get_cocostuff
from src.knn import _extract_layers_with_hooks, _resolve_forward_layers
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import init_distributed

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)


# Standard ImageNet mean and stdev (RGB)
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406))
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225))

# Default C values for logistic regression hyperparameter search
DEFAULT_LOGREG_C_VALUES = tuple(10 ** np.linspace(-6, 5, 8))


def accuracy(y_true, y_pred, ignore_labels: Sequence[int]):
    """Compute pixel accuracy ignoring specified labels."""
    gt = y_true.flatten().cpu().numpy()
    pred = y_pred.flatten().cpu().numpy()
    mask = ~np.isin(gt, ignore_labels)
    return float(np.mean((gt[mask] == pred[mask]).astype(float)))


def mIoU(y_true, y_pred, ignore_labels: Sequence[int]):
    """Compute mean Intersection over Union ignoring specified labels."""
    gt = y_true.flatten().cpu().numpy()
    pred = y_pred.flatten().cpu().numpy()
    mask = ~np.isin(gt, ignore_labels)
    return float(sklearn.metrics.jaccard_score(gt[mask], pred[mask], average="macro"))


metrics_dict = {
    "iou": mIoU,
    "top1": accuracy,
}


class MetricLogger:
    """Simple metric logger for iteration progress."""

    def __init__(self, delimiter: str = "  "):
        self.delimiter = delimiter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        if not header:
            header = ""
        start_time = time.time()
        for obj in iterable:
            yield obj
            i += 1
            if i % print_freq == 0:
                elapsed = time.time() - start_time
                logger.info(f"{header} [{i}] time: {elapsed:.2f}s")
        total_time = time.time() - start_time
        logger.info(f"{header} Total time: {total_time:.2f}s")


class StandardScaler:
    """Standardize features by removing the mean and scaling to unit variance."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, x):
        self.mean_ = x.mean(axis=0, keepdims=True).astype(np.float64)
        self.std_ = x.std(axis=0, keepdims=True).astype(np.float64) + 1e-8
        return self

    def transform(self, x):
        return (x - self.mean_) / self.std_

    def fit_transform(self, x):
        return self.fit(x).transform(x)


class Classifier:
    """Base classifier class for segmentation evaluation."""

    hparam_grids: dict[str, Iterable[Any]]
    n_pixels_per_sample: int
    label_dtype: torch.dtype
    inference_bs: int
    train_set_subsampling: int
    ignore_labels: Sequence[int]

    def fit(self, features: Tensor, labels: Tensor) -> None:
        self.unfit()
        if self.train_set_subsampling > 1:
            labels = labels[:: self.train_set_subsampling]
            features = features[:: self.train_set_subsampling]
        mask = torch.isin(labels.mode(dim=-1).values, torch.tensor(self.ignore_labels))
        self._fit(features[~mask], labels[~mask])

    def unfit(self) -> None:
        pass

    def upscale(self, labels: Tensor) -> Tensor:
        """Convert from patch-level to pixel-level."""
        return labels[:, None].expand(-1, self.n_pixels_per_sample)

    def select_hparams(
        self,
        features_train: Tensor,
        labels_train: Tensor,
        features_val: Tensor,
        labels_val: Tensor,
        metric_name: str = "iou",
        checkpoint_path: str | None = None,
    ) -> dict[str, float]:
        hparam_names, grids = zip(*self.hparam_grids.items(), strict=False)
        hparam_grid = list(itertools.product(*grids))
        metrics = {}
        r = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        n = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        rank_results: dict[int, float] = {}

        # Load existing checkpoint if available
        completed_indices: set[int] = set()
        if checkpoint_path is not None and os.path.exists(checkpoint_path):
            try:
                checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                # Verify the grid matches
                if checkpoint.get("hparam_grid") == hparam_grid:
                    rank_results = checkpoint.get("rank_results", {})
                    # Find all completed indices across all ranks
                    completed_indices = set(rank_results.keys())
                    logger.info(f"Rank {r} loaded checkpoint with {len(completed_indices)} completed hparam sets")
                else:
                    logger.warning("Checkpoint grid doesn't match current grid, starting fresh")
            except Exception as e:
                logger.warning(f"Failed to load checkpoint: {e}, starting fresh")

        if len(hparam_grid) > 1:
            # Split the grid among ranks, skipping already completed indices
            my_indices = [
                (hparam_idx, hparam_set)
                for hparam_idx, hparam_set in list(enumerate(hparam_grid))[r::n]
                if hparam_idx not in completed_indices
            ]
            logger.info(
                f"Rank {r} has {len(my_indices)} hparam sets to evaluate "
                f"(skipped {len(list(enumerate(hparam_grid))[r::n]) - len(my_indices)} already completed)"
            )

            for hparam_idx, hparam_set in my_indices:
                logger.info(f"Rank {r} testing hparam set {hparam_idx}/{len(hparam_grid)}")
                gc.collect()
                torch.cuda.empty_cache()
                for k, v in zip(hparam_names, hparam_set, strict=False):
                    logger.info(f"Setting {k}={v}")
                    setattr(self, k, v)
                self.fit(features_train, labels_train)
                preds = self.predict(features_val)
                score = metrics_dict[metric_name](labels_val, preds, self.ignore_labels)
                rank_results[hparam_idx] = score
                logger.info(
                    "Tested "
                    + "_".join(f"{k}={v}" for k, v in zip(hparam_names, hparam_set, strict=False))
                    + f", {metric_name}={score:.3f}",
                )
                self.unfit()
                gc.collect()
                torch.cuda.empty_cache()

                # Save checkpoint after each iteration (rank 0 gathers and saves)
                if checkpoint_path is not None:
                    if torch.distributed.is_initialized():
                        torch.distributed.barrier()
                        gathered_results = [{} for _ in range(torch.distributed.get_world_size())]
                        torch.distributed.all_gather_object(gathered_results, rank_results)
                        combined_results = reduce(lambda x, y: {**x, **y}, gathered_results)
                        if r == 0:
                            safe_torch_save(
                                {"hparam_grid": hparam_grid, "rank_results": combined_results},
                                checkpoint_path,
                            )
                            logger.info(f"Saved checkpoint with {len(combined_results)} completed hparam sets")
                    else:
                        safe_torch_save(
                            {"hparam_grid": hparam_grid, "rank_results": rank_results},
                            checkpoint_path,
                        )
                        logger.info(f"Saved checkpoint with {len(rank_results)} completed hparam sets")

            if torch.distributed.is_initialized():
                torch.distributed.barrier()
                gathered_results = [{} for _ in range(torch.distributed.get_world_size())]
                torch.distributed.all_gather_object(gathered_results, rank_results)
                all_results = reduce(lambda x, y: {**x, **y}, gathered_results)
            else:
                all_results = rank_results

            best_hparam_idx, best_score = max(all_results.items(), key=lambda x: x[1])
            best_hparam_set = hparam_grid[best_hparam_idx]
            # Log results
            for idx, score in all_results.items():
                hruid = f"{metric_name}_" + "_".join(
                    f"{k}={v}" for k, v in zip(hparam_names, hparam_grid[idx], strict=True)
                )
                metrics[hruid] = score
            logger.info(
                "Best hparam set: "
                + "_".join(f"{k}={v}" for k, v in zip(hparam_names, best_hparam_set, strict=True))
                + f" with {metric_name} {best_score:.3f}",
            )
        else:
            logger.info("Grid is length 1, skipping hparam search")
            best_hparam_set = hparam_grid[0]

        # Set the best hparams
        for k, v in zip(hparam_names, best_hparam_set, strict=False):
            setattr(self, k, v)
        return metrics

    @torch.no_grad()
    def predict(self, features: Tensor) -> Tensor:
        predictions = torch.zeros(features.shape[0], self.n_pixels_per_sample, dtype=self.label_dtype, device="cpu")
        for i in MetricLogger().log_every(
            range(0, features.shape[0], self.inference_bs),
            print_freq=10,
            header=f"{type(self).__name__} inference",
        ):
            predictions[i : i + self.inference_bs] = self._predict_batch(features[i : i + self.inference_bs])
            gc.collect()
        return predictions

    def _fit(self, features: Tensor, labels: Tensor) -> None:
        raise NotImplementedError

    def _predict_batch(self, features: Tensor) -> Tensor:
        raise NotImplementedError


class KNNClassifier(Classifier):
    """K-Nearest Neighbors classifier for segmentation."""

    num_neighbors: int
    distance: str

    def __init__(
        self,
        ignore_labels: Sequence[int],
        inference_bs: int = 1024,
        train_set_chunk_size: int | None = 262144,
        train_set_subsampling: int = 1,
        device: str | None = None,
        dtype: str = "float32",
        num_neighbors: Sequence[int] = (1, 3, 10, 30),
        distance: Sequence[str] = ("cosine", "L2"),
    ):
        super().__init__()
        # Auto-detect device if not specified
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        logger.info(f"KNNClassifier using device: {self.device}")
        self.dtype = getattr(torch, dtype)
        self.inference_bs = inference_bs
        self.train_set_chunk_size = train_set_chunk_size
        self.train_set_subsampling = train_set_subsampling
        self.ignore_labels = ignore_labels
        # Try to make this grid divisible by 8 if possible
        self.hparam_grids = {
            "num_neighbors": num_neighbors,
            "distance": distance,
        }

    def unfit(self):
        if hasattr(self, "train_X"):
            del self.train_X
        if hasattr(self, "train_y"):
            del self.train_y

    def _fit(self, features: Tensor, labels: Tensor) -> None:
        self.train_X = features.to(self.dtype).to(self.device, non_blocking=True)
        self.train_y = labels.to(self.device, non_blocking=True)
        self.n_pixels_per_sample = labels.shape[-1]
        self.label_dtype = labels.dtype

    def _cdist(self, a: Tensor, b: Tensor) -> Tensor:
        if self.distance == "L2":
            return torch.cdist(a, b, p=2)
        if self.distance == "cosine":
            a = a / (torch.norm(a, dim=-1, keepdim=True) + 1e-8)
            b = b / (torch.norm(b, dim=-1, keepdim=True) + 1e-8)
            return 1 - a @ b.T
        if self.distance == "L1":
            return torch.cdist(a, b, p=1)
        if self.distance == "Linf":
            return torch.cdist(a, b, p=float("inf"))
        if self.distance == "inner_product":
            return -a @ b.T
        raise NotImplementedError(f"Distance {self.distance} not implemented")

    def _find_closest_chunk(
        self,
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
    ) -> tuple[Tensor, Tensor]:
        dists = self._cdist(queries, keys)
        # Get top k closest neighbors
        k = min(self.num_neighbors, dists.shape[-1])
        distances, indices = torch.topk(dists, k, dim=-1, largest=False)
        closest_values = torch.gather(
            values,
            0,
            indices.flatten()[..., None].expand(indices.numel(), values.shape[1]),
        ).reshape(*indices.shape, *values.shape[1:])
        return distances, closest_values

    def _predict_batch(self, features: Tensor) -> Tensor:
        features = features.to(self.dtype).to(self.device, non_blocking=True)
        chunk_size = self.train_set_chunk_size
        if chunk_size is None:
            chunk_size = self.train_X.shape[0]
        aggregated_distances = []
        aggregated_labels = []
        for i in range(0, self.train_X.shape[0], chunk_size):
            distances, closest_values = self._find_closest_chunk(
                features,
                self.train_X[i : i + chunk_size].to(self.dtype).to(self.device),
                self.train_y[i : i + chunk_size].to(self.device),
            )
            aggregated_distances.append(distances.cpu())
            aggregated_labels.append(closest_values.cpu())
            del distances
            del closest_values
        _, aggregation_indices = torch.topk(
            torch.cat(aggregated_distances, dim=1),
            self.num_neighbors,
            dim=1,
            largest=False,
        )
        del aggregated_distances
        neighbor_labels = torch.gather(
            torch.cat(aggregated_labels, dim=1),
            1,
            aggregation_indices[..., None].expand(*aggregation_indices.shape, self.train_y.shape[1]),
        )
        del aggregated_labels
        # Get the most common label
        return neighbor_labels.mode(dim=1).values


class LogregClassifier(Classifier):
    """Logistic Regression classifier for segmentation.

    Uses sklearn's LogisticRegression with L-BFGS solver.
    For GPU acceleration with cuML, set use_cuml=True (requires cuML installed).
    """

    C: float
    max_iter: int
    tol: float
    linesearch_max_iter: int
    lbfgs_hessian_rank: int

    def __init__(
        self,
        ignore_labels: Sequence[int],
        train_set_subsampling: int = 1,
        inference_bs: int = 1024,
        C: Iterable[float] = DEFAULT_LOGREG_C_VALUES,
        max_iter: Iterable[int] = (1000,),
        tol: Iterable[float] = (1e-12,),
        linesearch_max_iter: Iterable[int] = (50,),
        lbfgs_hessian_rank: Iterable[int] = (5,),
        use_cuml: bool = False,
    ):
        super().__init__()
        self.train_set_subsampling = train_set_subsampling
        self.inference_bs = inference_bs
        self.ignore_labels = ignore_labels
        self.use_cuml = use_cuml
        self.hparam_grids = {
            "C": C,
            "max_iter": max_iter,
            "tol": tol,
            "linesearch_max_iter": linesearch_max_iter,
            "lbfgs_hessian_rank": lbfgs_hessian_rank,
        }

    def unfit(self):
        if hasattr(self, "estimator"):
            del self.estimator

    def _fit(self, features: Tensor, labels: Tensor) -> None:
        self.label_dtype = labels.dtype
        self.n_pixels_per_sample = labels.shape[-1]
        patch_labels = labels.cpu().mode(dim=-1).values.flatten().numpy()
        features_np = features.cpu().numpy()

        if self.use_cuml:
            try:
                import cuml.linear_model

                self.estimator = cuml.linear_model.LogisticRegression(
                    penalty="l2",
                    C=self.C,
                    max_iter=self.max_iter,
                    output_type="numpy",
                    tol=self.tol,
                    linesearch_max_iter=self.linesearch_max_iter,
                    verbose=True,
                )
                self.estimator.solver_model.lbfgs_memory = self.lbfgs_hessian_rank
            except ImportError:
                logger.warning("cuML not available, falling back to sklearn")
                self.use_cuml = False

        if not self.use_cuml:
            from sklearn.linear_model import LogisticRegression

            self.estimator = LogisticRegression(
                penalty="l2",
                C=self.C,
                max_iter=self.max_iter,
                tol=self.tol,
                solver="lbfgs",
                n_jobs=-1,
                verbose=1,
            )

        self.estimator.fit(features_np, patch_labels)

    def _predict_batch(self, features: Tensor) -> Tensor:
        return self.upscale(torch.from_numpy(self.estimator.predict(features.numpy())))


classifiers_dict = {
    "knn": KNNClassifier,
    "logreg": LogregClassifier,
}


@torch.no_grad()
def extract_features(
    model: nn.Module,
    data_loader,
    device,
    patch_size: int,
    amp_dtype=None,
    gather_on_cpu: bool = True,
    encoder_resolution: int | None = None,
    target_layer: str | None = None,
) -> tuple[Tensor, Tensor]:
    """Extract patch-level features from the model.

    Parameters
    ----------
    target_layer : str, optional
        Name of an intermediate encoder layer to extract from (e.g.
        ``"block11.out"`` for pre-norm last block, ``"final"`` for post-norm).
        Uses ``model.forward_layers(...)`` when available, otherwise forward
        hooks. The returned tensor is full-sequence (with prefix tokens) and
        prefix tokens are stripped via grid-size detection. Default ``None``
        falls back to the legacy ``model(imgs)`` call.

    Returns:
        features: Tensor of shape [len(dataset), ih, iw, d]
        labels: Tensor of shape [len(dataset), ih, iw, ps**2]
    """
    model.eval()

    bs = ih = iw = dim = 0
    features, all_labels = None, None
    gather_device = torch.device("cpu") if gather_on_cpu else device

    use_amp = amp_dtype is not None and amp_dtype != torch.float32

    forward_layers_fn = _resolve_forward_layers(model) if target_layer is not None else None

    header = "Extracting features"
    if target_layer is not None:
        header = f"Extracting features [{target_layer}]"

    for itr, (samples, labels_batch) in enumerate(MetricLogger().log_every(data_loader, 10, header=header)):
        samples = samples.to(device, non_blocking=True)

        # Downsample images to encoder resolution if different from data pipeline resolution.
        # Labels are kept at the data pipeline resolution — each encoder patch covers an
        # effective_ps × effective_ps region in the label map.
        if encoder_resolution is not None and samples.shape[2] != encoder_resolution:
            encoder_grid = encoder_resolution // patch_size
            effective_ps = samples.shape[2] // encoder_grid
            samples = F.interpolate(samples, size=(encoder_resolution, encoder_resolution), mode="bilinear")
        else:
            effective_ps = patch_size

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            if target_layer is None:
                # Legacy single-output model() call. Try with prefix-token-removal kwargs first.
                try:
                    output = model(samples, remove_cls_tokens=True, remove_reg_tokens=True)
                except TypeError:
                    # Model doesn't support these kwargs, call normally
                    output = model(samples)
            else:
                # Multi-layer mode: pull a named intermediate. Output is full-sequence
                # (with prefix tokens) — the grid-size check below strips them.
                if forward_layers_fn is not None:
                    reps = forward_layers_fn(samples, layers={target_layer})
                else:
                    reps = _extract_layers_with_hooks(model, samples, [target_layer])
                if target_layer not in reps:
                    raise RuntimeError(
                        f"Layer {target_layer!r} not produced by encoder " f"(available: {sorted(reps.keys())})"
                    )
                output = reps[target_layer]

            # Handle different output formats (in case forward returns tuple even with kwargs)
            if isinstance(output, tuple):
                output = output[0]

            bs = output.shape[0]
            dim = output.shape[-1]
            seq_len = output.shape[1]
            ih = iw = int(np.sqrt(seq_len))

            # If sequence length doesn't match a perfect grid, prefix tokens
            # are still present (e.g. model silently ignored remove_cls_tokens)
            if ih * iw != seq_len:
                num_prefix = seq_len - ih * iw
                if num_prefix <= 0:
                    # Sequence is shorter than nearest grid — try rounding down
                    ih = iw = int(np.sqrt(seq_len))
                    num_prefix = seq_len - ih * iw
                if num_prefix > 0:
                    output = output[:, num_prefix:]
                    seq_len = output.shape[1]
                    ih = iw = int(np.sqrt(seq_len))

            # Reshape to [B, ih, iw, D]
            featmap = output.reshape(bs, ih, iw, dim)

        features_rank = featmap.reshape(bs * ih * iw, dim).float()

        # Process labels: reshape to match patch grid
        # labels_batch shape: [B, H, W] where H, W are label dimensions
        # effective_ps accounts for stride when encoder_resolution < data resolution
        labels_rank = (
            labels_batch.reshape(
                bs,
                ih,
                effective_ps,
                iw,
                effective_ps,
            )
            .permute(0, 1, 3, 2, 4)
            .reshape(bs * ih * iw, effective_ps * effective_ps)
        )
        labels_rank = labels_rank.to(device, non_blocking=True)

        sample_count = len(data_loader.dataset) * ih * iw

        # Init storage feature matrix
        if features is None or all_labels is None:
            features = torch.zeros(
                sample_count,
                dim,
                device=gather_device,
                dtype=features_rank.dtype,
            )
            labels_shape = list(labels_rank.shape)
            labels_shape[0] = sample_count
            all_labels = torch.full(
                labels_shape,
                fill_value=-1,
                device=gather_device,
                dtype=labels_rank.dtype,
            )
            logger.info(f"Storing features into tensor of shape {features.shape}")

        # Compute indices for this batch
        start_idx = itr * bs * ih * iw
        end_idx = start_idx + features_rank.shape[0]

        # Store features and labels
        if end_idx <= features.shape[0]:
            features[start_idx:end_idx] = features_rank.to(gather_device)
            all_labels[start_idx:end_idx] = labels_rank.to(gather_device)

    gc.collect()
    torch.cuda.empty_cache()

    assert features is not None and all_labels is not None
    dataset_len = len(data_loader.dataset)
    return features.reshape(dataset_len, ih, iw, dim), all_labels.reshape(dataset_len, ih, iw, -1)


def save_features(
    features: dict[str, Tensor],
    labels: dict[str, Tensor],
    features_path: str,
    train_indices: list[int] | None = None,
    val_indices: list[int] | None = None,
) -> None:
    """Save extracted features to disk."""
    logger.info(f"Saving features to {features_path}")
    save_dict = {
        "features": features,
        "labels": labels,
    }
    if train_indices is not None:
        save_dict["train_indices"] = train_indices
    if val_indices is not None:
        save_dict["val_indices"] = val_indices
    safe_torch_save(save_dict, features_path)
    logger.info(f"Features saved to {features_path}")


def load_features(features_path: str) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """Load extracted features from disk."""
    logger.info(f"Loading features from {features_path}")
    data = torch.load(features_path, map_location="cpu", weights_only=True)
    logger.info(f"Features loaded from {features_path}")
    return data["features"], data["labels"]


def eval_model(
    model: nn.Module | None,
    train_loader,
    val_loader,
    test_loader,
    device,
    patch_size: int,
    classifiers: Sequence[str] = ("knn", "logreg"),
    standardization: Literal["StandardScaler", None] = "StandardScaler",
    autocast_dtype: torch.dtype | None = None,
    classifiers_kwargs: dict[str, dict[str, float]] | None = None,
    ignore_labels: Sequence[int] = (0, 255),
    features_path: str | None = None,
    extract_features_only: bool = False,
    train_indices: list[int] | None = None,
    val_indices: list[int] | None = None,
    hparam_checkpoint_folder: str | None = None,
    encoder_resolution: int | None = None,
    target_layers: Sequence[str] | None = None,
) -> dict[str, float]:
    """Evaluate model on semantic segmentation using CAPI methodology.

    Parameters
    ----------
    model : nn.Module or None
        Encoder model. Can be None if loading features from disk.
    features_path : str, optional
        Path to save/load features. If the file exists and extract_features_only=False,
        features will be loaded from disk instead of extracted. In multi-layer mode
        a per-layer suffix is inserted before the extension.
    extract_features_only : bool, default=False
        If True, extract features, save to features_path, and return early.
        Useful for splitting GPU feature extraction from CPU classifier fitting.
    train_indices, val_indices : list[int], optional
        Indices used for train/val split, saved with features for reproducibility.
    hparam_checkpoint_folder : str, optional
        Folder to save hyperparameter search checkpoints. Enables resumption after
        preemption. Checkpoint files are saved as `{classifier}_hparam_checkpoint.pt`
        (or under a per-layer subfolder in multi-layer mode).
    target_layers : list[str], optional
        Encoder layer names to evaluate (e.g. ``["block11.out", "final"]``).
        When provided, the function loops over layers — extracting,
        standardizing, and classifying one layer at a time so peak RAM is
        bounded to a single layer's features. Result keys are prefixed with
        the layer name. ``None`` keeps legacy single-output behavior.
    """
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    # Probe-filter target_layers against encoder capability so layers the
    # encoder can't emit (e.g. "tokenize.out" on DINOv2/CaPI/Franca wrappers
    # that fall back to forward hooks) get skipped with a warning instead of
    # raising mid-extraction.
    if target_layers is not None and model is not None:
        probe_forward_layers_fn = _resolve_forward_layers(model)
        producible: set[str]
        if probe_forward_layers_fn is not None:
            try:
                model_device = next(model.parameters()).device
            except StopIteration:
                model_device = device
            with torch.no_grad():
                dummy = torch.zeros(1, 3, encoder_resolution or 224, encoder_resolution or 224, device=model_device)
                probe_reps = probe_forward_layers_fn(dummy, layers=set(target_layers))
            producible = set(probe_reps.keys())
        else:
            # Hooks fallback supports "final" and "blockN.*" patterns only.
            producible = {layer for layer in target_layers if layer == "final" or layer.startswith("block")}
        missing = [layer for layer in target_layers if layer not in producible]
        if missing:
            logger.warning(f"Encoder does not produce layers {missing}; skipping these.")
            target_layers = [layer for layer in target_layers if layer in producible]
        if not target_layers:
            raise RuntimeError("No producible layers remain after capability filter.")

    layer_iter: list[str | None] = list(target_layers) if target_layers is not None else [None]

    def _layer_paths(target_layer: str | None) -> tuple[str | None, str | None]:
        """Return (per-layer features_path, per-layer hparam_checkpoint_folder)."""
        if target_layer is None:
            return features_path, hparam_checkpoint_folder
        layer_safe = target_layer.replace(".", "_")
        layer_features_path = features_path
        if features_path is not None:
            base, ext = os.path.splitext(features_path)
            layer_features_path = f"{base}_{layer_safe}{ext}"
        layer_hparam_folder = hparam_checkpoint_folder
        if hparam_checkpoint_folder is not None:
            layer_hparam_folder = os.path.join(hparam_checkpoint_folder, layer_safe)
            if rank == 0:
                os.makedirs(layer_hparam_folder, exist_ok=True)
        return layer_features_path, layer_hparam_folder

    results_dict: dict[str, float] = {}

    for target_layer in layer_iter:
        layer_features_path, layer_hparam_folder = _layer_paths(target_layer)
        layer_log_tag = f"[{target_layer}] " if target_layer is not None else ""

        features = {}
        labels = {}

        # Check if we should load features from disk
        if layer_features_path is not None and os.path.exists(layer_features_path) and not extract_features_only:
            features, labels = load_features(layer_features_path)
            features_train = features["train"]
            labels_train = labels["train"]
            features_val = features["val"]
            labels_val = labels["val"]
            features_test = features["test"]
            labels_test = labels["test"]
        else:
            # Extract features from model
            if model is None:
                raise ValueError("Model must be provided for feature extraction")

            logger.info(f"{layer_log_tag}Extracting features from train set...")
            features_train, labels_train = extract_features(
                model,
                train_loader,
                device,
                patch_size=patch_size,
                amp_dtype=autocast_dtype,
                gather_on_cpu=True,
                encoder_resolution=encoder_resolution,
                target_layer=target_layer,
            )
            features_train = features_train.flatten(0, -2)
            labels_train = labels_train.flatten(0, -2)

            logger.info(f"{layer_log_tag}Extracting features from validation set...")
            features_val, labels_val = extract_features(
                model,
                val_loader,
                device,
                patch_size=patch_size,
                amp_dtype=autocast_dtype,
                gather_on_cpu=True,
                encoder_resolution=encoder_resolution,
                target_layer=target_layer,
            )
            features_val = features_val.flatten(0, -2)
            labels_val = labels_val.flatten(0, -2)

            logger.info(f"{layer_log_tag}Extracting features from test set...")
            features_test, labels_test = extract_features(
                model,
                test_loader,
                device,
                patch_size=patch_size,
                amp_dtype=autocast_dtype,
                gather_on_cpu=True,
                encoder_resolution=encoder_resolution,
                target_layer=target_layer,
            )
            features_test = features_test.flatten(0, -2)
            labels_test = labels_test.flatten(0, -2)

            # Save features if path provided
            if layer_features_path is not None:
                if rank == 0:
                    features = {"train": features_train, "val": features_val, "test": features_test}
                    labels = {"train": labels_train, "val": labels_val, "test": labels_test}
                    save_features(features, labels, layer_features_path, train_indices, val_indices)

                if torch.distributed.is_initialized():
                    torch.distributed.barrier()

            gc.collect()
            torch.cuda.empty_cache()

            # Exit early if only extracting features. In multi-layer mode this
            # finishes once every layer has been extracted to disk.
            if extract_features_only:
                logger.info(f"{layer_log_tag}Feature extraction complete.")
                continue

        # Standardize features (per-layer; mean/std differ across layers)
        if standardization is not None:
            logger.info(f"{layer_log_tag}Standardizing with {standardization}")
            preproc = StandardScaler()
            # Don't fit preproc on val/test set
            preproc.fit(features_train.numpy())
            features_train = torch.tensor(preproc.transform(features_train.numpy()))
            features_val = torch.tensor(preproc.transform(features_val.numpy()))
            features_test = torch.tensor(preproc.transform(features_test.numpy()))

        layer_prefix = "" if target_layer is None else f"{target_layer}/"

        for classifier_name in classifiers:
            logger.info(f"{layer_log_tag}Training {classifier_name}")
            kw = {}
            if classifiers_kwargs is not None:
                kw = classifiers_kwargs.get(classifier_name, {})
            classifier = classifiers_dict[classifier_name](ignore_labels=ignore_labels, **kw)

            # Hyperparameter search on validation set
            hparam_checkpoint_path = None
            if layer_hparam_folder is not None:
                hparam_checkpoint_path = os.path.join(layer_hparam_folder, f"{classifier_name}_hparam_checkpoint.pt")
            hparam_metrics = classifier.select_hparams(
                features_train,
                labels_train,
                features_val,
                labels_val,
                checkpoint_path=hparam_checkpoint_path,
            )
            for k, v in hparam_metrics.items():
                results_dict[f"SemSeg/{layer_prefix}{classifier_name}/val/{k}"] = v

            if rank == 0:
                # Train on train + val, evaluate on test
                classifier.fit(
                    torch.cat([features_train, features_val]),
                    torch.cat([labels_train, labels_val]),
                )
                preds = classifier.predict(features_test)
                logger.info(f"{layer_log_tag}Predictions shape: {preds.shape}")

                for metric_name, metric in metrics_dict.items():
                    result_name = f"SemSeg/{layer_prefix}{classifier_name}/test/{metric_name}"
                    results_dict[result_name] = float(metric(labels_test, preds, ignore_labels))
                    logger.info(f"{result_name}: {results_dict[result_name]:.4f}")

            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            del classifier
            gc.collect()
            torch.cuda.empty_cache()

        # Free per-layer feature tensors before moving to next layer to bound peak RAM
        del features_train, features_val, features_test
        del labels_train, labels_val, labels_test
        gc.collect()
        torch.cuda.empty_cache()

    # All layers done — free model
    if model is not None:
        model.cpu()
    gc.collect()
    torch.cuda.empty_cache()

    if extract_features_only:
        return {}

    logger.info("Segmentation evaluation done")
    logger.info("Results:\n" + "\n".join([f"{k}: {results_dict[k]:.4g}" for k in sorted(results_dict.keys())]))

    return results_dict


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
):
    """Main entry point for CAPI-style semantic segmentation evaluation."""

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
    num_workers = args_data.get("num_workers", 4)
    dataset_name = args_data["dataset_name"] = args_data.get("dataset_name", "ADE20k")
    resolution = args_data["resolution"] = args_data.get("resolution", args_data.get("crop_size", 224))
    encoder_resolution = args_data.get("encoder_resolution", None)
    model_resolution = encoder_resolution if encoder_resolution is not None else resolution
    batch_size = args_data.get("batch_size", 128)
    persistent_workers = args_data.get("persistent_workers", True)
    copy_data = args_data.get("copy_data", None)

    # -- OPTIMIZATION / CLASSIFIERS
    args_opt = args_eval.get("optimization", {})
    amp_dtype = args_opt.get("use_bfloat16", False)
    if amp_dtype == "bfloat16" or amp_dtype is True:
        amp_dtype = torch.bfloat16
    elif amp_dtype == "float16":
        amp_dtype = torch.float16
    else:
        amp_dtype = None

    classifiers = args_eval.get("classifiers", ["knn", "logreg"])
    if isinstance(classifiers, dict):
        # Handle dict format with kwargs
        classifiers_list = list(classifiers.keys())
        classifiers_kwargs = classifiers
    else:
        classifiers_list = classifiers
        classifiers_kwargs = args_eval.get("classifiers_kwargs", {})

    standardization = args_eval.get("standardization", "StandardScaler")
    ignore_labels = args_eval.get("ignore_labels", [IGNORE_CLASS_INDEX])

    # -- FEATURE CACHING
    extract_features_only = args_eval.get("extract_features_only", False)

    # -- ENCODER OVERWRITE ARGS
    encoder_args = args_eval.get("encoder", {})
    drop_path_rate = encoder_args.get("drop_path_rate", 0.0)
    remove_final_norm = encoder_args.get("remove_final_norm", False)
    # target_layers: list of encoder layer names (e.g. ["block11.out", "final"])
    # or a string sentinel ("all", "quartiles", "final_only") that is resolved
    # at runtime against the loaded encoder's depth — lets one config cover
    # ViT-S/B/L/H without per-arch duplication. ``None`` keeps the legacy
    # single-output behavior (default ``model(imgs)`` call).
    target_layers = encoder_args.get("target_layers", None)
    if target_layers is not None and not isinstance(target_layers, str):
        target_layers = list(target_layers)
    if target_layers is not None and remove_final_norm:
        # The layer-name contract (``"final"`` => post-norm, ``"blockN.out"`` =>
        # pre-norm) is what target_layers gives us; replacing the encoder norm
        # with Identity would silently corrupt that contract.
        logger.warning(
            "remove_final_norm=True is incompatible with target_layers — "
            "ignoring remove_final_norm. Use target_layers=['block{N-1}.out'] "
            "for pre-norm features instead."
        )
        remove_final_norm = False

    # -- LOGGING
    args_logging = args_eval.get("logging", {})
    eval_tag = args_logging.get("tag", args_eval.get("tag", None))
    use_wandb = args_logging.get("use_wandb", False)

    if eval_tag is None and args_eval.get("config_file") is not None:
        config_filename = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
        eval_tag = config_filename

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

    # -- output folders and features path (computed early for skip_model_loading check)
    # Features are stored at the base level (shared across eval configs)
    # Results are stored in tag-specific subfolders
    base_folder = os.path.join(pretrain_folder, "semantic_segmentation/")
    folder = os.path.join(base_folder, eval_tag) if eval_tag is not None else base_folder

    # Auto-derive features_path from base_folder (not tag-specific folder)
    # Filename encodes dataset (if not default ADE20K), checkpoint_key (if not
    # default), and remove_final_norm.
    # Set features_path to null in YAML to disable feature caching entirely.
    _UNSET = object()
    features_path = args_eval.get("features_path", _UNSET)
    if features_path is _UNSET:
        # Build filename: features[_<dataset>][_<key>][_nonorm].pt
        ds_suffix = "" if dataset_name.lower() == "ade20k" else f"_{dataset_name.lower()}"
        if dataset_name.lower() == "cocostuff":
            # Caches from before 2026-12-05 hold labels decoded with the wrong (1-based) COCO-Stuff mapping
            ds_suffix = "_cocostuff2"
        key_suffix = "" if checkpoint_key == "target_encoder" else f"_{checkpoint_key}"
        norm_suffix = "_nonorm" if remove_final_norm else ""
        if remove_final_norm and third_party_checkpoint is not None:
            # Third-party "_nonorm" caches from before 2026-12-05 hold *normalised* features: the wrappers ignored
            # the removal. A new name stops them being reused.
            norm_suffix = "_nonorm2"
        features_fname = f"features{ds_suffix}{key_suffix}{norm_suffix}.pt"
        features_path = os.path.join(base_folder, features_fname)
    elif features_path is None:
        # Explicitly set to null in config — disable feature caching
        pass
    logger.info(f"Features path: {features_path}")

    # Check if we can skip model loading (when loading features from disk).
    # In multi-layer mode the cache is per-layer and the layer list isn't
    # resolved until after the encoder loads, so we always load the encoder
    # there and let eval_model do per-layer cache lookups.
    skip_model_loading = (
        target_layers is None
        and features_path is not None
        and os.path.exists(features_path)
        and not extract_features_only
    )

    # Initialize model (skip if loading features from disk)
    encoder = None
    pretraining_info = {"config": {"meta": {}}}
    if skip_model_loading:
        logger.info(f"Skipping model loading - will load features from {features_path}")
        # We still need patch_size for label reshaping if not provided
        if patch_size is None:
            # Try to infer from features file or use default
            logger.warning("patch_size not provided and model not loaded. Using default patch_size=16.")
            patch_size = 16
    elif third_party_checkpoint is not None:
        encoder, pretraining_info = load_third_party_model(
            model_type=third_party_checkpoint,
            model_name=pretrained_checkpoint,
            img_size=model_resolution,
            device=device,
            checkpoint_key=checkpoint_key,
        )
        # Apply remove_final_norm (same as init_model does; skips POST-norm models such as data2vec2)
        if remove_final_norm:
            remove_final_norm_(encoder)
        patch_size = encoder.patch_size
    else:
        encoder, pretraining_info = init_model(
            crop_size=model_resolution,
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
        # Interpolate pos embeddings
        patch_size = args_eval["pretrain"]["patch_size"] = encoder.patch_size
        grid_size = (model_resolution // patch_size, model_resolution // patch_size)
        encoder.pos_embed = resample_abs_pos_embed(
            posemb=encoder.pos_embed, old_size=encoder.grid_size, new_size=grid_size
        )
        encoder.grid_size = grid_size

    if encoder is not None:
        encoder.eval()
        for p in encoder.parameters():
            p.requires_grad = False

    # Resolve target_layers sentinel against the loaded encoder's depth so a
    # single config (e.g. target_layers: "all") works for ViT-S/B/L/H.
    if isinstance(target_layers, str) and encoder is not None:
        resolved = get_layer_names_for_model(encoder, selection=target_layers)
        logger.info(f"Resolved target_layers={target_layers!r} -> {resolved}")
        target_layers = resolved
        encoder_args["target_layers"] = target_layers

    if encoder_resolution is not None:
        assert (
            encoder_resolution % patch_size == 0
        ), f"encoder_resolution ({encoder_resolution}) must be divisible by patch_size ({patch_size})"
        encoder_grid_size = encoder_resolution // patch_size
        assert resolution % encoder_grid_size == 0, (
            f"resolution ({resolution}) must be divisible by encoder grid size"
            f" ({encoder_grid_size} = encoder_resolution {encoder_resolution} / patch_size {patch_size})"
        )

    if model_name is None and pretraining_info["config"]["meta"].get("model_name"):
        model_name = pretraining_info["config"]["meta"]["model_name"]
    if pretraining_info["config"] is not None:
        if "epoch" in pretraining_info:
            args_eval["pretrain"]["epoch"] = pretraining_info["epoch"]

    # -- init data-loaders (skip if loading features from disk)
    train_loader = None
    val_loader = None
    test_loader = None
    train_indices = None
    val_indices = None

    if not skip_model_loading:
        # For CAPI methodology, we use the validation set for hyperparameter tuning
        # and test on the validation set (ADE20K/Cityscapes don't have a separate test set)
        # We split the training set for train/val

        # Select dataset loader based on dataset_name
        if dataset_name.lower() == "cityscapes":
            get_dataset_fn = get_cityscapes
        elif dataset_name.lower() == "cocostuff":
            get_dataset_fn = get_cocostuff
        else:
            get_dataset_fn = get_ADE

        # Get full training set (no augmentation for feature extraction)
        train_loader_full = get_dataset_fn(
            is_train=True,
            img_size=resolution,
            batch_size=batch_size,
            num_workers=num_workers,
            persistent_workers=persistent_workers,
            world_size=world_size,
            rank=rank,
            augmentation_args={"scale_limit": (1.0, 1.0), "hflip_prob": 0.0},
            copy_data=copy_data,
        )

        # Split training data: 90% train, 10% val (for hparam search)
        n_train = len(train_loader_full.dataset)
        n_val = n_train // 10
        n_train = n_train - n_val

        # Create subset datasets
        indices = torch.randperm(len(train_loader_full.dataset))
        if torch.distributed.is_initialized():
            # Broadcast indices from rank 0 to ensure consistent split
            indices = indices.cuda()
            torch.distributed.broadcast(indices, 0)
            indices = indices.cpu()
        train_indices = indices[:n_train].tolist()
        val_indices = indices[n_train:].tolist()

        train_subset = torch.utils.data.Subset(train_loader_full.dataset, train_indices)
        val_subset = torch.utils.data.Subset(train_loader_full.dataset, val_indices)

        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_subset, num_replicas=world_size, rank=rank, shuffle=False
        )
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_subset, num_replicas=world_size, rank=rank, shuffle=False
        )

        # Handle persistent_workers when num_workers=0
        use_persistent_workers = persistent_workers and num_workers > 0

        train_loader = torch.utils.data.DataLoader(
            train_subset,
            sampler=train_sampler,
            batch_size=batch_size,
            num_workers=num_workers,
            persistent_workers=use_persistent_workers,
            pin_memory=True,
            drop_last=False,
        )
        val_loader = torch.utils.data.DataLoader(
            val_subset,
            sampler=val_sampler,
            batch_size=batch_size,
            num_workers=num_workers,
            persistent_workers=use_persistent_workers,
            pin_memory=True,
            drop_last=False,
        )

        # Test set is the validation split
        test_loader = get_dataset_fn(
            is_train=False,
            img_size=resolution,
            batch_size=batch_size,
            num_workers=num_workers,
            persistent_workers=persistent_workers,
            world_size=world_size,
            rank=rank,
            copy_data=copy_data,
        )

        logger.info(
            f"Train samples: {len(train_subset)}, Val samples: {len(val_subset)}, "
            f"Test samples: {len(test_loader.dataset)}"
        )
    else:
        logger.info("Skipping data loader creation - loading features from disk")

    # -- create output folders (base_folder for features, folder for results)
    if rank == 0:
        os.makedirs(base_folder, exist_ok=True)
        os.makedirs(folder, exist_ok=True)

    # -- wandb logging
    wandb_run_id = None
    if use_wandb:
        import wandb

        wandb_run_name = f"{eval_tag}__" + os.path.basename(pretrain_folder.strip("/"))
        wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
        if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
            wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "semantic_segmentation", "knn", "logreg"]
        if eval_tag:
            tags.append(eval_tag[:64])

        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            "dir": folder,
            "job_type": "semseg",
            "tags": tags,
            "resume": "never",
            "settings": wandb.Settings(init_timeout=120),
        }
        wandb.init(**wandb_args)
        log_gpu_diagnostics()

    # Run evaluation
    start_time = time.time()
    results = eval_model(
        model=encoder,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        patch_size=patch_size,
        classifiers=classifiers_list,
        standardization=standardization,
        autocast_dtype=amp_dtype,
        classifiers_kwargs=classifiers_kwargs,
        ignore_labels=ignore_labels,
        features_path=features_path,
        extract_features_only=extract_features_only,
        train_indices=train_indices,
        val_indices=val_indices,
        hparam_checkpoint_folder=folder,
        encoder_resolution=encoder_resolution,
        target_layers=target_layers,
    )
    elapsed = time.time() - start_time
    logger.info(f"Total evaluation time: {elapsed:.2f}s")

    # Save results
    if rank == 0:
        import json

        results_path = os.path.join(folder, "results.json")
        with open(results_path, "w") as f:
            json.dump({"results": results, "config": args_eval}, f, indent=2)
        logger.info(f"Results saved to {results_path}")

    if use_wandb:
        wandb.log(results)
        wandb.finish(exit_code=0)

    return results
