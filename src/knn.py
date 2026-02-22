# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is adapted from the original at
# https://github.com/facebookresearch/dinov2/blob/592541c/dinov2/eval/knn.py
# licensed under the Apache License, Version 2.0
# found in the LICENSE file at
# https://raw.githubusercontent.com/facebookresearch/dinov2/592541c/LICENSE


import logging

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.functional import one_hot, softmax
from torchvision import transforms

logger = logging.getLogger(__name__)


def make_knn_eval_transform(resolution=224, normalization=None):
    """Create evaluation transform (resize + center crop + normalize)."""
    if normalization is None:
        normalization = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    return transforms.Compose(
        [
            transforms.Resize(size=int(np.round(resolution * 256 / 224))),
            transforms.CenterCrop(size=resolution),
            transforms.ToTensor(),
            transforms.Normalize(normalization[0], normalization[1]),
        ]
    )


def filter_train(mapping, n_per_class, seed):
    torch.manual_seed(seed)
    final_indices = []
    for k in mapping.keys():
        index = torch.randperm(len(mapping[k]))[:n_per_class]
        final_indices.append(mapping[k][index])
    return torch.cat(final_indices).squeeze()


def create_class_indices_mapping(labels):
    unique_labels, inverse = torch.unique(labels, return_inverse=True)
    mapping = {unique_labels[i]: (inverse == i).nonzero() for i in range(len(unique_labels))}
    return mapping


def create_stratified_split(dataset, train_per_class, test_per_class, seed=0):
    """Select stratified, disjoint train and test subsets from a dataset.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Dataset with .targets attribute (list of integer labels).
    train_per_class : int
        Number of kNN training samples per class.
    test_per_class : int
        Number of kNN test (query) samples per class.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    train_indices : list[int]
        Selected kNN training dataset indices.
    test_indices : list[int]
        Selected kNN test dataset indices.
    """
    targets = torch.tensor(dataset.targets)
    mapping = create_class_indices_mapping(targets)
    total_per_class = train_per_class + test_per_class

    all_indices = filter_train(mapping, total_per_class, seed=seed)

    # Split the flat list into per-class chunks, then train/test
    train_indices = []
    test_indices = []
    offset = 0
    for label in mapping.keys():
        n = min(total_per_class, len(mapping[label]))
        train_indices.extend(all_indices[offset : offset + train_per_class].tolist())
        test_indices.extend(all_indices[offset + train_per_class : offset + n].tolist())
        offset += n

    return train_indices, test_indices


@torch.inference_mode()
def extract_features(model, dataset, indices, batch_size, device, num_workers=4):
    """Extract CLS token features from the encoder for a subset of the dataset.

    Parameters
    ----------
    model : nn.Module
        Encoder model in eval mode.
    dataset : torch.utils.data.Dataset
        Full dataset (eval transforms already applied).
    indices : list[int]
        Subset indices to extract features from.
    batch_size : int
        Batch size for feature extraction.
    device : torch.device
        Device to run inference on.
    num_workers : int
        Number of data loading workers.

    Returns
    -------
    features : torch.Tensor
        L2-normalized CLS token features, shape (len(indices), D). On CPU.
    labels : torch.Tensor
        Corresponding labels, shape (len(indices),). On CPU.
    """
    subset = torch.utils.data.Subset(dataset, indices)

    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

    sampler = torch.utils.data.distributed.DistributedSampler(
        subset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False,
    )

    loader = torch.utils.data.DataLoader(
        subset,
        sampler=sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    all_features = []
    all_labels = []
    for imgs, labs in loader:
        imgs = imgs.to(device, non_blocking=True)
        # Forward through encoder: returns (B, num_prefix_tokens + num_patches, D)
        # Default args: no masks, no target_names, remove_cls_tokens=False
        out = model(imgs)
        # Take CLS token (position 0)
        cls_features = out[:, 0, :]
        # L2 normalize
        cls_features = torch.nn.functional.normalize(cls_features, dim=-1, p=2)
        all_features.append(cls_features.cpu())
        all_labels.append(labs)

    all_features = torch.cat(all_features, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    if world_size > 1:
        # Gather features from all ranks and deduplicate DistributedSampler padding
        all_features = _gather_with_dedup(all_features, len(indices), device)
        all_labels = _gather_with_dedup(all_labels, len(indices), device)

    return all_features, all_labels


def _gather_with_dedup(tensor, total_size, device):
    """Gather tensor across all ranks and deduplicate DistributedSampler padding."""
    tensor_gpu = tensor.to(device)
    gathered = [torch.zeros_like(tensor_gpu) for _ in range(dist.get_world_size())]
    dist.all_gather(gathered, tensor_gpu)
    gathered = torch.cat(gathered, dim=0)
    # DistributedSampler pads by wrapping around; truncate to original size.
    gathered = gathered[:total_size]
    return gathered.cpu()


class KnnModule(torch.nn.Module):
    """
    Gets knn of test features from all processes on a chunk of the train features

    Each rank gets a chunk of the train features as well as a chunk of the test features.
    In `compute_neighbors`, for each rank one after the other, its chunk of test features
    is sent to all devices, partial knns are computed with each chunk of train features
    then collated back on the original device.
    """

    def __init__(self, train_features, train_labels, nb_knn, T, device, num_classes=1000):
        super().__init__()

        self.global_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        self.global_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

        self.device = device
        self.train_features_rank_T = train_features.chunk(self.global_size)[self.global_rank].T.to(self.device)
        self.candidates = train_labels.chunk(self.global_size)[self.global_rank].view(1, -1).to(self.device)

        self.nb_knn = nb_knn
        self.max_k = max(self.nb_knn)
        self.T = T
        self.num_classes = num_classes

    def _get_knn_sims_and_labels(self, similarity, train_labels):
        topk_sims, indices = similarity.topk(self.max_k, largest=True, sorted=True)
        neighbors_labels = torch.gather(train_labels, 1, indices)
        return topk_sims, neighbors_labels

    def _similarity_for_rank(self, features_rank, source_rank):
        # Send the features from `source_rank` to all ranks
        broadcast_shape = torch.tensor(features_rank.shape).to(self.device)
        torch.distributed.broadcast(broadcast_shape, source_rank)

        broadcasted = features_rank
        if self.global_rank != source_rank:
            broadcasted = torch.zeros(*broadcast_shape, dtype=features_rank.dtype, device=self.device)
        torch.distributed.broadcast(broadcasted, source_rank)

        # Compute the neighbors for `source_rank` among `train_features_rank_T`
        similarity_rank = torch.mm(broadcasted, self.train_features_rank_T)
        candidate_labels = self.candidates.expand(len(similarity_rank), -1)
        return self._get_knn_sims_and_labels(similarity_rank, candidate_labels)

    def _gather_all_knn_for_rank(self, topk_sims, neighbors_labels, target_rank):
        # Gather all neighbors for `target_rank`
        topk_sims_rank = retrieved_rank = None
        if self.global_rank == target_rank:
            topk_sims_rank = [torch.zeros_like(topk_sims) for _ in range(self.global_size)]
            retrieved_rank = [torch.zeros_like(neighbors_labels) for _ in range(self.global_size)]

        torch.distributed.gather(topk_sims, topk_sims_rank, dst=target_rank)
        torch.distributed.gather(neighbors_labels, retrieved_rank, dst=target_rank)

        if self.global_rank == target_rank:
            # Perform a second top-k on the k * global_size retrieved neighbors
            topk_sims_rank = torch.cat(topk_sims_rank, dim=1)
            retrieved_rank = torch.cat(retrieved_rank, dim=1)
            results = self._get_knn_sims_and_labels(topk_sims_rank, retrieved_rank)
            return results
        return None

    def compute_neighbors(self, features_rank):
        for rank in range(self.global_size):
            topk_sims, neighbors_labels = self._similarity_for_rank(features_rank, rank)
            results = self._gather_all_knn_for_rank(topk_sims, neighbors_labels, rank)
            if results is not None:
                topk_sims_rank, neighbors_labels_rank = results
        return topk_sims_rank, neighbors_labels_rank

    def forward(self, features_rank):
        """
        Compute the results on all values of `self.nb_knn` neighbors from the full `self.max_k`
        """
        assert all(k <= self.max_k for k in self.nb_knn)

        topk_sims, neighbors_labels = self.compute_neighbors(features_rank)
        batch_size = neighbors_labels.shape[0]
        topk_sims_transform = softmax(topk_sims / self.T, 1)
        matmul = torch.mul(
            one_hot(neighbors_labels, num_classes=self.num_classes),
            topk_sims_transform.view(batch_size, -1, 1),
        )
        probas_for_k = {k: torch.sum(matmul[:, :k, :], 1) for k in self.nb_knn}
        return probas_for_k


def _compute_knn_single_gpu(train_features, train_labels, test_features, test_labels, nb_knn, T, num_classes, device):
    """Single-GPU kNN classification (no distributed communication)."""
    train_features_T = train_features.T.to(device)
    train_labels_dev = train_labels.view(1, -1).to(device)
    test_features_dev = test_features.to(device)

    max_k = max(nb_knn)
    similarity = torch.mm(test_features_dev, train_features_T)
    topk_sims, indices = similarity.topk(max_k, largest=True, sorted=True)
    neighbors_labels = torch.gather(train_labels_dev.expand(len(test_features_dev), -1), 1, indices)

    batch_size = neighbors_labels.shape[0]
    topk_sims_transform = softmax(topk_sims / T, 1)
    matmul = torch.mul(
        one_hot(neighbors_labels, num_classes=num_classes),
        topk_sims_transform.view(batch_size, -1, 1),
    )

    test_labels_dev = test_labels.to(device)
    results = {}
    for k in nb_knn:
        probas = torch.sum(matmul[:, :k, :], 1)
        _, preds = probas.topk(5, dim=1, largest=True, sorted=True)
        correct_top1 = (preds[:, 0] == test_labels_dev).float().mean().item() * 100.0
        correct_top5 = (preds == test_labels_dev.unsqueeze(1)).any(dim=1).float().mean().item() * 100.0
        results[k] = {"top1": correct_top1, "top5": correct_top5}
    return results


def knn_classify(train_features, train_labels, test_features, test_labels, nb_knn, T, device):
    """Run kNN classification given pre-extracted features.

    Returns
    -------
    results : dict[int, dict[str, float]]
        {k: {"top1": float, "top5": float}} with accuracy percentages.
    """
    num_classes = int(train_labels.max().item()) + 1
    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

    if world_size == 1:
        return _compute_knn_single_gpu(
            train_features, train_labels, test_features, test_labels, nb_knn, T, num_classes, device
        )

    # Distributed kNN using KnnModule
    knn_module = KnnModule(
        train_features=train_features,
        train_labels=train_labels,
        nb_knn=nb_knn,
        T=T,
        device=device,
        num_classes=num_classes,
    )

    # Each rank processes its chunk of test features
    rank = dist.get_rank()
    test_chunks = test_features.chunk(world_size)
    test_label_chunks = test_labels.chunk(world_size)
    test_features_rank = test_chunks[rank].to(device)
    test_labels_rank = test_label_chunks[rank].to(device)

    probas_for_k = knn_module(test_features_rank)

    results = {}
    for k in nb_knn:
        probas = probas_for_k[k]
        _, preds = probas.topk(5, dim=1, largest=True, sorted=True)
        correct_top1 = (preds[:, 0] == test_labels_rank).float().sum()
        correct_top5 = (preds == test_labels_rank.unsqueeze(1)).any(dim=1).float().sum()
        n_local = torch.tensor(len(test_labels_rank), device=device, dtype=torch.float)
        # Reduce across ranks
        dist.all_reduce(correct_top1)
        dist.all_reduce(correct_top5)
        dist.all_reduce(n_local)
        results[k] = {
            "top1": (correct_top1 / n_local).item() * 100.0,
            "top5": (correct_top5 / n_local).item() * 100.0,
        }

    return results


def run_knn_probe(
    target_encoder,
    dataset,
    device,
    train_per_class=100,
    test_per_class=20,
    nb_knn=None,
    temperature=0.07,
    batch_size=256,
    seed=0,
    num_workers=4,
    use_bfloat16=True,
):
    """Run kNN probe on stratified subsets of the training set.

    Parameters
    ----------
    target_encoder : nn.Module
        EMA target encoder (will be used in eval mode).
    dataset : torch.utils.data.Dataset
        Training dataset with eval transforms applied.
    device : torch.device
        Device for inference.
    train_per_class : int
        Number of kNN training samples per class.
    test_per_class : int
        Number of kNN test (query) samples per class.
    nb_knn : list[int], optional
        List of k values. Default: [10, 20, 100, 200].
    temperature : float
        Temperature for kNN softmax voting.
    batch_size : int
        Batch size for feature extraction.
    seed : int
        Random seed for stratified sampling.
    num_workers : int
        Number of data loading workers.
    use_bfloat16 : bool
        Whether to use bfloat16 autocast for feature extraction.

    Returns
    -------
    results : dict[int, dict[str, float]] or None
        {k: {"top1": float, "top5": float}} on all ranks.
        None if the dataset doesn't support kNN probing (no .targets attribute).
    """
    if nb_knn is None:
        nb_knn = [10, 20, 100, 200]

    if not hasattr(dataset, "targets"):
        logger.warning("Dataset has no .targets attribute; skipping kNN probe.")
        return None

    # Create stratified, disjoint train and test subsets
    train_indices, test_indices = create_stratified_split(dataset, train_per_class, test_per_class, seed=seed)

    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

    logger.info(f"kNN probe: extracting features for {len(train_indices)} train samples...")

    was_training = target_encoder.training
    target_encoder.eval()

    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat16):
        train_features, train_labels = extract_features(
            target_encoder, dataset, train_indices, batch_size, device, num_workers=num_workers
        )
        logger.info(f"kNN probe: extracting features for {len(test_indices)} test samples...")
        test_features, test_labels = extract_features(
            target_encoder, dataset, test_indices, batch_size, device, num_workers=num_workers
        )

    logger.info(f"kNN probe: train features {train_features.shape}, test features {test_features.shape}")

    # Run kNN classification
    results = knn_classify(
        train_features=train_features,
        train_labels=train_labels,
        test_features=test_features,
        test_labels=test_labels,
        nb_knn=nb_knn,
        T=temperature,
        device=device,
    )

    if rank == 0:
        for k, metrics in sorted(results.items()):
            logger.info(f"kNN probe: k={k}, top1={metrics['top1']:.2f}%, top5={metrics['top5']:.2f}%")

    if was_training:
        target_encoder.train()

    return results
