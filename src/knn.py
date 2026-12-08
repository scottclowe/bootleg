# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modifications copyright (c) Scott C. Lowe.
#
# This source code is adapted from the original at
# https://github.com/facebookresearch/dinov2/blob/592541c/dinov2/eval/knn.py
# licensed under the Apache License, Version 2.0
# found in the LICENSE file at
# https://raw.githubusercontent.com/facebookresearch/dinov2/592541c/LICENSE


import logging
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.functional import one_hot, softmax
from torchvision import transforms

from src.utils.distributed import concat_all_gather, trim_distributed_sampler_padding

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


class _CachedLoader:
    """Lightweight iterable that replays pre-loaded (imgs, labels) batches from CPU memory.

    Images are stored in float16 to halve memory usage and yielded as float32.
    """

    def __init__(self, batches):
        self._batches = batches  # list of (imgs_half, labels)

    def __iter__(self):
        for imgs, labels in self._batches:
            yield imgs.float(), labels

    def __len__(self):
        return len(self._batches)


def _get_num_cls_tokens(model):
    """Get number of CLS tokens from a native, wrapped, or bare third-party ViT.

    Native ViTs and the timm/torchvision wrappers declare ``num_cls_tokens``.
    Bare third-party modules (the ``mae``, ``data2vec`` and ``dinov2`` paths
    return timm- or DINOv2-style ``VisionTransformer`` objects) do not, so fall
    back to the presence of a ``cls_token`` parameter. Without this fallback the
    CLS readout is silently dropped for those models.
    """
    inner = getattr(model, "model", None)
    for m in (model, inner):
        if m is not None and hasattr(m, "num_cls_tokens"):
            return m.num_cls_tokens
    for m in (model, inner):
        if m is not None and getattr(m, "cls_token", None) is not None:
            return 1
    return 0


def _get_num_prefix_tokens(model):
    """Get number of prefix tokens (CLS + register) from a model.

    Models that declare their geometry (``num_prefix_tokens``, or
    ``num_cls_tokens`` + ``num_reg_tokens``) are used as declared. Only bare
    third-party modules that declare neither fall back to their inner module and
    to DINOv2's ``num_register_tokens``.
    """
    num_prefix = getattr(model, "num_prefix_tokens", None)
    if num_prefix is not None:
        return num_prefix
    if hasattr(model, "num_cls_tokens"):
        return model.num_cls_tokens + getattr(model, "num_reg_tokens", 0)
    inner = getattr(model, "model", None)
    if inner is not None and getattr(inner, "num_prefix_tokens", None) is not None:
        return inner.num_prefix_tokens
    num_reg = 0
    for m in (model, inner):
        if m is None:
            continue
        # Native/wrappers: num_reg_tokens; DINOv2: num_register_tokens.
        num_reg = getattr(m, "num_reg_tokens", None) or getattr(m, "num_register_tokens", None) or 0
        if num_reg:
            break
    return _get_num_cls_tokens(model) + num_reg


def _pool_features(out, model):
    """Pool 3D encoder output into dict of {pool_name: (B, D) tensor}.

    Auto-detects CLS token presence and computes both CLS and patch_avg
    when CLS exists, otherwise just patch_avg.

    Parameters
    ----------
    out : torch.Tensor
        Encoder output of shape (B, num_prefix + num_patches, D).
    model : nn.Module
        Encoder model (used to read num_cls_tokens, num_prefix_tokens).

    Returns
    -------
    pooled : dict[str, torch.Tensor]
        {pool_name: features} where features are (B, D).
    """
    num_cls = _get_num_cls_tokens(model)
    num_prefix = _get_num_prefix_tokens(model)
    pooled = {}
    # Patch average (excluding CLS and register tokens)
    pooled["patch_avg"] = out[:, num_prefix:, :].mean(dim=1)
    # CLS token if present
    if num_cls > 0:
        pooled["cls"] = out[:, 0, :]
    return pooled


def _resolve_forward_layers(model):
    """Return a callable ``forward_layers(imgs, layers=set)`` if available, else None.

    Checks the encoder itself first, then a wrapped ``model.model`` (used by
    third-party wrappers that delegate to a held inner module).
    """
    if hasattr(model, "forward_layers"):
        return model.forward_layers
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "forward_layers"):
        return inner.forward_layers
    return None


def _find_blocks(model):
    """Return the transformer block list of a (possibly wrapped) ViT, or None.

    Looks at ``model.blocks``, then ``model.model.blocks`` (third-party wrappers
    that hold an inner module), then ``model.model.encoder.blocks``: CAPI's
    ``EncoderDecoder`` keeps its ViT trunk in ``.encoder`` (with a separate
    ``.decoder``), and its wrapper deliberately exposes no ``blocks`` of its own.
    """
    blocks = getattr(model, "blocks", None)
    if blocks is not None:
        return blocks
    inner = getattr(model, "model", model)
    blocks = getattr(inner, "blocks", None)
    if blocks is not None:
        return blocks
    return getattr(getattr(inner, "encoder", None), "blocks", None)


def _extract_layers_with_hooks(model, imgs, target_layers):
    """Extract per-layer outputs via forward hooks, for models without ``forward_layers``.

    Mirrors ``evals/ood_detection/feature_extraction._extract_with_hooks`` but
    returns the *full* ``(B, N, D)`` tensor per layer so the caller can apply
    its own pooling.

    Supported layer name formats:
        - ``"final"``: hook on ``encoder.norm`` (or ``encoder.model.norm``).
        - ``"blockN.out"``: hook on the N-th transformer block. Handles flat
          ``ModuleList`` and DINOv2-style nested chunks.
    """
    features = {}
    hooks = []

    def make_hook(name):
        def hook(_module, _input, output):
            if isinstance(output, tuple):
                output = output[0]
            features[name] = output

        return hook

    inner = getattr(model, "model", model)
    blocks = _find_blocks(inner)
    norm = getattr(inner, "norm", None)

    for layer in target_layers:
        if layer == "final":
            if norm is not None:
                hooks.append(norm.register_forward_hook(make_hook(layer)))
        elif layer.startswith("block"):
            try:
                block_idx = int(layer.split(".")[0].replace("block", ""))
            except ValueError:
                continue
            if blocks is None:
                continue
            # Detect layout from the first element. Flat layouts (ModuleList
            # or Sequential of Blocks — timm/MAE/data2vec) index directly.
            # DINOv2 wraps blocks in a single-chunk ModuleList[ModuleList[Block]],
            # so the first element is itself a container.
            try:
                first = blocks[0]
            except (IndexError, TypeError):
                continue
            is_nested = isinstance(first, (torch.nn.ModuleList, torch.nn.Sequential))
            if not is_nested:
                if 0 <= block_idx < len(blocks):
                    hooks.append(blocks[block_idx].register_forward_hook(make_hook(layer)))
            else:
                flat = 0
                done = False
                for chunk in blocks:
                    for blk in chunk:
                        if flat == block_idx:
                            hooks.append(blk.register_forward_hook(make_hook(layer)))
                            done = True
                            break
                        flat += 1
                    if done:
                        break

    try:
        _ = model(imgs)
    finally:
        for h in hooks:
            h.remove()
    return features


def _pool_and_normalize(out, model):
    """Pool a layer's output and L2-normalize each pool variant.

    Returns ``dict[pool_name -> (B, D) tensor]``. Falls back to a single
    ``"pooled"`` entry when the layer already returns 2D features.
    """
    if out.ndim == 2:
        feats = torch.nn.functional.normalize(out, dim=-1, p=2)
        return {"pooled": feats}
    pooled = _pool_features(out, model)
    return {name: torch.nn.functional.normalize(feats, dim=-1, p=2) for name, feats in pooled.items()}


@torch.inference_mode()
def extract_features(model, data_loader, device, total_size=None, target_layers=None):
    """Extract features with auto-detected pooling types, optionally from many layers.

    When ``target_layers is None`` (default), behaves like the original
    single-layer extractor: returns pre-norm features from the last block
    (via ``forward_layers([block{N-1}.out])`` if the model has ``blocks``,
    else ``model(imgs)``) as a flat ``{pool_name: (features, labels)}``
    dict. Used by ``run_knn_probe`` and in-training kNN.

    When ``target_layers`` is a list of layer names (e.g.
    ``["block5.out", "block11.out", "final"]``), extracts each requested
    layer in a single forward pass via ``forward_layers`` (preferred) or
    forward hooks (fallback for DINOv2/CaPI/Franca wrappers without
    ``forward_layers``). Each layer is pooled with all auto-detected pool
    types. Returns a nested ``{layer_name: {pool_name: (features, labels)}}``
    dict.

    When running distributed, gathers across ranks at the end of extraction
    and removes ``DistributedSampler`` padding via
    :func:`src.utils.distributed.trim_distributed_sampler_padding`. The
    previous post-hoc ``gathered[:total_size]`` strategy was incorrect:
    under ``shuffle=False``, padding ends up at the *last* position of the
    highest-index ranks, not at the global tail of the rank-major
    concatenation, so naive truncation drops real items from the last rank
    and keeps duplicates from earlier ranks (any time
    ``total_size % world_size > 1``).

    Parameters
    ----------
    model : nn.Module
        Encoder model in eval mode.
    data_loader : DataLoader
        DataLoader yielding (images, labels) batches.
    device : torch.device
        Device for inference.
    total_size : int, optional
        Original dataset size before DistributedSampler padding.
        If provided and running distributed, gathers across ranks and
        deduplicates.
    target_layers : list[str], optional
        Layer names to extract. ``None`` selects single-layer pre-norm
        legacy behavior. Otherwise extracts each named layer.

    Returns
    -------
    features : dict
        Single-layer (``target_layers is None``):
            ``{pool_name: (features, labels)}``.
        Multi-layer:
            ``{layer_name: {pool_name: (features, labels)}}``.
        Features are L2-normalized and on CPU.
    durations : dict[str, float]
        ``{"dataloader": float, "encoder": float}`` in seconds.
    """
    multi_layer = target_layers is not None

    forward_layers_fn = _resolve_forward_layers(model)
    if multi_layer:
        layers = list(target_layers)
    elif forward_layers_fn is not None and hasattr(model, "blocks"):
        # Legacy: single-layer pre-norm extraction from the last block.
        layers = [f"block{len(model.blocks) - 1}.out"]
    else:
        layers = None  # plain model(imgs) call (third-party post-norm fallback)

    # nested layer -> pool -> list of per-batch (B, D) tensors on CPU
    all_pooled = {layer: {} for layer in layers} if layers is not None else {None: {}}
    all_labels = []
    time_dataloader = 0.0
    time_encoder = 0.0

    t_batch_start = time.time()
    for imgs, labs in data_loader:
        t_enc = time.time()
        time_dataloader += t_enc - t_batch_start

        imgs = imgs.to(device, non_blocking=True)

        if layers is None:
            out = model(imgs)
            pooled = _pool_and_normalize(out, model)
            for name, feats in pooled.items():
                all_pooled[None].setdefault(name, []).append(feats.cpu())
        else:
            if forward_layers_fn is not None:
                reps = forward_layers_fn(imgs, layers=set(layers))
            else:
                reps = _extract_layers_with_hooks(model, imgs, layers)
            for layer in layers:
                if layer not in reps:
                    continue
                pooled = _pool_and_normalize(reps[layer], model)
                for name, feats in pooled.items():
                    all_pooled[layer].setdefault(name, []).append(feats.cpu())

        all_labels.append(labs)
        time_encoder += time.time() - t_enc

        t_batch_start = time.time()

    durations = {"dataloader": time_dataloader, "encoder": time_encoder}

    # Concatenate local-rank tensors. Pop as we go so per-batch lists are
    # freed immediately after their cat — a naive dict comprehension keeps
    # ``all_pooled`` alive while ``features_nested`` is built, doubling
    # peak CPU memory (e.g. 57 GB → 114 GB for ViT-B all-blocks, OOM in
    # a 120 GB Slurm allocation).
    labels = torch.cat(all_labels, dim=0)
    all_labels.clear()
    features_nested = {}
    for layer in list(all_pooled.keys()):
        pool_lists = all_pooled.pop(layer)
        pools_done = {}
        for name in list(pool_lists.keys()):
            feat_list = pool_lists.pop(name)
            pools_done[name] = torch.cat(feat_list, dim=0)
            del feat_list
        features_nested[layer] = pools_done

    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    if world_size > 1 and total_size is not None:
        labels = trim_distributed_sampler_padding(concat_all_gather(labels.to(device)), total_size, world_size).cpu()
        # Same pop-as-we-go pattern: replace in-place per (layer, pool) so
        # the pre-gather CPU tensor is freed before the next gather, rather
        # than keeping the entire pre-gather dict alive while the post-gather
        # dict is being built.
        for layer in list(features_nested.keys()):
            pool_dict = features_nested[layer]
            for name in list(pool_dict.keys()):
                feats = pool_dict.pop(name)
                gathered = trim_distributed_sampler_padding(
                    concat_all_gather(feats.to(device)), total_size, world_size
                ).cpu()
                del feats
                pool_dict[name] = gathered

    if multi_layer:
        return (
            {
                layer: {name: (feats, labels) for name, feats in pools.items()}
                for layer, pools in features_nested.items()
            },
            durations,
        )
    # Legacy flat shape for backward compat
    flat = next(iter(features_nested.values()))
    return {name: (feats, labels) for name, feats in flat.items()}, durations


def make_knn_dataloaders(dataset, train_per_class, test_per_class, batch_size, seed=0, num_workers=4, cache=False):
    """Create kNN train/test dataloaders from stratified subsets.

    Parameters
    ----------
    dataset : torch.utils.data.Dataset
        Full dataset with .targets attribute and eval transforms applied.
    train_per_class : int
        Number of kNN training samples per class.
    test_per_class : int
        Number of kNN test (query) samples per class.
    batch_size : int
        Batch size for feature extraction.
    seed : int
        Random seed for stratified sampling.
    num_workers : int
        Number of data loading workers.
    cache : bool
        If True, pre-iterate the DataLoaders once and cache all batches
        in CPU memory (as float16).  Subsequent iterations are instant
        (no disk I/O or transforms).  Default: False.

    Returns
    -------
    train_loader : DataLoader or _CachedLoader
        DataLoader (or cached replay) for kNN training subset.
    test_loader : DataLoader or _CachedLoader
        DataLoader (or cached replay) for kNN test subset.
    train_size : int
        Number of training samples (before DistributedSampler padding).
    test_size : int
        Number of test samples (before DistributedSampler padding).
    """
    train_indices, test_indices = create_stratified_split(dataset, train_per_class, test_per_class, seed=seed)

    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

    loaders = []
    for indices in (train_indices, test_indices):
        subset = torch.utils.data.Subset(dataset, indices)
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
            persistent_workers=not cache and num_workers > 0,
            timeout=300 if num_workers > 0 else 0,
        )
        loaders.append(loader)

    if cache:
        logger.info("Pre-caching kNN batches into CPU memory...")
        cached_loaders = []
        for loader in loaders:
            batches = [(imgs.half(), labels) for imgs, labels in loader]
            cached_loaders.append(_CachedLoader(batches))
        del loaders
        return cached_loaders[0], cached_loaders[1], len(train_indices), len(test_indices)

    return loaders[0], loaders[1], len(train_indices), len(test_indices)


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


def _compute_knn_single_gpu(
    train_features, train_labels, test_features, test_labels, nb_knn, T, num_classes, device, chunk_size=1024
):
    """Single-GPU kNN classification, chunked over test features.

    Building the full ``(test_size, train_size)`` similarity matrix at once is
    infeasible at ImageNet scale (50k × 1.28M × 4 bytes ≈ 256 GB). We process
    test queries in chunks of ``chunk_size`` so the per-step similarity matrix
    is ``(chunk_size, train_size)``. Train features remain resident on GPU.

    With chunk_size=1024 and ViT-B (D=768) on full IN-1k:
      train_features_T:                          ~3.9 GB
      per-chunk similarity (1024 × 1.28M × 4B):  ~5.2 GB
    """
    train_features_T = train_features.T.to(device)
    train_labels_dev = train_labels.to(device)
    test_labels_dev = test_labels.to(device)

    max_k = max(nb_knn)
    n_test = test_features.shape[0]
    correct_top1 = dict.fromkeys(nb_knn, 0.0)
    correct_top5 = dict.fromkeys(nb_knn, 0.0)

    for start in range(0, n_test, chunk_size):
        end = min(start + chunk_size, n_test)
        test_chunk = test_features[start:end].to(device)
        labels_chunk = test_labels_dev[start:end]

        similarity = torch.mm(test_chunk, train_features_T)
        topk_sims, indices = similarity.topk(max_k, largest=True, sorted=True)
        neighbors_labels = train_labels_dev[indices]  # (chunk, max_k)

        chunk_bs = neighbors_labels.shape[0]
        topk_sims_transform = softmax(topk_sims / T, 1)
        matmul = torch.mul(
            one_hot(neighbors_labels, num_classes=num_classes),
            topk_sims_transform.view(chunk_bs, -1, 1),
        )

        for k in nb_knn:
            probas = torch.sum(matmul[:, :k, :], 1)
            _, preds = probas.topk(5, dim=1, largest=True, sorted=True)
            correct_top1[k] += (preds[:, 0] == labels_chunk).float().sum().item()
            correct_top5[k] += (preds == labels_chunk.unsqueeze(1)).any(dim=1).float().sum().item()

    return {
        k: {
            "top1": correct_top1[k] / n_test * 100.0,
            "top5": correct_top5[k] / n_test * 100.0,
        }
        for k in nb_knn
    }


def knn_classify(train_features, train_labels, test_features, test_labels, nb_knn, T, device, chunk_size=1024):
    """Run kNN classification given pre-extracted features.

    Parameters
    ----------
    chunk_size : int
        Test-query chunk size for the single-GPU path. Bounds peak GPU memory
        of the similarity matrix (``chunk_size × train_size × 4B``). Ignored
        in the multi-GPU path (which chunks per-rank instead).

    Returns
    -------
    results : dict[int, dict[str, float]]
        {k: {"top1": float, "top5": float}} with accuracy percentages.
    """
    num_classes = int(train_labels.max().item()) + 1
    world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

    if world_size == 1:
        return _compute_knn_single_gpu(
            train_features,
            train_labels,
            test_features,
            test_labels,
            nb_knn,
            T,
            num_classes,
            device,
            chunk_size=chunk_size,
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
    train_loader,
    test_loader,
    train_size,
    test_size,
    device,
    nb_knn=None,
    temperature=0.07,
    use_bfloat16=True,
    return_features=False,
    classify_chunk_size=1024,
):
    """Run kNN probe using pre-built dataloaders.

    Extracts pre-norm features with multiple pooling types (CLS and/or
    patch_avg), then runs kNN classification for each pool independently.

    Parameters
    ----------
    target_encoder : nn.Module
        Encoder model (will be set to eval mode during probing).
    train_loader : DataLoader
        DataLoader for kNN training (gallery) samples.
    test_loader : DataLoader
        DataLoader for kNN test (query) samples.
    train_size : int
        Original training subset size (before DistributedSampler padding).
    test_size : int
        Original test subset size (before DistributedSampler padding).
    device : torch.device
        Device for inference.
    nb_knn : list[int], optional
        List of k values. Default: [10, 20, 100, 200].
    temperature : float
        Temperature for kNN softmax voting.
    use_bfloat16 : bool
        Whether to use bfloat16 autocast for feature extraction.
    return_features : bool
        If True, return train features as a third element.
    classify_chunk_size : int
        Single-GPU classification chunk size (passed to ``knn_classify``).
        Bounds peak GPU memory of the (chunk × train_size) similarity matrix.

    Returns
    -------
    results : dict[str, dict[int, dict[str, float]]]
        {pool_name: {k: {"top1": float, "top5": float}}} on all ranks.
    durations : dict[str, float]
        Component durations in seconds: "dataloader", "encoder",
        "classify", and "total".
    train_features_dict : dict[str, tuple[Tensor, Tensor]], optional
        Only returned when ``return_features=True``.
        {pool_name: (features, labels)} with L2-normalized features on CPU.
    """
    if nb_knn is None:
        nb_knn = [10, 20, 100, 200]

    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0

    was_training = target_encoder.training
    target_encoder.eval()

    t_total_start = time.time()
    durations = {"dataloader": 0.0, "encoder": 0.0, "classify": 0.0}

    logger.info(f"kNN probe: extracting train features ({train_size} samples)...")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat16):
        train_features_dict, train_dur = extract_features(target_encoder, train_loader, device, total_size=train_size)
        logger.info(f"kNN probe: extracting test features ({test_size} samples)...")
        test_features_dict, test_dur = extract_features(target_encoder, test_loader, device, total_size=test_size)

    durations["dataloader"] = train_dur["dataloader"] + test_dur["dataloader"]
    durations["encoder"] = train_dur["encoder"] + test_dur["encoder"]

    # Run kNN classification for each pool type
    pool_names = sorted(train_features_dict.keys())
    logger.info(f"kNN probe: pool types = {pool_names}")

    t_classify_start = time.time()
    results = {}
    for pool_name in pool_names:
        train_features, train_labels = train_features_dict[pool_name]
        test_features, test_labels = test_features_dict[pool_name]
        logger.info(f"kNN probe [{pool_name}]: train {train_features.shape}, test {test_features.shape}")

        pool_results = knn_classify(
            train_features=train_features,
            train_labels=train_labels,
            test_features=test_features,
            test_labels=test_labels,
            nb_knn=nb_knn,
            T=temperature,
            device=device,
            chunk_size=classify_chunk_size,
        )
        results[pool_name] = pool_results

        # Best over all k values
        best_top1 = max(m["top1"] for m in pool_results.values())
        best_top5 = max(m["top5"] for m in pool_results.values())
        results[pool_name]["best"] = {"top1": best_top1, "top5": best_top5}

        if rank == 0:
            for k, metrics in sorted((k, m) for k, m in pool_results.items() if k != "best"):
                logger.info(
                    f"kNN probe [{pool_name}]: k={k:3d}, top1={metrics['top1']:.2f}%, top5={metrics['top5']:.2f}%"
                )
            logger.info(f"kNN probe [{pool_name}]: best top1={best_top1:.2f}%, best top5={best_top5:.2f}%")

    durations["classify"] = time.time() - t_classify_start
    durations["total"] = time.time() - t_total_start

    logger.info(
        f"kNN probe durations: dataloader={durations['dataloader']:.1f}s, "
        f"encoder={durations['encoder']:.1f}s, classify={durations['classify']:.1f}s, "
        f"total={durations['total']:.1f}s"
    )

    if was_training:
        target_encoder.train()

    if return_features:
        return results, durations, train_features_dict
    return results, durations
