"""
Multi-layer feature extraction utilities for OOD detection.

Supports extracting features from multiple hidden layers of vision transformers
for comparing OOD detection across network depth.
"""

import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from tqdm import tqdm

from src.utils.distributed import concat_all_gather, trim_distributed_sampler_padding

logger = logging.getLogger(__name__)


def get_layer_names_for_model(
    encoder: nn.Module,
    selection: str = "quartiles",
    num_blocks: Optional[int] = None,
) -> List[str]:
    """
    Get layer names for feature extraction based on selection strategy.

    Parameters
    ----------
    encoder : nn.Module
        Vision transformer encoder.
    selection : str, default="quartiles"
        Selection strategy:
        - "quartiles": Layers at 25%, 50%, 75%, 100% depth + final norm
        - "all": Tokenizer output + all block outputs + final
        - "final_only": Only final normalized output
        - Explicit list like ["block2.out", "block5.out", "final"]
    num_blocks : int, optional
        Number of blocks in encoder. If None, inferred from encoder.

    Returns
    -------
    list of str
        Layer names for extraction, e.g., ["block2.out", "block5.out", "final"]
    """
    if isinstance(selection, list):
        return selection

    # Infer number of blocks
    if num_blocks is None:
        # _find_blocks also resolves CAPI, whose trunk is at .model.encoder.blocks
        # (without it CAPI's 24 blocks fall back to the 12-block default below).
        from src.knn import _find_blocks

        blocks = _find_blocks(encoder)
        if blocks is not None:
            # Detect layout from first element. Flat (ModuleList or Sequential
            # of Blocks — timm/MAE/data2vec) just uses len(blocks). DINOv2
            # wraps in ModuleList[ModuleList[Block]] — sum chunk lengths.
            try:
                first = blocks[0]
            except (IndexError, TypeError):
                first = None
            if isinstance(first, (nn.ModuleList, nn.Sequential)):
                num_blocks = sum(len(chunk) for chunk in blocks)
            else:
                num_blocks = len(blocks)
        else:
            num_blocks = 12  # Default fallback for ViT-B
        logger.info(f"Inferred {num_blocks} blocks in encoder")

    if selection == "final_only":
        return ["final"]
    elif selection == "all":
        # "tokenize.out" is the post-pos-embed, post-prefix-token-concat
        # representation that feeds into block 0 — the rawest tokenized
        # input. Wrappers without forward_layers (DINOv2/CaPI/Franca) won't
        # emit it; downstream callers must skip missing layers.
        return ["tokenize.out"] + [f"block{i}.out" for i in range(num_blocks)] + ["final"]
    elif selection == "quartiles":
        # Select layers at 25%, 50%, 75%, 100% of depth
        # For ViT-B/12: blocks 2, 5, 8, 11 (0-indexed: 3, 6, 9, 12)
        # For ViT-L/24: blocks 5, 11, 17, 23
        indices = [
            int(0.25 * num_blocks) - 1,
            int(0.50 * num_blocks) - 1,
            int(0.75 * num_blocks) - 1,
            num_blocks - 1,
        ]
        # Remove duplicates and ensure valid indices
        indices = sorted({max(0, i) for i in indices})
        layers = [f"block{i}.out" for i in indices] + ["final"]
        return layers
    else:
        raise ValueError(f"Unknown selection strategy: {selection}")


def extract_features_single_layer(
    encoder: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    max_samples: Optional[int] = None,
    show_progress: bool = True,
    world_size: int = 1,
    rank: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract final-layer features from encoder.

    Parameters
    ----------
    encoder : nn.Module
        Vision transformer encoder.
    dataloader : torch.utils.data.DataLoader
        Data loader for images (should use DistributedSampler for DDP).
    device : torch.device
        Device to use.
    amp_dtype : torch.dtype, optional
        Mixed precision dtype.
    max_samples : int, optional
        Maximum number of samples to extract. If None, extract all.
    show_progress : bool, default=True
        Whether to show progress bar.
    world_size : int, default=1
        Number of distributed processes.
    rank : int, default=0
        Rank of current process.

    Returns
    -------
    features : torch.Tensor
        Features of shape (N, D). Gathered from all ranks if world_size > 1.
    labels : torch.Tensor
        Labels of shape (N,). Gathered from all ranks if world_size > 1.
    """
    encoder.eval()
    use_amp = amp_dtype is not None

    # Dataset length is used to locate DistributedSampler padding, which only
    # ever appears in the final batch. It must stay the *true* dataset size:
    # the max_samples cap is a caller-side subsample, not padding, and folding
    # it in here makes trim_distributed_sampler_padding reject any cap that is
    # not a multiple of the batch size.
    dataset_length = len(dataloader.dataset)
    sample_cap = dataset_length if max_samples is None else min(dataset_length, max_samples)

    all_features = []
    all_labels = []
    running_total_samples = 0
    kept_samples = 0

    iterator = tqdm(dataloader, desc="Extracting features", disable=(rank != 0 or not show_progress))

    with torch.no_grad():
        for batch in iterator:
            imgs, labels = batch[0], batch[1]

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                # Handle different encoder types
                encoder_kwargs = {}
                if hasattr(encoder, "reg_tokens") or (
                    hasattr(encoder, "module") and hasattr(encoder.module, "reg_tokens")
                ):
                    encoder_kwargs["remove_reg_tokens"] = False

                features = encoder(imgs, **encoder_kwargs)

                # Handle different output formats
                if isinstance(features, dict):
                    # I-JEPA style with forward_layers
                    features = features.get("final", list(features.values())[-1])

                # Global pool or use CLS token
                if features.dim() == 3:
                    # (B, num_tokens, D) -> take CLS or mean pool
                    num_prefix = getattr(encoder, "num_prefix_tokens", 0)
                    if num_prefix == 0:
                        num_prefix = getattr(encoder, "num_cls_tokens", 0)
                        num_prefix += getattr(encoder, "num_reg_tokens", 0)

                    if num_prefix > 0:
                        # Use CLS token
                        features = features[:, 0]
                    else:
                        # Mean pool patch tokens
                        features = features.mean(dim=1)

            # Gather from all ranks if distributed
            if world_size > 1:
                all_feats = concat_all_gather(features)
                all_labs = concat_all_gather(labels)
            else:
                all_feats = features
                all_labs = labels

            # Drop DistributedSampler padding (lives at interior positions for
            # the last batch when total_pad > 0; see trim_distributed_sampler_padding).
            real_samples = min(len(all_labs), dataset_length - running_total_samples)
            all_feats = trim_distributed_sampler_padding(all_feats, real_samples, world_size)
            all_labs = trim_distributed_sampler_padding(all_labs, real_samples, world_size)
            running_total_samples += real_samples

            # Apply the max_samples cap by plain head-truncation: every row here
            # is real, we just want fewer of them.
            if kept_samples + all_feats.size(0) > sample_cap:
                keep_n = sample_cap - kept_samples
                all_feats = all_feats[:keep_n]
                all_labs = all_labs[:keep_n]
            kept_samples += all_feats.size(0)

            all_features.append(all_feats.cpu())
            all_labels.append(all_labs.cpu())

            if kept_samples >= sample_cap or running_total_samples >= dataset_length:
                break

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)

    return features, labels


def extract_features_multilayer(
    encoder: nn.Module,
    dataloader: torch.utils.data.DataLoader,
    layers: List[str],
    device: torch.device,
    amp_dtype: Optional[torch.dtype] = None,
    max_samples: Optional[int] = None,
    show_progress: bool = True,
    world_size: int = 1,
    rank: int = 0,
) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Extract features from multiple hidden layers of encoder.

    Parameters
    ----------
    encoder : nn.Module
        Vision transformer encoder with forward_layers() method.
    dataloader : torch.utils.data.DataLoader
        Data loader for images (should use DistributedSampler for DDP).
    layers : list of str
        Layer names to extract, e.g., ["block2.out", "block5.out", "final"].
    device : torch.device
        Device to use.
    amp_dtype : torch.dtype, optional
        Mixed precision dtype.
    max_samples : int, optional
        Maximum number of samples to extract. If None, extract all.
    show_progress : bool, default=True
        Whether to show progress bar.
    world_size : int, default=1
        Number of distributed processes.
    rank : int, default=0
        Rank of current process.

    Returns
    -------
    dict
        Mapping from layer name to (features, labels) tuple.
        features: torch.Tensor of shape (N, D). Gathered from all ranks if world_size > 1.
        labels: torch.Tensor of shape (N,). Gathered from all ranks if world_size > 1.
    """
    encoder.eval()
    use_amp = amp_dtype is not None

    # True dataset size for padding detection; the cap is applied separately.
    # See the note in extract_features_single_layer.
    dataset_length = len(dataloader.dataset)
    sample_cap = dataset_length if max_samples is None else min(dataset_length, max_samples)

    # Check if encoder supports forward_layers
    has_forward_layers = hasattr(encoder, "forward_layers")
    if not has_forward_layers:
        # Check wrapped models
        if hasattr(encoder, "model") and hasattr(encoder.model, "forward_layers"):
            has_forward_layers = True
            forward_layers_fn = encoder.model.forward_layers
        else:
            logger.warning("Encoder does not have forward_layers(), using hooks instead")
    else:
        forward_layers_fn = encoder.forward_layers

    # Initialize storage
    layer_features = {layer: [] for layer in layers}
    all_labels = []
    running_total_samples = 0
    kept_samples = 0

    iterator = tqdm(dataloader, desc="Extracting multi-layer features", disable=(rank != 0 or not show_progress))

    with torch.no_grad():
        for batch in iterator:
            imgs, labels = batch[0], batch[1]

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                if has_forward_layers:
                    # Use forward_layers for efficient multi-layer extraction
                    reps = forward_layers_fn(imgs, layers=set(layers))

                    for layer in layers:
                        if layer in reps:
                            feat = reps[layer]
                            # Handle token dimension
                            if feat.dim() == 3:
                                # Use CLS token or mean pool
                                num_prefix = getattr(encoder, "num_prefix_tokens", 0)
                                if num_prefix == 0:
                                    num_prefix = getattr(encoder, "num_cls_tokens", 0)
                                    num_prefix += getattr(encoder, "num_reg_tokens", 0)

                                if num_prefix > 0:
                                    feat = feat[:, 0]  # CLS token
                                else:
                                    feat = feat.mean(dim=1)

                            # Gather from all ranks if distributed
                            if world_size > 1:
                                feat = concat_all_gather(feat)

                            layer_features[layer].append(feat.cpu())
                else:
                    # Fallback: use hooks for models without forward_layers
                    features_dict = _extract_with_hooks(encoder, imgs, layers)
                    for layer, feat in features_dict.items():
                        # Gather from all ranks if distributed
                        if world_size > 1:
                            feat = concat_all_gather(feat)
                        layer_features[layer].append(feat.cpu())

            # Gather labels from all ranks
            if world_size > 1:
                all_labs = concat_all_gather(labels)
            else:
                all_labs = labels

            # Drop DistributedSampler padding from this batch's contributions.
            real_samples = min(len(all_labs), dataset_length - running_total_samples)
            running_total_samples += real_samples

            # Head-truncation applies the max_samples cap; see the note in
            # extract_features_single_layer.
            all_labs = trim_distributed_sampler_padding(all_labs, real_samples, world_size)
            keep_n = min(all_labs.size(0), sample_cap - kept_samples)
            for layer in layers:
                if layer_features[layer]:
                    layer_features[layer][-1] = trim_distributed_sampler_padding(
                        layer_features[layer][-1], real_samples, world_size
                    )[:keep_n]

            all_labels.append(all_labs[:keep_n].cpu())
            kept_samples += keep_n

            if kept_samples >= sample_cap or running_total_samples >= dataset_length:
                break

    # Concatenate all batches
    labels = torch.cat(all_labels, dim=0)

    results = {}
    for layer in layers:
        if layer_features[layer]:
            feat = torch.cat(layer_features[layer], dim=0)
            results[layer] = (feat, labels)
        else:
            logger.warning(f"No features extracted for layer '{layer}'")

    return results


def _extract_with_hooks(
    encoder: nn.Module,
    imgs: torch.Tensor,
    layers: List[str],
) -> Dict[str, torch.Tensor]:
    """
    Extract features using forward hooks for models without forward_layers().

    Parameters
    ----------
    encoder : nn.Module
        Vision transformer encoder.
    imgs : torch.Tensor
        Input images.
    layers : list of str
        Layer names to extract.

    Returns
    -------
    dict
        Mapping from layer name to features tensor.
    """
    features = {}
    hooks = []

    def get_hook(name):
        def hook(module, input, output):
            if isinstance(output, tuple):
                output = output[0]
            if output.dim() == 3:
                # Use CLS token
                features[name] = output[:, 0]
            else:
                features[name] = output

        return hook

    # Register hooks based on layer names
    for layer in layers:
        if layer == "final":
            # Hook on final norm
            if hasattr(encoder, "norm"):
                hooks.append(encoder.norm.register_forward_hook(get_hook(layer)))
            elif hasattr(encoder, "model") and hasattr(encoder.model, "norm"):
                hooks.append(encoder.model.norm.register_forward_hook(get_hook(layer)))
        elif layer.startswith("block"):
            # Parse block index
            parts = layer.split(".")
            block_idx = int(parts[0].replace("block", ""))
            blocks = None
            if hasattr(encoder, "blocks"):
                blocks = encoder.blocks
            elif hasattr(encoder, "model") and hasattr(encoder.model, "blocks"):
                blocks = encoder.model.blocks
            if blocks is None:
                continue
            # Detect layout from the first element. Flat layouts (ModuleList
            # or Sequential of Blocks — timm/MAE/data2vec) index directly.
            # DINOv2 wraps blocks in ModuleList[ModuleList[Block]].
            try:
                first = blocks[0]
            except (IndexError, TypeError):
                continue
            is_nested = isinstance(first, (nn.ModuleList, nn.Sequential))
            if not is_nested:
                if 0 <= block_idx < len(blocks):
                    hooks.append(blocks[block_idx].register_forward_hook(get_hook(layer)))
            else:
                flat_idx = 0
                done = False
                for chunk in blocks:
                    for block in chunk:
                        if flat_idx == block_idx:
                            hooks.append(block.register_forward_hook(get_hook(layer)))
                            done = True
                            break
                        flat_idx += 1
                    if done:
                        break

    try:
        # Forward pass
        _ = encoder(imgs)
    finally:
        # Remove hooks
        for hook in hooks:
            hook.remove()

    return features
