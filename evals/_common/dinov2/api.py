"""
API for loading DINOv2 pretrained models.

DINOv2 models are Vision Transformers trained with self-supervised learning.
The official models are trained on LVD-142M and served through torch.hub. Two
unofficial ImageNet-1k models are also supported: the DINOv2 baselines the
SimDINO authors trained for comparison, released from their repository. Those
are in the SimDINO checkpoint format and carry four register tokens, so they are
loaded through :mod:`evals._common.simdinov2`, which owns that format.

This module also holds the shared architecture builder for the family, since
SimDINOv2's backbone is upstream DINOv2's.

References
----------
- Paper: https://arxiv.org/abs/2304.07193
- Registers paper: https://arxiv.org/abs/2309.16588
- Code: https://github.com/facebookresearch/dinov2
- SimDINO (ImageNet-1k): https://github.com/RobinWu218/SimDINO
"""

import logging
import os
import sys
from functools import partial
from inspect import getsourcefile

import torch
import torch.nn as nn

from ..downloads import download_gdrive_weights

logger = logging.getLogger(__name__)

DINOV2_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(DINOV2_SOURCE_DIR, ".cache")

# The upstream DINOv2 source, fetched and cached by torch.hub. Every model in
# this family -- and the SimDINO family, which reuses the same architecture --
# is an instance of its DinoVisionTransformer.
DINOV2_HUB_REPO = "facebookresearch/dinov2"
DINOV2_HUB_DIR_NAME = "facebookresearch_dinov2_main"

# DINOv2 pretrained model URLs
# https://github.com/facebookresearch/dinov2
_BASE_URL = "https://dl.fbaipublicfiles.com/dinov2"

model_name_to_url = {
    # Official models - LVD-142M pretrained (no registers)
    "dinov2_vits14": f"{_BASE_URL}/dinov2_vits14/dinov2_vits14_pretrain.pth",
    "dinov2_vitb14": f"{_BASE_URL}/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
    "dinov2_vitl14": f"{_BASE_URL}/dinov2_vitl14/dinov2_vitl14_pretrain.pth",
    "dinov2_vitg14": f"{_BASE_URL}/dinov2_vitg14/dinov2_vitg14_pretrain.pth",
    # Official models - LVD-142M pretrained with registers (4 register tokens)
    "dinov2_vits14_reg": f"{_BASE_URL}/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth",
    "dinov2_vitb14_reg": f"{_BASE_URL}/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
    "dinov2_vitl14_reg": f"{_BASE_URL}/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
    "dinov2_vitg14_reg": f"{_BASE_URL}/dinov2_vitg14/dinov2_vitg14_reg4_pretrain.pth",
}

# Unofficial models - ImageNet-1k pretrained. These are the DINOv2 baselines the
# SimDINO authors trained to compare against, released from their repository and
# in their checkpoint format, so they are loaded by the simdinov2 module.
# https://github.com/RobinWu218/SimDINO
model_name_to_gdrive_id = {
    "dinov2_vitb16_in1k": "1QZpUkC_yX2V9rWqHW3qLTFfvD6BUqyN_",
    "dinov2_vitl16_in1k": "1p-cUWNShnZEFBJ_mnw77HnvCFIV0FthN",
}

model_name_to_url.update(
    {name: f"https://drive.google.com/file/d/{file_id}/view" for name, file_id in model_name_to_gdrive_id.items()}
)

# Model weight filenames for caching
model_name_to_weights = {name: f"{name}.pth" for name in model_name_to_gdrive_id}

# Models that require Google Drive download
GDRIVE_MODELS = set(model_name_to_gdrive_id)

# Model configurations
MODEL_CONFIGS = {
    # Official models (patch_size=14)
    "vits14": {
        "embed_dim": 384,
        "depth": 12,
        "num_heads": 6,
        "patch_size": 14,
    },
    "vitb14": {
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "patch_size": 14,
    },
    "vitl14": {
        "embed_dim": 1024,
        "depth": 24,
        "num_heads": 16,
        "patch_size": 14,
    },
    "vitg14": {
        "embed_dim": 1536,
        "depth": 40,
        "num_heads": 24,
        "patch_size": 14,
    },
    # SimDINO ImageNet-1k models (patch_size=16)
    "vitb16_in1k": {
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "patch_size": 16,
    },
    "vitl16_in1k": {
        "embed_dim": 1024,
        "depth": 24,
        "num_heads": 16,
        "patch_size": 16,
    },
}


def ensure_dinov2_source(download=True):
    """
    Make the upstream DINOv2 source importable, fetching it via torch.hub if needed.

    ``torch.hub.list`` downloads and caches the repository without building a
    model, which is all that is wanted here: the SimDINO-family loaders need the
    ``DinoVisionTransformer`` class, not a throwaway set of random weights.

    Parameters
    ----------
    download : bool, default=True
        Whether fetching the repository is permitted. If False and it is not
        already cached, a FileNotFoundError is raised.

    Returns
    -------
    str
        Path to the cached ``facebookresearch/dinov2`` checkout.
    """
    source_dir = os.path.join(torch.hub.get_dir(), DINOV2_HUB_DIR_NAME)

    if not os.path.isdir(source_dir):
        is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
        rank = torch.distributed.get_rank() if is_distributed else 0
        if not download:
            raise FileNotFoundError(
                f"The DINOv2 source is not cached at {source_dir}. Set download=True, or run "
                f"`python -c \"import torch; torch.hub.list('{DINOV2_HUB_REPO}', trust_repo=True)\"` "
                "on a machine with internet access."
            )
        if rank == 0:
            logger.info(f"Fetching the DINOv2 source from {DINOV2_HUB_REPO} into {source_dir}")
            torch.hub.list(DINOV2_HUB_REPO, trust_repo=True)
        if is_distributed:
            torch.distributed.barrier()

    if not os.path.isdir(source_dir):
        raise FileNotFoundError(f"DINOv2 source not found: {source_dir}")

    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    return source_dir


def build_dinov2_vit(
    embed_dim,
    depth,
    num_heads,
    patch_size,
    img_size,
    num_register_tokens=0,
    init_values=1.0e-5,
    interpolate_antialias=False,
    interpolate_offset=0.1,
    download=True,
):
    """
    Build an untrained upstream ``DinoVisionTransformer``.

    Used for the checkpoints that are not served by DINOv2's own torch.hub
    entrypoints -- the SimDINO repository's ImageNet-1k models -- which share
    this architecture but ship only weights.

    Parameters
    ----------
    embed_dim, depth, num_heads, patch_size : int
        Architecture geometry.
    img_size : int
        The resolution the checkpoint was *pretrained* at, not the evaluation
        resolution. It fixes the size of ``pos_embed``, which must match the
        checkpoint exactly; other resolutions are handled at forward time by
        ``interpolate_pos_encoding``, exactly as for the official models.
    num_register_tokens : int, default=0
        Number of register tokens the checkpoint was trained with.
    init_values : float, default=1e-5
        LayerScale init. Only whether it is truthy matters (that decides whether
        the ``ls1``/``ls2`` parameters exist); the value is overwritten on load.
    interpolate_antialias : bool, default=False
    interpolate_offset : float, default=0.1
        Position-embedding interpolation behaviour, which differs between DINOv2
        generations. Inert while evaluating at the pretraining resolution.
    download : bool, default=True
        Whether fetching the DINOv2 source is permitted.

    Returns
    -------
    nn.Module
        An untrained ``DinoVisionTransformer`` with flat (unchunked) blocks,
        matching the layout of the official torch.hub models.
    """
    ensure_dinov2_source(download=download)

    from dinov2.layers import MemEffAttention
    from dinov2.layers import NestedTensorBlock as Block
    from dinov2.models.vision_transformer import DinoVisionTransformer

    return DinoVisionTransformer(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=4,
        init_values=init_values,
        block_fn=partial(Block, attn_class=MemEffAttention),
        ffn_layer="mlp",
        # block_chunks=0 gives a flat blocks ModuleList, as the official hub
        # entrypoints use. Every model in the family then indexes its blocks the
        # same way, which the per-block feature extractors rely on.
        block_chunks=0,
        num_register_tokens=num_register_tokens,
        interpolate_antialias=interpolate_antialias,
        interpolate_offset=interpolate_offset,
    )


class DINOv2Wrapper(nn.Module):
    """
    Wrapper around DINOv2 model for evaluation.

    By default, DINOv2 returns only the CLS token. This wrapper provides
    access to patch tokens for dense prediction tasks.

    Parameters
    ----------
    model : nn.Module
        DINOv2 DinoVisionTransformer model.
    global_pool : bool, default=False
        Whether to use global average pooling (True) or return all patch tokens (False).
    """

    def __init__(self, model, global_pool=False):
        super().__init__()
        self.model = model
        self.global_pool = global_pool

        # Copy attributes from the underlying model
        self.patch_size = model.patch_size
        self.embed_dim = model.embed_dim
        self.num_heads = model.num_heads
        self.num_register_tokens = getattr(model, "num_register_tokens", 0)
        self.num_prefix_tokens = 1 + self.num_register_tokens  # CLS + registers
        # DinoVisionTransformer declares neither of these, and inferring them
        # from timm's attributes finds no registers -- which would leave the
        # register tokens in the patch-average readout. Declare them, in this
        # repo's naming, so the eval-side geometry helpers read them directly.
        self.num_cls_tokens = 1
        self.num_reg_tokens = self.num_register_tokens

    def forward(self, x):
        """
        Forward pass extracting features.

        Parameters
        ----------
        x : torch.Tensor
            Input images of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            If global_pool=True: (B, embed_dim) CLS token or averaged features.
            If global_pool=False: (B, 1 + num_reg + num_patches, embed_dim) all tokens.
        """
        if self.global_pool:
            # DINOv2's default forward returns CLS token
            return self.model(x)
        else:
            # Get intermediate features with patch tokens
            # forward_features returns dict with 'x_norm_clstoken', 'x_norm_regtokens', 'x_norm_patchtokens'
            features = self.model.forward_features(x)

            if isinstance(features, dict):
                # Reconstruct full sequence: [CLS | registers | patches]
                cls_token = features["x_norm_clstoken"]
                if cls_token.dim() == 2:
                    cls_token = cls_token.unsqueeze(1)  # (B, D) -> (B, 1, D)

                patch_tokens = features["x_norm_patchtokens"]

                if self.num_register_tokens > 0 and "x_norm_regtokens" in features:
                    reg_tokens = features["x_norm_regtokens"]
                    return torch.cat([cls_token, reg_tokens, patch_tokens], dim=1)
                else:
                    return torch.cat([cls_token, patch_tokens], dim=1)
            else:
                # Fallback: features already tensor [B, 1 + num_reg + num_patches, D]
                return features

    def forward_features(self, x):
        """Alias for forward() for compatibility with timm-style models."""
        return self.forward(x)


def load_pretrained_model(
    model_name,
    pretrained_dir=None,
    download=True,
    drop_path=0.0,
    global_pool=False,
    img_size=224,
    device=None,
):
    """
    Load a pretrained DINOv2 vision model.

    Parameters
    ----------
    model_name : str
        One of the keys in model_name_to_url, or shorthand like 'vits14', 'vitl14_reg'.
    pretrained_dir : str, optional
        Not used for DINOv2 (weights managed by torch.hub).
    download : bool, default=True
        Whether to download weights if not present.
    drop_path : float, default=0.0
        Drop path rate. Note: DINOv2 models don't support changing drop_path after loading,
        this parameter is accepted for API compatibility but not applied.
    global_pool : bool, default=False
        Whether to use global average pooling / CLS token (True) or return patch tokens (False).
    img_size : int, default=224
        Input image size. DINOv2 supports variable sizes via position embedding interpolation.
    device : torch.device or str, optional
        Device to load model on.

    Returns
    -------
    model : nn.Module
        DINOv2Wrapper with loaded weights.
    config : dict
        Model configuration info.

    Notes
    -----
    DINOv2 models use learned position embeddings with bicubic interpolation
    for variable image sizes. The models were trained at 518x518 but work
    well at other resolutions.
    """
    if drop_path != 0.0:
        raise ValueError(f"dinov2 pretrained models only support drop_path = 0.0, but {drop_path} was requested")

    original_model_name = model_name

    # Normalize model name
    model_name = model_name.lower()

    # Handle shorthand names
    name_mapping = {
        # Without registers (official LVD-142M)
        "vits14": "dinov2_vits14",
        "vitb14": "dinov2_vitb14",
        "vitl14": "dinov2_vitl14",
        "vitg14": "dinov2_vitg14",
        "vits": "dinov2_vits14",
        "vitb": "dinov2_vitb14",
        "vitl": "dinov2_vitl14",
        "vitg": "dinov2_vitg14",
        "small": "dinov2_vits14",
        "base": "dinov2_vitb14",
        "large": "dinov2_vitl14",
        "giant": "dinov2_vitg14",
        # With registers (official LVD-142M)
        "vits14_reg": "dinov2_vits14_reg",
        "vitb14_reg": "dinov2_vitb14_reg",
        "vitl14_reg": "dinov2_vitl14_reg",
        "vitg14_reg": "dinov2_vitg14_reg",
        "vits_reg": "dinov2_vits14_reg",
        "vitb_reg": "dinov2_vitb14_reg",
        "vitl_reg": "dinov2_vitl14_reg",
        "vitg_reg": "dinov2_vitg14_reg",
        "small_reg": "dinov2_vits14_reg",
        "base_reg": "dinov2_vitb14_reg",
        "large_reg": "dinov2_vitl14_reg",
        "giant_reg": "dinov2_vitg14_reg",
        # ImageNet-1k pretrained (SimDINO, patch_size=16)
        "vitb16_in1k": "dinov2_vitb16_in1k",
        "vitl16_in1k": "dinov2_vitl16_in1k",
        "vitb_in1k": "dinov2_vitb16_in1k",
        "vitl_in1k": "dinov2_vitl16_in1k",
        "base_in1k": "dinov2_vitb16_in1k",
        "large_in1k": "dinov2_vitl16_in1k",
    }

    if model_name in name_mapping:
        model_name = name_mapping[model_name]
    elif not model_name.startswith("dinov2_"):
        model_name = "dinov2_" + model_name

    if model_name not in model_name_to_url:
        raise ValueError(
            f"Unrecognized DINOv2 model '{original_model_name}'. "
            f"Available models are: {list(model_name_to_url.keys())}."
        )

    # Determine model config
    has_registers = model_name.endswith("_reg")
    base_name = model_name.replace("dinov2_", "").replace("_reg", "")
    model_config = MODEL_CONFIGS[base_name]
    patch_size = model_config["patch_size"]

    print(f"Loading DINOv2 model '{model_name}', with global_pool={global_pool}")

    # In distributed training, rank 0 downloads first, then others load from cache
    is_distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0
    if is_distributed and rank > 0:
        # Wait for rank 0 to finish downloading
        torch.distributed.barrier()

    # Check if this is a Google Drive model (SimDINO ImageNet-1k)
    is_gdrive_model = model_name in GDRIVE_MODELS

    if is_gdrive_model:
        # These are the SimDINO repository's own DINOv2 baselines, so they are
        # in the SimDINO checkpoint format (an EMA `teacher` with `backbone.`
        # keys and chunked blocks) rather than the official pretrain format.
        # Imported here rather than at module level because the simdinov2 module
        # imports this one for the shared architecture builder.
        from ..simdinov2.api import SIMDINO_REPO_ARCH, load_simdino_repo_checkpoint

        cache_dir = pretrained_dir if pretrained_dir else DEFAULT_CACHE
        weights_path = os.path.join(cache_dir, model_name_to_weights[model_name])
        download_gdrive_weights(
            model_name_to_gdrive_id[model_name],
            weights_path,
            download=download,
            description=model_name,
        )

        model = load_simdino_repo_checkpoint(
            weights_path,
            model_config,
            model_name=model_name,
            download=download,
        )
        # Trained in the SimDINO repo, whose default config gives every model
        # four register tokens -- including these DINOv2 baselines.
        num_reg_tokens = SIMDINO_REPO_ARCH["num_register_tokens"]
        dataset_name = "ImageNet-1k"
    else:
        # Load official model via PyTorch Hub
        try:
            model = torch.hub.load(
                "facebookresearch/dinov2",
                model_name,
                trust_repo=True,
            )
        except Exception as e:
            if not download:
                raise FileNotFoundError(
                    f"Could not load DINOv2 model '{model_name}'. Set download=True to download from PyTorch Hub."
                ) from e
            raise RuntimeError(f"Failed to load DINOv2 model '{model_name}' from PyTorch Hub: {e}") from e

        num_reg_tokens = 4 if has_registers else 0
        dataset_name = "LVD-142M"

    # Signal to other ranks that download is complete
    if is_distributed and rank == 0:
        torch.distributed.barrier()

    # Set model to eval mode
    model.eval()

    # Wrap the model for evaluation
    model = DINOv2Wrapper(model, global_pool=global_pool)

    # Calculate grid size for the image
    grid_size = (img_size // patch_size, img_size // patch_size)

    # Store metadata on model
    model.grid_size = grid_size

    config = {
        "model_name": model_name,
        "patch_size": patch_size,
        "cls_tokens": 1,
        "reg_tokens": num_reg_tokens,
        "use_rope": False,
        "use_layer_scale": True,  # DINOv2 uses layer scale
        "dataset_name": dataset_name,
    }

    if device is not None:
        model = model.to(device)

    logger.info(f"Loaded DINOv2 model '{model_name}'")

    return model, config
