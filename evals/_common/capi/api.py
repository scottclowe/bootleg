"""
API for loading CaPI (Cluster and Predict latent patches) pretrained models.

CaPI models use a custom ViT architecture with RoPE positional embeddings
and register tokens.

References
----------
- Paper: https://arxiv.org/abs/2502.08769
- Code: https://github.com/facebookresearch/capi
"""

import logging
import os
import urllib.request
from inspect import getsourcefile

import torch
import torch.nn as nn

from . import models

logger = logging.getLogger(__name__)

# CaPI pretrained model URLs
# https://github.com/facebookresearch/capi
model_name_to_url = {
    "capi_vitl14_in1k": "https://dl.fbaipublicfiles.com/capi/capi_vitl14_in1k.pth",
    "capi_vitl14_in22k": "https://dl.fbaipublicfiles.com/capi/capi_vitl14_i22k.pth",
    "capi_vitl14_lvd": "https://dl.fbaipublicfiles.com/capi/capi_vitl14_lvd.pth",
    "capi_vitl14_p205": "https://dl.fbaipublicfiles.com/capi/capi_vitl14_p205.pth",
}
model_name_to_weights = {k: v.split("/")[-1] for k, v in model_name_to_url.items()}

# Model configurations
MODEL_CONFIGS = {
    "vitl14": {
        "embed_dim": 1024,
        "depth": 24,
        "num_heads": 16,
        "patch_size": 14,
        "n_registers": 16,
    },
}

CAPI_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(CAPI_SOURCE_DIR, ".cache")


class CAPIEncoderWrapper(nn.Module):
    """
    Wrapper around CaPI EncoderDecoder model for evaluation.

    Extracts encoder features compatible with standard ViT evaluation pipelines.
    Returns spatial features after removing register tokens.

    Parameters
    ----------
    model : nn.Module
        CaPI EncoderDecoder model.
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
        self.n_registers = model.n_registers
        self.num_prefix_tokens = model.n_registers  # No CLS token, only registers
        # Spelled out in this repo's naming too, so the eval-side geometry
        # helpers don't have to infer a CLS token CaPI doesn't have.
        self.num_cls_tokens = 0
        self.num_reg_tokens = model.n_registers
        # Attention is inside residual1.fn in our implementation
        self.num_heads = model.encoder.blocks[0].residual1.fn.num_heads

        # Final norm, aliased but deliberately NOT registered as a submodule, so the state dict (and every saved
        # checkpoint) is unchanged. ``encoder.norm = nn.Identity()`` -- what every eval's ``remove_final_norm`` does --
        # then registers the Identity under this name and shadows the alias, and ``forward`` honours it.
        object.__setattr__(self, "norm", model.enc_norm)

    def forward(self, x):
        """
        Forward pass extracting encoder features.

        Parameters
        ----------
        x : torch.Tensor
            Input images of shape (B, C, H, W).

        Returns
        -------
        torch.Tensor
            If global_pool=True: (B, embed_dim) averaged features.
            If global_pool=False: (B, num_reg + num_patches, embed_dim) all tokens.
        """
        # Skip the 12-layer decoder — it's only needed for CaPI's training
        # objective, not for feature extraction.
        # EncoderDecoder.forward applies ``enc_norm`` internally; run its encoder path directly so ``self.norm`` (the
        # same module unless the final norm was removed) is the one applied.
        m = self.model
        tokens, coords, _ = m.prepare_tokens_and_drop(x, None)
        enc_out = m.encoder(tokens, coords=coords, return_layers={m.out_layer})[m.out_layer]
        enc_out = self.norm(enc_out)
        B, _, H, W = x.shape
        registers = enc_out[:, : m.num_prefix_tokens]
        feature_map = enc_out[:, m.num_prefix_tokens :].reshape(B, H // m.patch_size, W // m.patch_size, m.embed_dim)

        if self.global_pool:
            # Mean-pool encoder patch features
            B, H, W, D = feature_map.shape
            return feature_map.reshape(B, H * W, D).mean(dim=1)
        else:
            # Return full sequence: [registers | patches]
            # Note: CaPI has NO CLS token (cls_tokens=0), only 16 registers
            B, H, W, D = feature_map.shape
            patch_tokens = feature_map.reshape(B, H * W, D)
            return torch.cat([registers, patch_tokens], dim=1)

    def forward_features(self, x):
        """Alias for forward() for compatibility with timm-style models."""
        return self.forward(x)


def load_pretrained_model(
    model_name,
    pretrained_dir=DEFAULT_CACHE,
    download=True,
    drop_path=0.0,
    global_pool=False,
    img_size=224,
    device=None,
):
    """
    Load a pretrained CaPI vision model.

    Parameters
    ----------
    model_name : str
        One of the keys in model_name_to_url, or shorthand like 'vitl14_in1k'.
    pretrained_dir : str, optional
        Directory to cache downloaded weights.
    download : bool, default=True
        Whether to download weights if not present.
    drop_path : float, default=0.0
        Drop path rate. Note: CaPI models use drop_path=0 for inference,
        this parameter is accepted for API compatibility but not applied.
    global_pool : bool, default=False
        Whether to use global average pooling (True) or return patch tokens (False).
    img_size : int, default=224
        Input image size. CaPI models are trained at 224x224.
    device : torch.device or str, optional
        Device to load model on.

    Returns
    -------
    model : nn.Module
        CAPIEncoderWrapper with loaded weights.
    config : dict
        Model configuration info.

    Notes
    -----
    CaPI models use RoPE (Rotary Position Embeddings) which handle variable
    image sizes naturally, so no position embedding interpolation is needed.
    However, models are trained at 224x224 and may perform differently at
    other resolutions.
    """
    original_model_name = model_name

    # Normalize model name
    model_name = model_name.lower()

    # Handle shorthand names
    name_mapping = {
        "vitl14_in1k": "capi_vitl14_in1k",
        "vitl14_in22k": "capi_vitl14_in22k",
        "vitl14_lvd": "capi_vitl14_lvd",
        "vitl14_p205": "capi_vitl14_p205",
        "vitl_in1k": "capi_vitl14_in1k",
        "vitl_in22k": "capi_vitl14_in22k",
        "vitl_lvd": "capi_vitl14_lvd",
        "vitl_p205": "capi_vitl14_p205",
        "in1k": "capi_vitl14_in1k",
        "in22k": "capi_vitl14_in22k",
        "lvd": "capi_vitl14_lvd",
        "p205": "capi_vitl14_p205",
        "places205": "capi_vitl14_p205",
    }

    if model_name in name_mapping:
        model_name = name_mapping[model_name]
    elif not model_name.startswith("capi_"):
        model_name = "capi_" + model_name

    if model_name not in model_name_to_url:
        raise ValueError(
            f"Unrecognized CaPI model '{original_model_name}'. "
            f"Available models are: {list(model_name_to_url.keys())}."
        )

    # Get model config
    model_config = MODEL_CONFIGS["vitl14"]
    patch_size = model_config["patch_size"]

    print(f"Loading CaPI model '{model_name}', with global_pool={global_pool}")

    # In distributed training, rank 0 downloads first, then others load from cache
    is_distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0

    # Create model
    model = models.create_vitl14_model()

    # Download weights if needed
    weight_path = os.path.join(pretrained_dir, model_name_to_weights[model_name])

    if not os.path.isfile(weight_path) and download:
        if rank == 0:
            print(f"Downloading weights from\n\t{model_name_to_url[model_name]}\n\tto {weight_path}")
            os.makedirs(pretrained_dir, exist_ok=True)
            urllib.request.urlretrieve(model_name_to_url[model_name], weight_path)
        # Synchronize: other ranks wait for rank 0 to finish downloading
        if is_distributed:
            torch.distributed.barrier()

    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    print(f"=> loading checkpoint '{weight_path}'")
    checkpoint = torch.load(weight_path, weights_only=True, map_location="cpu")

    # Remove 'backbone.' prefix from state dict keys (CaPI training wrapper adds this)
    # Also filter out training head weights which aren't needed for evaluation
    IGNORED_KEYS = {"head.last_layer.weight_g", "head.last_layer.weight_v"}
    state_dict = {}
    for key, value in checkpoint.items():
        if key.startswith("backbone."):
            state_dict[key[9:]] = value  # Remove 'backbone.' prefix
        elif key not in IGNORED_KEYS:
            state_dict[key] = value

    # Load weights with strict=True to catch any real errors
    model.load_state_dict(state_dict, strict=True)

    print(f"=> loaded pretrained CaPI model '{model_name}'")

    # Set model to eval mode
    model.eval()

    # Wrap the model for evaluation
    model = CAPIEncoderWrapper(model, global_pool=global_pool)

    # Free decoder parameters — they're only needed for CaPI's training
    # objective, not for feature extraction. This saves ~300MB of VRAM.
    del model.model.decoder
    del model.model.dec_norm
    del model.model.mask_token

    # Calculate grid size for the image
    grid_size = (img_size // patch_size, img_size // patch_size)

    # Store metadata on model
    model.grid_size = grid_size

    config = {
        "model_name": model_name,
        "patch_size": patch_size,
        "cls_tokens": 0,  # CaPI uses registers, not CLS token
        "reg_tokens": model_config["n_registers"],
        "use_rope": True,
        "use_layer_scale": False,
        "dataset_name": _get_dataset_name(model_name),
    }

    if device is not None:
        model = model.to(device)

    logger.info(f"Loaded CaPI model '{model_name}'")

    return model, config


def _get_dataset_name(model_name):
    """Get the pretraining dataset name from model name."""
    if "in1k" in model_name:
        return "ImageNet-1k"
    elif "in22k" in model_name or "i22k" in model_name:
        return "ImageNet-22k"
    elif "lvd" in model_name:
        return "LVD-142M"
    elif "p205" in model_name:
        return "Places205"
    return "Unknown"
