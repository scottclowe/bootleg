"""
API for loading DINOv2 pretrained models.

DINOv2 models are Vision Transformers trained with self-supervised learning
on the LVD-142M dataset. Models are loaded via PyTorch Hub from the official
Facebook Research repository.

References
----------
- Paper: https://arxiv.org/abs/2304.07193
- Registers paper: https://arxiv.org/abs/2309.16588
- Code: https://github.com/facebookresearch/dinov2
"""

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# DINOv2 pretrained model URLs
# https://github.com/facebookresearch/dinov2
_BASE_URL = "https://dl.fbaipublicfiles.com/dinov2"

model_name_to_url = {
    # Standard models (no registers)
    "dinov2_vits14": f"{_BASE_URL}/dinov2_vits14/dinov2_vits14_pretrain.pth",
    "dinov2_vitb14": f"{_BASE_URL}/dinov2_vitb14/dinov2_vitb14_pretrain.pth",
    "dinov2_vitl14": f"{_BASE_URL}/dinov2_vitl14/dinov2_vitl14_pretrain.pth",
    "dinov2_vitg14": f"{_BASE_URL}/dinov2_vitg14/dinov2_vitg14_pretrain.pth",
    # Models with registers (4 register tokens)
    "dinov2_vits14_reg": f"{_BASE_URL}/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth",
    "dinov2_vitb14_reg": f"{_BASE_URL}/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth",
    "dinov2_vitl14_reg": f"{_BASE_URL}/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth",
    "dinov2_vitg14_reg": f"{_BASE_URL}/dinov2_vitg14/dinov2_vitg14_reg4_pretrain.pth",
}

# Model configurations
MODEL_CONFIGS = {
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
}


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
            If global_pool=False: (B, num_patches, embed_dim) patch tokens.
        """
        if self.global_pool:
            # DINOv2's default forward returns CLS token
            return self.model(x)
        else:
            # Get intermediate features with patch tokens
            # forward_features returns dict with 'x_norm_clstoken', 'x_norm_regtokens', 'x_norm_patchtokens'
            features = self.model.forward_features(x)

            if isinstance(features, dict):
                # New DINOv2 API returns a dict
                return features["x_norm_patchtokens"]
            else:
                # Fallback: features is tensor [B, 1 + num_reg + num_patches, D]
                # Skip CLS and register tokens
                num_prefix = 1 + self.num_register_tokens
                return features[:, num_prefix:]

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
    original_model_name = model_name

    # Normalize model name
    model_name = model_name.lower()

    # Handle shorthand names
    name_mapping = {
        # Without registers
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
        # With registers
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

    # Load model via PyTorch Hub
    try:
        model = torch.hub.load(
            "facebookresearch/dinov2",
            model_name,
            trust_repo=True,
        )
    except Exception as e:
        if not download:
            raise FileNotFoundError(
                f"Could not load DINOv2 model '{model_name}'. " "Set download=True to download from PyTorch Hub."
            ) from e
        raise RuntimeError(f"Failed to load DINOv2 model '{model_name}' from PyTorch Hub: {e}") from e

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
        "reg_tokens": 4 if has_registers else 0,
        "use_rope": False,
        "use_layer_scale": True,  # DINOv2 uses layer scale
        "dataset_name": "LVD-142M",
    }

    if device is not None:
        model = model.to(device)

    logger.info(f"Loaded DINOv2 model '{model_name}'")

    return model, config
