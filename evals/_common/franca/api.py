"""
API for loading Franca pretrained models.

Franca models are Vision Transformers trained with DINOv2 + CyclicMask,
a self-supervised learning method using cyclic masking for improved
spatial understanding.

References
----------
- Paper: https://arxiv.org/abs/2507.14137
- Code: https://github.com/valeoai/Franca
"""

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Franca pretrained model names and their torch.hub entry points
# Format: "model_name": {"hub_name": ..., "weights": ..., "dataset": ...}
model_name_to_url = {
    # ImageNet-21K pretrained
    "franca_vitb14": "torch.hub:valeoai/Franca:franca_vitb14:IN21K",
    "franca_vitl14": "torch.hub:valeoai/Franca:franca_vitl14:IN21K",
    "franca_vitg14": "torch.hub:valeoai/Franca:franca_vitg14:IN21K",
    # LAION-600M pretrained (vitl14, vitg14 only)
    "franca_vitl14_laion": "torch.hub:valeoai/Franca:franca_vitl14:LAION",
    "franca_vitg14_laion": "torch.hub:valeoai/Franca:franca_vitg14:LAION",
    # DINOv2 baseline models (for comparison)
    "franca_vitb14_dinov2": "torch.hub:valeoai/Franca:franca_vitb14:DINOV2_IN21K",
    "franca_vitl14_dinov2": "torch.hub:valeoai/Franca:franca_vitl14:DINOV2_IN21K",
    "franca_vitg14_dinov2": "torch.hub:valeoai/Franca:franca_vitg14:DINOV2_IN21K",
}

# Model configurations
MODEL_CONFIGS = {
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

# Mapping from weights suffix to dataset name
WEIGHTS_TO_DATASET = {
    "IN21K": "ImageNet-21K",
    "LAION": "LAION-600M",
    "DINOV2_IN21K": "LVD-142M (DINOv2 baseline)",
}


class FrancaWrapper(nn.Module):
    """
    Wrapper around Franca model for evaluation.

    By default, Franca (like DINOv2) returns only the CLS token. This wrapper
    provides access to patch tokens for dense prediction tasks.

    Parameters
    ----------
    model : nn.Module
        Franca DinoVisionTransformer model.
    global_pool : bool, default=False
        Whether to use global average pooling / CLS token (True) or return all patch tokens (False).
    """

    def __init__(self, model, global_pool=False):
        super().__init__()
        self.model = model
        self.global_pool = global_pool

        # Copy attributes from the underlying model
        self.patch_size = getattr(model, "patch_size", 14)
        self.embed_dim = model.embed_dim
        self.num_heads = getattr(model, "num_heads", None)
        self.num_register_tokens = getattr(model, "num_register_tokens", 0)
        self.num_prefix_tokens = 1 + self.num_register_tokens  # CLS + registers
        # Franca's DINOv2-derived VisionTransformer declares neither of these,
        # and the eval-side fallback would have to guess. Declare them in this
        # repo's naming so the geometry helpers read them directly.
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
            # Franca's default forward returns CLS token
            return self.model(x)
        else:
            # Get intermediate features with patch tokens
            # forward_features returns dict with 'x_norm_clstoken', 'x_norm_regtokens', 'x_norm_patchtokens'
            features = self.model.forward_features(x)

            if isinstance(features, dict):
                # Reconstruct full sequence: [CLS | registers | patches]
                cls_token = features.get("x_norm_clstoken", features.get("x_clstoken"))
                if cls_token.dim() == 2:
                    cls_token = cls_token.unsqueeze(1)  # (B, D) -> (B, 1, D)

                patch_tokens = features.get("x_norm_patchtokens", features.get("x_patchtokens"))

                if self.num_register_tokens > 0:
                    reg_tokens = features.get("x_norm_regtokens", features.get("x_regtokens"))
                    if reg_tokens is not None:
                        return torch.cat([cls_token, reg_tokens, patch_tokens], dim=1)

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
    weights=None,
    use_rasa_head=False,
):
    """
    Load a pretrained Franca vision model via torch.hub.

    Parameters
    ----------
    model_name : str
        One of the keys in model_name_to_url, or shorthand like 'vitb14', 'vitl14_laion'.
    pretrained_dir : str, optional
        Not used for Franca (weights managed by torch.hub).
    download : bool, default=True
        Whether to download weights if not present.
    drop_path : float, default=0.0
        Drop path rate. Note: Franca models don't support changing drop_path after loading,
        this parameter is accepted for API compatibility but not applied.
    global_pool : bool, default=False
        Whether to use global average pooling / CLS token (True) or return patch tokens (False).
    img_size : int, default=224
        Input image size. Franca supports variable sizes via position embedding interpolation.
    device : torch.device or str, optional
        Device to load model on.
    weights : str, optional
        Weight variant to load. One of 'IN21K', 'LAION', 'DINOV2_IN21K'.
        If None, inferred from model_name (default: 'IN21K').
    use_rasa_head : bool, default=False
        Whether to use the RASA projection head.

    Returns
    -------
    model : nn.Module
        FrancaWrapper with loaded weights.
    config : dict
        Model configuration info.

    Notes
    -----
    Franca models are trained with DINOv2 + CyclicMask at 224x224 resolution.
    They support variable image sizes via learned position embedding interpolation.
    """
    original_model_name = model_name

    # Normalize model name
    model_name = model_name.lower()

    # Handle shorthand names and extract weights variant
    name_mapping = {
        # Base models (ImageNet-21K)
        "vitb14": "franca_vitb14",
        "vitl14": "franca_vitl14",
        "vitg14": "franca_vitg14",
        "vitb": "franca_vitb14",
        "vitl": "franca_vitl14",
        "vitg": "franca_vitg14",
        "base": "franca_vitb14",
        "large": "franca_vitl14",
        "giant": "franca_vitg14",
        # LAION-600M models
        "vitl14_laion": "franca_vitl14_laion",
        "vitg14_laion": "franca_vitg14_laion",
        "vitl_laion": "franca_vitl14_laion",
        "vitg_laion": "franca_vitg14_laion",
        "large_laion": "franca_vitl14_laion",
        "giant_laion": "franca_vitg14_laion",
        # DINOv2 baseline models
        "vitb14_dinov2": "franca_vitb14_dinov2",
        "vitl14_dinov2": "franca_vitl14_dinov2",
        "vitg14_dinov2": "franca_vitg14_dinov2",
        "vitb_dinov2": "franca_vitb14_dinov2",
        "vitl_dinov2": "franca_vitl14_dinov2",
        "vitg_dinov2": "franca_vitg14_dinov2",
        "base_dinov2": "franca_vitb14_dinov2",
        "large_dinov2": "franca_vitl14_dinov2",
        "giant_dinov2": "franca_vitg14_dinov2",
    }

    if model_name in name_mapping:
        model_name = name_mapping[model_name]
    elif not model_name.startswith("franca_"):
        model_name = "franca_" + model_name

    if model_name not in model_name_to_url:
        raise ValueError(
            f"Unrecognized Franca model '{original_model_name}'. "
            f"Available models are: {list(model_name_to_url.keys())}."
        )

    # Determine hub model name and weights variant
    if "_laion" in model_name:
        hub_model_name = model_name.replace("_laion", "")
        weights_variant = "LAION" if weights is None else weights
    elif "_dinov2" in model_name:
        hub_model_name = model_name.replace("_dinov2", "")
        weights_variant = "DINOV2_IN21K" if weights is None else weights
    else:
        hub_model_name = model_name
        weights_variant = "IN21K" if weights is None else weights

    # Extract base architecture name for config lookup
    base_arch = hub_model_name.replace("franca_", "")  # e.g., "vitl14"
    if base_arch not in MODEL_CONFIGS:
        raise ValueError(f"Unknown Franca architecture: {base_arch}")

    model_config = MODEL_CONFIGS[base_arch]
    patch_size = model_config["patch_size"]

    print(f"Loading Franca model '{model_name}' (weights={weights_variant}), with global_pool={global_pool}")

    # In distributed training, rank 0 downloads first, then others load from cache
    is_distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0
    if is_distributed and rank > 0:
        # Wait for rank 0 to finish downloading
        torch.distributed.barrier()

    # Determine the correct image size for loading.
    # Franca IN21K and LAION checkpoints are trained at 518px, but the hub
    # functions for ViT-L and ViT-G incorrectly default to 224px (only ViT-B
    # has the correct default). We pass img_size explicitly to work around this.
    if weights_variant == "DINOV2_IN21K":
        hub_img_size = img_size  # DINOv2 baselines use 224px
    else:
        hub_img_size = 518  # Franca IN21K and LAION models use 518px

    # Load via PyTorch Hub
    try:
        model = torch.hub.load(
            "valeoai/Franca",
            hub_model_name,
            weights=weights_variant,
            img_size=hub_img_size,
            use_rasa_head=use_rasa_head,
            trust_repo=True,
        )
    except Exception as e:
        if not download:
            raise FileNotFoundError(
                f"Could not load Franca model '{model_name}'. " "Set download=True to download from PyTorch Hub."
            ) from e
        raise RuntimeError(f"Failed to load Franca model '{model_name}' from PyTorch Hub: {e}") from e

    # Signal to other ranks that download is complete
    if is_distributed and rank == 0:
        torch.distributed.barrier()

    # Set model to eval mode
    model.eval()

    # Wrap the model for evaluation
    model = FrancaWrapper(model, global_pool=global_pool)

    # Calculate grid size for the image
    grid_size = (img_size // patch_size, img_size // patch_size)

    # Store metadata on model
    model.grid_size = grid_size

    # Get dataset name from weights variant
    dataset_name = WEIGHTS_TO_DATASET.get(weights_variant, weights_variant)

    config = {
        "model_name": model_name,
        "patch_size": patch_size,
        "cls_tokens": model.num_cls_tokens,
        # Every released Franca checkpoint has 0 registers (the hub's ViT config
        # leaves num_register_tokens at its default), but read it off the model
        # so a future registered variant doesn't silently fold its registers
        # into the patch-average readout. `model` is the wrapper by this point.
        "reg_tokens": model.num_reg_tokens,
        "use_rope": False,
        "use_layer_scale": True,  # DINOv2-based models use layer scale
        "dataset_name": dataset_name,
    }

    if device is not None:
        model = model.to(device)

    logger.info(f"Loaded Franca model '{model_name}' (weights={weights_variant})")

    return model, config
