"""
API for loading pretrained ViT models from timm.

Provides access to timm ViT models (supervised, DeiT, AugReg, etc.) for comparison
with SSL methods.

References
----------
- timm: https://github.com/huggingface/pytorch-image-models
- "An Image is Worth 16x16 Words" Dosovitskiy et al., ICLR 2021
- "How to train your ViT?" Steiner et al., 2022
"""

import logging
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import timm
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# Common supervised ViT models
SUPERVISED_MODELS = {
    # AugReg models (ImageNet-21k pretrained, ImageNet-1k finetuned)
    "vit_base_patch16_224.augreg_in21k_ft_in1k": "ViT-B/16 AugReg IN-21k→IN-1k",
    "vit_large_patch16_224.augreg_in21k_ft_in1k": "ViT-L/16 AugReg IN-21k→IN-1k",
    "vit_base_patch16_384.augreg_in21k_ft_in1k": "ViT-B/16 AugReg IN-21k→IN-1k @384",
    # Original ViT (ImageNet-21k pretrained, ImageNet-1k finetuned)
    "vit_base_patch16_224.orig_in21k_ft_in1k": "ViT-B/16 Original IN-21k→IN-1k",
    "vit_large_patch16_224.orig_in21k_ft_in1k": "ViT-L/16 Original IN-21k→IN-1k",
    # ImageNet-1k only
    "vit_base_patch16_224.augreg_in1k": "ViT-B/16 AugReg IN-1k",
    "vit_small_patch16_224.augreg_in21k_ft_in1k": "ViT-S/16 AugReg IN-21k→IN-1k",
    # DeiT models
    "deit_base_patch16_224": "DeiT-B/16 IN-1k",
    "deit_small_patch16_224": "DeiT-S/16 IN-1k",
    "deit3_base_patch16_224.fb_in1k": "DeiT-III-B/16 IN-1k",
    "deit3_large_patch16_224.fb_in1k": "DeiT-III-L/16 IN-1k",
}


class TimmViTWrapper(nn.Module):
    """
    Wrapper around timm ViT models for evaluation.

    Provides a unified interface with forward_layers() for multi-layer feature extraction,
    consistent with the I-JEPA VisionTransformer API.

    Used both for timm's own pretrained weights and for third-party SSL
    checkpoints (DINO, iBOT, MoCo-v3) whose backbones are plain timm ViTs.

    Parameters
    ----------
    model : nn.Module
        timm ViT model.
    num_classes : int
        Number of output classes (0 for feature extraction).
    """

    def __init__(self, model: nn.Module, num_classes: int = 0):
        super().__init__()
        self.model = model
        self._num_classes = num_classes

        # Extract model properties
        self.embed_dim = model.embed_dim
        self.num_heads = model.blocks[0].attn.num_heads
        self.patch_size = model.patch_embed.patch_size[0]
        self.num_prefix_tokens = model.num_prefix_tokens
        self.num_cls_tokens = 1 if model.cls_token is not None else 0
        self.num_reg_tokens = getattr(model, "num_reg_tokens", 0)

        # For compatibility with I-JEPA-style code
        self.blocks = model.blocks
        self.norm = model.norm

    @property
    def num_blocks(self) -> int:
        return len(self.model.blocks)

    def forward(self, x: torch.Tensor, remove_reg_tokens: bool = True) -> torch.Tensor:
        """
        Forward pass extracting features.

        Parameters
        ----------
        x : torch.Tensor
            Input images of shape (B, C, H, W).
        remove_reg_tokens : bool, default=True
            Whether to remove register tokens from output.

        Returns
        -------
        torch.Tensor
            Features of shape (B, num_tokens, D) or (B, D) depending on model.
        """
        # Mirror timm's VisionTransformer.forward_features, but finish with ``self.norm`` rather than
        # ``self.model.norm``. They are the same module unless the caller removed the final norm with
        # ``encoder.norm = nn.Identity()``, which every eval's ``remove_final_norm`` does; calling
        # ``self.model.forward_features`` would silently keep it.
        features = self.model.patch_embed(x)
        features = self.model._pos_embed(features)
        features = self.model.patch_drop(features)
        features = self.model.norm_pre(features)
        if self.model.grad_checkpointing and not torch.jit.is_scripting():
            from timm.models._manipulate import checkpoint_seq

            features = checkpoint_seq(self.model.blocks, features)
        else:
            features = self.model.blocks(features)
        features = self.norm(features)

        # Remove register tokens if requested (timm models typically don't have registers)
        if remove_reg_tokens and self.num_reg_tokens > 0:
            # Keep CLS, remove registers, keep patches
            cls_token = features[:, : self.num_cls_tokens]
            patch_tokens = features[:, self.num_prefix_tokens :]
            features = torch.cat([cls_token, patch_tokens], dim=1)

        return features

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Alias for forward() for compatibility."""
        return self.forward(x, remove_reg_tokens=False)

    def forward_layers(
        self,
        x: torch.Tensor,
        masks: Optional[torch.Tensor] = None,
        layers: Optional[set] = None,
    ) -> OrderedDict:
        """
        Forward pass extracting features from multiple layers.

        Parameters
        ----------
        x : torch.Tensor
            Input images of shape (B, C, H, W).
        masks : torch.Tensor, optional
            Not used for supervised models (included for API compatibility).
        layers : set of str, optional
            Layer names to extract. If None, returns final output only.

        Returns
        -------
        OrderedDict
            Mapping from layer name to features tensor.
        """
        if masks is not None:
            raise ValueError("timm ViT wrappers do not support masked forward passes.")

        reps = OrderedDict()
        requested = {"final"} if layers is None else set(layers)

        # Mirror timm's VisionTransformer.forward_features so the tokens fed to
        # block 0 are bit-identical to a plain forward pass. _pos_embed handles
        # prefix-token concatenation, the no_embed_class convention and any
        # position embedding interpolation, none of which can be assumed here.
        x = self.model.patch_embed(x)
        x = self.model._pos_embed(x)
        x = self.model.patch_drop(x)
        x = self.model.norm_pre(x)

        # Tokenizer output: post-pos-embed, post-prefix-token-concat — the
        # rawest tokenized input that feeds into block 0. Matches the native
        # I-JEPA ViT's "tokenize.out" naming.
        if "tokenize.out" in requested:
            reps["tokenize.out"] = x

        # Process blocks
        for i, block in enumerate(self.model.blocks):
            x = block(x)
            layer_name = f"block{i}.out"
            if layer_name in requested:
                reps[layer_name] = x

        # Final norm (``self.norm``, so that removing it with ``encoder.norm = nn.Identity()`` takes effect)
        if self.norm is not None:
            x = self.norm(x)
            if f"block{len(self.model.blocks)-1}.out.norm" in requested:
                reps[f"block{len(self.model.blocks)-1}.out.norm"] = x

        reps["final"] = x
        return reps

    def forward_head(self, features: torch.Tensor) -> torch.Tensor:
        """Apply the classification head to features from forward_features()."""
        return self.model.forward_head(features)

    def get_classifier(self) -> nn.Module:
        """Get the classification head."""
        return self.model.head


# Backward-compatible alias: this wrapper is no longer only used for supervised
# models, but the old name is referenced by existing configs and notebooks.
SupervisedViTWrapper = TimmViTWrapper


def load_pretrained_model(
    model_name: str,
    img_size: int = 224,
    drop_path: float = 0.0,
    global_pool: bool = False,
    device: Optional[torch.device] = None,
    download: bool = True,
    num_classes: int = 0,
) -> Tuple[nn.Module, dict]:
    """
    Load a pretrained supervised vision model from timm.

    Parameters
    ----------
    model_name : str
        timm model name or shorthand (e.g., "vit_base_patch16_224.augreg_in21k_ft_in1k").
    img_size : int, default=224
        Input image size.
    drop_path : float, default=0.0
        Drop path rate for stochastic depth.
    global_pool : bool, default=False
        Whether to use global average pooling (True) or CLS token (False).
    device : torch.device, optional
        Device to load model on.
    download : bool, default=True
        Whether to download weights if not present.
    num_classes : int, default=0
        Number of output classes. Use 0 for feature extraction mode (removes
        classification head). Use 1000 to keep the pretrained ImageNet-1k head.

    Returns
    -------
    model : nn.Module
        SupervisedViTWrapper with loaded weights.
    config : dict
        Model configuration info.
    """
    # Normalize model name
    original_name = model_name
    model_name = model_name.lower()

    # Handle shorthand names
    shorthand_mapping = {
        "supervised_vitb16": "vit_base_patch16_224.augreg_in21k_ft_in1k",
        "supervised_vitl16": "vit_large_patch16_224.augreg_in21k_ft_in1k",
        "supervised_vits16": "vit_small_patch16_224.augreg_in21k_ft_in1k",
        "vitb16_supervised": "vit_base_patch16_224.augreg_in21k_ft_in1k",
        "vitl16_supervised": "vit_large_patch16_224.augreg_in21k_ft_in1k",
        "vits16_supervised": "vit_small_patch16_224.augreg_in21k_ft_in1k",
        # DeiT
        "deit_base": "deit_base_patch16_224",
        "deit_small": "deit_small_patch16_224",
        "deit3_base": "deit3_base_patch16_224.fb_in1k",
        "deit3_large": "deit3_large_patch16_224.fb_in1k",
    }

    if model_name in shorthand_mapping:
        model_name = shorthand_mapping[model_name]

    logger.info(f"Loading supervised model: {model_name}")

    # Check if model exists in timm
    if not timm.is_model(model_name):
        available = list(SUPERVISED_MODELS.keys())
        raise ValueError(f"Model '{original_name}' not found in timm. " f"Common supervised ViT models: {available}")

    # Load model from timm
    try:
        model = timm.create_model(
            model_name,
            pretrained=download,
            num_classes=num_classes,
            drop_path_rate=drop_path,
            img_size=img_size,
        )
    except Exception as e:
        if not download:
            raise FileNotFoundError(
                f"Could not load model '{model_name}'. Set download=True to download weights."
            ) from e
        raise RuntimeError(f"Failed to load model '{model_name}': {e}") from e

    model.eval()

    # Wrap the model
    wrapper = TimmViTWrapper(model, num_classes=num_classes)

    # Extract patch size from model name or model config
    patch_size = 16  # Default
    if hasattr(model, "patch_embed") and hasattr(model.patch_embed, "patch_size"):
        patch_size = model.patch_embed.patch_size[0]
    elif "patch16" in model_name:
        patch_size = 16
    elif "patch14" in model_name:
        patch_size = 14
    elif "patch32" in model_name:
        patch_size = 32

    # Determine training dataset from model name
    if "in21k" in model_name and "in1k" in model_name:
        dataset_name = "ImageNet-21k→1k"
    elif "in21k" in model_name:
        dataset_name = "ImageNet-21k"
    else:
        dataset_name = "ImageNet-1k"

    # Calculate grid size
    grid_size = (img_size // patch_size, img_size // patch_size)
    wrapper.grid_size = grid_size

    config = {
        "model_name": model_name,
        "patch_size": patch_size,
        # Read both counts off the model rather than assuming a CLS token: timm
        # serves class-token-free ViTs too (the *_gap_* and *_siglip_* families
        # build with class_token=False), and claiming a prefix token that isn't
        # there would shift every probe's patch-token window by one.
        "cls_tokens": wrapper.num_cls_tokens,
        "reg_tokens": wrapper.num_reg_tokens,
        "use_rope": False,
        "use_layer_scale": False,
        "dataset_name": dataset_name,
        "num_classes": num_classes,
    }

    if device is not None:
        wrapper = wrapper.to(device)

    logger.info(f"Loaded supervised model: {model_name} ({dataset_name})")

    return wrapper, config


def get_available_models() -> Dict[str, str]:
    """
    Get available supervised ViT models.

    Returns
    -------
    dict
        Mapping from model name to description.
    """
    return SUPERVISED_MODELS.copy()
