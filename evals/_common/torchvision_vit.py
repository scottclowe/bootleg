"""
API for loading pretrained ViT models from torchvision.

Provides access to torchvision ViT models (supervised, SWAG, etc.) for comparison
with SSL methods.

References
----------
- torchvision: https://pytorch.org/vision/
- "An Image is Worth 16x16 Words" Dosovitskiy et al., ICLR 2021
- "Revisiting Weakly Supervised Pre-Training of Visual Perception Models" Singh et al., CVPR 2022
"""

import logging
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torchvision.models as tv

logger = logging.getLogger(__name__)

# Available torchvision ViT models: {friendly_name: (model_fn, weights_name)}
TORCHVISION_MODELS = {
    "tv_vit_b_16": (tv.vit_b_16, "IMAGENET1K_V1"),
    "tv_vit_b_16_swag": (tv.vit_b_16, "IMAGENET1K_SWAG_LINEAR_V1"),
    "tv_vit_b_16_swag_e2e": (tv.vit_b_16, "IMAGENET1K_SWAG_E2E_V1"),
    "tv_vit_l_16": (tv.vit_l_16, "IMAGENET1K_V1"),
    "tv_vit_l_16_swag": (tv.vit_l_16, "IMAGENET1K_SWAG_LINEAR_V1"),
    "tv_vit_l_16_swag_e2e": (tv.vit_l_16, "IMAGENET1K_SWAG_E2E_V1"),
    "tv_vit_b_32": (tv.vit_b_32, "IMAGENET1K_V1"),
    "tv_vit_l_32": (tv.vit_l_32, "IMAGENET1K_V1"),
    "tv_vit_h_14_swag": (tv.vit_h_14, "IMAGENET1K_SWAG_LINEAR_V1"),
    "tv_vit_h_14_swag_e2e": (tv.vit_h_14, "IMAGENET1K_SWAG_E2E_V1"),
}


class TorchvisionViTWrapper(nn.Module):
    """
    Wrapper around torchvision ViT models for evaluation.

    Provides a unified interface with forward_layers() for multi-layer feature extraction,
    consistent with the I-JEPA VisionTransformer and SupervisedViTWrapper APIs.

    Parameters
    ----------
    model : nn.Module
        torchvision ViT model.
    num_classes : int
        Number of output classes (0 for feature extraction).
    """

    def __init__(self, model: nn.Module, num_classes: int = 0):
        super().__init__()
        self.model = model
        self._num_classes = num_classes

        # Extract model properties (torchvision ViT attribute names)
        self.embed_dim = model.hidden_dim
        self.num_heads = model.encoder.layers[0].self_attention.num_heads
        self.patch_size = model.patch_size
        self.num_prefix_tokens = 1  # CLS token only
        self.num_cls_tokens = 1
        self.num_reg_tokens = 0  # torchvision ViTs don't have register tokens

        # For compatibility with I-JEPA-style code
        self.blocks = model.encoder.layers
        self.norm = model.encoder.ln

    @property
    def num_blocks(self) -> int:
        return len(self.model.encoder.layers)

    def forward(self, x: torch.Tensor, remove_reg_tokens: bool = True) -> torch.Tensor:
        """
        Forward pass extracting features (without classification head).

        Parameters
        ----------
        x : torch.Tensor
            Input images of shape (B, C, H, W).
        remove_reg_tokens : bool, default=True
            Ignored for torchvision models (no register tokens).

        Returns
        -------
        torch.Tensor
            Features of shape (B, seq_len, D).
        """
        # Reconstruct torchvision ViT forward without the classifier head
        x = self.model._process_input(x)
        batch_class_token = self.model.class_token.expand(x.shape[0], -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = x + self.model.encoder.pos_embedding
        x = self.model.encoder.dropout(x)
        for block in self.model.encoder.layers:
            x = block(x)
        x = self.norm(x)  # == self.model.encoder.ln unless the final norm was removed
        return x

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
            Not used for torchvision models (included for API compatibility).
        layers : set of str, optional
            Layer names to extract. If None, returns final output only.

        Returns
        -------
        OrderedDict
            Mapping from layer name to features tensor.
        """
        reps = OrderedDict()
        requested = {"final"} if layers is None else set(layers)

        # Patch embedding + reshape
        x = self.model._process_input(x)

        # Add CLS token
        batch_class_token = self.model.class_token.expand(x.shape[0], -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)

        # Add position embeddings
        x = x + self.model.encoder.pos_embedding
        x = self.model.encoder.dropout(x)

        # Tokenizer output: post-pos-embed, post-CLS-concat — the rawest
        # tokenized input that feeds into block 0. Matches the native
        # I-JEPA ViT's "tokenize.out" naming.
        if "tokenize.out" in requested:
            reps["tokenize.out"] = x

        # Process blocks
        for i, block in enumerate(self.model.encoder.layers):
            x = block(x)
            layer_name = f"block{i}.out"
            if layer_name in requested:
                reps[layer_name] = x

        # Final norm
        x = self.norm(x)  # == self.model.encoder.ln unless the final norm was removed
        if f"block{len(self.model.encoder.layers)-1}.out.norm" in requested:
            reps[f"block{len(self.model.encoder.layers)-1}.out.norm"] = x

        reps["final"] = x
        return reps

    def forward_head(self, features: torch.Tensor) -> torch.Tensor:
        """Apply the classification head to features from forward/forward_features()."""
        x = features[:, 0]  # CLS token
        return self.model.heads(x)

    def get_classifier(self) -> nn.Module:
        """Get the classification head."""
        return self.model.heads


def _resolve_weights(model_fn, weights_name):
    """Resolve a weights enum member from model function and weight name string."""
    # Get the Weights enum for this model function
    # torchvision convention: model_fn.meta["all_weights"] or use get_model_weights
    from torchvision.models import get_model_weights

    # Extract the model name from the function
    fn_name = model_fn.__name__  # e.g. "vit_b_16"
    weights_enum = get_model_weights(fn_name)
    return weights_enum[weights_name]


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
    Load a pretrained vision model from torchvision.

    Parameters
    ----------
    model_name : str
        Model name from TORCHVISION_MODELS (e.g. "tv_vit_b_16") or a raw
        torchvision identifier in the format "model.WEIGHTS" (e.g.
        "vit_b_16.IMAGENET1K_V1").
    img_size : int, default=224
        Input image size (not used for torchvision models, but kept for API compat).
    drop_path : float, default=0.0
        Drop path rate (not used for torchvision models, but kept for API compat).
    global_pool : bool, default=False
        Whether to use global average pooling (not used, kept for API compat).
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
        TorchvisionViTWrapper with loaded weights.
    config : dict
        Model configuration info.
    """
    original_name = model_name
    model_name_lower = model_name.lower()

    if model_name_lower in TORCHVISION_MODELS:
        model_fn, weights_name = TORCHVISION_MODELS[model_name_lower]
    elif "." in model_name:
        # Parse "model_name.WEIGHTS_NAME" format
        parts = model_name.split(".", 1)
        fn_name = parts[0].lower()
        weights_name = parts[1]
        if not hasattr(tv, fn_name):
            raise ValueError(
                f"Model function '{fn_name}' not found in torchvision.models. "
                f"Available torchvision ViT models: {list(TORCHVISION_MODELS.keys())}"
            )
        model_fn = getattr(tv, fn_name)
    else:
        raise ValueError(
            f"Model '{original_name}' not recognized. "
            f"Use a name from TORCHVISION_MODELS or 'model.WEIGHTS' format. "
            f"Available: {list(TORCHVISION_MODELS.keys())}"
        )

    logger.info(f"Loading torchvision model: {model_fn.__name__} with weights={weights_name}")

    # Resolve weights enum
    weights = _resolve_weights(model_fn, weights_name)

    # Load model
    model = model_fn(weights=weights if download else None)
    model.eval()

    # Remove classification head if num_classes == 0
    if num_classes == 0:
        model.heads = nn.Identity()

    # Wrap the model
    wrapper = TorchvisionViTWrapper(model, num_classes=num_classes)

    # Extract patch size
    patch_size = model.patch_size

    # Determine training dataset from weights name
    weights_name_lower = weights_name.lower()
    if "swag" in weights_name_lower:
        dataset_name = "Instagram (SWAG)→ImageNet-1k"
    else:
        dataset_name = "ImageNet-1k"

    # Calculate grid size
    grid_size = (img_size // patch_size, img_size // patch_size)
    wrapper.grid_size = grid_size

    config = {
        "model_name": f"{model_fn.__name__}.{weights_name}",
        "patch_size": patch_size,
        "cls_tokens": 1,
        "reg_tokens": 0,
        "use_rope": False,
        "use_layer_scale": False,
        "dataset_name": dataset_name,
        "num_classes": num_classes,
    }

    if device is not None:
        wrapper = wrapper.to(device)

    logger.info(f"Loaded torchvision model: {model_fn.__name__} ({dataset_name})")

    return wrapper, config


def get_available_models() -> Dict[str, str]:
    """
    Get available torchvision ViT models.

    Returns
    -------
    dict
        Mapping from model name to description.
    """
    descriptions = {}
    for name, (model_fn, weights_name) in TORCHVISION_MODELS.items():
        descriptions[name] = f"{model_fn.__name__} ({weights_name})"
    return descriptions
