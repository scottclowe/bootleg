"""
API for loading DINOv2 pretrained models.

DINOv2 models are Vision Transformers trained with self-supervised learning.
Official models are trained on LVD-142M, unofficial ImageNet-1k models are
also supported from the SimDINO repository.

References
----------
- Paper: https://arxiv.org/abs/2304.07193
- Registers paper: https://arxiv.org/abs/2309.16588
- Code: https://github.com/facebookresearch/dinov2
- SimDINO (ImageNet-1k): https://github.com/RobinWu218/SimDINO
"""

import logging
import os
from inspect import getsourcefile

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

DINOV2_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(DINOV2_SOURCE_DIR, ".cache")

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
    # Unofficial models - ImageNet-1k pretrained (SimDINO, Google Drive)
    # https://github.com/RobinWu218/SimDINO
    "dinov2_vitb16_in1k": "https://drive.google.com/uc?id=1QZpUkC_yX2V9rWqHW3qLTFfvD6BUqyN_",
    "dinov2_vitl16_in1k": "https://drive.google.com/uc?id=1p-cUWNShnZEFBJ_mnw77HnvCFIV0FthN",
}

# Model weight filenames for caching
model_name_to_weights = {
    "dinov2_vitb16_in1k": "dinov2_vitb16_in1k.pth",
    "dinov2_vitl16_in1k": "dinov2_vitl16_in1k.pth",
}

# Models that require Google Drive download
GDRIVE_MODELS = {"dinov2_vitb16_in1k", "dinov2_vitl16_in1k"}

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


def _download_from_gdrive(url, output_path):
    """
    Download a file from Google Drive using gdown.

    Parameters
    ----------
    url : str
        Google Drive URL (format: https://drive.google.com/uc?id=FILE_ID).
    output_path : str
        Local path to save the downloaded file.

    Returns
    -------
    bool
        True if download succeeded, False otherwise.
    """
    try:
        import gdown
    except ImportError:
        print(
            "ERROR: gdown is required to download SimDINO checkpoints from Google Drive.\n"
            "Install it with: pip install gdown\n"
            f"Or manually download from: {url}\n"
            f"And save to: {output_path}"
        )
        return False

    print(f"Downloading from Google Drive to {output_path}...")
    try:
        gdown.download(url, output_path, quiet=False, fuzzy=True)
        return True
    except Exception as e:
        print(f"Failed to download from Google Drive: {e}")
        print(f"Please manually download from: {url}")
        print(f"And save to: {output_path}")
        return False


def _convert_simdino_state_dict(state_dict):
    """
    Convert SimDINO state dict to match DINOv2 format.

    SimDINO checkpoints have:
    - 'backbone.' prefix on all encoder weights
    - Staged block structure: 'blocks.{stage}.{absolute_block}' instead of 'blocks.{n}'
    - Extra keys like 'dino_head.*' and 'register_tokens' which we skip

    Parameters
    ----------
    state_dict : dict
        Original state dict from SimDINO checkpoint.

    Returns
    -------
    dict
        Converted state dict compatible with DINOv2 model.
    """
    import re

    new_state_dict = {}
    # Pattern to match staged blocks: blocks.{stage}.{absolute_block}.xxx
    block_pattern = re.compile(r"blocks\.(\d+)\.(\d+)\.")

    for key, value in state_dict.items():
        new_key = key

        # Remove 'backbone.' prefix if present
        if new_key.startswith("backbone."):
            new_key = new_key[9:]

        # Skip DINO head and other training-specific keys
        if new_key.startswith("dino_head.") or new_key == "register_tokens" or new_key == "mask_token":
            continue

        # Convert staged blocks format to DINOv2's single-chunk format
        # SimDINO: blocks.{stage}.{absolute_block}.xxx -> DINOv2: blocks.0.{absolute_block}.xxx
        # DINOv2 uses block_chunks=1 by default, so all blocks are in blocks[0]
        match = block_pattern.search(new_key)
        if match:
            absolute_block = match.group(2)  # Use the absolute block index
            new_key = block_pattern.sub(f"blocks.0.{absolute_block}.", new_key)

        new_state_dict[new_key] = value

    return new_state_dict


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
        # Handle SimDINO ImageNet-1k models from Google Drive
        # These require manual download and weight loading

        # Determine cache path
        cache_dir = pretrained_dir if pretrained_dir else DEFAULT_CACHE
        os.makedirs(cache_dir, exist_ok=True)
        weights_filename = model_name_to_weights[model_name]
        weights_path = os.path.join(cache_dir, weights_filename)

        # Download if not cached
        if not os.path.exists(weights_path):
            if not download:
                raise FileNotFoundError(
                    f"Weights for '{model_name}' not found at {weights_path}. "
                    "Set download=True to download from Google Drive."
                )
            url = model_name_to_url[model_name]
            success = _download_from_gdrive(url, weights_path)
            if not success:
                raise RuntimeError(f"Failed to download weights for '{model_name}' from Google Drive.")

        # Create model architecture using torch.hub (without pretrained weights)
        # Map to the base architecture name
        if "vitb16" in model_name:
            hub_model_name = "dinov2_vitb14"  # Use vitb14 architecture as template
        elif "vitl16" in model_name:
            hub_model_name = "dinov2_vitl14"  # Use vitl14 architecture as template
        else:
            raise ValueError(f"Unknown SimDINO model architecture: {model_name}")

        # Load base architecture from hub, then modify for patch_size=16
        # We need to instantiate the model directly since patch_size differs
        try:
            # Import the DINOv2 model class from torch.hub cache
            dinov2_hub = torch.hub.load(
                "facebookresearch/dinov2",
                hub_model_name,
                pretrained=False,
                trust_repo=True,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load DINOv2 architecture from PyTorch Hub: {e}") from e

        # The hub model has patch_size=14, but SimDINO uses patch_size=16
        # We need to rebuild with correct patch_size
        # Access the DinoVisionTransformer class from the loaded hub
        hub_path = torch.hub.get_dir()
        import sys

        dinov2_path = os.path.join(hub_path, "facebookresearch_dinov2_main")
        if dinov2_path not in sys.path:
            sys.path.insert(0, dinov2_path)

        from dinov2.models.vision_transformer import DinoVisionTransformer

        # Create model with correct patch_size and layer scale enabled
        # SimDINO uses layer scale (ls1.gamma, ls2.gamma in checkpoint)
        model = DinoVisionTransformer(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=model_config["embed_dim"],
            depth=model_config["depth"],
            num_heads=model_config["num_heads"],
            mlp_ratio=4,
            init_values=1e-5,  # Enable layer scale
            block_fn=dinov2_hub.blocks[0].__class__,
            num_register_tokens=0,
            interpolate_antialias=False,
            interpolate_offset=0.1,
        )

        # Load weights
        print(f"Loading weights from {weights_path}")
        checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)

        # Handle different checkpoint formats
        if "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        elif "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "teacher" in checkpoint:
            state_dict = checkpoint["teacher"]
        else:
            state_dict = checkpoint

        # Convert state dict keys
        state_dict = _convert_simdino_state_dict(state_dict)

        # Load weights (strict=False to handle any minor mismatches)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            logger.warning(f"Missing keys when loading weights: {missing}")
        if unexpected:
            logger.warning(f"Unexpected keys when loading weights: {unexpected}")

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
        "reg_tokens": 4 if has_registers else 0,
        "use_rope": False,
        "use_layer_scale": True,  # DINOv2 uses layer scale
        "dataset_name": dataset_name,
    }

    if device is not None:
        model = model.to(device)

    logger.info(f"Loaded DINOv2 model '{model_name}'")

    return model, config
