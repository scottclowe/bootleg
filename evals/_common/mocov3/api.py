"""
API for loading MoCo v3 pretrained models.

MoCo v3 is contrastive learning with a momentum encoder, an extra prediction
head, and a symmetrized InfoNCE loss. All released checkpoints are ImageNet-1k
pretrained and store the full pretraining state: the ``state_dict`` holds
``module.base_encoder.*``, ``module.momentum_encoder.*`` and
``module.predictor.*``. We take the base (query) encoder, which is what MoCo
v3's own linear-probe protocol evaluates.

Architecture note
-----------------
MoCo v3's ViT-Small is **not** DeiT-S/DINO's ViT-S: it uses 12 attention heads
rather than 6 (``vits.py`` in the upstream repo), so an encoder loaded with the
DeiT-S head count would produce silently different features. Its position
embeddings are fixed 2-D sin-cos rather than learned, but they are stored in the
checkpoint and so load like any other tensor.

References
----------
- Paper: "An Empirical Study of Training Self-Supervised Vision Transformers",
  Chen et al., ICCV 2021. https://arxiv.org/abs/2104.02057
- Code: https://github.com/facebookresearch/moco-v3
"""

import logging
import os
from inspect import getsourcefile

import torch

from ..downloads import download_weights
from ..resnet_encoder import (
    build_resnet,
    load_resnet_state_dict,
    resnet_config,
    wrap_resnet,
)
from ..timm_vit import TimmViTWrapper
from ..vit_builder import (
    build_timm_vit,
    clean_state_dict,
    extract_state_dict,
    load_vit_state_dict,
)

logger = logging.getLogger(__name__)

MOCOV3_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(MOCOV3_SOURCE_DIR, ".cache")

_BASE_URL = "https://dl.fbaipublicfiles.com/moco-v3"

# Official MoCo v3 checkpoints, all ImageNet-1k pretrained.
# https://github.com/facebookresearch/moco-v3#models
model_name_to_url = {
    "mocov3_vits16": f"{_BASE_URL}/vit-s-300ep/vit-s-300ep.pth.tar",
    "mocov3_vitb16": f"{_BASE_URL}/vit-b-300ep/vit-b-300ep.pth.tar",
    "mocov3_resnet50_100ep": f"{_BASE_URL}/r-50-100ep/r-50-100ep.pth.tar",
    "mocov3_resnet50_300ep": f"{_BASE_URL}/r-50-300ep/r-50-300ep.pth.tar",
    "mocov3_resnet50_1000ep": f"{_BASE_URL}/r-50-1000ep/r-50-1000ep.pth.tar",
}

model_name_to_weights = {name: os.path.basename(url) for name, url in model_name_to_url.items()}

MODEL_CONFIGS = {
    # num_heads=12 for ViT-S is intentional; see the module docstring.
    "mocov3_vits16": {"embed_dim": 384, "depth": 12, "num_heads": 12, "patch_size": 16},
    "mocov3_vitb16": {"embed_dim": 768, "depth": 12, "num_heads": 12, "patch_size": 16},
    "mocov3_resnet50_100ep": {"patch_size": 32},
    "mocov3_resnet50_300ep": {"patch_size": 32},
    "mocov3_resnet50_1000ep": {"patch_size": 32},
}

NAME_ALIASES = {
    "vits16": "mocov3_vits16",
    "vitb16": "mocov3_vitb16",
    "vits": "mocov3_vits16",
    "vitb": "mocov3_vitb16",
    "small": "mocov3_vits16",
    "base": "mocov3_vitb16",
    "resnet50": "mocov3_resnet50_1000ep",
    "r50": "mocov3_resnet50_1000ep",
    "resnet50_100ep": "mocov3_resnet50_100ep",
    "resnet50_300ep": "mocov3_resnet50_300ep",
    "resnet50_1000ep": "mocov3_resnet50_1000ep",
    # Upstream checkpoint stems.
    "vit-s-300ep": "mocov3_vits16",
    "vit-b-300ep": "mocov3_vitb16",
    "r-50-100ep": "mocov3_resnet50_100ep",
    "r-50-300ep": "mocov3_resnet50_300ep",
    "r-50-1000ep": "mocov3_resnet50_1000ep",
}

# The query encoder we evaluate, and the parts of the checkpoint that belong to
# the pretraining objective rather than the backbone.
_ENCODER_PREFIX = "module.base_encoder."
_DROP_PREFIXES = ("head.", "fc.")


def _canonicalize(model_name):
    """Map a user-supplied model name onto a key of ``model_name_to_url``."""
    name = model_name.lower().removesuffix(".pth.tar")
    for candidate in (name, NAME_ALIASES.get(name), f"mocov3_{name}"):
        if candidate in model_name_to_url:
            return candidate
    raise ValueError(
        f"Unrecognized MoCo v3 model '{model_name}'. Available models are: {list(model_name_to_url.keys())}."
    )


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
    Load a pretrained MoCo v3 model.

    Parameters
    ----------
    model_name : str
        One of the keys in ``model_name_to_url``, or a shorthand such as
        ``'vitb16'``, ``'r-50-1000ep'`` or ``'resnet50'``.
    pretrained_dir : str, optional
        Directory to cache weights in. Defaults to ``evals/_common/mocov3/.cache``.
    download : bool, default=True
        Whether to download weights if not already cached.
    drop_path : float, default=0.0
        Stochastic depth rate. Only supported for the ViT checkpoints.
    global_pool : bool, default=False
        For the ResNet-50 checkpoints, whether ``forward`` returns pooled
        features instead of the spatial token sequence. Ignored for ViTs.
    img_size : int, default=224
        Input image size. Position embeddings are bicubically resampled if this
        differs from the 224px the checkpoints were trained at.
    device : torch.device or str, optional
        Device to load the model onto.

    Returns
    -------
    model : nn.Module
        Loaded encoder, wrapped so it returns a ``(B, num_tokens, embed_dim)``
        token sequence.
    config : dict
        Model configuration info.
    """
    model_name = _canonicalize(model_name)
    model_config = MODEL_CONFIGS[model_name]
    patch_size = model_config["patch_size"]
    is_resnet = "resnet50" in model_name

    cache_dir = pretrained_dir if pretrained_dir else DEFAULT_CACHE
    weights_path = os.path.join(cache_dir, model_name_to_weights[model_name])
    download_weights(model_name_to_url[model_name], weights_path, download=download, description=model_name)

    logger.info(f"Loading MoCo v3 model '{model_name}' from {weights_path}")
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    state_dict = extract_state_dict(checkpoint, candidate_keys=("state_dict", "model"))

    # Keep only the base (query) encoder; discard the momentum encoder, the
    # predictor, and the encoder's projection head.
    state_dict = {k: v for k, v in state_dict.items() if k.startswith(_ENCODER_PREFIX)}
    if not state_dict:
        raise RuntimeError(f"No '{_ENCODER_PREFIX}*' weights found in the checkpoint for '{model_name}'.")
    state_dict = clean_state_dict(state_dict, strip_prefixes=(_ENCODER_PREFIX,), drop_prefixes=_DROP_PREFIXES)

    if is_resnet:
        if drop_path != 0.0:
            raise ValueError(f"MoCo v3 ResNet-50 does not support drop_path, but {drop_path} was requested.")
        model = build_resnet("resnet50")
        load_resnet_state_dict(model, state_dict, model_name=model_name)
        model = wrap_resnet(
            model,
            model_name,
            global_pool=global_pool,
            img_size=img_size,
            device=device,
            output_stride=patch_size,
        )
        config = resnet_config(model_name, patch_size, dataset_name="ImageNet-1k")
        return model, config

    model = build_timm_vit(
        embed_dim=model_config["embed_dim"],
        depth=model_config["depth"],
        num_heads=model_config["num_heads"],
        patch_size=patch_size,
        img_size=img_size,
        drop_path=drop_path,
    )
    load_vit_state_dict(model, state_dict, model_name=model_name)
    model.eval()

    wrapper = TimmViTWrapper(model, num_classes=0)
    wrapper.grid_size = (img_size // patch_size, img_size // patch_size)
    if device is not None:
        wrapper = wrapper.to(device)

    config = {
        "model_name": model_name,
        "patch_size": patch_size,
        "cls_tokens": 1,
        "reg_tokens": 0,
        "use_rope": False,
        "use_layer_scale": False,
        "dataset_name": "ImageNet-1k",
    }

    logger.info(f"Loaded MoCo v3 model '{model_name}' (ImageNet-1k)")

    return wrapper, config
