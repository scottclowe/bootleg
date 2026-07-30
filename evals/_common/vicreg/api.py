"""
API for loading VICReg pretrained models.

VICReg ("variance-invariance-covariance regularization") is a non-contrastive
joint-embedding method: two views are encoded and the loss combines an
invariance term with explicit variance and covariance regularizers, so no
negatives, momentum encoder or stop-gradient is needed.

All released checkpoints are ImageNet-1k pretrained ResNets — VICReg never
released a ViT — so they are exposed through the shared ResNet token-sequence
wrapper. The ``x2`` variants widen the stem and all four stages, giving a
4096-d output rather than 2048-d.

The ``*.pth`` files are backbone-only state dicts in torchvision key naming;
the corresponding ``*_fullckpt.pth`` files additionally contain the expander
and optimizer state and are not needed here.

References
----------
- Paper: "VICReg: Variance-Invariance-Covariance Regularization for
  Self-Supervised Learning", Bardes et al., ICLR 2022.
  https://arxiv.org/abs/2105.04906
- Code: https://github.com/facebookresearch/vicreg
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
    strip_fc,
    wrap_resnet,
)
from ..vit_builder import clean_state_dict, extract_state_dict

logger = logging.getLogger(__name__)

VICREG_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(VICREG_SOURCE_DIR, ".cache")

_BASE_URL = "https://dl.fbaipublicfiles.com/vicreg"

# Official VICReg checkpoints, all ImageNet-1k pretrained.
# https://github.com/facebookresearch/vicreg#pretrained-models
model_name_to_url = {
    "vicreg_resnet50": f"{_BASE_URL}/resnet50.pth",
    "vicreg_resnet50x2": f"{_BASE_URL}/resnet50x2.pth",
    "vicreg_resnet200x2": f"{_BASE_URL}/resnet200x2.pth",
}

# Upstream filenames are bare (``resnet50.pth``), so prefix the cache filename
# with the method to keep the cache self-describing.
model_name_to_weights = {name: f"{name}.pth" for name in model_name_to_url}

MODEL_CONFIGS = {
    "vicreg_resnet50": {"arch": "resnet50", "widen": 1},
    "vicreg_resnet50x2": {"arch": "resnet50", "widen": 2},
    "vicreg_resnet200x2": {"arch": "resnet200", "widen": 2},
}

NAME_ALIASES = {
    "resnet50": "vicreg_resnet50",
    "resnet50x2": "vicreg_resnet50x2",
    "resnet200x2": "vicreg_resnet200x2",
    "r50": "vicreg_resnet50",
    "r50x2": "vicreg_resnet50x2",
    "r200x2": "vicreg_resnet200x2",
}

OUTPUT_STRIDE = 32


def _canonicalize(model_name):
    """Map a user-supplied model name onto a key of ``model_name_to_url``."""
    name = model_name.lower().removesuffix(".pth")
    for candidate in (name, NAME_ALIASES.get(name), f"vicreg_{name}"):
        if candidate in model_name_to_url:
            return candidate
    raise ValueError(
        f"Unrecognized VICReg model '{model_name}'. Available models are: {list(model_name_to_url.keys())}."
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
    Load a pretrained VICReg model.

    Parameters
    ----------
    model_name : str
        One of the keys in ``model_name_to_url``, or a shorthand such as
        ``'resnet50'`` or ``'r50x2'``.
    pretrained_dir : str, optional
        Directory to cache weights in. Defaults to ``evals/_common/vicreg/.cache``.
    download : bool, default=True
        Whether to download weights if not already cached.
    drop_path : float, default=0.0
        Not supported: VICReg's ResNets have no stochastic depth.
    global_pool : bool, default=False
        Whether ``forward`` returns pooled features instead of the spatial token
        sequence.
    img_size : int, default=224
        Input image size, used to record the token grid size.
    device : torch.device or str, optional
        Device to load the model onto.

    Returns
    -------
    model : ResNetEncoderWrapper
        Loaded backbone, returning a ``(B, num_tokens, embed_dim)`` token sequence.
    config : dict
        Model configuration info.
    """
    if drop_path != 0.0:
        raise ValueError(f"VICReg ResNets do not support drop_path, but {drop_path} was requested.")

    model_name = _canonicalize(model_name)
    model_config = MODEL_CONFIGS[model_name]

    cache_dir = pretrained_dir if pretrained_dir else DEFAULT_CACHE
    weights_path = os.path.join(cache_dir, model_name_to_weights[model_name])
    download_weights(model_name_to_url[model_name], weights_path, download=download, description=model_name)

    logger.info(f"Loading VICReg model '{model_name}' from {weights_path}")
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    state_dict = extract_state_dict(checkpoint, candidate_keys=("model", "state_dict"))
    state_dict = clean_state_dict(state_dict, strip_prefixes=("module.", "backbone."))

    model = build_resnet(model_config["arch"], widen=model_config["widen"])
    load_resnet_state_dict(model, strip_fc(state_dict), model_name=model_name)
    model = wrap_resnet(
        model,
        model_name,
        global_pool=global_pool,
        img_size=img_size,
        device=device,
        output_stride=OUTPUT_STRIDE,
    )

    config = resnet_config(model_name, OUTPUT_STRIDE, dataset_name="ImageNet-1k")

    logger.info(f"Loaded VICReg model '{model_name}' (ImageNet-1k)")

    return model, config
