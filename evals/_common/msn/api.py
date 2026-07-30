"""
API for loading MSN (Masked Siamese Networks) pretrained models.

MSN is a prototype-based joint-embedding method: an anchor view with randomly
masked patches and an unmasked target view are both encoded, projected, and
soft-assigned to a set of learnable prototypes; the loss is a cross-entropy
between the two assignment distributions (the target's sharpened, produced by
an EMA teacher) plus a mean-entropy-maximization term that stops the assignment
collapsing onto a few prototypes. Masking acts purely as an augmentation --
nothing about the masked content is reconstructed or predicted -- which is what
separates MSN from I-JEPA despite the shared authors. It is the SwAV/DINO
prototype-clustering paradigm carried over to a ViT.

All released checkpoints are ImageNet-1k pretrained. Each stores only
``target_encoder`` (the EMA teacher backbone, ``module.``-prefixed, which is
what upstream's ``logistic_eval.py`` evaluates) and ``prototypes``. The
``module.fc.*`` entries inside ``target_encoder`` are MSN's 3-layer projection
head, not a classifier, and are dropped here.

MSN's ``src/deit.py`` is copy-pasted from timm, so the backbone keys are already
timm's and load into a stock ``timm`` VisionTransformer. Note that MSN's ViT-S
is the standard 6-head DeiT-S, unlike MoCo-v3's 12-head ViT-S.

References
----------
- Paper: "Masked Siamese Networks for Label-Efficient Learning",
  Assran et al., ECCV 2022. https://arxiv.org/abs/2204.07141
- Code: https://github.com/facebookresearch/msn
"""

import logging
import os
from inspect import getsourcefile

import torch

from ..downloads import download_weights
from ..timm_vit import TimmViTWrapper
from ..vit_builder import (
    build_timm_vit,
    clean_state_dict,
    extract_state_dict,
    load_vit_state_dict,
)

logger = logging.getLogger(__name__)

MSN_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(MSN_SOURCE_DIR, ".cache")

_BASE_URL = "https://dl.fbaipublicfiles.com/msn"

# Official MSN checkpoints, all ImageNet-1k pretrained.
# https://github.com/facebookresearch/msn#pre-trained-models
model_name_to_url = {
    "msn_vits16": f"{_BASE_URL}/vits16_800ep.pth.tar",
    "msn_vitb16": f"{_BASE_URL}/vitb16_600ep.pth.tar",
    "msn_vitl16": f"{_BASE_URL}/vitl16_600ep.pth.tar",
    # Small-patch variants. These are the paper's headline low-shot models, but
    # are expensive to evaluate: at 224px, /4 gives 3136 patch tokens and /7
    # gives 1024, against 196 for the /16 models.
    "msn_vitb4": f"{_BASE_URL}/vitb4_300ep.pth.tar",
    "msn_vitl7": f"{_BASE_URL}/vitl7_200ep.pth.tar",
}

# Local cache filenames, kept identical to the upstream filenames so a manually
# downloaded checkpoint drops straight into the cache directory.
model_name_to_weights = {name: os.path.basename(url) for name, url in model_name_to_url.items()}

# Architecture of each checkpoint, from the ``deit_*`` constructors in
# https://github.com/facebookresearch/msn/blob/main/src/deit.py
MODEL_CONFIGS = {
    "msn_vits16": {"embed_dim": 384, "depth": 12, "num_heads": 6, "patch_size": 16},
    "msn_vitb16": {"embed_dim": 768, "depth": 12, "num_heads": 12, "patch_size": 16},
    "msn_vitl16": {"embed_dim": 1024, "depth": 24, "num_heads": 16, "patch_size": 16},
    "msn_vitb4": {"embed_dim": 768, "depth": 12, "num_heads": 12, "patch_size": 4},
    "msn_vitl7": {"embed_dim": 1024, "depth": 24, "num_heads": 16, "patch_size": 7},
}

# Shorthand aliases accepted for --pretrained-checkpoint.
NAME_ALIASES = {
    "vits16": "msn_vits16",
    "vitb16": "msn_vitb16",
    "vitl16": "msn_vitl16",
    "vitb4": "msn_vitb4",
    "vitl7": "msn_vitl7",
    "small": "msn_vits16",
    "base": "msn_vitb16",
    "large": "msn_vitl16",
    # Upstream filename stems, so a checkpoint name copied from the MSN README works.
    "vits16_800ep": "msn_vits16",
    "vitb16_600ep": "msn_vitb16",
    "vitl16_600ep": "msn_vitl16",
    "vitb4_300ep": "msn_vitb4",
    "vitl7_200ep": "msn_vitl7",
}


def _canonicalize(model_name):
    """Map a user-supplied model name onto a key of ``model_name_to_url``."""
    name = model_name.lower().removesuffix(".pth.tar")
    for candidate in (name, NAME_ALIASES.get(name), f"msn_{name}"):
        if candidate in model_name_to_url:
            return candidate
    raise ValueError(f"Unrecognized MSN model '{model_name}'. Available models are: {list(model_name_to_url.keys())}.")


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
    Load a pretrained MSN model.

    Parameters
    ----------
    model_name : str
        One of the keys in ``model_name_to_url``, or a shorthand such as
        ``'vits16'`` or ``'large'``.
    pretrained_dir : str, optional
        Directory to cache weights in. Defaults to ``evals/_common/msn/.cache``.
    download : bool, default=True
        Whether to download weights if not already cached.
    drop_path : float, default=0.0
        Stochastic depth rate.
    global_pool : bool, default=False
        Unused; the wrapper always returns the full token sequence, and pooling
        is the probe head's job. Accepted for signature compatibility with the
        other third-party loaders.
    img_size : int, default=224
        Input image size. Position embeddings are bicubically resampled if this
        differs from the 224px the checkpoints were trained at.
    device : torch.device or str, optional
        Device to load the model onto.

    Returns
    -------
    model : TimmViTWrapper
        Loaded encoder, returning a ``(B, num_tokens, embed_dim)`` token sequence.
    config : dict
        Model configuration info.
    """
    model_name = _canonicalize(model_name)
    model_config = MODEL_CONFIGS[model_name]
    patch_size = model_config["patch_size"]

    cache_dir = pretrained_dir if pretrained_dir else DEFAULT_CACHE
    weights_path = os.path.join(cache_dir, model_name_to_weights[model_name])
    download_weights(model_name_to_url[model_name], weights_path, download=download, description=model_name)

    logger.info(f"Loading MSN model '{model_name}' from {weights_path}")
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    state_dict = extract_state_dict(checkpoint, candidate_keys=("target_encoder", "encoder"))
    # "fc." is MSN's projection head onto the prototype space, not a classifier.
    state_dict = clean_state_dict(state_dict, strip_prefixes=("module.",), drop_prefixes=("fc.",))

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

    logger.info(f"Loaded MSN model '{model_name}' (ImageNet-1k)")

    return wrapper, config
