"""
API for loading iBOT pretrained models.

iBOT ("image BERT pre-training with online tokenizer") adds a masked-image
-modelling objective to DINO's self-distillation, using the momentum teacher as
the tokenizer. Its ViT is DINO's ViT, so the released backbones load into a
stock ``timm`` VisionTransformer.

Checkpoint variants
-------------------
- ``checkpoint_teacher.pth`` — the teacher backbone; this is what iBOT's own
  linear-probe and k-NN evaluations use, and the default here.
- ``checkpoint_student.pth`` — released *instead of* the teacher for the
  ImageNet-22k runs.
- ``checkpoint.pth`` — the full training state (student + teacher + heads +
  optimizer); we prefer the smaller backbone-only files.
- ``*_rand_mask`` — ablation runs that use random block masking instead of
  iBOT's default blockwise masking.

References
----------
- Paper: "iBOT: Image BERT Pre-Training with Online Tokenizer",
  Zhou et al., ICLR 2022. https://arxiv.org/abs/2111.07832
- Code: https://github.com/bytedance/ibot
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

IBOT_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(IBOT_SOURCE_DIR, ".cache")

_BASE_URL = "https://lf3-nlp-opensource.bytetos.com/obj/nlp-opensource/archive/2022/ibot"

# Official iBOT checkpoints.
# https://github.com/bytedance/ibot#pre-trained-models
# The ImageNet-22k runs release the student rather than the teacher.
model_name_to_url = {
    "ibot_vits16": f"{_BASE_URL}/vits_16/checkpoint_teacher.pth",
    "ibot_vitb16": f"{_BASE_URL}/vitb_16/checkpoint_teacher.pth",
    "ibot_vitl16": f"{_BASE_URL}/vitl_16/checkpoint_teacher.pth",
    "ibot_vitb16_rand_mask": f"{_BASE_URL}/vitb_16_rand_mask/checkpoint_teacher.pth",
    "ibot_vitl16_rand_mask": f"{_BASE_URL}/vitl_16_rand_mask/checkpoint_teacher.pth",
    "ibot_vitb16_in22k": f"{_BASE_URL}/vitb_16_pt22k/checkpoint_student.pth",
    "ibot_vitl16_in22k": f"{_BASE_URL}/vitl_16_pt22k/checkpoint_student.pth",
}

# Upstream filenames are all ``checkpoint_{teacher,student}.pth``, so the cache
# filename is derived from our own model name to keep the files distinguishable.
model_name_to_weights = {
    name: f"{name}_{os.path.basename(url).removeprefix('checkpoint_')}" for name, url in model_name_to_url.items()
}

MODEL_CONFIGS = {
    "ibot_vits16": {"embed_dim": 384, "depth": 12, "num_heads": 6, "patch_size": 16, "dataset_name": "ImageNet-1k"},
    "ibot_vitb16": {"embed_dim": 768, "depth": 12, "num_heads": 12, "patch_size": 16, "dataset_name": "ImageNet-1k"},
    "ibot_vitl16": {"embed_dim": 1024, "depth": 24, "num_heads": 16, "patch_size": 16, "dataset_name": "ImageNet-1k"},
    "ibot_vitb16_rand_mask": {
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "patch_size": 16,
        "dataset_name": "ImageNet-1k",
    },
    "ibot_vitl16_rand_mask": {
        "embed_dim": 1024,
        "depth": 24,
        "num_heads": 16,
        "patch_size": 16,
        "dataset_name": "ImageNet-1k",
    },
    "ibot_vitb16_in22k": {
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "patch_size": 16,
        "dataset_name": "ImageNet-22k",
    },
    "ibot_vitl16_in22k": {
        "embed_dim": 1024,
        "depth": 24,
        "num_heads": 16,
        "patch_size": 16,
        "dataset_name": "ImageNet-22k",
    },
}

NAME_ALIASES = {
    "vits16": "ibot_vits16",
    "vitb16": "ibot_vitb16",
    "vitl16": "ibot_vitl16",
    "small": "ibot_vits16",
    "base": "ibot_vitb16",
    "large": "ibot_vitl16",
    # Upstream directory names.
    "vits_16": "ibot_vits16",
    "vitb_16": "ibot_vitb16",
    "vitl_16": "ibot_vitl16",
    "vitb_16_rand_mask": "ibot_vitb16_rand_mask",
    "vitl_16_rand_mask": "ibot_vitl16_rand_mask",
    "vitb_16_pt22k": "ibot_vitb16_in22k",
    "vitl_16_pt22k": "ibot_vitl16_in22k",
}

# iBOT's ViT keeps a learned mask token for its MIM objective. It is not part of
# the backbone forward pass at evaluation time, so it is dropped rather than
# treated as an architecture mismatch.
_DROP_PREFIXES = ("masked_embed", "mask_token", "head.")


def _canonicalize(model_name):
    """Map a user-supplied model name onto a key of ``model_name_to_url``."""
    name = model_name.lower()
    for candidate in (name, NAME_ALIASES.get(name), f"ibot_{name}"):
        if candidate in model_name_to_url:
            return candidate
    raise ValueError(f"Unrecognized iBOT model '{model_name}'. Available models are: {list(model_name_to_url.keys())}.")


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
    Load a pretrained iBOT model.

    Parameters
    ----------
    model_name : str
        One of the keys in ``model_name_to_url``, or a shorthand such as
        ``'vitb16'`` or ``'vitl_16_pt22k'``.
    pretrained_dir : str, optional
        Directory to cache weights in. Defaults to ``evals/_common/ibot/.cache``.
    download : bool, default=True
        Whether to download weights if not already cached.
    drop_path : float, default=0.0
        Stochastic depth rate.
    global_pool : bool, default=False
        Accepted for API compatibility; the wrapper always returns the full
        token sequence and the probe head decides how to pool it.
    img_size : int, default=224
        Input image size. Position embeddings are bicubically resampled if this
        differs from the 224px the checkpoints were trained at.
    device : torch.device or str, optional
        Device to load the model onto.

    Returns
    -------
    model : nn.Module
        ``TimmViTWrapper`` around the loaded backbone.
    config : dict
        Model configuration info.
    """
    model_name = _canonicalize(model_name)
    model_config = MODEL_CONFIGS[model_name]
    patch_size = model_config["patch_size"]

    cache_dir = pretrained_dir if pretrained_dir else DEFAULT_CACHE
    weights_path = os.path.join(cache_dir, model_name_to_weights[model_name])
    download_weights(model_name_to_url[model_name], weights_path, download=download, description=model_name)

    logger.info(f"Loading iBOT model '{model_name}' from {weights_path}")
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    state_dict = extract_state_dict(checkpoint, candidate_keys=("state_dict", "teacher", "student", "model"))
    state_dict = clean_state_dict(state_dict, strip_prefixes=("module.", "backbone."), drop_prefixes=_DROP_PREFIXES)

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
        "dataset_name": model_config["dataset_name"],
    }

    logger.info(f"Loaded iBOT model '{model_name}' ({model_config['dataset_name']})")

    return wrapper, config
