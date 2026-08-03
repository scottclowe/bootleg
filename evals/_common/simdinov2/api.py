"""
API for loading SimDINOv2 pretrained models.

SimDINO simplifies DINO/DINOv2 by deleting the prototype head and the
centering/sharpening machinery that keep it from collapsing, and replacing them
with an explicit coding-rate regulariser: the loss is a cosine distance between
the student's and teacher's projected features plus a term that rewards a large
coding rate (log-determinant of the feature covariance), which is what keeps the
representation from collapsing. This removes the temperature schedules,
centering momentum, Sinkhorn iterations and prototype count from the recipe.

The backbone is unchanged from DINOv2 -- ``simdinov2/`` in the upstream repo is
a fork of ``dinov2/`` with the loss and head swapped out, and the eval-path
modules (patch embed, blocks, attention, layer scale, position-embedding
interpolation) are numerically identical. The released weights therefore load
straight into upstream's ``DinoVisionTransformer``, which is what this module
builds.

The released checkpoints are the full training state (``teacher``, ``student``,
optimizer, ...). We take the ``teacher`` -- the EMA target encoder, which is
what the DINO family evaluates -- and keep only its ``backbone.`` keys, dropping
``dino_head.*`` (the projection onto the coding-rate objective, not a
classifier). The teacher's blocks are stored in DINOv2's chunked layout
(``blocks.{chunk}.{index}.``, from ``block_chunks=4``) and are flattened here so
they load into the unchunked model the official hub entrypoints build.

Only the v2 models are supported here. SimDINO (v1) is built on the DINO-v1
codebase, not this one, and its checkpoints do not load into this architecture.

References
----------
- Paper: "Simplifying DINO via Coding Rate Regularization",
  Wu et al., ICML 2025. https://arxiv.org/abs/2502.10385
- Code: https://github.com/RobinWu218/SimDINO
"""

import logging
import os
import re
from inspect import getsourcefile

import torch

from ..dinov2.api import DINOv2Wrapper, build_dinov2_vit
from ..downloads import download_gdrive_weights
from ..vit_builder import extract_state_dict

logger = logging.getLogger(__name__)

SIMDINOV2_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(SIMDINOV2_SOURCE_DIR, ".cache")

# Google Drive file ids of the official SimDINOv2 checkpoints, from the model
# table in https://github.com/RobinWu218/SimDINO#pretrained-models
model_name_to_gdrive_id = {
    "simdinov2_vitb16": "1g_f3aEFdfiKCn8IH11Y4FwtEDu1pPbQv",
    "simdinov2_vitl16": "1IotEWszh1chGtzwl8X_ul6j3ACT7Tn6i",
}

# Kept for interface parity with the other third-party families, whose loaders
# are keyed on a plain URL. Google Drive share links are not directly
# downloadable, so the id above is what is actually used.
model_name_to_url = {
    name: f"https://drive.google.com/file/d/{file_id}/view" for name, file_id in model_name_to_gdrive_id.items()
}

model_name_to_weights = {name: f"{name}.pth" for name in model_name_to_gdrive_id}

# Architecture of each checkpoint. Geometry follows DINOv2's ViT-B/ViT-L; the
# patch size is 16 rather than 14 (SimDINOv2's ``ssl_default_config.yaml``).
MODEL_CONFIGS = {
    "simdinov2_vitb16": {"embed_dim": 768, "depth": 12, "num_heads": 12, "patch_size": 16},
    "simdinov2_vitl16": {"embed_dim": 1024, "depth": 24, "num_heads": 16, "patch_size": 16},
}

# Settings shared by every checkpoint released from the SimDINO repository,
# taken from simdinov2/configs/ssl_default_config.yaml. These also apply to the
# repo's reproduced DINOv2 ImageNet-1k baselines, which evals/_common/dinov2
# loads through this module.
#
# interpolate_offset=0.0 with antialiasing is DINOv2's post-registers behaviour;
# the difference from the original 0.1/no-antialias only shows up away from the
# pretraining resolution, where interpolate_pos_encoding actually runs.
SIMDINO_REPO_ARCH = {
    "num_register_tokens": 4,
    "init_values": 1.0e-5,  # layerscale
    "interpolate_antialias": True,
    "interpolate_offset": 0.0,
}

# Resolution the checkpoints were pretrained at (``global_crops_size``). Fixes
# the stored pos_embed grid; other eval resolutions are interpolated at forward
# time, as for the official DINOv2 models.
PRETRAIN_IMG_SIZE = 224

# Shorthand aliases accepted for --pretrained-checkpoint.
NAME_ALIASES = {
    "vitb16": "simdinov2_vitb16",
    "vitl16": "simdinov2_vitl16",
    "vitb": "simdinov2_vitb16",
    "vitl": "simdinov2_vitl16",
    "base": "simdinov2_vitb16",
    "large": "simdinov2_vitl16",
}

# Non-backbone entries in the teacher state dict. SimDINOv2 sets
# `remove_last_layer: true`, so there is no `dino_head.last_layer`, and
# `separate_head: false`, so there is no `ibot_head` -- but the repo's DINOv2
# baselines, loaded through the same code, have both.
_HEAD_PREFIXES = ("dino_head.", "ibot_head.")

_BACKBONE_PREFIX = "backbone."

# blocks.{chunk}.{absolute_index}. -> blocks.{absolute_index}.
_CHUNKED_BLOCK = re.compile(r"^blocks\.\d+\.(\d+)\.")


def _canonicalize(model_name):
    """Map a user-supplied model name onto a key of ``model_name_to_url``."""
    name = model_name.lower().removesuffix(".pth").removesuffix(".pth.tar")
    for candidate in (name, NAME_ALIASES.get(name), f"simdinov2_{name}"):
        if candidate in model_name_to_url:
            return candidate
    raise ValueError(
        f"Unrecognized SimDINOv2 model '{model_name}'. Available models are: {list(model_name_to_url.keys())}."
    )


def convert_state_dict(state_dict):
    """
    Turn a SimDINO-repo teacher state dict into upstream DINOv2 backbone keys.

    Keeps only the ``backbone.`` entries (dropping the DINO/iBOT projection
    heads) and flattens DINOv2's chunked block layout, so the result loads into
    a ``DinoVisionTransformer`` built with ``block_chunks=0``.

    Parameters
    ----------
    state_dict : dict
        The ``teacher`` sub-dict of a SimDINO-repo checkpoint.

    Returns
    -------
    dict
        Backbone-only state dict in upstream DINOv2 naming.
    """
    converted = {}
    for key, value in state_dict.items():
        if not key.startswith(_BACKBONE_PREFIX):
            if not key.startswith(_HEAD_PREFIXES):
                logger.debug(f"Dropping unrecognized checkpoint key '{key}'")
            continue
        new_key = key[len(_BACKBONE_PREFIX) :]
        new_key = _CHUNKED_BLOCK.sub(r"blocks.\1.", new_key)
        converted[new_key] = value

    if not converted:
        raise ValueError(
            f"No '{_BACKBONE_PREFIX}' weights found in the checkpoint. "
            f"Its keys start with: {sorted({k.split('.')[0] for k in state_dict})}."
        )
    return converted


def load_simdino_repo_checkpoint(
    weights_path,
    model_config,
    model_name="model",
    download=True,
):
    """
    Build a DINOv2 backbone and strictly load a SimDINO-repository checkpoint.

    Shared by this module and :mod:`evals._common.dinov2`, whose two
    ImageNet-1k models are the DINOv2 baselines trained in the same repository
    and so ship in exactly this format.

    Parameters
    ----------
    weights_path : str
        Path to the downloaded checkpoint.
    model_config : dict
        ``embed_dim`` / ``depth`` / ``num_heads`` / ``patch_size``.
    model_name : str, default="model"
        Name used in log and error messages.
    download : bool, default=True
        Whether fetching the upstream DINOv2 source is permitted.

    Returns
    -------
    nn.Module
        A ``DinoVisionTransformer`` in eval mode with the checkpoint's weights.
    """
    model = build_dinov2_vit(
        embed_dim=model_config["embed_dim"],
        depth=model_config["depth"],
        num_heads=model_config["num_heads"],
        patch_size=model_config["patch_size"],
        img_size=PRETRAIN_IMG_SIZE,
        download=download,
        **SIMDINO_REPO_ARCH,
    )

    logger.info(f"Loading SimDINO-format weights for '{model_name}' from {weights_path}")
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    state_dict = extract_state_dict(checkpoint, candidate_keys=("teacher", "model", "state_dict"))
    state_dict = convert_state_dict(state_dict)

    # Strict: a mismatch here means the wrong architecture was built, and a
    # partial load would silently evaluate an encoder with random blocks.
    model.load_state_dict(state_dict, strict=True)
    logger.info(f"Loaded backbone weights for '{model_name}' ({len(state_dict)} tensors)")

    model.eval()
    return model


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
    Load a pretrained SimDINOv2 model.

    Parameters
    ----------
    model_name : str
        One of the keys in ``model_name_to_url``, or a shorthand such as
        ``'vitb16'`` or ``'large'``.
    pretrained_dir : str, optional
        Directory to cache weights in. Defaults to
        ``evals/_common/simdinov2/.cache``.
    download : bool, default=True
        Whether to download weights if not already cached.
    drop_path : float, default=0.0
        Unsupported; the released models are evaluated without stochastic depth.
    global_pool : bool, default=False
        Whether the wrapper returns the pooled CLS feature (True) or the full
        token sequence (False).
    img_size : int, default=224
        Input image size. Position embeddings are interpolated at forward time
        if this differs from the 224px the checkpoints were pretrained at.
    device : torch.device or str, optional
        Device to load the model onto.

    Returns
    -------
    model : DINOv2Wrapper
        Loaded encoder, returning a ``(B, 1 + 4 + num_patches, embed_dim)``
        token sequence: CLS, then the four register tokens, then the patches.
    config : dict
        Model configuration info.

    Notes
    -----
    The weights are hosted on Google Drive, which needs ``gdown`` and outbound
    internet -- fetch them on a login node before submitting cluster jobs. The
    upstream DINOv2 source is likewise fetched through ``torch.hub`` on first
    use, so warm both caches together.
    """
    if drop_path != 0.0:
        raise ValueError(f"simdinov2 pretrained models only support drop_path = 0.0, but {drop_path} was requested")

    model_name = _canonicalize(model_name)
    model_config = MODEL_CONFIGS[model_name]
    patch_size = model_config["patch_size"]

    cache_dir = pretrained_dir if pretrained_dir else DEFAULT_CACHE
    weights_path = os.path.join(cache_dir, model_name_to_weights[model_name])
    download_gdrive_weights(
        model_name_to_gdrive_id[model_name],
        weights_path,
        download=download,
        description=model_name,
    )

    model = load_simdino_repo_checkpoint(
        weights_path,
        model_config,
        model_name=model_name,
        download=download,
    )

    wrapper = DINOv2Wrapper(model, global_pool=global_pool)
    wrapper.grid_size = (img_size // patch_size, img_size // patch_size)
    if device is not None:
        wrapper = wrapper.to(device)

    config = {
        "model_name": model_name,
        "patch_size": patch_size,
        "cls_tokens": 1,
        "reg_tokens": SIMDINO_REPO_ARCH["num_register_tokens"],
        "use_rope": False,
        "use_layer_scale": True,
        "dataset_name": "ImageNet-1k",
    }

    logger.info(f"Loaded SimDINOv2 model '{model_name}' (ImageNet-1k)")

    return wrapper, config
