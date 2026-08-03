"""
API for loading the official I-JEPA pretrained models released by Meta.

I-JEPA predicts the representations of masked target blocks from a context
block, entirely in latent space: a context encoder sees the visible patches, a
narrow predictor is conditioned on the target positions, and the regression
targets come from an EMA teacher (the "target encoder") that sees the full
image. This repository is a fork of that codebase, so no architecture needs
vendoring -- the released weights load straight into
``src.models.vision_transformer.VisionTransformer`` with this fork's
Bootleg-specific options left at their defaults (no CLS token, no register
tokens, no RoPE, no layer scale, fixed 2-D sincos position embeddings), which is
exactly the upstream architecture. The state dicts were checked key-for-key
against a freshly built ``vit_huge(patch_size=14)``.

Only four checkpoints were released, all ViT-H or ViT-g; there is no official
ViT-B or ViT-L. Evaluation uses ``target_encoder`` (the EMA teacher), which is
what the paper reports and what upstream's own checkpoints are keyed on;
``checkpoint_key='encoder'`` selects the context encoder instead.

Note on disk: the released files are *full training states* -- context encoder,
predictor, target encoder, and the AdamW moments -- so they run 10.4 GB (ViT-H)
to 16.5 GB (ViT-g), roughly three quarters of which is optimizer state we have
no use for. :func:`_ensure_slim_checkpoint` therefore downloads once, writes a
backbone-only file (~2.5 GB / ~4 GB), and deletes the full download again unless
it was already sitting in the cache when we got there (i.e. a user put it
there). Loading afterwards only ever touches the slim file.

References
----------
- Paper: "Self-Supervised Learning from Images with a Joint-Embedding
  Predictive Architecture", Assran et al., CVPR 2023.
  https://arxiv.org/abs/2301.08243
- Code: https://github.com/facebookresearch/ijepa
"""

import logging
import math
import os
from inspect import getsourcefile

import torch

from src.models import vision_transformer as vit_models

from ..downloads import download_weights
from ..utils import resample_abs_pos_embed

logger = logging.getLogger(__name__)

IJEPA_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(IJEPA_SOURCE_DIR, ".cache")

_BASE_URL = "https://dl.fbaipublicfiles.com/ijepa"

# The four official checkpoints.
# https://github.com/facebookresearch/ijepa#pretrained-models
model_name_to_url = {
    "ijepa_vith14_in1k": f"{_BASE_URL}/IN1K-vit.h.14-300e.pth.tar",
    "ijepa_vith16_448_in1k": f"{_BASE_URL}/IN1K-vit.h.16-448px-300e.pth.tar",
    "ijepa_vith14_in22k": f"{_BASE_URL}/IN22K-vit.h.14-900e.pth.tar",
    "ijepa_vitg16_in22k": f"{_BASE_URL}/IN22K-vit.g.16-600e.pth.tar",
}

# Local cache filenames, kept identical to the upstream filenames so a manually
# downloaded checkpoint drops straight into the cache directory.
model_name_to_weights = {name: os.path.basename(url) for name, url in model_name_to_url.items()}

# Architecture and pretraining setup of each checkpoint. ``arch`` names a
# constructor in src.models.vision_transformer; the widths/depths there are
# unchanged from upstream (ViT-H = 1280x32x16 heads, ViT-g = 1408x40x16 heads
# with mlp_ratio 48/11).
#
# ``epochs`` follows the README's table rather than the filenames, which
# disagree for the two ImageNet-22k entries: the files are named ``-900e`` and
# ``-600e`` but the table (and the linked configs, in22k_vith14_ep66.yaml /
# in22k_vitg16_ep44.yaml) say 66 and 44 epochs.
MODEL_CONFIGS = {
    "ijepa_vith14_in1k": {
        "arch": "vit_huge",
        "patch_size": 14,
        "train_img_size": 224,
        "epochs": 300,
        "dataset_name": "ImageNet-1k",
    },
    "ijepa_vith16_448_in1k": {
        "arch": "vit_huge",
        "patch_size": 16,
        "train_img_size": 448,
        "epochs": 300,
        "dataset_name": "ImageNet-1k",
    },
    "ijepa_vith14_in22k": {
        "arch": "vit_huge",
        "patch_size": 14,
        "train_img_size": 224,
        "epochs": 66,
        "dataset_name": "ImageNet-22k",
    },
    "ijepa_vitg16_in22k": {
        "arch": "vit_giant",
        "patch_size": 16,
        "train_img_size": 224,
        "epochs": 44,
        "dataset_name": "ImageNet-22k",
    },
}

# Shorthand aliases accepted for --pretrained-checkpoint.
NAME_ALIASES = {
    "vith14": "ijepa_vith14_in1k",
    "vith16_448": "ijepa_vith16_448_in1k",
    "vith16": "ijepa_vith16_448_in1k",  # the only released /16 ViT-H is the 448px one
    "vith14_in22k": "ijepa_vith14_in22k",
    "vitg16": "ijepa_vitg16_in22k",  # the only released ViT-g is IN22K
    "vitg16_in22k": "ijepa_vitg16_in22k",
    "huge": "ijepa_vith14_in1k",
    "giant": "ijepa_vitg16_in22k",
    # Upstream filename stems, so a name copied from the I-JEPA README works.
    "in1k-vit.h.14-300e": "ijepa_vith14_in1k",
    "in1k-vit.h.16-448px-300e": "ijepa_vith16_448_in1k",
    "in22k-vit.h.14-900e": "ijepa_vith14_in22k",
    "in22k-vit.g.16-600e": "ijepa_vitg16_in22k",
}

# Entries of the released checkpoints that hold a ViT backbone. "target_encoder"
# is the EMA teacher (what the paper evaluates); "encoder" is the context
# encoder, which only ever sees masked inputs during pretraining.
CHECKPOINT_KEYS = ("target_encoder", "encoder")


def _canonicalize(model_name):
    """Map a user-supplied model name onto a key of ``model_name_to_url``."""
    name = model_name.lower().removesuffix(".pth.tar")
    for candidate in (name, NAME_ALIASES.get(name), f"ijepa_{name}"):
        if candidate in model_name_to_url:
            return candidate
    raise ValueError(
        f"Unrecognized I-JEPA model '{model_name}'. Available models are: {list(model_name_to_url.keys())}."
    )


def _slim_checkpoint(full_path, slim_path, model_name, checkpoint_key):
    """
    Write a backbone-only copy of a full I-JEPA training checkpoint.

    The full file is memory-mapped so the optimizer state (three quarters of it)
    is never paged in; only the requested encoder's tensors are read.

    Parameters
    ----------
    full_path : str
        Path to the released ``.pth.tar`` training state.
    slim_path : str
        Path to write the backbone-only checkpoint to.
    model_name : str
        Canonical model name, recorded in the slim file for provenance.
    checkpoint_key : str
        Which encoder to keep, one of :data:`CHECKPOINT_KEYS`.
    """
    logger.info(f"Extracting '{checkpoint_key}' from {full_path} -> {slim_path}")
    checkpoint = torch.load(full_path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint_key not in checkpoint:
        raise KeyError(
            f"Checkpoint {full_path} has no '{checkpoint_key}' entry; it contains {sorted(checkpoint.keys())}."
        )
    # Weights were saved under DDP, and .clone() detaches them from the mmap so
    # the full file can be deleted straight afterwards.
    state_dict = {key.removeprefix("module."): value.clone() for key, value in checkpoint[checkpoint_key].items()}
    payload = {
        "state_dict": state_dict,
        "model_name": model_name,
        "checkpoint_key": checkpoint_key,
        "epoch": checkpoint.get("epoch"),
        "source_url": model_name_to_url[model_name],
    }
    # Write-then-rename, so an interrupted conversion cannot leave behind a
    # truncated file that looks cached.
    tmp_path = f"{slim_path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, slim_path)
    logger.info(f"Wrote {len(state_dict)} backbone tensors to {slim_path}")


def _ensure_slim_checkpoint(model_name, cache_dir, checkpoint_key, download=True):
    """
    Return the path to the backbone-only checkpoint, creating it if necessary.

    On a miss this downloads the full (10-16 GB) training state, extracts the
    requested encoder, and removes the download again -- unless it was already
    cached before this call, in which case a user placed it there and it is left
    alone. Under distributed evaluation only rank 0 downloads and converts.

    Parameters
    ----------
    model_name : str
        Canonical model name, a key of :data:`model_name_to_url`.
    cache_dir : str
        Directory holding the cached weights.
    checkpoint_key : str
        Which encoder to extract, one of :data:`CHECKPOINT_KEYS`.
    download : bool, default=True
        Whether downloading is permitted.

    Returns
    -------
    str
        Path to the slim checkpoint.
    """
    slim_path = os.path.join(cache_dir, f"{model_name}.{checkpoint_key}.pth")
    if os.path.isfile(slim_path):
        return slim_path

    is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0

    full_path = os.path.join(cache_dir, model_name_to_weights[model_name])
    was_cached = os.path.isfile(full_path)
    # All ranks call this; it downloads on rank 0 and barriers internally.
    download_weights(model_name_to_url[model_name], full_path, download=download, description=model_name)

    if rank == 0:
        _slim_checkpoint(full_path, slim_path, model_name, checkpoint_key)
        if not was_cached:
            logger.info(f"Removing the full training state {full_path} now that the backbone has been extracted")
            os.remove(full_path)
    if is_distributed:
        torch.distributed.barrier()

    if not os.path.isfile(slim_path):
        raise FileNotFoundError(f"Backbone checkpoint not found: {slim_path}")
    return slim_path


def load_pretrained_model(
    model_name,
    pretrained_dir=None,
    download=True,
    drop_path=0.0,
    global_pool=False,
    img_size=224,
    device=None,
    checkpoint_key="target_encoder",
):
    """
    Load an official I-JEPA model.

    Parameters
    ----------
    model_name : str
        One of the keys in ``model_name_to_url``, or a shorthand such as
        ``'vith14'`` or ``'huge'``.
    pretrained_dir : str, optional
        Directory to cache weights in. Defaults to ``evals/_common/ijepa/.cache``.
    download : bool, default=True
        Whether to download weights if not already cached.
    drop_path : float, default=0.0
        Stochastic depth rate.
    global_pool : bool, default=False
        Unused; the encoder always returns the full token sequence, and pooling
        is the probe head's job. Accepted for signature compatibility with the
        other third-party loaders.
    img_size : int, default=224
        Input image size. Position embeddings are bicubically resampled if this
        differs from the resolution the checkpoint was trained at -- note that
        ``ijepa_vith16_448_in1k`` was trained at 448px, not 224px.
    device : torch.device or str, optional
        Device to load the model onto.
    checkpoint_key : str, default="target_encoder"
        Which encoder to load, one of :data:`CHECKPOINT_KEYS`.

    Returns
    -------
    model : src.models.vision_transformer.VisionTransformer
        Loaded encoder, returning a ``(B, num_patches, embed_dim)`` token
        sequence. This is the same class ``src.helper.init_model`` returns, so
        ``forward_layers`` and the rest of the native API are available.
    config : dict
        Model configuration info.
    """
    model_name = _canonicalize(model_name)
    spec = MODEL_CONFIGS[model_name]
    patch_size = spec["patch_size"]

    if checkpoint_key is None:
        checkpoint_key = "target_encoder"
    if checkpoint_key not in CHECKPOINT_KEYS:
        raise ValueError(
            f"I-JEPA checkpoints hold no '{checkpoint_key}' encoder; checkpoint_key must be one of"
            f" {list(CHECKPOINT_KEYS)}."
        )

    cache_dir = pretrained_dir if pretrained_dir else DEFAULT_CACHE
    slim_path = _ensure_slim_checkpoint(model_name, cache_dir, checkpoint_key, download=download)

    logger.info(f"Loading I-JEPA model '{model_name}' ({checkpoint_key}) from {slim_path}")
    payload = torch.load(slim_path, map_location="cpu", weights_only=True)
    state_dict = dict(payload["state_dict"])

    if img_size != spec["train_img_size"]:
        logger.warning(
            f"'{model_name}' was pretrained at {spec['train_img_size']}px but is being evaluated at {img_size}px;"
            " its position embeddings will be resampled."
        )

    model = getattr(vit_models, spec["arch"])(
        patch_size=patch_size,
        img_size=img_size,
        drop_path_rate=drop_path,
    )

    ckpt_pos_embed = state_dict.get("pos_embed")
    if ckpt_pos_embed is not None and ckpt_pos_embed.shape != model.pos_embed.shape:
        num_old = ckpt_pos_embed.shape[1]
        old_grid = int(round(math.sqrt(num_old)))
        if old_grid * old_grid != num_old:
            raise ValueError(f"Checkpoint position embedding has {num_old} tokens, which is not a square grid.")
        logger.info(
            f"Resampling '{model_name}' position embedding from grid ({old_grid}, {old_grid})"
            f" to {tuple(model.grid_size)}"
        )
        state_dict["pos_embed"] = resample_abs_pos_embed(
            ckpt_pos_embed,
            new_size=list(model.grid_size),
            old_size=(old_grid, old_grid),
        )

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"Architecture mismatch loading '{model_name}' ({checkpoint_key}):"
            f" missing={list(missing)}, unexpected={list(unexpected)}."
        )
    logger.info(f"Loaded backbone weights for '{model_name}' ({len(state_dict)} tensors)")
    model.eval()

    if device is not None:
        model = model.to(device)

    config = {
        "model_name": model_name,
        "patch_size": patch_size,
        "cls_tokens": 0,
        "reg_tokens": 0,
        "use_rope": False,
        "use_layer_scale": False,
        "dataset_name": spec["dataset_name"],
    }

    logger.info(
        f"Loaded I-JEPA model '{model_name}' ({spec['arch']}/{patch_size},"
        f" {spec['dataset_name']}, {spec['epochs']} epochs)"
    )

    return model, config
