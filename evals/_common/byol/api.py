"""
API for loading BYOL pretrained models.

BYOL ("bootstrap your own latent") trains an online network to predict a
momentum target network's projection of a second view, with no negatives and no
contrastive term; collapse is avoided by the predictor plus the target's
stop-gradient.

DeepMind released BYOL only as JAX/Haiku pickles, so the checkpoints are
converted to PyTorch on first use and the result is cached alongside the
original file. See :mod:`evals._common.byol.convert` for what the conversion
involves. Both released checkpoints are ImageNet-1k pretrained ResNets — BYOL
has no ViT variant — so they are exposed through the shared ResNet
token-sequence wrapper.

References
----------
- Paper: "Bootstrap Your Own Latent: A New Approach to Self-Supervised
  Learning", Grill et al., NeurIPS 2020. https://arxiv.org/abs/2006.07733
- Code: https://github.com/google-deepmind/deepmind-research/tree/master/byol
"""

import logging
import os
from inspect import getsourcefile

import torch
import torch.nn as nn

from ..downloads import download_weights
from ..resnet_encoder import (
    build_resnet,
    load_resnet_state_dict,
    resnet_config,
    wrap_resnet,
)
from .convert import (
    convert_backbone,
    convert_classifier,
    load_jax_checkpoint,
    to_same_padding,
)

logger = logging.getLogger(__name__)

BYOL_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(BYOL_SOURCE_DIR, ".cache")

_BASE_URL = "https://storage.googleapis.com/deepmind-byol/checkpoints"

# Official BYOL checkpoints, both ImageNet-1k pretrained. These are the only two
# still served from the public bucket.
model_name_to_url = {
    "byol_resnet50": f"{_BASE_URL}/pretrain_res50x1.pkl",
    "byol_resnet200x2": f"{_BASE_URL}/pretrain_res200x2.pkl",
}

model_name_to_weights = {name: os.path.basename(url) for name, url in model_name_to_url.items()}

MODEL_CONFIGS = {
    "byol_resnet50": {"arch": "resnet50", "widen": 1},
    "byol_resnet200x2": {"arch": "resnet200", "widen": 2},
}

NAME_ALIASES = {
    "resnet50": "byol_resnet50",
    "resnet50x1": "byol_resnet50",
    "res50x1": "byol_resnet50",
    "r50": "byol_resnet50",
    "resnet200x2": "byol_resnet200x2",
    "res200x2": "byol_resnet200x2",
    "r200x2": "byol_resnet200x2",
    "pretrain_res50x1": "byol_resnet50",
    "pretrain_res200x2": "byol_resnet200x2",
}

OUTPUT_STRIDE = 32


def _canonicalize(model_name):
    """Map a user-supplied model name onto a key of ``model_name_to_url``."""
    name = model_name.lower().removesuffix(".pkl")
    for candidate in (name, NAME_ALIASES.get(name), f"byol_{name}"):
        if candidate in model_name_to_url:
            return candidate
    raise ValueError(f"Unrecognized BYOL model '{model_name}'. Available models are: {list(model_name_to_url.keys())}.")


def _convert_checkpoint(jax_path, torch_path, model_name):
    """Convert a BYOL JAX pickle to a PyTorch checkpoint at ``torch_path``."""
    logger.info(f"Converting BYOL JAX checkpoint for '{model_name}':\n\t{jax_path}\n\t-> {torch_path}")
    online_params, online_state = load_jax_checkpoint(jax_path)
    converted = {
        "state_dict": convert_backbone(online_params, online_state),
        "classifier": convert_classifier(online_params),
    }
    # Write then rename, so an interrupted conversion cannot leave behind a
    # truncated file that later runs would treat as a valid cache entry.
    tmp_path = f"{torch_path}.tmp"
    torch.save(converted, tmp_path)
    os.replace(tmp_path, torch_path)
    return converted


def _load_or_convert(jax_path, torch_path, model_name):
    """Load the cached PyTorch conversion, creating it from the pickle if needed."""
    is_distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0

    if not os.path.isfile(torch_path):
        if rank == 0:
            _convert_checkpoint(jax_path, torch_path, model_name)
        if is_distributed:
            torch.distributed.barrier()

    return torch.load(torch_path, map_location="cpu", weights_only=True)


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
    Load a pretrained BYOL model.

    Parameters
    ----------
    model_name : str
        One of the keys in ``model_name_to_url``, or a shorthand such as
        ``'resnet50'`` or ``'res200x2'``.
    pretrained_dir : str, optional
        Directory to cache weights in. Defaults to ``evals/_common/byol/.cache``.
        Both the downloaded JAX pickle and the converted PyTorch checkpoint live
        here.
    download : bool, default=True
        Whether to download weights if not already cached.
    drop_path : float, default=0.0
        Not supported: BYOL's ResNets have no stochastic depth.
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
        Loaded backbone, returning a ``(B, num_tokens, embed_dim)`` token
        sequence. BYOL's auxiliary online classifier, if present, is attached as
        the wrapper's ``head``.
    config : dict
        Model configuration info.
    """
    if drop_path != 0.0:
        raise ValueError(f"BYOL ResNets do not support drop_path, but {drop_path} was requested.")

    model_name = _canonicalize(model_name)
    model_config = MODEL_CONFIGS[model_name]

    cache_dir = pretrained_dir if pretrained_dir else DEFAULT_CACHE
    jax_path = os.path.join(cache_dir, model_name_to_weights[model_name])
    torch_path = os.path.join(cache_dir, f"{model_name}.pth")

    if not os.path.isfile(torch_path):
        download_weights(model_name_to_url[model_name], jax_path, download=download, description=model_name)
    converted = _load_or_convert(jax_path, torch_path, model_name)

    logger.info(f"Loading BYOL model '{model_name}' from {torch_path}")
    model = build_resnet(model_config["arch"], widen=model_config["widen"])
    # Match Haiku's asymmetric 'SAME' padding before loading, so the weights sit
    # in the same geometry they were trained in. Conv2dSame subclasses Conv2d,
    # so the state dict keys are unaffected.
    to_same_padding(model)
    load_resnet_state_dict(model, converted["state_dict"], model_name=model_name)

    head = None
    classifier = converted.get("classifier")
    if classifier is not None:
        head = nn.Linear(classifier["weight"].shape[1], classifier["weight"].shape[0])
        head.load_state_dict(classifier)

    model = wrap_resnet(
        model,
        model_name,
        global_pool=global_pool,
        img_size=img_size,
        device=device,
        output_stride=OUTPUT_STRIDE,
        head=head,
    )

    config = resnet_config(
        model_name,
        OUTPUT_STRIDE,
        dataset_name="ImageNet-1k",
        num_classes=0 if head is None else head.out_features,
    )

    logger.info(f"Loaded BYOL model '{model_name}' (ImageNet-1k)")

    return model, config
