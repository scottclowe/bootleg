"""
Unified API for loading third-party pretrained vision models.

Supports:
- MAE (Masked Autoencoder) models from Meta
- Data2Vec 2.0 vision models from Meta/fairseq
- CaPI (Cluster and Predict latent patches) models from Meta
- DINOv2 models from Meta
- Franca (DINOv2 + CyclicMask) models from Valeo.ai
- SimDINOv2 (DINOv2 + coding-rate regularization) models from Wu et al.
- DINO (v1) models from Meta
- iBOT models from ByteDance
- MSN (Masked Siamese Networks) models from Meta
- I-JEPA models from Meta (the official ViT-H/ViT-g releases)
- MoCo v3 models from Meta
- VICReg models from Meta
- BYOL models from DeepMind (converted from JAX)
- timm ViT models (ImageNet pretrained, supervised, DeiT, AugReg, etc.)
- torchvision ViT models (supervised, SWAG, etc.)
"""

import logging

from .byol.api import load_pretrained_model as load_byol_model
from .byol.api import model_name_to_url as byol_models
from .capi.api import load_pretrained_model as load_capi_model
from .capi.api import model_name_to_url as capi_models
from .data2vec.api import load_pretrained_model as load_data2vec_model
from .data2vec.api import model_name_to_url as data2vec_models
from .dino.api import load_pretrained_model as load_dino_model
from .dino.api import model_name_to_url as dino_models
from .dinov2.api import load_pretrained_model as load_dinov2_model
from .dinov2.api import model_name_to_url as dinov2_models
from .franca.api import load_pretrained_model as load_franca_model
from .franca.api import model_name_to_url as franca_models
from .ibot.api import load_pretrained_model as load_ibot_model
from .ibot.api import model_name_to_url as ibot_models
from .ijepa.api import load_pretrained_model as load_ijepa_model
from .ijepa.api import model_name_to_url as ijepa_models
from .mae.api import load_pretrained_model as load_mae_model
from .mae.api import model_name_to_url as mae_models
from .mocov3.api import load_pretrained_model as load_mocov3_model
from .mocov3.api import model_name_to_url as mocov3_models
from .msn.api import load_pretrained_model as load_msn_model
from .msn.api import model_name_to_url as msn_models
from .simdinov2.api import load_pretrained_model as load_simdinov2_model
from .simdinov2.api import model_name_to_url as simdinov2_models
from .timm_vit import get_available_models as timm_models
from .timm_vit import load_pretrained_model as load_timm_model
from .torchvision_vit import get_available_models as torchvision_models
from .torchvision_vit import load_pretrained_model as load_torchvision_model
from .vicreg.api import load_pretrained_model as load_vicreg_model
from .vicreg.api import model_name_to_url as vicreg_models

logger = logging.getLogger(__name__)

# Model type aliases
MODEL_TYPE_ALIASES = {
    "mae": "mae",
    "data2vec": "data2vec",
    "data2vec2": "data2vec",
    "d2v": "data2vec",
    "d2v2": "data2vec",
    "capi": "capi",
    "dinov2": "dinov2",
    "dino2": "dinov2",
    "franca": "franca",
    "simdinov2": "simdinov2",
    "simdino2": "simdinov2",
    "simdino_v2": "simdinov2",
    "dino": "dino",
    "dinov1": "dino",
    "dino1": "dino",
    "ibot": "ibot",
    "msn": "msn",
    "ijepa": "ijepa",
    "i-jepa": "ijepa",
    "mocov3": "mocov3",
    "moco_v3": "mocov3",
    "moco-v3": "mocov3",
    "moco": "mocov3",
    "vicreg": "vicreg",
    "byol": "byol",
    "timm": "timm",
    "supervised": "timm",  # backward compat alias
    "torchvision": "torchvision",
    "tv": "torchvision",
}

# Prefixes used to auto-detect model type from checkpoint name
MODEL_TYPE_PREFIXES = {
    "mae": ["mae_", "imagenet-mae-cross-"],
    "data2vec": ["data2vec2_", "data2vec_"],
    "capi": ["capi_"],
    "dinov2": ["dinov2_"],
    "franca": ["franca_"],
    # "simdinov2_" cannot collide with "dinov2_", which anchors at the start.
    "simdinov2": ["simdinov2_"],
    # "dino_" cannot collide with "dinov2_", but keep DINOv2 first regardless.
    "dino": ["dino_"],
    "ibot": ["ibot_"],
    "msn": ["msn_"],
    # The last two are the upstream filename stems, which carry no method name.
    "ijepa": ["ijepa_", "in1k-vit.", "in22k-vit."],
    "mocov3": ["mocov3_", "moco_v3_", "moco-v3_"],
    "vicreg": ["vicreg_"],
    "byol": ["byol_"],
    "timm": ["vit_", "deit_", "deit3_"],
    "torchvision": ["tv_vit_", "tv_deit_"],
}


def infer_model_type(model_name: str) -> str | None:
    """
    Infer the model type from a checkpoint/model name based on its prefix.

    Parameters
    ----------
    model_name : str
        The name of the model checkpoint.

    Returns
    -------
    str or None
        The inferred model type, or None if no match found.

    Examples
    --------
    >>> infer_model_type("mae_pretrain_vit_base")
    'mae'
    >>> infer_model_type("dinov2_vitl14_reg")
    'dinov2'
    >>> infer_model_type("capi_vitl14_in1k")
    'capi'
    >>> infer_model_type("data2vec2_vit_large")
    'data2vec'
    >>> infer_model_type("franca_vitl14")
    'franca'
    >>> infer_model_type("simdinov2_vitb16")
    'simdinov2'
    >>> infer_model_type("dino_vitb16")
    'dino'
    >>> infer_model_type("ibot_vitl16")
    'ibot'
    >>> infer_model_type("msn_vitb16")
    'msn'
    >>> infer_model_type("ijepa_vith14_in1k")
    'ijepa'
    >>> infer_model_type("IN1K-vit.h.14-300e")
    'ijepa'
    >>> infer_model_type("mocov3_vits16")
    'mocov3'
    >>> infer_model_type("vicreg_resnet50")
    'vicreg'
    >>> infer_model_type("byol_resnet50")
    'byol'
    """
    model_name_lower = model_name.lower()
    for model_type, prefixes in MODEL_TYPE_PREFIXES.items():
        for prefix in prefixes:
            if model_name_lower.startswith(prefix):
                return model_type
    return None


def load_pretrained_model(
    model_type,
    model_name,
    img_size=224,
    drop_path=0.0,
    global_pool=False,
    device=None,
    download=True,
    checkpoint_key="target_encoder",
    num_classes=0,
):
    """
    Load a pretrained third-party vision model.

    Parameters
    ----------
    model_type : str
        Type of model to load. One of: 'mae', 'data2vec', 'capi', 'dinov2',
        'franca', 'simdinov2', 'dino', 'ibot', 'msn', 'ijepa', 'mocov3',
        'vicreg', 'byol', 'timm', 'torchvision'.
    model_name : str
        Name of the model variant (e.g., 'vit_base', 'vit_large', 'vit_huge').
    img_size : int, default=224
        Input image size (for position embedding interpolation).
    drop_path : float, default=0.0
        Drop path rate for stochastic depth.
    global_pool : bool, default=False
        Whether to use global average pooling (True) or CLS token (False).
    device : torch.device or str, optional
        Device to load model on.
    download : bool, default=True
        Whether to download weights if not present.
    checkpoint_key : str, default="target_encoder"
        Which entry of the released checkpoint to load. Only consulted by the
        families that ship more than one backbone per file ('data2vec',
        'ijepa'); ignored by the rest.

    Returns
    -------
    model : nn.Module
        Loaded model.
    pretraining_info : dict
        Pretraining configuration matching the format returned by init_model().
        Contains config.meta, config.mask, and config.data.

    Examples
    --------
    >>> model, pretraining_info = load_pretrained_model('mae', 'vit_base', img_size=224)
    >>> model, pretraining_info = load_pretrained_model('data2vec', 'vit_base', img_size=224)
    >>> model, pretraining_info = load_pretrained_model('capi', 'vitl14_in1k', img_size=224)
    >>> model, pretraining_info = load_pretrained_model('dinov2', 'vitl14', img_size=224)
    >>> model, pretraining_info = load_pretrained_model('franca', 'vitl14', img_size=224)
    >>> model, pretraining_info = load_pretrained_model('simdinov2', 'vitb16', img_size=224)
    """
    # Normalize model type
    model_type = model_type.lower()
    if model_type in MODEL_TYPE_ALIASES:
        model_type = MODEL_TYPE_ALIASES[model_type]
    else:
        raise ValueError(f"Unknown model type: '{model_type}'. " f"Available types: {list(MODEL_TYPE_ALIASES.keys())}")

    logger.info(f"Loading third-party model: type={model_type}, name={model_name}")

    if model_type == "mae":
        model, config = load_mae_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
        )
    elif model_type == "data2vec":
        model, config = load_data2vec_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
            checkpoint_key=checkpoint_key,
        )
    elif model_type == "capi":
        model, config = load_capi_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
        )
    elif model_type == "dinov2":
        model, config = load_dinov2_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
        )
    elif model_type == "simdinov2":
        model, config = load_simdinov2_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
        )
    elif model_type == "franca":
        model, config = load_franca_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
        )
    elif model_type == "dino":
        model, config = load_dino_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
        )
    elif model_type == "ibot":
        model, config = load_ibot_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
        )
    elif model_type == "msn":
        model, config = load_msn_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
        )
    elif model_type == "ijepa":
        model, config = load_ijepa_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
            checkpoint_key=checkpoint_key,
        )
    elif model_type == "mocov3":
        model, config = load_mocov3_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
        )
    elif model_type == "vicreg":
        model, config = load_vicreg_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
        )
    elif model_type == "byol":
        model, config = load_byol_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
        )
    elif model_type == "timm":
        model, config = load_timm_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
            num_classes=num_classes,
        )
    elif model_type == "torchvision":
        model, config = load_torchvision_model(
            model_name=model_name,
            img_size=img_size,
            drop_path=drop_path,
            global_pool=global_pool,
            device=device,
            download=download,
            num_classes=num_classes,
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    # Add model_type to config
    config["model_type"] = model_type

    # Build pretraining_info in the same format as init_model returns
    pretraining_info = {
        "config": {
            "meta": config,
            "mask": {"patch_size": config["patch_size"]},
            "data": {"dataset_name": config["dataset_name"]},
        }
    }

    return model, pretraining_info


def get_available_models(model_type=None):
    """
    Get list of available models.

    Parameters
    ----------
    model_type : str, optional
        If specified, return models for this type only.
        If None, return all available models grouped by type.

    Returns
    -------
    list or dict
        If model_type specified: list of model names.
        If model_type is None: dict mapping type to list of model names.
    """
    available_models = {
        "mae": list(mae_models.keys()),
        "data2vec": list(data2vec_models.keys()),
        "capi": list(capi_models.keys()),
        "dinov2": list(dinov2_models.keys()),
        "franca": list(franca_models.keys()),
        "simdinov2": list(simdinov2_models.keys()),
        "dino": list(dino_models.keys()),
        "ibot": list(ibot_models.keys()),
        "msn": list(msn_models.keys()),
        "ijepa": list(ijepa_models.keys()),
        "mocov3": list(mocov3_models.keys()),
        "vicreg": list(vicreg_models.keys()),
        "byol": list(byol_models.keys()),
        "timm": list(timm_models().keys()),
        "torchvision": list(torchvision_models().keys()),
    }

    if model_type is not None:
        model_type = model_type.lower()
        if model_type in MODEL_TYPE_ALIASES:
            model_type = MODEL_TYPE_ALIASES[model_type]
        if model_type not in available_models:
            raise ValueError(f"Unknown model type: {model_type}")
        return available_models[model_type]
    return available_models
