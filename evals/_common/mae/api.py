import os
import urllib.request
from inspect import getsourcefile

import torch

from ..utils import resample_abs_pos_embed
from . import models_vit
from .models_mae import MAEDecoder

model_name_to_url = {
    "mae_pretrain_vit_base": "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth",
    "mae_pretrain_vit_large": "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_large.pth",
    "mae_pretrain_vit_huge": "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_huge.pth",
    # _full variants additionally ship the decoder + mask_token (needed for TTT-MAE).
    "mae_pretrain_vit_base_full": "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base_full.pth",
    "mae_pretrain_vit_large_full": "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_large_full.pth",
    "mae_pretrain_vit_huge_full": "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_huge_full.pth",
    "mae_finetuned_vit_base": "https://dl.fbaipublicfiles.com/mae/finetune/mae_finetuned_vit_base.pth",
    "mae_finetuned_vit_large": "https://dl.fbaipublicfiles.com/mae/finetune/mae_finetuned_vit_large.pth",
    "mae_finetuned_vit_huge": "https://dl.fbaipublicfiles.com/mae/finetune/mae_finetuned_vit_huge.pth",
    "imagenet-mae-cross-vits-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui": "https://huggingface.co/longlian/CrossMAE/resolve/main/vits-mr0.75-kmr0.75-dd12/imagenet-mae-cross-vits-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui.pth",
    "imagenet-mae-cross-vitb-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui": "https://huggingface.co/longlian/CrossMAE/resolve/main/vitb-mr0.75-kmr0.75-dd12/imagenet-mae-cross-vitb-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui.pth",
    "imagenet-mae-cross-vitl-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui": "https://huggingface.co/longlian/CrossMAE/resolve/main/vitl-mr0.75-kmr0.75-dd12/imagenet-mae-cross-vitl-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui.pth",
    "imagenet-mae-cross-vith-pretrain-wfm-mr0.75-kmr0.25-dd12-ep800-ui": "https://huggingface.co/longlian/CrossMAE/resolve/main/vith-mr0.75-kmr0.25-dd12/imagenet-mae-cross-vith-pretrain-wfm-mr0.75-kmr0.25-dd12-ep800-ui.pth",
}
model_name_to_weights = {k: v.split("/")[-1] for k, v in model_name_to_url.items()}

MAE_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(MAE_SOURCE_DIR, ".cache")


def load_pretrained_model(
    model_name,
    pretrained_dir=DEFAULT_CACHE,
    download=True,
    drop_path=0.0,
    global_pool=None,
    img_size=224,
    device=None,
):
    # Default with the SSL pretrained model
    if model_name.startswith("vit_"):
        model_name = "pretrain_" + model_name

    # Support global token pooling or cls (not token pooling) being specified in the model name
    if model_name.endswith("_global"):
        global_pool = True
        model_name = model_name[:-7]
    if model_name.endswith("_cls"):
        global_pool = False
        model_name = model_name[:-4]
    if global_pool is None:
        global_pool = False
        print(f"Automatically selecting global_pool={global_pool}")

    model_name = model_name.replace("_base_patch16", "_base")
    model_name = model_name.replace("_large_patch16", "_large")
    model_name = model_name.replace("_huge_patch14", "_huge")

    if model_name not in model_name_to_weights:
        raise ValueError(
            f"Unrecognized MAE model '{model_name}'. Available models are: " f"{list(model_name_to_weights.keys())}."
        )

    print(f"Loading MAE model '{model_name}', with global_pool={global_pool}")

    # In distributed training, rank 0 downloads first, then others load from cache
    is_distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0
    if "vit_small" in model_name or "vits" in model_name:
        model = models_vit.vit_small_patch16(
            num_classes=0,
            img_size=img_size,
            drop_path_rate=drop_path,
            global_pool=global_pool,
        )
    elif "vit_base" in model_name or "vitb" in model_name:
        model = models_vit.vit_base_patch16(
            num_classes=0,
            img_size=img_size,
            drop_path_rate=drop_path,
            global_pool=global_pool,
        )
    elif "vit_large" in model_name or "vitl" in model_name:
        model = models_vit.vit_large_patch16(
            num_classes=0,
            img_size=img_size,
            drop_path_rate=drop_path,
            global_pool=global_pool,
        )
    elif "vit_huge" in model_name or "vith" in model_name:
        model = models_vit.vit_huge_patch14(
            num_classes=0,
            img_size=img_size,
            drop_path_rate=drop_path,
            global_pool=global_pool,
        )
    else:
        raise ValueError(f"Unrecognized MAE model '{model_name}'.")

    weight_path = os.path.join(pretrained_dir, model_name_to_weights[model_name])

    if not os.path.isfile(weight_path) and download:
        if rank == 0:
            print(f"Downloading weights from\n\t{model_name_to_url[model_name]}" f"\n\tto {weight_path}")
            os.makedirs(pretrained_dir, exist_ok=True)
            urllib.request.urlretrieve(model_name_to_url[model_name], weight_path)
        # Synchronize: other ranks wait for rank 0 to finish downloading
        if is_distributed:
            torch.distributed.barrier()

    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    print(f"=> loading checkpoint '{weight_path}'")
    checkpoint = torch.load(weight_path, weights_only=False, map_location="cpu")

    # rename moco pre-trained keys
    state_dict = checkpoint["model"]
    state_dict = {k: v for (k, v) in state_dict.items() if not k.startswith("head.")}

    patch_size = 16
    grid_size = (14, 14)

    # Handle changes in pos_embed size
    if img_size != 224:
        new_grid_size = (img_size // patch_size, img_size // patch_size)
        cls_pos_embed = state_dict["pos_embed"][:, :1]
        new_pos_embed = resample_abs_pos_embed(
            posemb=state_dict["pos_embed"][:, 1:],
            new_size=new_grid_size,
            old_size=grid_size,
        )  # weights of interpolated pos embeddings
        new_pos_embed = torch.cat([cls_pos_embed, new_pos_embed], dim=1)
        state_dict["pos_embed"] = new_pos_embed
        grid_size = new_grid_size

    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)

    if not msg.missing_keys:
        print("Successfully loaded pre-trained model")

    acceptable_missing_keys = {"head.weight", "head.bias"}
    if global_pool:
        acceptable_missing_keys.update({"fc_norm.weight", "fc_norm.bias"})
    else:
        acceptable_missing_keys.update({"norm.weight", "norm.bias"})

    assert len(set(msg.missing_keys).difference(acceptable_missing_keys)) == 0

    print("=> loaded pre-trained model '{}'".format(weight_path))

    model.patch_size = patch_size
    model.grid_size = grid_size
    config = {
        "model_name": model_name,
        "patch_size": patch_size,
        "cls_tokens": 0 if model.cls_token is None else model.cls_token.shape[1],
        "reg_tokens": 0 if model.reg_token is None else model.reg_token.shape[1],
        "use_rope": False,
        "use_layer_scale": False,
        "dataset_name": "ImageNet-1k",
    }

    if device is not None:
        model = model.to(device)
    return model, config


# Mapping from encoder size to (encoder_embed_dim, patch_size) for the _full variants.
# Both values come from Meta MAE's standard recipe.
_MAE_ENCODER_SPECS = {
    "vit_base": {"encoder_embed_dim": 768, "patch_size": 16},
    "vit_large": {"encoder_embed_dim": 1024, "patch_size": 16},
    "vit_huge": {"encoder_embed_dim": 1280, "patch_size": 14},
}


def load_pretrained_decoder(
    encoder_name: str,
    img_size: int = 224,
    pretrained_dir: str = DEFAULT_CACHE,
    download: bool = True,
    device=None,
):
    """Load Meta MAE's pretrained pixel decoder for a given encoder size.

    Parameters
    ----------
    encoder_name : str
        One of ``"vit_base"``, ``"vit_large"``, ``"vit_huge"`` (optionally prefixed with
        ``"mae_pretrain_"`` or similar — only the size tag is used).
    img_size : int
        Input resolution (affects ``num_patches`` = ``(img_size/patch_size)**2``).
    pretrained_dir, download, device :
        Same meaning as :func:`load_pretrained_model`.

    Returns
    -------
    (MAEDecoder, dict)
        The decoder with weights loaded from the ``_full`` pretrain checkpoint, and a
        small config dict.
    """
    # Normalize encoder_name to vit_base / vit_large / vit_huge.
    name = encoder_name
    for prefix in ("mae_pretrain_", "mae_finetuned_"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    name = name.replace("_patch16", "").replace("_patch14", "")
    if name.endswith("_full"):
        name = name[: -len("_full")]
    if name not in _MAE_ENCODER_SPECS:
        raise ValueError(
            f"Unrecognized MAE encoder '{encoder_name}' (normalized to '{name}'). "
            f"Supported: {sorted(_MAE_ENCODER_SPECS)}."
        )

    full_key = f"mae_pretrain_{name}_full"
    if full_key not in model_name_to_url:
        raise ValueError(f"No _full checkpoint URL registered for {full_key}")

    spec = _MAE_ENCODER_SPECS[name]
    patch_size = spec["patch_size"]
    encoder_embed_dim = spec["encoder_embed_dim"]
    if img_size % patch_size != 0:
        raise ValueError(f"img_size={img_size} not divisible by patch_size={patch_size}")
    num_patches = (img_size // patch_size) ** 2

    is_distributed = torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_distributed else 0
    weight_path = os.path.join(pretrained_dir, model_name_to_weights[full_key])

    if not os.path.isfile(weight_path) and download:
        if rank == 0:
            print(f"Downloading MAE decoder weights from\n\t{model_name_to_url[full_key]}\n\tto {weight_path}")
            os.makedirs(pretrained_dir, exist_ok=True)
            urllib.request.urlretrieve(model_name_to_url[full_key], weight_path)
        if is_distributed:
            torch.distributed.barrier()

    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"MAE _full weight file not found: {weight_path}")

    print(f"=> loading MAE decoder from '{weight_path}'")
    checkpoint = torch.load(weight_path, weights_only=False, map_location="cpu")
    state_dict = checkpoint["model"]
    decoder_sd = {k: v for k, v in state_dict.items() if k.startswith("decoder_") or k == "mask_token"}
    if not decoder_sd:
        raise RuntimeError(
            f"Checkpoint at {weight_path} has no decoder/mask_token keys — this is not a _full checkpoint."
        )

    # If img_size differs from pretraining (224), the stored decoder_pos_embed has the
    # wrong length. We rebuild sincos inside MAEDecoder.__init__, then overwrite only if
    # the shapes match.
    decoder = MAEDecoder(
        encoder_embed_dim=encoder_embed_dim,
        patch_size=patch_size,
        num_patches=num_patches,
    )
    if decoder_sd["decoder_pos_embed"].shape != decoder.decoder_pos_embed.shape:
        print(
            f"  decoder_pos_embed shape mismatch "
            f"{tuple(decoder_sd['decoder_pos_embed'].shape)} vs "
            f"{tuple(decoder.decoder_pos_embed.shape)} — keeping rebuilt sincos"
        )
        decoder_sd.pop("decoder_pos_embed")
        missing, unexpected = decoder.load_state_dict(decoder_sd, strict=False)
        unexpected = list(unexpected)
        missing = [k for k in missing if k != "decoder_pos_embed"]
        if missing or unexpected:
            raise RuntimeError(f"Unexpected decoder load mismatch: missing={missing}, unexpected={unexpected}")
    else:
        decoder.load_state_dict(decoder_sd, strict=True)

    # The pretrain encoder's final LayerNorm lives in the same checkpoint; the decoder
    # was trained against its output. Return it so callers can restore it on probes/FTs
    # whose own norm was removed or retrained (remove_final_norm, global_pool='avg').
    pretrain_norm = None
    if "norm.weight" in state_dict and "norm.bias" in state_dict:
        pretrain_norm = torch.nn.LayerNorm(encoder_embed_dim, eps=1e-6)
        pretrain_norm.weight.data.copy_(state_dict["norm.weight"])
        pretrain_norm.bias.data.copy_(state_dict["norm.bias"])

    config = {
        "model_name": full_key,
        "encoder_embed_dim": encoder_embed_dim,
        "patch_size": patch_size,
        "num_patches": num_patches,
        "pretrain_norm": pretrain_norm,
    }
    if device is not None:
        decoder = decoder.to(device)
        if pretrain_norm is not None:
            pretrain_norm.to(device)
            config["pretrain_norm"] = pretrain_norm
    return decoder, config
