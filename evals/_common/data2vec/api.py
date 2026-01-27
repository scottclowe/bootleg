import os
import urllib.request
from inspect import getsourcefile

import torch

from ..utils import resample_abs_pos_embed
from . import models_vit

# Data2Vec 2.0 vision model URLs from fairseq
# https://github.com/facebookresearch/fairseq/tree/main/examples/data2vec
model_name_to_url = {
    # Pretrained (SSL) models
    "data2vec2_vit_base": "https://dl.fbaipublicfiles.com/fairseq/data2vec2/base_imagenet.pt",
    "data2vec2_vit_large": "https://dl.fbaipublicfiles.com/fairseq/data2vec2/large_imagenet.pt",
    "data2vec2_vit_huge": "https://dl.fbaipublicfiles.com/fairseq/data2vec2/huge_imagenet.pt",
    # Finetuned models
    "data2vec2_vit_base_ft": "https://dl.fbaipublicfiles.com/fairseq/data2vec2/base_imagenet_ft.pt",
    "data2vec2_vit_large_ft": "https://dl.fbaipublicfiles.com/fairseq/data2vec2/large_imagenet_ft.pt",
    "data2vec2_vit_huge_ft": "https://dl.fbaipublicfiles.com/fairseq/data2vec2/huge_imagenet_ft.pt",
}
model_name_to_weights = {k: v.split("/")[-1] for k, v in model_name_to_url.items()}

# Model configurations
MODEL_CONFIGS = {
    "vit_base": {
        "model_fn": "vit_base_patch16",
        "embed_dim": 768,
        "depth": 12,
        "num_heads": 12,
        "patch_size": 16,
    },
    "vit_large": {
        "model_fn": "vit_large_patch16",
        "embed_dim": 1024,
        "depth": 24,
        "num_heads": 16,
        "patch_size": 16,
    },
    "vit_huge": {
        "model_fn": "vit_huge_patch14",
        "embed_dim": 1280,
        "depth": 32,
        "num_heads": 16,
        "patch_size": 14,
    },
}

DATA2VEC_SOURCE_DIR = os.path.dirname(os.path.abspath(getsourcefile(lambda: 0)))
DEFAULT_CACHE = os.path.join(DATA2VEC_SOURCE_DIR, ".cache")


def convert_data2vec2_state_dict(state_dict, embed_dim, is_finetuned=False):
    """
    Convert data2vec 2.0 state dict keys to match our VisionTransformer format.

    Parameters
    ----------
    state_dict : dict
        Original data2vec 2.0 state dict.
    embed_dim : int
        Embedding dimension of the model.
    is_finetuned : bool, default=False
        Whether the checkpoint is from a finetuned model.

    Returns
    -------
    dict
        Converted state dict with compatible keys.

    Notes
    -----
    Data2Vec 2.0 format (pretrained):
        - modality_encoders.IMAGE.extra_tokens [1, 1, D] -> cls_token [1, 1, D]
        - modality_encoders.IMAGE.local_encoder.proj.* -> patch_embed.proj.*
        - modality_encoders.IMAGE.fixed_positional_encoder.positions [1, N, D] -> pos_embed [1, N+1, D]
        - modality_encoders.IMAGE.context_encoder.norm.* -> norm.*
        - blocks.{i}.attn.{q,k,v}_proj.* -> blocks.{i}.attn.qkv.* (combined)
        - blocks.{i}.attn.out_proj.* -> blocks.{i}.attn.proj.*
        - blocks.{i}.mlp.* -> blocks.{i}.mlp.*
        - blocks.{i}.norm*.* -> blocks.{i}.norm*.*
        - _ema -> (EMA teacher weights, same structure)

    Data2Vec 2.0 format (finetuned):
        - model.modality_encoders.IMAGE.* -> (same as above, with 'model.' prefix)
        - model.blocks.{i}.* -> blocks.{i}.*
        - fc_norm.* -> (classification norm, ignored)
        - head.* -> (classification head, ignored)

    Data2vec's pos_embed doesn't include CLS token position, but we expect it.
    We prepend a zero vector for the CLS token position.

    Fairseq uses separate q_proj, k_proj, v_proj while we use combined qkv.
    We concatenate them: qkv = cat([q, k, v], dim=0).
    """
    new_state_dict = {}

    # First pass: collect all keys and handle non-attention keys
    # We need to buffer q/k/v projections to combine them
    qkv_buffers = {}  # {block_idx: {'q': ..., 'k': ..., 'v': ...}}

    for key, value in state_dict.items():
        new_key = None

        # Skip decoder, classification head, and EMA weights
        if "decoder" in key or key == "_ema" or key.startswith("fc_norm") or key.startswith("head"):
            continue

        # Remove 'model.' prefix if present (finetuned checkpoints)
        if key.startswith("model."):
            key = key[6:]

        # Map modality encoder keys
        if key.startswith("modality_encoders.IMAGE."):
            suffix = key[len("modality_encoders.IMAGE.") :]

            if suffix == "extra_tokens":
                new_key = "cls_token"
            elif suffix.startswith("local_encoder.proj."):
                new_key = "patch_embed.proj." + suffix[len("local_encoder.proj.") :]
            elif suffix == "fixed_positional_encoder.positions":
                # Data2vec pos_embed is [1, num_patches, D], we expect [1, num_patches+1, D]
                # Prepend zeros for CLS token position
                cls_pos = torch.zeros(1, 1, embed_dim, dtype=value.dtype)
                value = torch.cat([cls_pos, value], dim=1)
                new_key = "pos_embed"
            elif suffix.startswith("context_encoder.norm."):
                new_key = "norm." + suffix[len("context_encoder.norm.") :]
            elif suffix.startswith("context_encoder.blocks."):
                # Handle blocks inside context_encoder
                # Strip "context_encoder." prefix to get "blocks.{i}.rest"
                block_key = suffix[len("context_encoder.") :]
                # Now process as if it were a top-level blocks.* key
                parts = block_key.split(".", 2)  # ['blocks', '{i}', 'rest...']
                if len(parts) >= 3:
                    block_idx = parts[1]
                    rest = parts[2]

                    # Handle attention projections - need to combine q/k/v
                    if rest.startswith("attn.q_proj."):
                        param_suffix = rest[len("attn.q_proj.") :]
                        if block_idx not in qkv_buffers:
                            qkv_buffers[block_idx] = {}
                        if param_suffix not in qkv_buffers[block_idx]:
                            qkv_buffers[block_idx][param_suffix] = {}
                        qkv_buffers[block_idx][param_suffix]["q"] = value

                    elif rest.startswith("attn.k_proj."):
                        param_suffix = rest[len("attn.k_proj.") :]
                        if block_idx not in qkv_buffers:
                            qkv_buffers[block_idx] = {}
                        if param_suffix not in qkv_buffers[block_idx]:
                            qkv_buffers[block_idx][param_suffix] = {}
                        qkv_buffers[block_idx][param_suffix]["k"] = value

                    elif rest.startswith("attn.v_proj."):
                        param_suffix = rest[len("attn.v_proj.") :]
                        if block_idx not in qkv_buffers:
                            qkv_buffers[block_idx] = {}
                        if param_suffix not in qkv_buffers[block_idx]:
                            qkv_buffers[block_idx][param_suffix] = {}
                        qkv_buffers[block_idx][param_suffix]["v"] = value

                    elif rest.startswith("attn.out_proj."):
                        # Rename out_proj to proj
                        param_suffix = rest[len("attn.out_proj.") :]
                        new_key = f"blocks.{block_idx}.attn.proj.{param_suffix}"

                    else:
                        # Other block keys (norm1, norm2, mlp) - pass through
                        new_key = block_key
            # Skip other modality encoder keys (decoder, etc.)

        # Map transformer blocks - need special handling for attention
        elif key.startswith("blocks."):
            # Parse block index and rest of key
            parts = key.split(".", 2)  # ['blocks', '{i}', 'rest...']
            if len(parts) < 3:
                new_key = key
            else:
                block_idx = parts[1]
                rest = parts[2]

                # Handle attention projections - need to combine q/k/v
                if rest.startswith("attn.q_proj."):
                    suffix = rest[len("attn.q_proj.") :]
                    if block_idx not in qkv_buffers:
                        qkv_buffers[block_idx] = {}
                    if suffix not in qkv_buffers[block_idx]:
                        qkv_buffers[block_idx][suffix] = {}
                    qkv_buffers[block_idx][suffix]["q"] = value
                    # Don't set new_key - will handle after collecting all q/k/v

                elif rest.startswith("attn.k_proj."):
                    suffix = rest[len("attn.k_proj.") :]
                    if block_idx not in qkv_buffers:
                        qkv_buffers[block_idx] = {}
                    if suffix not in qkv_buffers[block_idx]:
                        qkv_buffers[block_idx][suffix] = {}
                    qkv_buffers[block_idx][suffix]["k"] = value

                elif rest.startswith("attn.v_proj."):
                    suffix = rest[len("attn.v_proj.") :]
                    if block_idx not in qkv_buffers:
                        qkv_buffers[block_idx] = {}
                    if suffix not in qkv_buffers[block_idx]:
                        qkv_buffers[block_idx][suffix] = {}
                    qkv_buffers[block_idx][suffix]["v"] = value

                elif rest.startswith("attn.out_proj."):
                    # Rename out_proj to proj
                    suffix = rest[len("attn.out_proj.") :]
                    new_key = f"blocks.{block_idx}.attn.proj.{suffix}"

                else:
                    # Other block keys pass through unchanged (norm1, norm2, mlp)
                    new_key = key

        if new_key is not None:
            new_state_dict[new_key] = value

    # Second pass: combine q/k/v projections into qkv
    for block_idx, suffixes in qkv_buffers.items():
        for suffix, qkv_dict in suffixes.items():
            if "q" in qkv_dict and "k" in qkv_dict and "v" in qkv_dict:
                # Concatenate q, k, v along dim 0 to create combined qkv
                qkv_combined = torch.cat([qkv_dict["q"], qkv_dict["k"], qkv_dict["v"]], dim=0)
                new_key = f"blocks.{block_idx}.attn.qkv.{suffix}"
                new_state_dict[new_key] = qkv_combined
            else:
                print(f"Warning: incomplete q/k/v for block {block_idx}, suffix {suffix}: {list(qkv_dict.keys())}")

    return new_state_dict


def load_pretrained_model(
    model_name,
    pretrained_dir=DEFAULT_CACHE,
    download=True,
    drop_path=0.0,
    global_pool=False,
    img_size=224,
    device=None,
    checkpoint_key="target_encoder",
):
    """
    Load a pretrained data2vec 2.0 vision model.

    Parameters
    ----------
    model_name : str
        One of the keys in model_name_to_url, or shorthand like 'vit_base'.
    pretrained_dir : str, optional
        Directory to cache downloaded weights.
    download : bool, default=True
        Whether to download weights if not present.
    drop_path : float, default=0.0
        Drop path rate for stochastic depth.
    global_pool : bool, default=False
        Whether to use global average pooling (True) or CLS token (False).
    img_size : int, default=224
        Input image size (for position embedding interpolation).
    device : torch.device or str, optional
        Device to load model on.

    Returns
    -------
    model : nn.Module
        VisionTransformer model with loaded weights.
    config : dict
        Model configuration info.
    """
    original_model_name = model_name

    # Normalize model name
    model_name = model_name.lower()

    # Handle shorthand names
    if model_name in ("vit_base", "vitb", "base"):
        model_name = "data2vec2_vit_base"
    elif model_name in ("vit_large", "vitl", "large"):
        model_name = "data2vec2_vit_large"
    elif model_name in ("vit_huge", "vith", "huge"):
        model_name = "data2vec2_vit_huge"
    elif model_name in ("vit_base_ft", "vitb_ft", "base_ft"):
        model_name = "data2vec2_vit_base_ft"
    elif model_name in ("vit_large_ft", "vitl_ft", "large_ft"):
        model_name = "data2vec2_vit_large_ft"
    elif model_name in ("vit_huge_ft", "vith_ft", "huge_ft"):
        model_name = "data2vec2_vit_huge_ft"
    elif not model_name.startswith("data2vec2_"):
        model_name = "data2vec2_" + model_name

    if model_name not in model_name_to_weights:
        raise ValueError(
            f"Unrecognized data2vec2 model '{original_model_name}'. "
            f"Available models are: {list(model_name_to_weights.keys())}."
        )

    is_finetuned = model_name.endswith("_ft")

    # Determine model variant
    if "base" in model_name:
        model_config = MODEL_CONFIGS["vit_base"]
    elif "large" in model_name:
        model_config = MODEL_CONFIGS["vit_large"]
    elif "huge" in model_name:
        model_config = MODEL_CONFIGS["vit_huge"]
    else:
        raise ValueError(f"Cannot determine model variant for '{model_name}'")

    patch_size = model_config["patch_size"]
    embed_dim = model_config["embed_dim"]
    model_fn = model_config["model_fn"]

    print(f"Loading data2vec2 model '{model_name}', with global_pool={global_pool}")

    # Create model using local models_vit (based on timm)
    model = models_vit.__dict__[model_fn](
        num_classes=0,
        img_size=img_size,
        drop_path_rate=drop_path,
        global_pool=global_pool,
    )

    # Download weights if needed
    weight_path = os.path.join(pretrained_dir, model_name_to_weights[model_name])

    if not os.path.isfile(weight_path) and download:
        print(f"Downloading weights from\n\t{model_name_to_url[model_name]}\n\tto {weight_path}")
        os.makedirs(pretrained_dir, exist_ok=True)
        urllib.request.urlretrieve(model_name_to_url[model_name], weight_path)

    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Weight file not found: {weight_path}")

    print(f"=> loading checkpoint '{weight_path}'")
    checkpoint = torch.load(weight_path, weights_only=False, map_location="cpu")

    # Get state dict based on checkpoint_key
    if checkpoint_key in ("target_encoder", "ema"):
        # Load EMA teacher weights
        if "_ema" in checkpoint["model"]:
            state_dict = checkpoint["model"]["_ema"]
            print(f"Loading EMA teacher weights (checkpoint_key={checkpoint_key})")
        else:
            print("Warning: No _ema weights found, falling back to student weights")
            state_dict = checkpoint["model"]
    else:
        # Load student weights
        state_dict = checkpoint["model"]
        print(f"Loading student weights (checkpoint_key={checkpoint_key})")

    # Convert state dict keys
    state_dict = convert_data2vec2_state_dict(state_dict, embed_dim=embed_dim, is_finetuned=is_finetuned)

    # Handle position embedding interpolation if image size differs
    grid_size = (14, 14)  # Original data2vec training size (224 // 16)
    if img_size != 224:
        new_grid_size = (img_size // patch_size, img_size // patch_size)
        if "pos_embed" in state_dict:
            # pos_embed includes CLS token position at index 0
            cls_pos_embed = state_dict["pos_embed"][:, :1]
            new_pos_embed = resample_abs_pos_embed(
                posemb=state_dict["pos_embed"][:, 1:],
                new_size=new_grid_size,
                old_size=grid_size,
            )
            state_dict["pos_embed"] = torch.cat([cls_pos_embed, new_pos_embed], dim=1)
        grid_size = new_grid_size

    # Load weights
    msg = model.load_state_dict(state_dict, strict=False)
    print(msg)

    if not msg.missing_keys:
        print("Successfully loaded pretrained model")

    # Check for acceptable missing keys
    acceptable_missing_keys = {"head.weight", "head.bias"}
    if global_pool:
        acceptable_missing_keys.update({"fc_norm.weight", "fc_norm.bias"})

    unexpected_missing = set(msg.missing_keys) - acceptable_missing_keys
    if unexpected_missing:
        print(f"Warning: unexpected missing keys: {unexpected_missing}")

    print(f"=> loaded pretrained data2vec2 model '{model_name}'")

    # Store metadata on model
    model.patch_size = patch_size
    model.grid_size = grid_size

    config = {
        "model_name": model_name,
        "patch_size": patch_size,
        "cls_tokens": 1,
        "reg_tokens": 0,
        "use_rope": False,
        "use_layer_scale": False,
        "dataset_name": "ImageNet-1k",
        "is_finetuned": is_finetuned,
    }

    if device is not None:
        model = model.to(device)

    return model, config
