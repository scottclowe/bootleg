"""
LoRA (Low-Rank Adaptation) for Vision Transformers.

Reference: Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022.
"""

import logging
import math

import torch.nn as nn

logger = logging.getLogger(__name__)


class LoRALinear(nn.Module):
    """Wraps an existing nn.Linear with a low-rank adaptation (LoRA).

    forward(x) = original_linear(x) + lora_B(lora_A(dropout(x))) * (alpha / rank)

    The original linear layer is frozen; only lora_A and lora_B are trainable.
    Initialization: A with Kaiming uniform, B with zeros -> BA=0 at init.
    """

    def __init__(self, original_linear, rank=8, alpha=16, dropout=0.0):
        super().__init__()
        self.original_linear = original_linear
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        device = original_linear.weight.device
        self.lora_A = nn.Linear(in_features, rank, bias=False, device=device)
        self.lora_B = nn.Linear(rank, out_features, bias=False, device=device)
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Initialize: A with Kaiming uniform, B with zeros
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        base_out = self.original_linear(x)
        lora_out = self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
        return base_out + lora_out

    @property
    def in_features(self):
        return self.original_linear.in_features

    @property
    def out_features(self):
        return self.original_linear.out_features

    @property
    def weight(self):
        return self.original_linear.weight

    @property
    def bias(self):
        return self.original_linear.bias


def apply_lora_to_model(model, lora_config):
    """Replace target nn.Linear modules in model.blocks with LoRALinear.

    Args:
        model: VisionTransformer encoder with ``model.blocks``.
        lora_config: dict with keys ``rank``, ``alpha``, ``dropout``,
            ``target_modules`` (list of dotted paths like ``"attn.qkv"``).

    Returns:
        dict with metadata: param counts and list of replaced modules.
    """
    rank = lora_config.get("rank", 8)
    alpha = lora_config.get("alpha", 16)
    dropout = lora_config.get("dropout", 0.0)
    target_modules = lora_config.get("target_modules", ["attn.qkv", "attn.proj"])

    replaced = []
    num_lora_params = 0

    for block_idx, block in enumerate(model.blocks):
        for target in target_modules:
            parts = target.split(".")
            # Navigate to the parent module
            parent = block
            for part in parts[:-1]:
                parent = getattr(parent, part)
            attr_name = parts[-1]
            original = getattr(parent, attr_name)

            if not isinstance(original, nn.Linear):
                logger.warning(f"blocks.{block_idx}.{target} is not nn.Linear, skipping")
                continue

            lora_linear = LoRALinear(original, rank=rank, alpha=alpha, dropout=dropout)
            setattr(parent, attr_name, lora_linear)

            n_params = rank * original.in_features + rank * original.out_features
            num_lora_params += n_params
            replaced.append(f"blocks.{block_idx}.{target}")

    info = {
        "num_lora_params": num_lora_params,
        "replaced_modules": replaced,
        "rank": rank,
        "alpha": alpha,
    }
    return info


def freeze_base_model(model, train_norm=True):
    """Freeze all parameters, then re-enable LoRA and (optionally) LayerNorm params.

    Args:
        model: encoder with LoRA modules already applied.
        train_norm: if True, also train LayerNorm parameters.
    """
    # Freeze everything
    for p in model.parameters():
        p.requires_grad = False

    # Unfreeze LoRA params
    for n, p in model.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            p.requires_grad = True

    # Optionally unfreeze LayerNorm params
    if train_norm:
        for module in model.modules():
            if isinstance(module, nn.LayerNorm):
                for p in module.parameters():
                    p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable encoder params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")


def get_lora_state_dict(model):
    """Extract only trainable (LoRA + norm) params from model state dict."""
    return {n: p for n, p in model.state_dict().items() if _is_lora_or_norm_key(n, model)}


def _is_lora_or_norm_key(name, model):
    """Check if a state dict key corresponds to a trainable LoRA/norm parameter."""
    # Check against the actual requires_grad status
    for n, p in model.named_parameters():
        if n == name:
            return p.requires_grad
    # Buffers (e.g. running stats) — include if they belong to a LayerNorm
    return False


def load_lora_state_dict(model, state_dict):
    """Load LoRA + norm params into model with strict=False, verifying coverage.

    Args:
        model: encoder with LoRA modules already applied.
        state_dict: dict of LoRA + norm parameters (from ``get_lora_state_dict``).
    """
    result = model.load_state_dict(state_dict, strict=False)

    # All keys in state_dict should have been loaded (no unexpected keys)
    if result.unexpected_keys:
        logger.warning(f"Unexpected keys when loading LoRA state dict: {result.unexpected_keys}")

    # Missing keys should only be frozen base params
    trainable_missing = [k for k in result.missing_keys if _is_trainable_key(k, model)]
    if trainable_missing:
        logger.warning(f"Trainable params missing from LoRA checkpoint: {trainable_missing}")

    return result


def _is_trainable_key(name, model):
    """Check if a named parameter is trainable."""
    for n, p in model.named_parameters():
        if n == name:
            return p.requires_grad
    return False
