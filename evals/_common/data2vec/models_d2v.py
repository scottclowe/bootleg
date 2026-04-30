"""
Data2Vec 2.0 convolutional decoder and teacher target helpers for TTT.

The decoder architecture and state-dict layout mirror fairseq's
``examples/data2vec/models/modalities/modules.py::Decoder2d``: a stack of
``decoder_layers`` residual blocks of grouped 2D convolutions followed by a
linear projection back to ``input_dim``. Each block is ``Conv2d -> SamePad2d
-> LayerNorm(unaffine) -> GELU``; with odd ``decoder_kernel`` ``SamePad2d`` is
a no-op, and the LayerNorm has no learnable parameters, so only the Conv2d
weights/biases and the final projection show up in the checkpoint. Per-encoder-
size hyperparameters (kernel, layers, decoder_dim) come from the upstream
fairseq YAMLs — see :mod:`evals._common.data2vec.api`.

Teacher targets follow the data2vec 2.0 image config: per-block output is the
MLP output BEFORE the final post-norm2 + residual (``ffn_targets=True,
end_of_block_targets=False``), the last ``average_top_k_layers`` are instance-
normalized per layer, averaged, then LayerNorm is applied on the average
(``layer_norm_targets=True``).
"""

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class Data2VecConvDecoder(nn.Module):
    """Grouped-conv 2D decoder from fairseq data2vec 2.0 image modality.

    Parameters mirror fairseq's ``D2vDecoderConfig``; the defaults are the
    values found in the public ``base_imagenet.pt`` checkpoint.
    """

    def __init__(
        self,
        input_dim: int = 768,
        decoder_dim: int = 768,
        decoder_kernel: int = 3,
        decoder_groups: int = 16,
        decoder_layers: int = 6,
        decoder_residual: bool = True,
        grid_size: Tuple[int, int] = (14, 14),
    ):
        super().__init__()
        self.input_dim = input_dim
        self.decoder_dim = decoder_dim
        self.grid_size = tuple(grid_size)
        self.decoder_residual = decoder_residual

        # With odd kernel, padding = k//2 keeps the spatial size, so fairseq's
        # SamePad2d is a no-op and we can skip it entirely.
        if decoder_kernel % 2 == 0:
            raise ValueError(f"decoder_kernel must be odd (got {decoder_kernel}); SamePad2d path not implemented")
        padding = decoder_kernel // 2

        def make_block(in_dim):
            return nn.Sequential(
                nn.Conv2d(
                    in_dim,
                    decoder_dim,
                    kernel_size=decoder_kernel,
                    padding=padding,
                    groups=decoder_groups,
                ),
                # Positions 1-4 in the fairseq block are SamePad2d (noop for odd k),
                # TransposeLast, unaffine LayerNorm, TransposeLast. None of them
                # carry parameters so we skip them for a cleaner state-dict.
                nn.GELU(),
            )

        self.blocks = nn.ModuleList([make_block(input_dim if i == 0 else decoder_dim) for i in range(decoder_layers)])
        self.proj = nn.Linear(decoder_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Decode context features back to per-patch target vectors.

        Parameters
        ----------
        x : (B, L, D)
            Context features from the student encoder, CLS already stripped.
            ``L == prod(grid_size)`` and ``D == decoder_dim``.

        Returns
        -------
        (B, L, D)
            Predicted target features for every patch. Downstream caller selects
            only masked positions for the loss.
        """
        b, t, c = x.shape
        h, w = self.grid_size
        if t != h * w:
            raise RuntimeError(f"Data2VecConvDecoder expected L={h * w} (from grid_size), got L={t}")

        x = x.transpose(1, 2).reshape(b, c, h, w)
        residual = x
        for layer in self.blocks:
            x = layer(x)
            # Fairseq's add_residual skips only when sizes mismatch or residual is None.
            if self.decoder_residual and residual is not None and residual.size(1) == x.size(1):
                x = x + residual
            residual = x
        x = x.reshape(b, -1, t).transpose(1, 2)
        x = self.proj(x)
        return x


_D2V_FFN_INTERNAL_DROPOUT = 0.0


def random_masking(
    batch_size: int,
    num_patches: int,
    mask_ratio: float,
    device: torch.device,
    generator: torch.Generator = None,
):
    """MAE-style random masking used as a TTT-time approximation of data2vec's
    block masking.

    Data2Vec 2.0 pretrains with ``mask_length=3, inverse_mask=True`` block
    masking; for TTT on held-out images the exact pattern is not critical, and
    a uniform random mask at the same ratio (0.8) is substantially simpler and
    a closer match than MAE's 0.75.

    Returns ``(ids_keep, ids_restore, mask)`` with the same semantics as
    :func:`evals._common.mae.models_mae.random_masking`.
    """
    len_keep = int(round(num_patches * (1.0 - mask_ratio)))
    noise = torch.rand(batch_size, num_patches, device=device, generator=generator)
    ids_shuffle = torch.argsort(noise, dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :len_keep]
    mask = torch.ones(batch_size, num_patches, device=device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    return ids_keep, ids_restore, mask


def _add_prenorm_to_sequence(encoder, x):
    """Apply the POST-norm model's pre-block norm if present (Data2Vec 2.0 only)."""
    if hasattr(encoder, "layer_norm_first") and not encoder.layer_norm_first:
        return encoder.norm(x)
    return x


def _apply_postnorm_if_needed(encoder, x):
    """PRE-norm models apply ``encoder.norm`` after the blocks; POST-norm don't."""
    if getattr(encoder, "layer_norm_first", True):
        return encoder.norm(x)
    return x


def encoder_forward_zero_masked(encoder: nn.Module, imgs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Run a data2vec ViT encoder with masked patches zeroed out.

    Mirrors fairseq's ``encoder_zero_mask=True`` path: masked patch tokens are
    set to zero after patch-embed+pos-embed, then the full (CLS + L) sequence
    passes through all transformer blocks. Unlike MAE, the sequence length
    does NOT change.

    Parameters
    ----------
    encoder : nn.Module
        A :class:`evals._common.data2vec.models_vit.VisionTransformer` (or any
        module with compatible ``patch_embed``, ``cls_token``, ``pos_embed``,
        ``pos_drop``, ``blocks``, ``norm``, ``layer_norm_first``).
    imgs : (N, C, H, W)
    mask : (N, L) float or int tensor, 1 for masked positions.

    Returns
    -------
    (N, 1 + L, D)
        Full sequence output after all blocks and the final norm (if PRE-norm).
    """
    b = imgs.shape[0]
    x = encoder.patch_embed(imgs)  # (B, L, D)
    cls = encoder.cls_token.expand(b, -1, -1)
    x = torch.cat((cls, x), dim=1)  # (B, 1 + L, D)
    x = x + encoder.pos_embed
    x = encoder.pos_drop(x)

    # Zero masked patches AFTER pos-embed, BEFORE the (optional) pre-block norm
    # and blocks. CLS is position 0 and always kept.
    m = mask.to(x.dtype).unsqueeze(-1)
    m = F.pad(m, (0, 0, 1, 0))  # prepend 0 for CLS
    x = x * (1.0 - m)

    x = _add_prenorm_to_sequence(encoder, x)
    for blk in encoder.blocks:
        x = blk(x)
    x = _apply_postnorm_if_needed(encoder, x)
    return x


def teacher_forward_layer_results(
    encoder: nn.Module,
    imgs: torch.Tensor,
    end_of_block_targets: bool = False,
) -> List[torch.Tensor]:
    """Run a data2vec ViT encoder and collect per-block layer results.

    No masking — the teacher sees the full image.

    Parameters
    ----------
    encoder : nn.Module
        :class:`VisionTransformer` using :class:`AltBlock` with
        ``layer_norm_first=False`` (data2vec 2.0 default).
    imgs : (N, C, H, W)
    end_of_block_targets : bool, default False
        If False (data2vec default), each layer result is the MLP output
        before the block's final norm2+residual. If True, use the full block
        output. False matches the pretrained checkpoint's training config.

    Returns
    -------
    list of tensors, each (N, 1 + L, D).
    """
    b = imgs.shape[0]
    x = encoder.patch_embed(imgs)
    cls = encoder.cls_token.expand(b, -1, -1)
    x = torch.cat((cls, x), dim=1)
    x = x + encoder.pos_embed
    x = encoder.pos_drop(x)
    x = _add_prenorm_to_sequence(encoder, x)

    results: List[torch.Tensor] = []
    layer_norm_first = getattr(encoder, "layer_norm_first", True)
    for blk in encoder.blocks:
        if end_of_block_targets or layer_norm_first:
            # Simple path: block output is the layer result.
            x = blk(x)
            results.append(x)
        else:
            # POST-norm AltBlock, ffn_targets=True + end_of_block_targets=False:
            # capture t = mlp(norm1(x + drop_path(attn(x)))) before norm2+residual.
            x = x + blk.drop_path(blk.attn(x))
            r = blk.norm1(x)
            t = blk.mlp(r)
            x = blk.norm2(r + blk.drop_path(blk.post_mlp_dropout(t)))
            results.append(t)
    return results


def make_data2vec_targets(
    layer_results: List[torch.Tensor],
    average_top_k: int,
    instance_norm_per_layer: bool = True,
    layer_norm_targets: bool = True,
) -> torch.Tensor:
    """Build data2vec 2.0 regression targets from teacher layer outputs.

    Parameters
    ----------
    layer_results : list of (B, L+1, D)
        Per-block teacher outputs. CLS token at position 0 is kept — the
        caller is responsible for dropping it before the loss if needed.
    average_top_k : int
        Use only the last ``average_top_k`` entries.
    instance_norm_per_layer : bool, default True
        Apply ``F.instance_norm`` on (B, D, L+1) per layer before averaging.
    layer_norm_targets : bool, default True
        Apply ``F.layer_norm`` (non-parametric) over the feature dim on the
        averaged result.

    Returns
    -------
    (B, L+1, D)
        Target tensor on the same device/dtype as ``layer_results[0]``.
    """
    if len(layer_results) == 0:
        raise ValueError("layer_results must be non-empty")
    top = layer_results[-average_top_k:] if average_top_k > 0 else layer_results

    if instance_norm_per_layer:
        top = [F.instance_norm(t.transpose(1, 2).float()).transpose(1, 2) for t in top]
    else:
        top = [t.float() for t in top]

    y = top[0]
    for t in top[1:]:
        y = y + t
    y = y / len(top)

    if layer_norm_targets:
        y = F.layer_norm(y, y.shape[-1:])

    return y


def teacher_targets(
    encoder: nn.Module,
    imgs: torch.Tensor,
    average_top_k: int = 10,
    end_of_block_targets: bool = False,
    instance_norm_per_layer: bool = True,
    layer_norm_targets: bool = True,
) -> torch.Tensor:
    """End-to-end helper: run teacher forward and build data2vec targets.

    Returns ``(B, L, D)`` — the CLS position is dropped before return.
    """
    with torch.no_grad():
        results = teacher_forward_layer_results(encoder, imgs, end_of_block_targets=end_of_block_targets)
        y = make_data2vec_targets(
            results,
            average_top_k=average_top_k,
            instance_norm_per_layer=instance_norm_per_layer,
            layer_norm_targets=layer_norm_targets,
        )
    return y[:, 1:, :]  # drop CLS; align with decoder output (B, L, D)
