"""
MAE decoder for TTT with MAE checkpoints.

Only the decoder is implemented here — the encoder is loaded via ``load_pretrained_model``
in ``evals/_common/mae/api.py``. The decoder architecture and state-dict layout follow
Meta's ``models_mae.py`` (https://github.com/facebookresearch/mae/blob/main/models_mae.py).
"""

import math
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from timm.models.vision_transformer import Block

_DEFAULT_NORM_LAYER = partial(nn.LayerNorm, eps=1e-6)


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool = False) -> np.ndarray:
    """MAE's 2D sincos positional embedding. Returns ``(N, embed_dim)`` numpy array."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w-major order, as in reference
    grid = np.stack(grid, axis=0).reshape(2, 1, grid_size, grid_size)
    pos_embed = _sincos_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def _sincos_from_grid(embed_dim: int, grid: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    emb_h = _sincos_1d(embed_dim // 2, grid[0])
    emb_w = _sincos_1d(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)


def _sincos_1d(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


def patchify(imgs: torch.Tensor, patch_size: int) -> torch.Tensor:
    """(N, C, H, W) -> (N, L, patch_size**2 * C), with H=W divisible by patch_size."""
    p = patch_size
    n, c, h, w = imgs.shape
    assert h == w and h % p == 0, f"expected square image divisible by {p}, got {imgs.shape}"
    gh = gw = h // p
    x = imgs.reshape(n, c, gh, p, gw, p)
    x = torch.einsum("nchpwq->nhwpqc", x)
    return x.reshape(n, gh * gw, p * p * c)


def unpatchify(x: torch.Tensor, patch_size: int, in_chans: int = 3) -> torch.Tensor:
    """(N, L, patch_size**2 * C) -> (N, C, H, W)."""
    p = patch_size
    n, L, _ = x.shape
    gh = gw = int(round(math.sqrt(L)))
    assert gh * gw == L, f"num patches {L} is not a perfect square"
    x = x.reshape(n, gh, gw, p, p, in_chans)
    x = torch.einsum("nhwpqc->nchpwq", x)
    return x.reshape(n, in_chans, gh * p, gw * p)


def encoder_masked_forward(encoder: nn.Module, imgs: torch.Tensor, ids_keep: torch.Tensor) -> torch.Tensor:
    """Run a timm ``VisionTransformer`` as MAE's ``forward_encoder`` on visible patches.

    Works on the MAE fine-tuning VisionTransformer subclass
    (``evals/_common/mae/models_vit.py``) and, by extension, any timm ViT that
    exposes ``patch_embed``, ``cls_token``, ``pos_embed``, ``pos_drop``, ``blocks``,
    and a ``norm`` attribute.

    Parameters
    ----------
    encoder : nn.Module
    imgs : (N, C, H, W)
    ids_keep : (N, L_keep) integer indices into the unmasked patch sequence.

    Returns
    -------
    (N, 1 + L_keep, D)
        CLS token at position 0 followed by the visible patch tokens, after all
        transformer blocks and the encoder-level LayerNorm (or, if ``norm`` was
        swapped to ``Identity`` by the avg-pool MAE subclass, after ``fc_norm``).
    """
    x = encoder.patch_embed(imgs)  # (N, L, D)
    x = x + encoder.pos_embed[:, 1:, :]
    d = x.shape[-1]
    x = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, d))

    cls = encoder.cls_token + encoder.pos_embed[:, :1, :]
    cls = cls.expand(x.shape[0], -1, -1)
    x = torch.cat([cls, x], dim=1)
    x = encoder.pos_drop(x)
    for blk in encoder.blocks:
        x = blk(x)

    # Pick whichever norm actually has parameters. MAE's FT subclass swaps the
    # pretrain ``norm`` for Identity when ``global_pool='avg'`` and introduces
    # a trained ``fc_norm`` instead; for ``global_pool='token'`` the pretrain
    # norm is preserved and fc_norm is Identity.
    if hasattr(encoder, "norm") and not isinstance(encoder.norm, nn.Identity):
        x = encoder.norm(x)
    elif hasattr(encoder, "fc_norm") and not isinstance(encoder.fc_norm, nn.Identity):
        x = encoder.fc_norm(x)
    return x


def random_masking(
    batch_size: int,
    num_patches: int,
    mask_ratio: float,
    device: torch.device,
    generator: torch.Generator = None,
):
    """MAE-style random masking.

    Returns ``(ids_keep, ids_restore, mask)``:
      * ``ids_keep``      (N, L_keep) — indices of kept patches in original order.
      * ``ids_restore``   (N, L)      — inverse permutation applied after re-adding mask tokens.
      * ``mask``          (N, L)      — 1 for masked, 0 for kept (float).
    """
    len_keep = int(round(num_patches * (1.0 - mask_ratio)))
    noise = torch.rand(batch_size, num_patches, device=device, generator=generator)
    ids_shuffle = torch.argsort(noise, dim=1)  # ascending; small-noise -> keep
    ids_restore = torch.argsort(ids_shuffle, dim=1)
    ids_keep = ids_shuffle[:, :len_keep]
    mask = torch.ones(batch_size, num_patches, device=device)
    mask[:, :len_keep] = 0
    mask = torch.gather(mask, dim=1, index=ids_restore)
    return ids_keep, ids_restore, mask


class MAEDecoder(nn.Module):
    """MAE pixel decoder matching Meta's reference implementation.

    State-dict keys mirror the official ``mae_pretrain_vit_{base,large,huge}_full.pth``
    checkpoints: ``decoder_embed.*``, ``mask_token``, ``decoder_pos_embed``,
    ``decoder_blocks.{i}.*``, ``decoder_norm.*``, ``decoder_pred.*``.
    """

    def __init__(
        self,
        encoder_embed_dim: int,
        patch_size: int = 16,
        num_patches: int = 196,
        in_chans: int = 3,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 8,
        decoder_num_heads: int = 16,
        mlp_ratio: float = 4.0,
        norm_layer=_DEFAULT_NORM_LAYER,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.in_chans = in_chans
        self.encoder_embed_dim = encoder_embed_dim
        self.decoder_embed_dim = decoder_embed_dim

        self.decoder_embed = nn.Linear(encoder_embed_dim, decoder_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        # decoder_pos_embed is fixed sincos in MAE; checkpoint stores the concrete values.
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)
        self.decoder_blocks = nn.ModuleList(
            [
                Block(
                    decoder_embed_dim,
                    decoder_num_heads,
                    mlp_ratio,
                    qkv_bias=True,
                    norm_layer=norm_layer,
                )
                for _ in range(decoder_depth)
            ]
        )
        self.decoder_norm = norm_layer(decoder_embed_dim)
        self.decoder_pred = nn.Linear(decoder_embed_dim, patch_size * patch_size * in_chans, bias=True)

        self._init_pos_embed()
        nn.init.normal_(self.mask_token, std=0.02)

    def _init_pos_embed(self):
        grid = int(round(math.sqrt(self.num_patches)))
        assert grid * grid == self.num_patches, f"num_patches={self.num_patches} is not a perfect square"
        pe = get_2d_sincos_pos_embed(self.decoder_embed_dim, grid, cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(pe).float().unsqueeze(0))

    def forward(self, x: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        """Decode encoder outputs (visible patches + CLS) back to pixel patches.

        Parameters
        ----------
        x : (N, 1 + L_keep, encoder_embed_dim)
            Encoder output, CLS token at index 0 followed by visible patches.
        ids_restore : (N, L)
            Inverse permutation from :func:`random_masking` used to scatter the visible
            tokens and mask tokens back into original patch order.

        Returns
        -------
        (N, L, patch_size**2 * in_chans)
            Pixel predictions for every patch (not just the masked ones).
        """
        x = self.decoder_embed(x)

        num_mask = ids_restore.shape[1] + 1 - x.shape[1]
        mask_tokens = self.mask_token.expand(x.shape[0], num_mask, -1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # patches only
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, x.shape[2]))
        x = torch.cat([x[:, :1, :], x_], dim=1)  # re-prepend CLS

        x = x + self.decoder_pos_embed
        for blk in self.decoder_blocks:
            x = blk(x)
        x = self.decoder_norm(x)
        x = self.decoder_pred(x)

        return x[:, 1:, :]  # drop CLS
