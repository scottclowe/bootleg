"""
CrossMAE decoder for TTT with CrossMAE checkpoints.

CrossMAE (Fu et al., ECCV 2024 — https://github.com/TonyLianLong/CrossMAE) replaces
MAE's self-attention decoder with a cross-attention decoder: each masked-token
query attends to encoder visible-patch keys/values. The released checkpoints (all
with ``--weight_fm --use_input``) additionally form a learnable weighted average
of every encoder block's output (plus the patch_embed input) and feed a different
weighted feature map into each decoder block.

Only the decoder + WFM live here. The encoder is the standard MAE timm-style
``VisionTransformer`` from :mod:`evals._common.mae.models_vit`, loaded by
:func:`evals._common.mae.api.load_pretrained_model`.

State-dict layout matches the upstream CrossMAE pretrain checkpoints
(``imagenet-mae-cross-vit{s,b,l,h}-pretrain-wfm-...-ui.pth``):
``mask_token``, ``decoder_pos_embed``, ``decoder_blocks.{i}.*``,
``decoder_norm.*``, ``decoder_pred.*``, ``wfm.linear.weight``,
``dec_norms.{i}.*``.
"""

import math
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_DEFAULT_NORM_LAYER = partial(nn.LayerNorm, eps=1e-6)


def _get_2d_sincos_pos_embed(embed_dim: int, grid_size: int, cls_token: bool = False) -> np.ndarray:
    """MAE's 2D sincos positional embedding (same as :func:`models_mae.get_2d_sincos_pos_embed`)."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape(2, 1, grid_size, grid_size)
    assert embed_dim % 2 == 0
    emb_h = _sincos_1d(embed_dim // 2, grid[0])
    emb_w = _sincos_1d(embed_dim // 2, grid[1])
    pos_embed = np.concatenate([emb_h, emb_w], axis=1)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def _sincos_1d(embed_dim: int, pos: np.ndarray) -> np.ndarray:
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)


class WeightedFeatureMaps(nn.Module):
    """Per-decoder-block weighted average over the encoder's per-block outputs.

    Mirrors upstream ``models_cross.WeightedFeatureMaps``: a single
    ``nn.Linear(k, decoder_depth, bias=False)`` whose ``i``-th column gives the
    weights that combine the ``k`` source feature maps into the input of the
    ``i``-th decoder block.
    """

    def __init__(self, k: int, decoder_depth: int):
        super().__init__()
        self.linear = nn.Linear(k, decoder_depth, bias=False)
        nn.init.normal_(self.linear.weight, mean=0.0, std=1.0 / math.sqrt(k))

    def forward(self, feature_maps):
        assert isinstance(feature_maps, list), "feature_maps must be a list"
        assert (
            len(feature_maps) == self.linear.weight.shape[1]
        ), f"got {len(feature_maps)} feature maps but expected {self.linear.weight.shape[1]}"
        # (B, L, C, k) -> (B, L, C, decoder_depth)
        stacked = torch.stack(feature_maps, dim=-1)
        return self.linear(stacked)


class _CrossAttention(nn.Module):
    """Decoder cross-attention: queries from decoder, keys/values from encoder.

    Encoder dim and decoder dim differ in CrossMAE; ``q`` projects decoder_dim →
    decoder_dim while ``kv`` projects encoder_dim → 2 × decoder_dim.
    """

    def __init__(self, encoder_dim: int, decoder_dim: int, num_heads: int = 8, qkv_bias: bool = True):
        super().__init__()
        if decoder_dim % num_heads != 0:
            raise ValueError(f"decoder_dim {decoder_dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.q = nn.Linear(decoder_dim, decoder_dim, bias=qkv_bias)
        self.kv = nn.Linear(encoder_dim, decoder_dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(decoder_dim, decoder_dim)

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        Ny = y.shape[1]
        head_dim = C // self.num_heads
        q = self.q(x).reshape(B, N, self.num_heads, head_dim).permute(0, 2, 1, 3)
        kv = self.kv(y).reshape(B, Ny, 2, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = F.scaled_dot_product_attention(q, k, v)
        x = attn.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class _SelfAttention(nn.Module):
    """Standard self-attention (used inside CrossAttentionBlock when ``self_attn=True``)."""

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        head_dim = C // self.num_heads
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        x = attn.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class _Mlp(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class CrossAttentionBlock(nn.Module):
    """One decoder block: optional self-attn, cross-attn (decoder→encoder), MLP.

    Parameter naming matches upstream so checkpoints load by-name:
    - ``norm0`` / ``self_attn`` (only present when ``self_attn=True``)
    - ``norm1`` / ``cross_attn`` (norm applied to decoder query; encoder kv is
      pre-normed by the caller via ``dec_norms[i]``)
    - ``norm2`` / ``mlp``
    """

    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        norm_layer=_DEFAULT_NORM_LAYER,
        self_attn: bool = False,
    ):
        super().__init__()
        self.has_self_attn = self_attn
        if self_attn:
            self.norm0 = norm_layer(decoder_dim)
            self.self_attn = _SelfAttention(decoder_dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm1 = norm_layer(decoder_dim)
        self.cross_attn = _CrossAttention(encoder_dim, decoder_dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(decoder_dim)
        self.mlp = _Mlp(decoder_dim, int(decoder_dim * mlp_ratio))

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.has_self_attn:
            x = x + self.self_attn(self.norm0(x))
        x = x + self.cross_attn(self.norm1(x), y)
        x = x + self.mlp(self.norm2(x))
        return x


class CrossMAEDecoder(nn.Module):
    """CrossMAE pixel decoder.

    Wraps the WFM + cross-attention decoder stack. Inputs are the encoder's
    per-block features (a list of ``(N, 1+L_keep, encoder_dim)`` tensors) and the
    masking metadata; output is the predicted pixel patches at the masked
    positions only — shape ``(N, L_masked, patch_size**2 * in_chans)``.

    Built solely to match the released CrossMAE pretrain checkpoints, which all
    use ``weight_fm=True``, ``use_input=True``, ``use_fm=[-1]`` (= every encoder
    block), ``self_attn=False``. Other settings are untested.
    """

    def __init__(
        self,
        encoder_embed_dim: int,
        encoder_depth: int,
        patch_size: int = 16,
        num_patches: int = 196,
        in_chans: int = 3,
        decoder_embed_dim: int = 512,
        decoder_depth: int = 12,
        decoder_num_heads: int = 16,
        mlp_ratio: float = 4.0,
        norm_layer=_DEFAULT_NORM_LAYER,
        use_input: bool = True,
        self_attn: bool = False,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = num_patches
        self.in_chans = in_chans
        self.encoder_embed_dim = encoder_embed_dim
        self.decoder_embed_dim = decoder_embed_dim
        self.encoder_depth = encoder_depth
        self.decoder_depth = decoder_depth
        self.use_input = use_input

        # WFM source-feature count: one per encoder block, plus one for the
        # patch_embed input if ``use_input`` is True.
        k = encoder_depth + (1 if use_input else 0)
        self.wfm = WeightedFeatureMaps(k, decoder_depth=decoder_depth)
        self.dec_norms = nn.ModuleList([norm_layer(encoder_embed_dim) for _ in range(decoder_depth)])

        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, decoder_embed_dim), requires_grad=False)

        self.decoder_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    encoder_dim=encoder_embed_dim,
                    decoder_dim=decoder_embed_dim,
                    num_heads=decoder_num_heads,
                    mlp_ratio=mlp_ratio,
                    norm_layer=norm_layer,
                    self_attn=self_attn,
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
        pe = _get_2d_sincos_pos_embed(self.decoder_embed_dim, grid, cls_token=True)
        self.decoder_pos_embed.data.copy_(torch.from_numpy(pe).float().unsqueeze(0))

    def forward(self, x_feats, mask: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:
        """Decode encoder features at the masked patch positions.

        Parameters
        ----------
        x_feats : list of Tensor
            Each ``(N, 1 + L_keep, encoder_embed_dim)``: CLS + visible patches at
            successive encoder stages. Length must equal ``encoder_depth +
            (1 if use_input else 0)``.
        mask : (N, L)
            1 for masked, 0 for kept (matches upstream convention).
        ids_restore : (N, L)
            Inverse permutation produced by random masking. Currently unused by
            the decoder (mask alone selects positional embeddings) but kept in
            the signature for symmetry with :class:`MAEDecoder` and potential
            future use.

        Returns
        -------
        (N, L_masked, patch_size**2 * in_chans)
            Pixel predictions at the masked positions only.
        """
        del ids_restore  # not needed; we select by mask directly
        assert isinstance(x_feats, list)
        assert len(x_feats) == self.encoder_depth + (
            1 if self.use_input else 0
        ), f"expected {self.encoder_depth + (1 if self.use_input else 0)} feature maps, got {len(x_feats)}"

        N, L = mask.shape
        # Build queries: mask_token + decoder_pos_embed at masked positions only.
        # decoder_pos_embed[:, 1:] has shape (1, L, decoder_embed_dim); select the
        # rows where mask==1 to get (N, L_masked, decoder_embed_dim).
        pos_at_masked = self.decoder_pos_embed[:, 1:].expand(N, -1, -1)
        pos_at_masked = pos_at_masked[mask.bool()].reshape(N, -1, self.decoder_embed_dim)
        x = pos_at_masked + self.mask_token

        # Weighted per-block feature maps -> (B, 1+L_keep, encoder_dim, decoder_depth)
        y_per_block = self.wfm(x_feats)

        for i, blk in enumerate(self.decoder_blocks):
            y_i = self.dec_norms[i](y_per_block[..., i])
            x = blk(x, y_i)

        x = self.decoder_norm(x)
        x = self.decoder_pred(x)
        return x


def crossmae_encoder_masked_forward(
    encoder: nn.Module,
    imgs: torch.Tensor,
    ids_keep: torch.Tensor,
    use_input: bool = True,
) -> list:
    """Run a CrossMAE encoder forward (no final norm) and collect per-block feats.

    Mirrors upstream ``models_cross.MaskedAutoencoderViT.forward_encoder`` for the
    ``weight_fm=True`` branch:

    1. patch_embed + pos_embed[1:] (positional embedding for non-CLS positions)
    2. select visible patches via ``ids_keep``
    3. prepend CLS token (CLS receives ``pos_embed[0]`` = 0 by sincos init)
    4. push through every transformer block, recording the output of each block
       (plus the pre-block input if ``use_input``)

    The encoder's final ``norm`` is **not** applied — CrossMAE's WFM-mode pretrain
    feeds raw block outputs to per-decoder-block norms (``dec_norms[i]``) instead.

    Parameters
    ----------
    encoder : nn.Module
        timm-style ``VisionTransformer`` exposing ``patch_embed``, ``cls_token``,
        ``pos_embed``, ``pos_drop``, ``blocks``.
    imgs : (N, C, H, W)
    ids_keep : (N, L_keep)
        Visible-patch indices into the original sequence.
    use_input : bool
        If True, the pre-block tensor (CLS + visible patches with pos embeddings,
        no transformer blocks applied) is included as the first element of the
        returned list — matching the released ``-ui`` checkpoints.

    Returns
    -------
    list of Tensor
        Length ``len(encoder.blocks) + (1 if use_input else 0)``. Each element
        has shape ``(N, 1 + L_keep, embed_dim)``. The final element is the
        post-last-block feature (pre-norm).
    """
    x = encoder.patch_embed(imgs)  # (N, L, D)
    x = x + encoder.pos_embed[:, 1:, :]
    d = x.shape[-1]
    x = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, d))

    cls = encoder.cls_token + encoder.pos_embed[:, :1, :]
    cls = cls.expand(x.shape[0], -1, -1)
    x = torch.cat([cls, x], dim=1)
    x = encoder.pos_drop(x)

    feats = []
    if use_input:
        feats.append(x)
    for blk in encoder.blocks:
        x = blk(x)
        feats.append(x)
    return feats
