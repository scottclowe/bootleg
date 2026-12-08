# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright (c) Scott C. Lowe.
#
# This file is derived from https://github.com/facebookresearch/jepa
# and has been modified from the original.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import math

import numpy as np
import torch


def get_3d_sincos_pos_embed(embed_dim, grid_size, grid_depth, cls_token=False, uniform_power=False):
    """
    grid_size: int of the grid height and width
    grid_depth: int of the grid depth
    returns:
        pos_embed: [grid_depth*grid_size*grid_size, embed_dim] (w/o cls_token)
                or [1+grid_depth*grid_size*grid_size, embed_dim] (w/ cls_token)
    """
    grid_d = np.arange(grid_depth, dtype=float)
    grid_h = np.arange(grid_size, dtype=float)
    grid_w = np.arange(grid_size, dtype=float)
    grid_h, grid_d, grid_w = np.meshgrid(
        grid_h, grid_d, grid_w
    )  # order of meshgrid is very important for indexing as [d,h,w]

    if not uniform_power:
        h_embed_dim = embed_dim // 4
        w_embed_dim = embed_dim // 4
        d_embed_dim = embed_dim // 2
    else:
        h_embed_dim = w_embed_dim = d_embed_dim = int(np.ceil(embed_dim / 6) * 2)

    emb_h = get_1d_sincos_pos_embed_from_grid(h_embed_dim, grid_h)  # (T*H*W, D1)
    emb_w = get_1d_sincos_pos_embed_from_grid(w_embed_dim, grid_w)  # (T*H*W, D2)
    emb_d = get_1d_sincos_pos_embed_from_grid(d_embed_dim, grid_d)  # (T*H*W, D3)
    pos_embed = np.concatenate([emb_d, emb_h, emb_w], axis=1)
    pos_embed = pos_embed[:, :embed_dim]
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    grid_size: int of the grid height and width
    returns:
        pos_embed: [grid_size*grid_size, embed_dim] (w/o cls_token)
                or [1+grid_size*grid_size, embed_dim] (w/ cls_token)
    """
    grid_h = np.arange(grid_size, dtype=float)
    grid_w = np.arange(grid_size, dtype=float)
    grid_w, grid_h = np.meshgrid(grid_w, grid_h)  # order of meshgrid is very important for indexing as [h, w]

    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid_h)  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid_w)  # (H*W, D/2)
    pos_embed = np.concatenate([emb_h, emb_w], axis=1)  # (H*W, D)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_1d_sincos_pos_embed(embed_dim, grid_size, cls_token=False):
    """
    embed_dim: output dimension for each position
    grid_size: int of the grid length
    returns:
        pos_embed: [grid_size, embed_dim] (w/o cls_token)
                or [1+grid_size, embed_dim] (w/ cls_token)
    """
    grid = np.arange(grid_size, dtype=float)
    pos_embed = get_1d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token:
        pos_embed = np.concatenate([np.zeros([1, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    returns: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=float)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum("m,d->md", pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out)  # (M, D/2)
    emb_cos = np.cos(out)  # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


@torch.no_grad()
def make_axial_rope_3d(
    head_dim: int,
    grid_size: tuple[int, int] = (14, 14),
    T: int = 1,
    p_zero_freqs: float = 0.0,
    use_depth_axis=True,
    dim_per_axis=None,
):
    ndim = 3 if use_depth_axis else 2
    if dim_per_axis is None:
        s_dim = math.floor(p_zero_freqs * head_dim)
        dim_per_axis = (head_dim - s_dim) // ndim
    dim_per_axis = int(2 * (dim_per_axis // 2))  # Ensure even; dim_per_axis = 2F
    d_dim = 0 if not use_depth_axis else dim_per_axis
    h_dim = dim_per_axis
    w_dim = dim_per_axis
    s_dim = head_dim - (d_dim + h_dim + w_dim)

    # -- compute angle for each position
    omega = torch.arange(dim_per_axis // 2)
    omega = omega / (dim_per_axis / 2.0)
    omega = 1.0 / 10000**omega  # (F,)

    # -- create meshgrid for 3D positions
    H, W = grid_size
    N = T * H * W
    x_THW = torch.arange(W).reshape(1, 1, W).expand(T, H, W)
    y_THW = torch.arange(H).reshape(1, H, 1).expand(T, H, W)
    to_stack = [y_THW, x_THW]
    if use_depth_axis:
        t_THW = torch.arange(T).reshape(T, 1, 1).expand(T, H, W)
        to_stack = [t_THW] + to_stack
    pos = torch.stack(to_stack, dim=-1).reshape(N, ndim)  # (N, 2) or (N, 3)

    # -- compute sin and cos embeddings for each axis
    freq = torch.einsum("..., f -> ... f", pos, omega)  # (..., N, 3, F), outer product

    # -- build rotation matrix
    emb_sin = freq.sin()  # (..., N, 3, F)
    emb_cos = freq.cos()  # (..., N, 3, F)
    emb_sin = emb_sin.reshape(N, -1)  # (N, 3F)
    emb_cos = emb_cos.reshape(N, -1)  # (N, 3F)

    # -- Add static embeddings for any leftover dimensions
    if s_dim > 0:
        emb_sin = torch.cat((emb_sin, torch.zeros(N, s_dim // 2)), dim=-1)
        emb_cos = torch.cat((emb_cos, torch.ones(N, s_dim // 2)), dim=-1)

    return emb_sin, emb_cos


_PHI = math.pi * (math.sqrt(5) - 1) / 2


@torch.no_grad()
def make_golden_gate_rope_2d(
    head_dim: int,
    num_heads: int,
    grid_size: tuple[int, int] = (14, 14),
    min_freq: float = 0.2,
    max_freq: float = 20.0,
    p_zero_freqs: float = 0.25,
    direction_spacing: float = _PHI,
):
    """
    Create 2D Golden Gate RoPE sin-cos embeddings.

    Args:
        head_dim: model dimension per attention head
        num_heads: number of attention heads
        grid_size: tuple of (height, width) of the token grid
        min_freq, max_freq: lowest and highest nonzero frequency magnitudes
        p_zero_freqs: proportion of frequencies set to 0
        direction_spacing: difference in radians between adjacent directions along
            which position is measured

    Dimension key:
        B: batch size
        H: grid_size[0]
        W: grid_size[1]
        N: number of tokens per sample
        h: n_heads
        d: head_dim
        F: num_freqs == d // 2

    References:
        - RoPE: https://arxiv.org/abs/2104.09864
        - Golden Gate RoPE: https://jerryxio.ng/posts/nd-rope/
    """
    assert head_dim % 2 == 0
    assert 0 <= p_zero_freqs <= 1
    n_freqs = head_dim // 2
    n_zero_freqs = round(p_zero_freqs * n_freqs)
    omega_F = torch.cat(
        (
            torch.zeros(n_zero_freqs),
            min_freq * (max_freq / min_freq) ** torch.linspace(0, 1, n_freqs - n_zero_freqs),
        )
    )
    phi_hF = torch.arange(num_heads * n_freqs).reshape(num_heads, n_freqs) * direction_spacing
    directions_hF2 = torch.stack((torch.cos(phi_hF), torch.sin(phi_hF)), dim=-1)
    freqs_h1F2 = (omega_F.unsqueeze(-1) * directions_hF2).unsqueeze(1)

    H, W = grid_size
    xlim, ylim = math.sqrt(W / H), math.sqrt(H / W)
    x_HW = torch.linspace(-xlim, xlim, W).reshape(1, W).expand(H, W)
    y_HW = torch.linspace(-ylim, ylim, H).reshape(H, 1).expand(H, W)
    positions_1N12 = torch.stack((x_HW, y_HW), dim=-1).reshape(1, H * W, 1, 2)

    theta_hNF = (freqs_h1F2 * positions_1N12).sum(dim=-1)
    emb_sin = torch.sin(theta_hNF)
    emb_cos = torch.cos(theta_hNF)
    return emb_sin, emb_cos


def make_rope_embed(dim: int, num_heads: int, method: str, grid_size: tuple[int, int] = (14, 14), T: int = 1, **kwargs):
    assert dim % num_heads == 0
    head_dim = dim // num_heads
    method = method.lower()
    if method == "axial2d":
        if T > 1:
            raise ValueError("Should not use 2D RoPE embeddings for temporal data.")
        emb_sin, emb_cos = make_axial_rope_3d(
            head_dim=head_dim,
            grid_size=grid_size,
            T=T,
            use_depth_axis=False,
            **kwargs,
        )  # shaped 2 x (num_patches, dim / (2 * num_heads))
        emb_sin, emb_cos = emb_sin.unsqueeze(0), emb_cos.unsqueeze(0)
    elif method in {"axial3d", "axial"}:
        emb_sin, emb_cos = make_axial_rope_3d(
            head_dim=head_dim,
            grid_size=grid_size,
            T=T,
            use_depth_axis=False,
            **kwargs,
        )  # shaped 2 x (num_patches, dim / (2 * num_heads))
        emb_sin, emb_cos = emb_sin.unsqueeze(0), emb_cos.unsqueeze(0)
    elif method == "vjepa":
        # V-JEPA 2/2.1 3D RoPE (upstream RoPEAttention) applied to a single frame: the head is split into
        # thirds of 2 * ((head_dim // 3) // 2) channels for the frame, row and column axes, and the rest is
        # left unrotated. The frame index of an image is 0, so its third is unrotated too, leaving rows and
        # columns a third each (vs a half each for axial2d), at the same per-axis frequencies as upstream.
        if T > 1:
            raise ValueError("The 'vjepa' RoPE method is only implemented for single-frame inputs.")
        emb_sin, emb_cos = make_axial_rope_3d(
            head_dim=head_dim,
            grid_size=grid_size,
            T=T,
            use_depth_axis=False,
            dim_per_axis=head_dim // 3,
            **kwargs,
        )
        emb_sin, emb_cos = emb_sin.unsqueeze(0), emb_cos.unsqueeze(0)
    elif method == "goldengate2d":
        if T > 1:
            raise ValueError("Should not use 2D RoPE embeddings for temporal data.")
        emb_sin, emb_cos = make_golden_gate_rope_2d(
            head_dim=head_dim,
            num_heads=num_heads,
            grid_size=grid_size,
            **kwargs,
        )  # shaped 2 x (h, num_patches, dim / (2 * num_heads))
    else:
        raise ValueError(f"Unrecognized RoPE method: {repr(method)}")
    return emb_sin, emb_cos  # shaped 2 x (h, num_patches, dim / (2 * num_heads))
