# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from collections import OrderedDict
from functools import partial
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        drop=0.
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.,
        proj_drop=0.,
        use_sdpa=True,
        is_causal=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale
        self.scale_factor = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa
        self.is_causal = is_causal

    def forward(self, x, mask=None, attn_mask=None):
        B, N, C = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, num_heads, N, D]

        if self.use_sdpa or attn_mask is not None or self.is_causal:
            # Automatically select the most efficient PyTorch implementation of scaled dot-product attention,
            # including flash attention.
            with torch.backends.cuda.sdp_kernel():
                x = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, dropout_p=self.proj_drop_prob, is_causal=self.is_causal, scale=self.scale
                )
                attn = None
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale_factor  # [B, num_heads, D, D]
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v)
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn


def rotate_queries_or_keys(x, pos):
    B, num_heads, N, D = x.size()
    assert D % 2 == 0, "Embedding dimension must be a multiple of 2 for block matrix rotation"

    # -- compute angle for each position
    omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
    omega /= D / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)
    freq = torch.einsum("..., f -> ... f", pos, omega)  # (..., N, D/2), outer product

    # -- build rotation matrix and apply
    emb_sin = freq.sin()  # (..., N, D/2)
    emb_cos = freq.cos()  # (..., N, D/2)
    # -- NOTE: This expansion has a subtle bug where frequencies are duplicated across the vector pair.
    # -- Fixing the bug would break compatibility with the pretrained model, but the fix can be applied by commenting
    # -- out the two lines below, and uncommenting the following two lines.
    # -- Thanks to @echosprint, original PR: https://github.com/facebookresearch/vjepa2/pull/15
    # emb_sin = emb_sin.squeeze(-1).repeat(1, 1, 1, 2)
    # emb_cos = emb_cos.squeeze(-1).repeat(1, 1, 1, 2)
    emb_sin = emb_sin.repeat_interleave(2, dim=-1)  # (..., N, D)
    emb_cos = emb_cos.repeat_interleave(2, dim=-1)  # (..., N, D)

    # --
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1)
    y = y.flatten(-2)
    return (x * emb_cos) + (y * emb_sin)


class AxialRoPE3d(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        grid_size=14,
        use_depth_axis=True,
        skip_depth_for_images=True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        # --
        self.use_depth_axis = use_depth_axis
        ndim = 3 if use_depth_axis else 2
        self.d_dim = 0 if not use_depth_axis else int(2 * ((head_dim // ndim) // 2))
        self.h_dim = int(2 * ((head_dim // ndim) // 2))
        self.w_dim = int(2 * ((head_dim // ndim) // 2))
        self.grid_size = grid_size
        self.skip_depth_for_images = skip_depth_for_images

    def _get_frame_pos(self, ids, H_patches=None, W_patches=None):
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
        else:
            tokens_per_frame = int(H_patches * W_patches)
        return ids // tokens_per_frame

    def _get_height_pos(self, ids, H_patches=None, W_patches=None):
        # Remove frame component from ids
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
            tokens_per_row = self.grid_size
        else:
            tokens_per_frame = int(H_patches * W_patches)
            tokens_per_row = W_patches
        frame_ids = self._get_frame_pos(ids, H_patches, W_patches)
        ids = ids - tokens_per_frame * frame_ids
        # --
        return ids // tokens_per_row

    def separate_positions(self, ids, H_patches=None, W_patches=None):
        if H_patches is None or W_patches is None:
            tokens_per_frame = int(self.grid_size * self.grid_size)
            tokens_per_row = self.grid_size
        else:
            tokens_per_frame = int(H_patches * W_patches)
            tokens_per_row = W_patches
        frame_ids = self._get_frame_pos(ids, H_patches, W_patches)
        # --
        height_ids = self._get_height_pos(ids, H_patches, W_patches)
        # --
        # Remove frame component from ids (1st term) and height component (2nd term)
        width_ids = (ids - tokens_per_frame * frame_ids) - tokens_per_row * height_ids
        return frame_ids, height_ids, width_ids

    def forward(self, q, k, mask=None, T=None, H_patches=None, W_patches=None):
        B, num_heads, N, D = q.size()
        grid_depth = int(N // (self.grid_size * self.grid_size))

        if mask is not None:
            mask = mask.unsqueeze(1).expand(-1, self.num_heads, -1)
            d_mask, h_mask, w_mask = self.separate_positions(mask, H_patches, W_patches)
        else:
            if T is None or H_patches is None or W_patches is None:
                mask = torch.arange(int(grid_depth * self.grid_size * self.grid_size), device=q.device)
            else:
                mask = torch.arange(int(T * H_patches * W_patches), device=q.device)
            d_mask, h_mask, w_mask = self.separate_positions(mask, H_patches, W_patches)

        s = 0
        # Rotate depth
        qd = q[..., s : s + self.d_dim]
        kd = k[..., s : s + self.d_dim]
        # -- maybe skip rotating depth if the mask is an image (single frame with d=0)
        if (self.d_dim > 0) and ((not self.skip_depth_for_images) or (d_mask.max().item() >= 1)):
            qd = rotate_queries_or_keys(qd, pos=d_mask)
            kd = rotate_queries_or_keys(kd, pos=d_mask)
        s += self.d_dim
        # Rotate height dim
        qh = rotate_queries_or_keys(q[..., s : s + self.h_dim], pos=h_mask)
        kh = rotate_queries_or_keys(k[..., s : s + self.h_dim], pos=h_mask)
        s += self.h_dim
        # Rotate width dim
        qw = rotate_queries_or_keys(q[..., s : s + self.w_dim], pos=w_mask)
        kw = rotate_queries_or_keys(k[..., s : s + self.w_dim], pos=w_mask)
        s += self.w_dim

        # Combine rotated dimension
        if s < self.head_dim:
            qr = q[..., s:]
            kr = k[..., s:]
            q = torch.cat([qd, qh, qw, qr], dim=-1)
            k = torch.cat([kd, kh, kw, kr], dim=-1)
        else:
            q = torch.cat([qd, qh, qw], dim=-1)
            k = torch.cat([kd, kh, kw], dim=-1)

        return q, k


class GoldenGateRoPE2d(nn.Module):
    def __init__(
        self,
        image_size: tuple[int, int],
        n_heads: int,
        head_dim: int,
        min_freq: float = 0.2,
        max_freq: float = 20.0,
        p_zero_freqs: float = 0.25,
        direction_spacing: float = math.pi * (math.sqrt(5) - 1) / 2,
    ):
        """
        Args:
            image_size: expected height and width of (patchified) input
            n_heads: number of attention heads
            head_dim: attention head dimensionality
            min_freq, max_freq: lowest and highest nonzero frequency magnitudes
            p_zero_freqs: proportion of frequencies set to 0
            direction_spacing: difference in radians between adjacent directions along
                which position is measured

        Dimension key:
            N: batch size
            H: image_size[0]
            W: image_size[1]
            h: n_heads
            d: head_dim
            F: num_freqs == d // 2

        References:
            - RoPE: https://arxiv.org/abs/2104.09864
            - Golden Gate RoPE: https://jerryxio.ng/posts/nd-rope/
        """
        super().__init__()
        assert head_dim % 2 == 0
        assert 0 <= p_zero_freqs <= 1
        n_freqs = head_dim // 2
        n_zero_freqs = round(p_zero_freqs * n_freqs)
        omega_F = torch.cat(
            (
                torch.zeros(n_zero_freqs),
                min_freq
                * (max_freq / min_freq) ** torch.linspace(0, 1, n_freqs - n_zero_freqs),
            )
        )
        phi_hF = (
            torch.arange(n_heads * n_freqs).reshape(n_heads, n_freqs)
            * direction_spacing
        )
        directions_hF2 = torch.stack((torch.cos(phi_hF), torch.sin(phi_hF)), dim=-1)
        freqs_hF2 = omega_F.unsqueeze(-1) * directions_hF2

        H, W = image_size
        xlim, ylim = math.sqrt(W / H), math.sqrt(H / W)
        x_HW = torch.linspace(-xlim, xlim, W).reshape(1, W).expand(H, W)
        y_HW = torch.linspace(-ylim, ylim, H).reshape(H, 1).expand(H, W)
        positions_HW112 = torch.stack((x_HW, y_HW), dim=-1).reshape(H, W, 1, 1, 2)

        theta_HWhF = (freqs_hF2 * positions_HW112).sum(dim=-1)
        self.register_buffer("cos_HWhF", torch.cos(theta_HWhF))
        self.register_buffer("sin_HWhF", torch.sin(theta_HWhF))

    def forward(self, input_NHWhd: torch.Tensor) -> torch.Tensor:
        x_NHWhF, y_NHWhF = input_NHWhd.float().chunk(2, dim=-1)
        x_out_NHWhF = x_NHWhF * self.cos_HWhF - y_NHWhF * self.sin_HWhF
        y_out_NHWhF = x_NHWhF * self.sin_HWhF + y_NHWhF * self.cos_HWhF
        output_NHWhd = torch.cat((x_out_NHWhF, y_out_NHWhF), dim=-1)
        return output_NHWhd.type_as(input_NHWhd)


class RoPEAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        grid_size=14,
        method="axial",
        skip_depth_for_images=True,
        use_sdpa=True,
        is_causal=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop_prob = proj_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa
        # --
        self.grid_size = grid_size
        self.is_causal = is_causal
        self.skip_depth_for_images = skip_depth_for_images
        self.method = method
        if method == "axial2d":
            self.rope = AxialRoPE3d(
                dim,
                num_heads=num_heads,
                grid_size=grid_size,
                use_depth_axis=False,
                skip_depth_for_images=skip_depth_for_images,
            )
        elif method in {"axial", "axial3d"}:
            self.rope = AxialRoPE3d(
                dim,
                num_heads=num_heads,
                grid_size=grid_size,
                use_depth_axis=True,
                skip_depth_for_images=skip_depth_for_images,
            )
        else:
            raise NotImplementedError(f"Unknown RoPE method: {repr(method)}")

    def forward(self, x, mask=None, attn_mask=None, T=None, H_patches=None, W_patches=None, num_prefix_tokens=0):
        B, N, C = x.size()

        qkv = self.qkv(x).unflatten(-1, (3, self.num_heads, -1)).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, num_heads, N, D]

        # Split off global/prefix tokens - these do not have positions
        if num_prefix_tokens > 0:
            q_prefix = q[:, :, :num_prefix_tokens, :]
            k_prefix = k[:, :, :num_prefix_tokens, :]
            q = q[:, :, num_prefix_tokens:, :]
            k = k[:, :, num_prefix_tokens:, :]

        # Apply RoPE to the non-prefix tokens
        q, k = self.rope(q, k, mask=mask, T=T, H_patches=H_patches, W_patches=W_patches)

        # Combine global/prefix tokens
        if num_prefix_tokens > 0:
            q = torch.cat([q_prefix, q], dim=2)
            k = torch.cat([k_prefix, k], dim=2)

        if attn_mask is not None or self.use_sdpa:
            with torch.backends.cuda.sdp_kernel():
                x = F.scaled_dot_product_attention(
                    q, k, v, dropout_p=self.proj_drop_prob, is_causal=self.is_causal, attn_mask=attn_mask
                )
                attn = None
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale  # [B, num_heads, D, D]
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, attn


def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class LayerScale(nn.Module):
    r"""
    Layer scale module.

    References:
      - https://arxiv.org/abs/2103.17239

    Args:
        dim: Dimension.
        init_values: Initial value for scaling.
        inplace: If True, perform inplace operations.
    """

    def __init__(
        self,
        dim: int,
        init_values: float = 1e-5,
        inplace: bool = False,
    ) -> None:
        super().__init__()
        self.inplace = inplace
        self.gamma = nn.Parameter(torch.full((dim,), init_values))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply layer scaling."""
        return x.mul_(self.gamma) if self.inplace else x * self.gamma

    def extra_repr(self):
        return f"dim={len(self.gamma)}"


class ScaleWithFullGrad(torch.autograd.Function):

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, input, scale):
        if scale.requires_grad:
            ctx.save_for_backward(input)
        return input * scale

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        if ctx.saved_tensors:
            input, = ctx.saved_tensors
            return grad_output, grad_output * input
        else:
            return grad_output, None


class LayerScaleFullGrad(nn.Module):
    r"""
    Layer scale module, but with full gradients sent back to input.

    Args:
        dim: Dimension.
        init_values: Initial value for scaling.
    """

    def __init__(
        self,
        dim: int,
        init_values: float = 1e-5,
    ) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), init_values))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply layer scaling."""
        return ScaleWithFullGrad.apply(x, self.gamma)

    def extra_repr(self):
        return f"dim={len(self.gamma)}"


class LayerScaleNorm(nn.Module):
    r"""
    Layer scale module, with normalization of the input, and per-channel scaling.

    Args:
        dim: Dimension.
        p: Norm degree (1 or 2).
        init_values: Initial value for scaling.
        inplace: If True, perform inplace operations.
    """

    def __init__(
        self,
        dim: int,
        p: int = 2,
        init_values: float = 1e-5,
        eps: float = 1e-3,
        inplace: bool = False,
    ) -> None:
        super().__init__()
        self.p = p
        self.eps = eps
        self.inplace = inplace
        self.gamma = nn.Parameter(torch.full((dim,), init_values))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply layer scaling."""
        # Take norm across sequence (assuming x is [batch, seq, dim])
        x_scale = torch.linalg.vector_norm(x, ord=self.p, dim=1, keepdim=True).clamp(min=self.eps)
        return x.mul_(self.gamma / x_scale) if self.inplace else x * (self.gamma / x_scale)

    def extra_repr(self):
        return f"dim={len(self.gamma)}"


class LayerScaleNormFlat(nn.Module):
    r"""
    Layer scale module, with per-sample normalization of the input and global scaling.

    Args:
        p: Norm degree (1 or 2).
        init_values: Initial value for scaling.
        inplace: If True, perform inplace operations.
    """

    def __init__(
        self,
        p: int = 2,
        init_values: float = 1e-5,
        eps: float = 1e-3,
        inplace: bool = False,
    ) -> None:
        super().__init__()
        self.p = p
        self.inplace = inplace
        self.gamma = nn.Parameter(torch.tensor(init_values))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply layer scaling."""
        # Take norm per sample
        x_flat = x.view(x.shape[0], -1)
        x_scale = torch.linalg.vector_norm(x_flat, ord=self.p, dim=1, keepdim=True).clamp(min=self.eps)
        x_scale = x_scale.view(-1, *([1] * (x.ndim - 1)))
        return x.mul_(self.gamma / x_scale) if self.inplace else x * (self.gamma / x_scale)


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.,
        qkv_bias=False,
        qk_scale=None,
        drop=0.,
        attn_drop=0.,
        drop_path=0.,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        use_sdpa=False,
        grid_size=16,
        use_rope=False,
        use_layer_scale=False,
        layer_scale_init_values=1e-5,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        if use_rope:
            self.attn = RoPEAttention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                use_sdpa=use_sdpa,
                grid_size=grid_size,
                proj_drop=drop,
            )
        else:
            self.attn = Attention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=drop,
                use_sdpa=use_sdpa,
            )
        if not use_layer_scale:
            ls = nn.Identity()
        elif use_layer_scale == "fullgrad":
            ls = LayerScaleFullGrad(dim, init_values=layer_scale_init_values)
        elif use_layer_scale == "l1":
            ls = LayerScaleNorm(dim, p=1, init_values=layer_scale_init_values)
        elif use_layer_scale == "l2":
            ls = LayerScaleNorm(dim, p=2, init_values=layer_scale_init_values)
        elif use_layer_scale == "l1flat":
            ls = LayerScaleNormFlat(p=1, init_values=layer_scale_init_values)
        elif use_layer_scale == "l2flat":
            ls = LayerScaleNormFlat(p=2, init_values=layer_scale_init_values)
        elif use_layer_scale in {"bn", "batchnorm"}:
            ls = nn.BatchNorm1d(dim, affine=True)
            ls.weight.data.fill_(layer_scale_init_values)
        else:
            ls = LayerScale(dim, init_values=layer_scale_init_values)
        self.ls1 = ls
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )
        if not use_layer_scale:
            ls = nn.Identity()
        elif use_layer_scale == "fullgrad":
            ls = LayerScaleFullGrad(dim, init_values=layer_scale_init_values)
        elif use_layer_scale == "l1":
            ls = LayerScaleNorm(dim, p=1, init_values=layer_scale_init_values)
        elif use_layer_scale == "l2":
            ls = LayerScaleNorm(dim, p=2, init_values=layer_scale_init_values)
        elif use_layer_scale == "l1flat":
            ls = LayerScaleNormFlat(p=1, init_values=layer_scale_init_values)
        elif use_layer_scale == "l2flat":
            ls = LayerScaleNormFlat(p=2, init_values=layer_scale_init_values)
        elif use_layer_scale in {"bn", "batchnorm"}:
            ls = nn.BatchNorm1d(dim, affine=True)
            ls.weight.data.fill_(layer_scale_init_values)
        else:
            ls = LayerScale(dim, init_values=layer_scale_init_values)
        self.ls2 = ls

    def forward(
        self,
        x,
        mask=None,
        attn_mask=None,
        return_attention=False,
        return_intermediaries=False,
        T=None,
        H_patches=None,
        W_patches=None,
        num_prefix_tokens=0,
    ):
        xn1 = self.norm1(x)
        attn_kwargs = {}
        if isinstance(self.attn, RoPEAttention):
            attn_kwargs.update(
                {
                    "T": T,
                    "H_patches": H_patches,
                    "W_patches": W_patches,
                    "num_prefix_tokens": num_prefix_tokens,
                }
            )
        r1, attn = self.attn(xn1, mask=mask, attn_mask=attn_mask, **attn_kwargs)
        if return_attention and not return_intermediaries:
            return attn
        r1 = self.ls1(r1)
        xmid = x = x + self.drop_path(r1)
        xn2 = self.norm2(x)
        r2 = self.ls2(self.mlp(xn2))
        x = x + self.drop_path(r2)
        if not return_intermediaries:
            return x
        intermediaries = OrderedDict(
            [("norm1", xn1), ("attn", attn), ("res1", r1), ("mid", xmid), ("norm2", xn2), ("res2", r2), ("out", x)]
        )
        return x, intermediaries


class CrossAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=12,
        qkv_bias=False,
        use_sdpa=True
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, int(dim*2), bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.use_sdpa = use_sdpa

    def forward(self, q, x):
        B, n, C = q.shape
        q = self.q(q).reshape(B, n, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        B, N, C = x.shape
        kv = self.kv(x).reshape(B, N, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # (batch_size, num_heads, seq_len, feature_dim_per_head)

        if self.use_sdpa:
            with torch.backends.cuda.sdp_kernel():
                q = F.scaled_dot_product_attention(q, k, v)
        else:
            xattn = (q @ k.transpose(-2, -1)) * self.scale
            xattn = xattn.softmax(dim=-1)  # (batch_size, num_heads, query_len, seq_len)
            q = (xattn @ v)

        q = q.transpose(1, 2).reshape(B, n, C)
        return q


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.,
        qkv_bias=False,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.xattn = CrossAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer)

    def forward(self, q, x):
        y = self.xattn(q, self.norm1(x))
        q = q + y
        q = q + self.mlp(self.norm2(q))
        return q
