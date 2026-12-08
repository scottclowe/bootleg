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
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0):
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


def apply_rot_embed_cat(x, emb_sincos, num_prefix_tokens=0):
    # Split off global/prefix tokens - these do not have positions
    if num_prefix_tokens != 0:
        x_prefix = x[..., :num_prefix_tokens, :]
        x = x[..., num_prefix_tokens:, :]

    emb_sin, emb_cos = emb_sincos

    x, y = x.chunk(2, dim=-1)
    x_out = x * emb_cos - y * emb_sin
    y_out = x * emb_sin + y * emb_cos
    out = torch.cat((x_out, y_out), dim=-1)

    # Recombine global/prefix tokens
    if num_prefix_tokens != 0:
        out = torch.cat([x_prefix, out], dim=-2)
    return out


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        use_sdpa=True,
        is_causal=False,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop_prob = attn_drop
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa
        self.is_causal = is_causal

    def forward(self, x, attn_mask=None, rope_emb=None, return_attention=False):
        shape = x.shape
        B = math.prod(shape[:-2])  # temporarily merge all leading dimension into one batch-like dimension
        N = shape[-2]
        qkv = self.qkv(x).view(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)  # [3, B, num_heads, N, D]
        qk, v = qkv[:2], qkv[2]  # [2, B, num_heads, N, D] and [B, num_heads, N, D]

        # Rotate q and k embeddings simultaneously using RoPE, if rope is specified
        if rope_emb is not None:
            num_rope_tokens = rope_emb.shape[-2]
            num_prefix_tokens = N - num_rope_tokens
            # Apply RoPE to the non-prefix tokens
            qk = apply_rot_embed_cat(qk, rope_emb, num_prefix_tokens=num_prefix_tokens).type_as(v)

        if attn_mask is not None or self.use_sdpa:
            with torch.backends.cuda.sdp_kernel():
                x = F.scaled_dot_product_attention(
                    qk[0],
                    qk[1],
                    v,
                    attn_mask=attn_mask,
                    dropout_p=self.attn_drop_prob,
                    is_causal=self.is_causal,
                    scale=self.scale,
                )
                attn = None
        else:
            attn = (qk[0] @ qk[1].transpose(-2, -1)) * self.scale  # [B, num_heads, D, D]
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = attn @ v

        x = x.transpose(-3, -2).reshape(shape)
        x = self.proj(x)
        x = self.proj_drop(x)
        if return_attention:
            return x, attn
        return x


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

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
            (input,) = ctx.saved_tensors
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


def make_layer_scale(dim, layer_scale_method, init_values=1e-5):
    if not layer_scale_method:
        ls = nn.Identity()
    elif layer_scale_method == "fullgrad":
        ls = LayerScaleFullGrad(dim, init_values=init_values)
    elif layer_scale_method == "l1":
        ls = LayerScaleNorm(dim, p=1, init_values=init_values)
    elif layer_scale_method == "l2":
        ls = LayerScaleNorm(dim, p=2, init_values=init_values)
    elif layer_scale_method == "l1flat":
        ls = LayerScaleNormFlat(p=1, init_values=init_values)
    elif layer_scale_method == "l2flat":
        ls = LayerScaleNormFlat(p=2, init_values=init_values)
    elif layer_scale_method in {"bn", "batchnorm"}:
        ls = nn.BatchNorm1d(dim, affine=True)
        ls.weight.data.fill_(init_values)
    else:
        ls = LayerScale(dim, init_values=init_values)
    return ls


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        use_sdpa=True,
        use_layer_scale=False,
        layer_scale_init_values=1e-5,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            use_sdpa=use_sdpa,
        )
        self.ls1 = make_layer_scale(dim, use_layer_scale, init_values=layer_scale_init_values)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )
        self.ls2 = make_layer_scale(dim, use_layer_scale, init_values=layer_scale_init_values)

    def forward(
        self,
        x,
        attn_mask=None,
        return_attention=False,
        return_intermediaries=False,
        rope_emb=None,
    ):
        xn1 = self.norm1(x)
        r1, attn = self.attn(xn1, attn_mask=attn_mask, rope_emb=rope_emb, return_attention=True)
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
        cross_dim=None,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        use_proj=True,
        use_sdpa=True,
    ):
        super().__init__()
        cross_dim = cross_dim or dim
        self.dim = dim
        self.cross_dim = cross_dim
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.wq = nn.Linear(dim, dim, bias=qkv_bias)
        self.wkv = nn.Linear(cross_dim, dim * 2, bias=qkv_bias)
        self.attn_drop_prob = attn_drop
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim) if use_proj else nn.Identity()
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa

    def forward(self, q, k, attn_mask=None, rope_emb_self=None, rope_emb_cross=None):
        q_shape = q.shape
        Nq = q_shape[-2]
        B, Nk, Ck = k.shape
        q = self.wq(q).unflatten(-1, (self.num_heads, self.head_dim)).transpose(-3, -2)  # (..., num_heads, Nq, D)
        kv = self.wkv(k).reshape(B, Nk, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]  # (B, num_heads, Nk, D)

        # Rotate query embeddings using RoPE, if rope is specified for them
        if rope_emb_self is not None:
            num_rope_tokens = rope_emb_self.shape[-2]
            num_prefix_tokens = Nq - num_rope_tokens
            # Apply RoPE to the non-prefix tokens
            q = apply_rot_embed_cat(q, rope_emb_self, num_prefix_tokens=num_prefix_tokens).type_as(v)

        # Rotate key embeddings using RoPE, if rope is specified for them
        if rope_emb_cross is not None:
            num_rope_tokens = rope_emb_cross.shape[-2]
            num_prefix_tokens = Nk - num_rope_tokens
            # Apply RoPE to the non-prefix tokens
            k = apply_rot_embed_cat(k, rope_emb_cross, num_prefix_tokens=num_prefix_tokens).type_as(v)

        if attn_mask is not None or self.use_sdpa:
            with torch.backends.cuda.sdp_kernel():
                x = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=attn_mask,
                    dropout_p=self.attn_drop_prob,
                    is_causal=False,
                    scale=self.scale,
                )
        else:
            xattn = (q @ k.transpose(-2, -1)) * self.scale  # [B, num_heads, D, D]
            xattn = xattn.softmax(dim=-1)  # (batch_size, num_heads, query_len, seq_len)
            xattn = self.attn_drop(xattn)
            x = xattn @ v

        x = x.transpose(-3, -2).reshape(q_shape)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class HybridCrossAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=12,
        cross_dim=None,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        use_proj=True,
        use_sdpa=True,
    ):
        super().__init__()
        cross_dim = cross_dim or dim
        self.dim = dim
        self.cross_dim = cross_dim
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5
        self.wqkv_self = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.wkv_cross = nn.Linear(cross_dim, dim * 2, bias=qkv_bias)
        self.attn_drop_prob = attn_drop
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim) if use_proj else nn.Identity()
        self.proj_drop = nn.Dropout(proj_drop)
        self.use_sdpa = use_sdpa

    def forward(self, x, y, attn_mask=None, rope_emb_self=None, rope_emb_cross=None):
        x_shape = x.shape  # ..., Nx, D
        Nx = x_shape[-2]
        B, Ny, Cy = y.shape

        x_qkv = self.wqkv_self(x).unflatten(-1, (3, self.num_heads, self.head_dim))
        x_qkv = x_qkv.permute(-3, *range(x.ndim - 2), -2, -4, -1)
        x_qk, x_v = x_qkv[:2], x_qkv[2]  # [2, ..., num_heads, N, D] and [..., num_heads, Nx, D]

        y_kv = self.wkv_cross(y).reshape(B, Ny, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        y_k, y_v = y_kv[0], y_kv[1]  # [B, num_heads, Ny, D] each

        # Rotate query embeddings using RoPE, if rope is specified for them
        if rope_emb_self is not None:
            num_rope_tokens = rope_emb_self.shape[-2]
            num_prefix_tokens = Nx - num_rope_tokens
            # Apply RoPE to the non-prefix tokens
            x_qk = apply_rot_embed_cat(x_qk, rope_emb_self, num_prefix_tokens=num_prefix_tokens).type_as(x_v)

        # Rotate key embeddings using RoPE, if rope is specified for them
        if rope_emb_cross is not None:
            num_rope_tokens = rope_emb_cross.shape[-2]
            num_prefix_tokens = Ny - num_rope_tokens
            # Apply RoPE to the non-prefix tokens
            y_k = apply_rot_embed_cat(y_k, rope_emb_cross, num_prefix_tokens=num_prefix_tokens).type_as(y_v)

        if x.ndim > y.ndim:
            dim_diff = x.ndim - y.ndim
            y_k = y_k.expand(*x_qk[1].shape[:dim_diff], *y_k.shape)
            y_v = y_v.expand(*x_v.shape[:dim_diff], *y_v.shape)
        q = x_qk[0]
        k = torch.cat([x_qk[1], y_k], dim=-2)  # Concatenate keys along sequence dimension
        v = torch.cat([x_v, y_v], dim=-2)  # Concatenate values along sequence dimension

        if attn_mask is not None or self.use_sdpa:
            with torch.backends.cuda.sdp_kernel():
                x = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask=attn_mask,
                    dropout_p=self.attn_drop_prob,
                    is_causal=False,
                    scale=self.scale,
                )
        else:
            xattn = (q @ k.transpose(-2, -1)) * self.scale  # [B, num_heads, D, D]
            xattn = xattn.softmax(dim=-1)  # (batch_size, num_heads, query_len, seq_len)
            xattn = self.attn_drop(xattn)
            x = xattn @ v

        x = x.transpose(-3, -2).reshape(x_shape)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        cross_dim=None,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        use_layer_scale=False,
        layer_scale_init_values=1e-5,
        self_attn="none",
        use_proj=None,
        use_residual=True,
        use_sdpa=True,
    ):
        super().__init__()
        cross_dim = cross_dim or dim
        self.use_residual = use_residual
        self.self_attn_mode = self_attn
        mlp_hidden_dim = int(dim * mlp_ratio)
        if self.self_attn_mode:
            assert self.self_attn_mode in {
                "first",
                "second",
                "third",
                "firstmlp",
                "secondmlp",
                "hybrid",
                "none",
            }, "self_attn must be either 'first', 'second', 'third', 'firstmlp', 'secondmlp', 'hybrid', or 'none'"
        if self.self_attn_mode and self.self_attn_mode != "none" and self.self_attn_mode != "hybrid":
            self.norm_sa = norm_layer(dim)
            self.self_attn = Attention(
                dim,
                num_heads=num_heads,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                attn_drop=attn_drop,
                proj_drop=drop,
                use_sdpa=use_sdpa,
            )
            self.ls_sa = make_layer_scale(dim, use_layer_scale, init_values=layer_scale_init_values)
            if self.self_attn_mode in {"firstmlp", "secondmlp"}:
                self.norm_sa2 = norm_layer(dim)
                self.mlp_sa = MLP(
                    in_features=dim,
                    hidden_features=mlp_hidden_dim,
                    act_layer=act_layer,
                    drop=drop,
                )
                self.ls_sa2 = make_layer_scale(dim, use_layer_scale, init_values=layer_scale_init_values)
        self.norm1 = norm_layer(cross_dim)
        use_proj = use_residual if use_proj is None else use_proj
        if self.self_attn_mode == "hybrid":
            xattn_factory = HybridCrossAttention
        else:
            xattn_factory = CrossAttention
        self.xattn = xattn_factory(
            dim,
            num_heads=num_heads,
            cross_dim=cross_dim,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop=attn_drop,
            proj_drop=drop,
            use_proj=use_proj,
            use_sdpa=use_sdpa,
        )
        if use_residual:
            self.ls1 = make_layer_scale(dim, use_layer_scale, init_values=layer_scale_init_values)
        else:
            self.ls1 = nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )
        self.ls2 = make_layer_scale(dim, use_layer_scale, init_values=layer_scale_init_values)

    def forward(self, q, k, attn_mask=None, rope_emb_self=None, rope_emb_cross=None):
        if self.self_attn_mode in {"first", "firstmlp"}:
            q = q + self.drop_path(self.ls_sa(self.self_attn(self.norm_sa(q), rope_emb=rope_emb_self)))
            if self.self_attn_mode == "firstmlp":
                q = q + self.drop_path(self.ls_sa2(self.mlp_sa(self.norm_sa2(q))))
        x = self.xattn(
            q, self.norm1(k), attn_mask=attn_mask, rope_emb_self=rope_emb_self, rope_emb_cross=rope_emb_cross
        )
        if self.use_residual:
            x = q + self.drop_path(self.ls1(x))
        if self.self_attn_mode == "second":
            x = x + self.drop_path(self.ls_sa(self.self_attn(self.norm_sa(x), rope_emb=rope_emb_self)))
        x = x + self.drop_path(self.ls2(self.mlp(self.norm2(x))))
        if self.self_attn_mode in {"third", "secondmlp"}:
            x = x + self.drop_path(self.ls_sa(self.self_attn(self.norm_sa(x), rope_emb=rope_emb_self)))
            if self.self_attn_mode == "secondmlp":
                x = x + self.drop_path(self.ls_sa2(self.mlp_sa(self.norm_sa2(x))))
        return x
