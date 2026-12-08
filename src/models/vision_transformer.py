# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright (c) Scott C. Lowe.
#
# This file is derived from https://github.com/facebookresearch/ijepa
# and has been modified from the original.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import math
from collections import OrderedDict
from contextlib import nullcontext
from functools import partial

import torch
import torch.nn as nn

from src.masks.utils import apply_masks
from src.utils.tensors import repeat_interleave_batch, trunc_normal_

from .utils.modules import Block, CrossAttentionBlock
from .utils.patch_embed import PatchEmbed
from .utils.pos_embs import get_2d_sincos_pos_embed, make_rope_embed


class WeightedFeatureMaps(nn.Module):
    def __init__(self, k, embed_dim, *, norm_layer=nn.LayerNorm, decoder_depth):
        super(WeightedFeatureMaps, self).__init__()
        self.linear = nn.Linear(k, decoder_depth, bias=False)

        std_dev = 1.0 / math.sqrt(k)
        nn.init.normal_(self.linear.weight, mean=0.0, std=std_dev)

    def forward(self, feature_maps):
        # Ensure the input is a list
        if isinstance(feature_maps, dict):
            feature_maps = list(feature_maps.values())
        assert isinstance(feature_maps, list), "Input should be a list of feature maps"
        # Ensure the list has the same length as the number of weights
        assert len(feature_maps) == (self.linear.weight.shape[1]), "Number of feature maps and weights should match"
        stacked_feature_maps = torch.stack(feature_maps, dim=-1)  # shape: (B, L, C, k)
        # compute a weighted average of the feature maps
        # decoder_depth is denoted as j
        output = self.linear(stacked_feature_maps)
        return output


class VisionTransformerPredictor(nn.Module):
    """Vision Transformer predictor module for masked prediction"""

    def __init__(
        self,
        grid_size,
        embed_dim=768,
        predictor_embed_dim=384,
        depth=6,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        zero_init_mask_tokens=False,
        prefix_tokens=0,
        reg_tokens=0,
        target_dim=None,
        num_target_groups=1,
        num_global_targets=0,
        use_rope=False,
        learnable_pos_emb=False,
        use_layer_scale=False,
        layer_scale_init_values=1e-5,
        use_sdpa=True,
        mask_noise_std=0.0,
        input_layers=None,
        context_head=False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.predictor_embed_dim = predictor_embed_dim
        self.target_dim = target_dim = target_dim or embed_dim
        self.mask_noise_std = mask_noise_std
        # Multi-level input, as in V-JEPA 2.1's deep self-supervision (arXiv:2603.14482): the
        # encoder's outputs at several depths are each layer-normed, concatenated along channels,
        # and fused down to the predictor width by an MLP.
        self.input_layers = list(input_layers) if input_layers else None
        if self.input_layers and len(self.input_layers) > 1:
            self.input_norms = nn.ModuleList([norm_layer(embed_dim) for _ in self.input_layers])
            self.predictor_embed = nn.Sequential(
                nn.Linear(embed_dim * len(self.input_layers), embed_dim, bias=True),
                nn.GELU(),
                nn.Linear(embed_dim, predictor_embed_dim, bias=True),
            )
        else:
            self.input_norms = None
            self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(num_target_groups, 1, predictor_embed_dim))
        self.num_global_targets = num_global_targets
        if num_global_targets > 0:
            self.mask_tokens_global = nn.Parameter(torch.zeros(1, num_global_targets, predictor_embed_dim))
        else:
            self.mask_tokens_global = None
        # --
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        self.grid_size = grid_size
        self.num_patches = num_patches = grid_size[0] * grid_size[1]
        # --
        # Position embedding
        self.num_heads = num_heads
        self.use_rope = use_rope
        self.learnable_pos_emb = learnable_pos_emb
        if self.use_rope:
            self.predictor_pos_embed = None
            self.predictor_rope_embed = nn.Parameter(self._init_rope_embed(), requires_grad=learnable_pos_emb)
            # predictor_rope_embed shaped (2, 1, h, num_patches, predictor_embed_dim // 2)
            # where h = num_heads or 1 depending on rope method
        else:
            self.predictor_pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, predictor_embed_dim), requires_grad=learnable_pos_emb
            )
            self.predictor_rope_embed = None
        # --
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.use_layer_scale = use_layer_scale
        self.predictor_blocks = nn.ModuleList(
            [
                Block(
                    dim=predictor_embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    use_sdpa=use_sdpa,
                    use_layer_scale=use_layer_scale,
                    layer_scale_init_values=layer_scale_init_values,
                )
                for i in range(depth)
            ]
        )
        if num_target_groups == 1:
            predictor_norm = norm_layer(predictor_embed_dim)
            predictor_proj = nn.Linear(predictor_embed_dim, target_dim, bias=True)
        else:
            self.predictor_heads = nn.ModuleList()
            for _ in range(num_target_groups):
                predictor_norm = norm_layer(predictor_embed_dim)
                predictor_proj = nn.Linear(predictor_embed_dim, target_dim, bias=True)
                self.predictor_heads.append(nn.Sequential(predictor_norm, predictor_proj))
        if num_target_groups == 1:
            self.predictor_norm = predictor_norm
            self.predictor_proj = predictor_proj
        # Separate output head for the context (visible) tokens, used by V-JEPA 2.1's dense
        # predictive loss. It shares predictor_norm with the masked-token head, as upstream does.
        if context_head:
            if num_target_groups != 1:
                raise NotImplementedError("context_head is not supported with multiple target groups.")
            self.predictor_proj_context = nn.Linear(predictor_embed_dim, target_dim, bias=True)
        else:
            self.predictor_proj_context = None
        # --
        assert prefix_tokens >= 0
        self.num_prefix_tokens = prefix_tokens
        # Add register tokens
        # See "Vision Transformers Need Registers" (2023). https://arxiv.org/abs/2309.16588
        assert reg_tokens >= 0
        self.num_reg_tokens = reg_tokens
        if reg_tokens:
            self.reg_tokens = nn.Parameter(torch.zeros(1, reg_tokens, predictor_embed_dim))
        else:
            self.reg_tokens = None
        # ------ initialize weights
        if self.predictor_pos_embed is not None:
            self._init_pos_embed(self.predictor_pos_embed.data)  # sincos pos-embed
        self.init_std = init_std
        if not zero_init_mask_tokens:
            trunc_normal_(self.mask_token, std=self.init_std)
            if self.mask_tokens_global is not None:
                trunc_normal_(self.mask_tokens_global, std=self.init_std)
        self.apply(self._init_weights)
        self.fix_init_weight()

    def _init_pos_embed(self, pos_embed):
        embed_dim = pos_embed.size(-1)
        grid_size = self.grid_size[0]  # TODO: update; currently assumes square input
        sincos = get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False)
        pos_embed.copy_(torch.from_numpy(sincos).float().unsqueeze(0))

    def _init_rope_embed(self):
        emb_sin, emb_cos = make_rope_embed(
            dim=self.predictor_embed_dim,
            num_heads=self.num_heads,
            method=self.use_rope,
            grid_size=self.grid_size,
            T=1,
        )
        rope_embed = torch.stack([emb_sin, emb_cos], dim=0).unsqueeze(1)
        return rope_embed

    def fix_init_weight(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.predictor_blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.init_std)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        if self.reg_tokens is not None:
            nn.init.normal_(self.reg_tokens, std=1e-6)

    def forward(self, x, masks_x, masks_y, num_prefix_tokens=None):
        assert (masks_y is not None) and (masks_x is not None), "Cannot run predictor without mask indices"
        if num_prefix_tokens is None:
            num_prefix_tokens = self.num_prefix_tokens

        if not isinstance(masks_x, list):
            masks_x = [masks_x]

        if not isinstance(masks_y, list):
            masks_y = [masks_y]

        # -- fuse multi-level encoder outputs, if given
        if self.input_layers is not None:
            if isinstance(x, dict):
                x = [x[k] for k in self.input_layers]
            if self.input_norms is not None:
                x = torch.cat([norm(xi) for norm, xi in zip(self.input_norms, x)], dim=-1)
            else:
                x = x[0]

        # -- Batch Size
        num_enc_masks = len(masks_x)
        num_pred_masks = len(masks_y)
        B = len(x) // len(masks_x)

        # -- map from encoder-dim to predictor-dim
        x = self.predictor_embed(x)

        # -- split off prefix tokens while we handle positioning
        if num_prefix_tokens > 0:
            x_prefix = x[:, :num_prefix_tokens, :]
            x = x[:, num_prefix_tokens:, :]

        _, Nx, D = x.shape

        # Make target tokens
        Ny = len(masks_y[0][0])
        if self.mask_token.shape[0] == 1:
            y = self.mask_token.repeat(B * num_enc_masks * num_pred_masks, Ny, 1)
        else:
            y = self.mask_token.repeat(1, Ny, 1)
            y = y.repeat_interleave(B * num_enc_masks * num_pred_masks // self.mask_token.shape[0], dim=0)
        if self.training and self.mask_noise_std > 0:
            y = y + torch.randn_like(y) * self.mask_noise_std

        # Handle absolute positional embeddings
        with torch.no_grad() if not self.learnable_pos_emb else nullcontext():
            if self.predictor_pos_embed is not None:
                pos_embed = self.predictor_pos_embed.expand(B, -1, -1)
                # -- add positional embedding to context tokens
                x += apply_masks(pos_embed, masks_x)
                # -- add positional embedding to target tokens
                y_pos_embed = apply_masks(pos_embed, masks_y)
                y_pos_embed = repeat_interleave_batch(y_pos_embed, B, repeat=num_enc_masks)
                y += y_pos_embed

        # Concatenate context & target tokens
        x = x.repeat(num_pred_masks, 1, 1)
        xy = torch.cat([x, y], dim=1)

        # Handle preparation for RoPE embeddings
        with torch.no_grad() if not self.learnable_pos_emb else nullcontext():
            # -- get RoPE embeddings for context and target tokens
            rope_embed = self.predictor_rope_embed
            if rope_embed is not None:
                # Positions of context & target tokens
                _mx = torch.cat(masks_x, dim=0)
                _my = torch.cat(masks_y, dim=0)
                _mx = _mx.repeat(num_pred_masks, 1)
                _my = repeat_interleave_batch(_my, B, repeat=num_enc_masks)
                masks = torch.cat([_mx, _my], dim=1)
                assert masks.shape == xy.shape[:2]
                # expand shapes to (2, B*nE*nP, num_heads, num_tokens, dim//2)
                masks = masks.reshape(1, masks.shape[0], 1, masks.shape[1], 1)
                masks = masks.expand(2, -1, self.predictor_rope_embed.size(2), -1, self.predictor_rope_embed.size(-1))
                rope_embed = torch.gather(
                    self.predictor_rope_embed.expand(-1, xy.shape[0], -1, -1, -1), dim=-2, index=masks
                )

        # Prepend any special, global tokens
        to_cat = []
        # -- register tokens
        if self.reg_tokens is not None:
            to_cat.append(self.reg_tokens.expand(xy.shape[0], -1, -1))
        # -- prefix tokens
        if num_prefix_tokens > 0:
            to_cat.append(x_prefix.repeat(num_pred_masks, 1, 1))
        # -- global mask tokens
        if self.num_global_targets > 0:
            to_cat.append(self.mask_tokens_global.expand(xy.shape[0], -1, -1))
        if len(to_cat) > 0:
            to_cat.append(xy)
            xy = torch.cat(to_cat, dim=1)  # (B, pred_reg + enc_prefix + global_tgt + Nx + Ny, D)

        # -- fwd prop
        for blk in self.predictor_blocks:
            xy = blk(xy, rope_emb=rope_embed)

        # -- remove prefix and context tokens
        with torch.no_grad():
            select = torch.zeros(xy.shape[1], dtype=torch.bool)
            offset = self.num_reg_tokens + num_prefix_tokens
            select[offset : offset + self.num_global_targets] = True
            select[-Ny:] = True
        y = xy[:, select]

        if hasattr(self, "predictor_heads"):
            y = y.unflatten(0, (len(self.predictor_heads), -1))
            y = torch.cat([head_i(y_i) for head_i, y_i in zip(self.predictor_heads, y)], dim=0)
        else:
            y = self.predictor_proj(self.predictor_norm(y))

        if self.predictor_proj_context is not None:
            # -- predictions at the context tokens, shaped (num_pred_masks * num_enc_masks * B, Nx, D)
            y_context = xy[:, -(Nx + Ny) : -Ny]
            y_context = self.predictor_proj_context(self.predictor_norm(y_context))
            return y, y_context

        return y


class VisionTransformerPredictorCrossAttention(nn.Module):
    """
    Vision Transformer predictor module for masked prediction with cross-attention blocks.
    """

    def __init__(
        self,
        grid_size,
        embed_dim=768,
        predictor_embed_dim=384,
        depth=6,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        zero_init_mask_tokens=False,
        prefix_tokens=0,
        reg_tokens=0,
        target_dim=None,
        num_target_groups=1,
        num_global_targets=0,
        use_rope=False,
        learnable_pos_emb=False,
        use_layer_scale=False,
        layer_scale_init_values=1e-5,
        use_sdpa=True,
        self_attn="none",
        weight_fm=0,  # Number of encoder feature maps to use
        mask_noise_std=0.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.predictor_embed_dim = predictor_embed_dim
        self.target_dim = target_dim = target_dim or embed_dim
        self.mask_noise_std = mask_noise_std
        self.mask_token = nn.Parameter(torch.zeros(num_target_groups, 1, predictor_embed_dim))
        self.num_global_targets = num_global_targets
        if num_global_targets > 0:
            self.mask_tokens_global = nn.Parameter(torch.zeros(1, num_global_targets, predictor_embed_dim))
        else:
            self.mask_tokens_global = None
        # --
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        self.grid_size = grid_size
        self.num_patches = num_patches = grid_size[0] * grid_size[1]
        # --
        # Position embedding
        self.num_heads = num_heads
        self.use_rope = use_rope
        self.learnable_pos_emb = learnable_pos_emb
        if self.use_rope:
            self.encoder_pos_embed = None
            self.predictor_pos_embed = None
            self.predictor_rope_embed = nn.Parameter(self._init_rope_embed(), requires_grad=learnable_pos_emb)
            # predictor_rope_embed shaped (2, 1, h, num_patches, predictor_embed_dim // 2)
            # where h = num_heads or 1 depending on rope method
        else:
            self.encoder_pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, embed_dim), requires_grad=learnable_pos_emb
            )
            self.predictor_pos_embed = nn.Parameter(
                torch.zeros(1, num_patches, predictor_embed_dim), requires_grad=learnable_pos_emb
            )
            self.predictor_rope_embed = None
        # --
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.predictor_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(
                    dim=predictor_embed_dim,
                    cross_dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    use_layer_scale=use_layer_scale,
                    layer_scale_init_values=layer_scale_init_values,
                    use_sdpa=use_sdpa,
                    self_attn="none" if (self_attn in {"first", "firstmlp"}) and (i == 0) else self_attn,
                )
                for i in range(depth)
            ]
        )
        # --
        # weighted feature maps for cross attention
        self.weight_fm = weight_fm
        if weight_fm:
            # print("Weighting feature maps!")
            # print("using feature maps: ", self.use_fm)
            dec_norms = []
            for _ in range(depth):
                norm_layer_i = norm_layer(embed_dim)
                dec_norms.append(norm_layer_i)
            self.dec_norms = nn.ModuleList(dec_norms)
            # feature weighting
            self.wfm = WeightedFeatureMaps(
                weight_fm,
                embed_dim,
                norm_layer=norm_layer,
                decoder_depth=depth,
            )
        # --
        if num_target_groups == 1:
            predictor_norm = norm_layer(predictor_embed_dim)
            predictor_proj = nn.Linear(predictor_embed_dim, target_dim, bias=True)
        else:
            self.predictor_heads = nn.ModuleList()
            for _ in range(num_target_groups):
                predictor_norm = norm_layer(predictor_embed_dim)
                predictor_proj = nn.Linear(predictor_embed_dim, target_dim, bias=True)
                self.predictor_heads.append(nn.Sequential(predictor_norm, predictor_proj))
        if num_target_groups == 1:
            self.predictor_norm = predictor_norm
            self.predictor_proj = predictor_proj
        # --
        assert prefix_tokens >= 0
        self.num_prefix_tokens = prefix_tokens
        assert (reg_tokens == 0) or (self_attn != "none"), "Cannot use register tokens without self-attention"
        self.num_reg_tokens = reg_tokens
        if reg_tokens:
            self.reg_tokens = nn.Parameter(torch.zeros(1, reg_tokens, predictor_embed_dim))
        else:
            self.reg_tokens = None
        # ------ initialize weights
        if self.encoder_pos_embed is not None:
            self._init_pos_embed(self.encoder_pos_embed.data)  # sincos pos-embed
        if self.predictor_pos_embed is not None:
            self._init_pos_embed(self.predictor_pos_embed.data)  # sincos pos-embed
        self.init_std = init_std
        if not zero_init_mask_tokens:
            trunc_normal_(self.mask_token, std=self.init_std)
            if self.mask_tokens_global is not None:
                trunc_normal_(self.mask_tokens_global, std=self.init_std)
        self.apply(self._init_weights)
        self.fix_init_weight()

    def _init_pos_embed(self, pos_embed):
        embed_dim = pos_embed.size(-1)
        grid_size = self.grid_size[0]  # TODO: update; currently assumes square input
        sincos = get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False)
        pos_embed.copy_(torch.from_numpy(sincos).float().unsqueeze(0))

    def _init_rope_embed(self):
        emb_sin, emb_cos = make_rope_embed(
            dim=self.predictor_embed_dim,
            num_heads=self.num_heads,
            method=self.use_rope,
            grid_size=self.grid_size,
            T=1,
        )
        rope_embed = torch.stack([emb_sin, emb_cos], dim=0).unsqueeze(1)
        return rope_embed

    def fix_init_weight(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.predictor_blocks):
            rescale(layer.xattn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.init_std)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        if self.reg_tokens is not None:
            nn.init.normal_(self.reg_tokens, std=1e-6)

    def forward(self, x, masks_x, masks_y, num_prefix_tokens=None):
        assert (masks_y is not None) and (masks_x is not None), "Cannot run predictor without mask indices"
        if num_prefix_tokens is None:
            num_prefix_tokens = self.num_prefix_tokens

        if not isinstance(masks_x, list):
            masks_x = [masks_x]

        if not isinstance(masks_y, list):
            masks_y = [masks_y]

        if self.weight_fm:
            # x input: an OrderedDict of Tensors {"block0.out": B, "block1.out": C, ...}
            x = self.wfm(x)

        # -- Batch Size
        num_enc_masks = len(masks_x)
        num_pred_masks = len(masks_y)
        B = len(x) // len(masks_x)
        assert num_enc_masks == 1, "Cross-attention predictor only supports a single encoder mask"

        # -- split off global context tokens while we handle positioning
        if num_prefix_tokens > 0:
            x_prefix = x[:, :num_prefix_tokens, :]
            x = x[:, num_prefix_tokens:, :]

        # Make target/query tokens
        Ny = len(masks_y[0][0])
        if self.mask_token.shape[0] == 1:
            y = self.mask_token.repeat(num_pred_masks, B * num_enc_masks, Ny, 1)
        else:
            y = self.mask_token.unsqueeze(1).repeat(1, B * num_enc_masks, Ny, 1)
            y = y.repeat_interleave(num_pred_masks // self.mask_token.shape[0], dim=0)
        if self.training and self.mask_noise_std > 0:
            y = y + torch.randn_like(y) * self.mask_noise_std

        # Handle positional embeddings, either add absolute positions or prepare RoPE
        with torch.no_grad() if not self.learnable_pos_emb else nullcontext():
            if self.encoder_pos_embed is not None:
                # -- add positional embedding to context tokens
                x_pos = apply_masks(self.encoder_pos_embed.expand(B, -1, -1), masks_x)
                if self.weight_fm:
                    x_pos.unsqueeze_(-1)
                x += x_pos
            if self.predictor_pos_embed is not None:
                # -- add positional embedding to target tokens
                y_pos_embed = self.predictor_pos_embed.expand(B, -1, -1)
                y_pos_embed = apply_masks(y_pos_embed, masks_y, stack=True)
                # y_pos_embed = repeat_interleave_batch(y_pos_embed, B, repeat=num_enc_masks)
                y += y_pos_embed
            # Get RoPE embeddings for context and target tokens
            if self.predictor_rope_embed is None:
                rope_embed_x = None
                rope_embed_y = None
            else:
                # Positions of context tokens
                mx = torch.cat(masks_x, dim=0)
                assert mx.shape == x.shape[:2]
                # expand shapes to (2, B*nE, num_heads, Nx, dim//2)
                mx = mx.reshape(1, mx.shape[0], 1, mx.shape[1], 1)
                mx = mx.expand(2, -1, self.predictor_rope_embed.size(2), -1, self.predictor_rope_embed.size(-1))
                rope_embed_x = torch.gather(
                    self.predictor_rope_embed.expand(-1, x.shape[0], -1, -1, -1),
                    dim=-2,
                    index=mx,
                )
                # Positions of target tokens
                my = torch.stack(masks_y, dim=0)
                # my = repeat_interleave_batch(my, B, repeat=num_enc_masks)
                assert my.shape == y.shape[:2]
                # expand shapes to (2, nP, B*nE, num_heads, Ny, dim//2)
                my = my.reshape(1, my.shape[0], my.shape[1], 1, my.shape[2], 1)
                my = my.expand(2, -1, -1, self.predictor_rope_embed.size(2), -1, self.predictor_rope_embed.size(-1))
                rope_embed_y = torch.gather(
                    self.predictor_rope_embed.expand(-1, y.shape[0], y.shape[1], -1, -1, -1),
                    dim=-2,
                    index=my,
                )

        # -- add back global context tokens
        if num_prefix_tokens > 0:
            x = torch.cat([x_prefix, x], dim=1)

        # Prepend any special, global tokens
        to_cat = []
        # -- register tokens
        if self.num_reg_tokens > 0:
            to_cat.append(self.reg_tokens.unsqueeze(0).expand(y.shape[0], y.shape[1], -1, -1))
        # -- global mask tokens
        if self.num_global_targets > 0:
            to_cat.append(self.mask_tokens_global.unsqueeze(0).expand(y.shape[0], y.shape[1], -1, -1))
        if len(to_cat) > 0:
            to_cat.append(y)
            y = torch.cat(to_cat, dim=-2)  # (nP, B*nE, pred_reg + global_tgt + Ny, D)

        # -- fwd prop
        for i, blk in enumerate(self.predictor_blocks):
            if self.weight_fm:
                k = self.dec_norms[i](x[..., i])
            else:
                k = x
            y = blk(q=y, k=k, rope_emb_self=rope_embed_y, rope_emb_cross=rope_embed_x)

        # -- remove register tokens
        if self.num_reg_tokens > 0:
            y = y[..., self.num_reg_tokens :, :]

        if hasattr(self, "predictor_heads"):
            y = y.unflatten(0, (len(self.predictor_heads), -1))
            y = torch.cat([head_i(y_i) for head_i, y_i in zip(self.predictor_heads, y)], dim=0)
        else:
            y = self.predictor_proj(self.predictor_norm(y))

        return y


class MultiPredictor(nn.Module):
    """
    Holds one independent predictor per target, concatenating their outputs.

    Each sub-predictor is a complete predictor network with its own trunk, mask
    token and output head, and is responsible for a single target. Their outputs
    are concatenated along the feature dimension, which reproduces the layout of
    the concatenated targets assembled by ``prepare_targets``. The rest of the
    training loop is therefore unchanged: the only difference from a single
    predictor with one wide output head is that no capacity is shared between
    targets.

    This is the multi-decoder counterpart used to compare, e.g., a joint
    predictor for {image, final} against separate MAE-style and I-JEPA-style
    decoders over the same masked positions.
    """

    def __init__(self, predictors):
        super().__init__()
        self.predictors = nn.ModuleList(predictors)
        self.embed_dim = self.predictors[0].embed_dim
        self.num_prefix_tokens = self.predictors[0].num_prefix_tokens
        self.target_dim = sum(p.target_dim for p in self.predictors)

    def forward(self, x, masks_x, masks_y, num_prefix_tokens=None):
        outs = [p(x, masks_x, masks_y, num_prefix_tokens=num_prefix_tokens) for p in self.predictors]
        if isinstance(outs[0], tuple):
            # Each sub-predictor also returned context-token predictions
            return tuple(torch.cat(o, dim=-1) for o in zip(*outs))
        return torch.cat(outs, dim=-1)


class VisionTransformer(nn.Module):
    """Vision Transformer"""

    def __init__(
        self,
        img_size=(224, 224),
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        cls_tokens=0,
        reg_tokens=0,
        use_rope=False,
        learnable_pos_emb=False,
        use_layer_scale=False,
        layer_scale_init_values=1e-5,
        use_sdpa=True,
    ):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.num_heads = num_heads
        # --
        if isinstance(img_size, int):
            img_size = (img_size, img_size)
        self.img_height, self.img_width = img_size
        self.patch_size = patch_size
        self.grid_size = (self.img_height // self.patch_size, self.img_width // self.patch_size)

        self.patch_embed = PatchEmbed(
            img_size=img_size[0], patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim
        )
        num_patches = self.patch_embed.num_patches
        # --
        # Position embedding
        self.use_rope = use_rope
        self.learnable_pos_emb = learnable_pos_emb
        if self.use_rope:
            self.pos_embed = None
            self.rope_embed = nn.Parameter(self._init_rope_embed(), requires_grad=learnable_pos_emb)
            # rope_embed shaped (2, 1, h, num_patches, predictor_embed_dim // 2)
            # where h = num_heads or 1 depending on rope method
        else:
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=learnable_pos_emb)
            self.rope_embed = None
        # --
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.use_layer_scale = use_layer_scale
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path=dpr[i],
                    norm_layer=norm_layer,
                    use_sdpa=use_sdpa,
                    use_layer_scale=use_layer_scale,
                    layer_scale_init_values=layer_scale_init_values,
                )
                for i in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        # --
        # Add class tokens
        assert cls_tokens >= 0
        self.num_cls_tokens = cls_tokens
        if cls_tokens:
            self.cls_tokens = nn.Parameter(torch.zeros(1, cls_tokens, embed_dim))
        else:
            self.cls_tokens = None
        # Add register tokens
        # See "Vision Transformers Need Registers" (2023). https://arxiv.org/abs/2309.16588
        assert reg_tokens >= 0
        self.num_reg_tokens = reg_tokens
        if reg_tokens:
            self.reg_tokens = nn.Parameter(torch.zeros(1, reg_tokens, embed_dim))
        else:
            self.reg_tokens = None
        self.num_prefix_tokens = self.num_cls_tokens + self.num_reg_tokens
        # ------ initialize weights
        if self.pos_embed is not None:
            self._init_pos_embed(self.pos_embed.data)  # sincos pos-embed
        self.init_std = init_std
        self.apply(self._init_weights)
        self.fix_init_weight()

    def _init_pos_embed(self, pos_embed):
        embed_dim = pos_embed.size(-1)
        grid_size = self.grid_size[0]  # TODO: update; currently assumes square input
        sincos = get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False)
        pos_embed.copy_(torch.from_numpy(sincos).float().unsqueeze(0))

    def _init_rope_embed(self):
        emb_sin, emb_cos = make_rope_embed(
            dim=self.embed_dim,
            num_heads=self.num_heads,
            method=self.use_rope,
            grid_size=self.grid_size,
            T=1,
        )
        rope_embed = torch.stack([emb_sin, emb_cos], dim=0).unsqueeze(1)
        return rope_embed

    def fix_init_weight(self):
        def rescale(param, layer_id):
            param.div_(math.sqrt(2.0 * layer_id))

        for layer_id, layer in enumerate(self.blocks):
            rescale(layer.attn.proj.weight.data, layer_id + 1)
            rescale(layer.mlp.fc2.weight.data, layer_id + 1)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.init_std)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        if self.cls_tokens is not None:
            nn.init.normal_(self.cls_tokens, std=1e-6)
        if self.reg_tokens is not None:
            nn.init.normal_(self.reg_tokens, std=1e-6)

    def patchify(self, imgs, patch_size=None):
        """
        imgs: (N, C, H, W)
        x: (N, L, patch_size**2 * C)
        """
        p = patch_size or self.patch_embed.patch_size
        assert imgs.shape[2] == imgs.shape[3] and imgs.shape[2] % p == 0

        c = imgs.shape[1]
        h = w = imgs.shape[2] // p
        x = imgs.reshape(shape=(imgs.shape[0], c, h, p, w, p))
        x = torch.einsum("nchpwq->nhwpqc", x)
        x = x.reshape(shape=(imgs.shape[0], h * w, p**2 * c))
        return x

    def unpatchify(self, x, patch_size=None, in_chans=None):
        """
        x: (N, L, patch_size**2 * C)
        imgs: (N, C, H, W)
        """
        p = patch_size or self.patch_embed.patch_size
        if in_chans is None:
            in_chans = self.patch_embed.proj.in_channels
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, in_chans))
        x = torch.einsum("nhwpqc->nchpwq", x)
        imgs = x.reshape(shape=(x.shape[0], in_chans, h * p, h * p))
        return imgs

    def forward_layers(self, x, masks=None, layers=None):
        reps = OrderedDict([])
        requested = {"final"} if layers is None else set(layers)
        if not requested:
            return reps

        if masks is not None and not isinstance(masks, list):
            masks = [masks]

        # -- patchify x
        x = self.patch_embed(x)
        B, N, D = x.shape

        # Handle positional embeddings, either add absolute positions or prepare RoPE
        with torch.no_grad() if not self.learnable_pos_emb else nullcontext():
            if self.pos_embed is not None:
                # -- add positional embedding to x
                pos_embed = self.interpolate_pos_encoding(x, self.pos_embed)
                x += pos_embed
            # Get RoPE embeddings for context tokens
            rope_embed = self.rope_embed
            if rope_embed is not None and masks is not None:
                # rope_embed is shaped (2, 1, h, num_patches, dim//2)
                # masks is list of tensors shaped (B, N)
                rope_masks = [
                    m.reshape(1, m.size(0), 1, m.size(1)).expand(2, -1, rope_embed.size(2), -1) for m in masks
                ]
                rope_embed = rope_embed.expand(-1, B, -1, -1, -1)
                # rope_embed is shaped (2, B, h, num_patches, dim//2)
                # rope_masks is list of tensors shaped (2, B, h, N)
                rope_embed = apply_masks(rope_embed, rope_masks)

        # -- mask x
        if masks is not None:
            x = apply_masks(x, masks)
            masks = torch.cat(masks, dim=0)

        # -- prepend CLS and register tokens
        if self.cls_tokens is not None or self.reg_tokens is not None:
            to_cat = []
            if self.cls_tokens is not None:
                to_cat.append(self.cls_tokens.expand(x.shape[0], -1, -1))
            if self.reg_tokens is not None:
                to_cat.append(self.reg_tokens.expand(x.shape[0], -1, -1))
            x = torch.cat((*to_cat, x), dim=1)

        reps["tokenize.out"] = x

        # -- determine which blocks need intermediaries stored
        _blocks_needing_intermediaries = set()
        for key in requested:
            if key.startswith("block"):
                dot_pos = key.find(".", len("block"))
                if dot_pos >= 0:
                    try:
                        _blocks_needing_intermediaries.add(int(key[len("block") : dot_pos]))
                    except ValueError:
                        pass

        # -- fwd prop
        for i, blk in enumerate(self.blocks):
            if not requested.difference(reps.keys()):
                return reps
            if i in _blocks_needing_intermediaries:
                x, hidden = blk(x, return_intermediaries=True, rope_emb=rope_embed)
                for k, v in hidden.items():
                    key = f"block{i}.{k}"
                    if key in requested:
                        reps[key] = v
            else:
                x = blk(x, rope_emb=rope_embed)

        if self.norm is not None:
            x = self.norm(x)
            reps[f"block{i}.out.norm"] = x

        reps["final"] = x
        return reps

    def forward(self, x, masks=None, target_names=None, remove_cls_tokens=None, remove_reg_tokens=True):
        if target_names is not None:
            if remove_cls_tokens is None:
                remove_cls_tokens = True
            return self.forward_targets(
                x,
                masks=masks,
                target_names=target_names,
                remove_cls_tokens=remove_cls_tokens,
                remove_reg_tokens=remove_reg_tokens,
            )
        elif remove_cls_tokens is None:
            remove_cls_tokens = False

        x = self.forward_layers(x, masks=masks)["final"]

        # -- remove cls and/or register tokens
        if self.num_prefix_tokens == 0:
            pass
        elif remove_cls_tokens and remove_reg_tokens:
            x = x[:, self.num_prefix_tokens :]
        elif remove_cls_tokens and self.cls_tokens is not None:
            x = x[:, self.num_cls_tokens :]
        elif remove_reg_tokens and self.reg_tokens is not None:
            with torch.no_grad():
                select = torch.ones(x.shape[1], dtype=torch.bool)
                select[self.num_cls_tokens : self.num_prefix_tokens] = False
            x = x[:, select]

        return x

    def forward_features(self, *args, remove_cls_tokens=False, remove_reg_tokens=False, **kwargs):
        return self.forward(*args, remove_cls_tokens=remove_cls_tokens, remove_reg_tokens=remove_reg_tokens, **kwargs)

    def forward_targets(self, imgs, masks=None, target_names=None, remove_cls_tokens=True, remove_reg_tokens=True):
        if masks is not None and not isinstance(masks, list):
            masks = [masks]

        if target_names is None:
            target_names = {"final"}
        elif isinstance(target_names, set):
            pass
        elif isinstance(target_names[0], str):
            target_names = set(target_names)
        else:
            target_names = {k for sublist in target_names for k in sublist}
        if not getattr(self, "_printed_target_names", False):
            print("target_names", target_names)
            self._printed_target_names = True
        targets = OrderedDict()

        image_key = "image"
        image_npl_key = "image.norm_pix"
        if image_key in target_names or image_npl_key in target_names:
            # patchify and mask input images to make pixel reconstruction targets
            im_target = self.patchify(imgs)
            if masks is not None:
                im_target = apply_masks(im_target, masks)
            if not remove_cls_tokens or not remove_reg_tokens:
                # Need to pad the image targets so the shape is consistent with the output tokens
                # To do this, we use a low-res version of the image as "global" tokens
                # by taking the mean of patches of the image, where each patch is sized the same as the grid size
                grid_size = imgs.shape[2] // self.patch_size
                im_grid = self.patchify(imgs, patch_size=grid_size)
                im_grid = im_grid.reshape(imgs.shape[0], self.patch_size**2, grid_size**2, imgs.shape[1])
                im_globals = []
                num_globals = 0
                if not remove_cls_tokens:
                    num_globals += self.num_cls_tokens
                if not remove_reg_tokens:
                    num_globals += self.num_reg_tokens
                for i in range(num_globals):
                    if i % 6 == 0:
                        xi = im_grid.mean(dim=-2, keepdim=False)
                    elif i % 6 == 1:
                        xi = im_grid.std(dim=-2, keepdim=False)
                    elif i % 6 == 2:
                        xi = torch.quantile(im_grid, 0.25, dim=-2, keepdim=False)
                    elif i % 6 == 3:
                        xi = torch.quantile(im_grid, 0.75, dim=-2, keepdim=False)
                    elif i % 6 == 4:
                        xi = torch.quantile(im_grid, torch.tensor([0.25, 0.75]), dim=-2, keepdim=False)
                        xi = xi[1] - xi[0]  # interquartile range
                    elif i % 6 == 5:
                        xi = im_grid.median(dim=-2, keepdim=False).values
                    im_globals.append(xi.reshape(imgs.shape[0], 1, im_target.shape[2]))
                im_target = torch.cat([*im_globals, im_target], dim=1)
            if image_key in target_names:
                targets[image_key] = im_target

        if image_npl_key in target_names:
            # "norm_pix_loss" version of the image, as used in MAE paper https://arxiv.org/abs/2111.06377
            # Here the pixels values are standardized *within each patch*, not across the whole image or dataset
            mean = im_target.mean(dim=-1, keepdim=True)
            var = im_target.var(dim=-1, keepdim=True)
            npl_target = (im_target - mean) / (var + 1.0e-6) ** 0.5
            targets[image_npl_key] = npl_target

        # -- run the model, recording hidden layers, stopping early if possible
        reps = self.forward_layers(imgs, masks=masks, layers=target_names.difference(targets.keys()))

        # -- keep only the requested hidden layers
        for k, v in reps.items():
            if k not in target_names:
                continue
            # -- remove CLS and/or register tokens from hidden layers
            if self.num_prefix_tokens == 0:
                pass
            elif remove_cls_tokens and remove_reg_tokens:
                v = v[:, self.num_prefix_tokens :]
            elif remove_cls_tokens and self.cls_tokens is not None:
                v = v[:, self.num_cls_tokens :]
            elif remove_reg_tokens and self.reg_tokens is not None:
                with torch.no_grad():
                    select = torch.ones(v.shape[1], dtype=torch.bool)
                    select[self.num_cls_tokens : self.num_prefix_tokens] = False
                v = v[:, select]

            targets[k] = v

        return targets

    def interpolate_pos_encoding(self, x, pos_embed):
        npatch = x.shape[1] - 1
        N = pos_embed.shape[1] - 1
        if npatch == N:
            return pos_embed
        class_emb = pos_embed[:, 0]
        pos_embed = pos_embed[:, 1:]
        dim = x.shape[-1]
        pos_embed = nn.functional.interpolate(
            pos_embed.reshape(1, int(math.sqrt(N)), int(math.sqrt(N)), dim).permute(0, 3, 1, 2),
            scale_factor=math.sqrt(npatch / N),
            mode="bicubic",
        )
        pos_embed = pos_embed.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_emb.unsqueeze(0), pos_embed), dim=1)


def vit_predictor(**kwargs):
    model = VisionTransformerPredictor(mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model


def vit_predictor_cross_attention(**kwargs):
    model = VisionTransformerPredictorCrossAttention(
        mlp_ratio=4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs
    )
    return model


def vit_pico(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=96,
        depth=12,
        num_heads=3,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_nano(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=128,
        depth=12,
        num_heads=4,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_tiny(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=192,
        depth=12,
        num_heads=3,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_small(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_medium(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=512,
        depth=20,
        num_heads=8,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_base(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_large(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_huge(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=1280,
        depth=32,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_giant(patch_size=16, **kwargs):
    model = VisionTransformer(
        patch_size=patch_size,
        embed_dim=1408,
        depth=40,
        num_heads=16,
        mlp_ratio=48 / 11,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


VIT_EMBED_DIMS = {
    "vit_pico": 96,
    "vit_nano": 128,
    "vit_tiny": 192,
    "vit_small": 384,
    "vit_medium": 512,
    "vit_base": 768,
    "vit_large": 1024,
    "vit_huge": 1280,
    "vit_giant": 1408,
}
