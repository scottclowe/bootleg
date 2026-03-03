# Convolutional decoder for masked prediction, inspired by data2vec 2.0.

from functools import partial

import torch
import torch.nn as nn

from src.utils.tensors import trunc_normal_


class _ChannelLayerNorm(nn.Module):
    """LayerNorm applied to the channel dimension of (B, C, H, W) tensors."""

    def __init__(self, num_channels, **kwargs):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, **kwargs)

    def forward(self, x):
        # (B, C, H, W) -> (B, H, W, C) -> norm -> (B, C, H, W)
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvolutionalDecoder2d(nn.Module):
    """
    Data2Vec 2.0-style convolutional decoder for masked prediction.

    Operates on a full 2D spatial grid rather than sparse token sequences.
    Uses grouped 2D convolutions with residual connections instead of
    transformer blocks, making it significantly faster.

    Reference: Baevski et al., "Efficient Self-supervised Learning with
    Contextualized Target Representations for Vision, Speech and Language"
    (data2vec 2.0), ICML 2023.
    """

    def __init__(
        self,
        grid_size,
        embed_dim=768,
        predictor_embed_dim=384,
        depth=5,
        kernel_size=5,
        groups=16,
        residual=True,
        input_dropout=0.1,
        norm_layer=nn.LayerNorm,
        init_std=0.02,
        zero_init_mask_tokens=False,
        prefix_tokens=0,
        reg_tokens=0,
        target_dim=None,
        num_target_groups=1,
        num_global_targets=0,
        mask_noise_std=0.0,
        # Accepted but ignored (for interface compatibility with init_model):
        num_heads=None,
        use_rope=False,
        learnable_pos_emb=False,
        use_sdpa=True,
        use_layer_scale=False,
        layer_scale_init_values=1e-5,
        **_ignored,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.predictor_embed_dim = predictor_embed_dim
        self.target_dim = target_dim = target_dim or embed_dim
        # Mask token lives in encoder dim space (placed into grid before projection)
        self.mask_token = nn.Parameter(torch.zeros(num_target_groups, 1, embed_dim))
        self.mask_noise_std = mask_noise_std
        self.num_global_targets = num_global_targets
        if num_global_targets > 0:
            self.mask_tokens_global = nn.Parameter(torch.zeros(1, num_global_targets, embed_dim))
        else:
            self.mask_tokens_global = None
        # --
        if isinstance(grid_size, int):
            grid_size = (grid_size, grid_size)
        self.grid_size = grid_size
        self.num_patches = grid_size[0] * grid_size[1]
        # --
        assert prefix_tokens >= 0
        self.num_prefix_tokens = prefix_tokens
        # Conv decoder doesn't use predictor-side register tokens (no token sequence)
        self.num_reg_tokens = 0
        # --
        self.input_proj = nn.Linear(embed_dim, predictor_embed_dim)
        self.input_dropout = nn.Dropout(input_dropout)
        # -- Conv blocks
        self.residual = residual
        self.conv_blocks = nn.ModuleList()
        for _ in range(depth):
            self.conv_blocks.append(
                nn.Sequential(
                    nn.Conv2d(
                        predictor_embed_dim,
                        predictor_embed_dim,
                        kernel_size=kernel_size,
                        padding=kernel_size // 2,
                        groups=groups,
                    ),
                    _ChannelLayerNorm(predictor_embed_dim),
                    nn.GELU(),
                )
            )
        # -- Prediction heads
        if num_target_groups == 1:
            self.predictor_norm = norm_layer(predictor_embed_dim)
            self.predictor_proj = nn.Linear(predictor_embed_dim, target_dim, bias=True)
        else:
            self.predictor_heads = nn.ModuleList()
            for _ in range(num_target_groups):
                predictor_norm = norm_layer(predictor_embed_dim)
                predictor_proj = nn.Linear(predictor_embed_dim, target_dim, bias=True)
                self.predictor_heads.append(nn.Sequential(predictor_norm, predictor_proj))
        # ------ initialize weights
        self.init_std = init_std
        if not zero_init_mask_tokens:
            trunc_normal_(self.mask_token, std=self.init_std)
            if self.mask_tokens_global is not None:
                trunc_normal_(self.mask_tokens_global, std=self.init_std)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x, masks_x, masks_y, num_prefix_tokens=None):
        assert (masks_y is not None) and (masks_x is not None), "Cannot run predictor without mask indices"
        if num_prefix_tokens is None:
            num_prefix_tokens = self.num_prefix_tokens

        if not isinstance(masks_x, list):
            masks_x = [masks_x]
        if not isinstance(masks_y, list):
            masks_y = [masks_y]

        # -- Batch Size
        num_enc_masks = len(masks_x)
        num_pred_masks = len(masks_y)
        B = len(x) // num_enc_masks
        H, W = self.grid_size

        # -- Strip prefix tokens (CLS/register)
        if num_prefix_tokens > 0:
            x = x[:, num_prefix_tokens:, :]

        # -- Build full spatial grid with mask tokens for masked positions
        # x: (B*nE, Nx, embed_dim), masks_x[i]: (B, Nx_indices)
        num_target_groups = self.mask_token.shape[0]
        results = []
        for p_idx in range(num_pred_masks):
            # For each prediction mask group, build a full grid
            for tg in range(num_target_groups):
                # Initialize grid with mask tokens
                grid = self.mask_token[tg].expand(B * num_enc_masks, self.num_patches, -1).clone()
                # Add noise to mask tokens (visible positions will be overwritten by scatter)
                if self.training and self.mask_noise_std > 0:
                    grid = grid + torch.randn_like(grid) * self.mask_noise_std
                # Scatter visible (encoder) tokens into their positions
                for e_idx in range(num_enc_masks):
                    mx = masks_x[e_idx]  # (B, Nx)
                    x_slice = x[e_idx * B : (e_idx + 1) * B]  # (B, Nx, D)
                    idx = mx.unsqueeze(-1).expand(-1, -1, self.embed_dim)  # (B, Nx, D)
                    grid[e_idx * B : (e_idx + 1) * B].scatter_(1, idx, x_slice)

                # Project to decoder dim and apply dropout
                grid = self.input_proj(grid)
                grid = self.input_dropout(grid)

                # Reshape to (B*nE, C, H, W) for conv processing
                grid = grid.transpose(1, 2).reshape(B * num_enc_masks, self.predictor_embed_dim, H, W)

                # Apply conv blocks with residual connections
                for conv_block in self.conv_blocks:
                    if self.residual:
                        grid = grid + conv_block(grid)
                    else:
                        grid = conv_block(grid)

                # Reshape back to (B*nE, L, C)
                grid = grid.reshape(B * num_enc_masks, self.predictor_embed_dim, self.num_patches)
                grid = grid.transpose(1, 2)

                # Extract target positions for this pred mask
                my = masks_y[p_idx]  # (B, Ny)
                idx_y = my.unsqueeze(-1).expand(-1, -1, self.predictor_embed_dim)  # (B, Ny, C)
                # When num_enc_masks > 1, repeat mask indices for each encoder mask
                if num_enc_masks > 1:
                    idx_y = idx_y.repeat(num_enc_masks, 1, 1)
                y = torch.gather(grid, 1, idx_y)  # (B*nE, Ny, C)

                # Handle global targets (prepend projected mask_tokens_global)
                if self.num_global_targets > 0:
                    globals_tok = self.mask_tokens_global.expand(B * num_enc_masks, -1, -1)
                    globals_tok = self.input_proj(globals_tok)
                    y = torch.cat([globals_tok, y], dim=1)

                results.append(y)

        # Stack results: (num_target_groups * num_pred_masks, B*nE, Ny, C)
        # -> reshape to (num_target_groups * num_pred_masks * B * nE, Ny, C)
        # But we need output shape: (nTG * nP * B * nE, Ny, target_dim)
        # results is ordered: [tg0_p0, tg1_p0, ..., tgN_p0, tg0_p1, ..., tgN_pM]
        # We need: tg0_p0, tg0_p1, ..., tg0_pM, tg1_p0, ..., tg1_pM (grouped by target group)
        # Reorder: from (p, tg) ordering to (tg, p) ordering
        reordered = []
        for tg in range(num_target_groups):
            for p_idx in range(num_pred_masks):
                reordered.append(results[p_idx * num_target_groups + tg])
        y = torch.cat(reordered, dim=0)  # (nTG * nP * B * nE, Ny, C)

        # Apply prediction head(s)
        if hasattr(self, "predictor_heads"):
            y = y.unflatten(0, (len(self.predictor_heads), -1))
            y = torch.cat([head_i(y_i) for head_i, y_i in zip(self.predictor_heads, y)], dim=0)
        else:
            y = self.predictor_proj(self.predictor_norm(y))

        return y


def conv_predictor_2d(**kwargs):
    model = ConvolutionalDecoder2d(norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    return model
