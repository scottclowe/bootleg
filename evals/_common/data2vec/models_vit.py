# --------------------------------------------------------
# Vision Transformer for Data2Vec 2.0
# Based on timm VisionTransformer with modifications for data2vec compatibility
# --------------------------------------------------------

from functools import partial

import timm.models.vision_transformer
import torch
import torch.nn as nn


class VisionTransformer(timm.models.vision_transformer.VisionTransformer):
    """
    Vision Transformer compatible with Data2Vec 2.0 checkpoints.

    Data2Vec 2.0 uses a standard ViT architecture but with different state dict
    key names. This class handles the key mapping when loading checkpoints.

    Parameters
    ----------
    global_pool : bool, default=False
        Whether to use global average pooling (True) or CLS token (False).
    **kwargs
        Additional arguments passed to timm VisionTransformer.
    """

    def __init__(self, global_pool=False, **kwargs):
        # Data2Vec 2.0 uses global average pooling by default (excluding CLS token)
        global_pool_mode = "avg" if global_pool else "token"
        super(VisionTransformer, self).__init__(global_pool=global_pool_mode, **kwargs)

        self.global_pool_mode = global_pool_mode

        if global_pool:
            norm_layer = kwargs.get("norm_layer", partial(nn.LayerNorm, eps=1e-6))
            embed_dim = kwargs["embed_dim"]
            self.fc_norm = norm_layer(embed_dim)
            self.norm = nn.Identity()  # remove the original norm
        else:
            self.fc_norm = nn.Identity()

        self.num_heads = kwargs.get("num_heads", self.blocks[0].attn.num_heads)

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)

        if self.global_pool_mode == "avg":
            # Average pool spatial tokens, excluding CLS token
            x = x[:, 1:, :].mean(dim=1)
            x = self.fc_norm(x)

        return x

    def forward(self, x, *args, **kwargs):
        return self.forward_features(x, *args, **kwargs)


def vit_base_patch16(**kwargs):
    model = VisionTransformer(
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_large_patch16(**kwargs):
    model = VisionTransformer(
        patch_size=16,
        embed_dim=1024,
        depth=24,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model


def vit_huge_patch14(**kwargs):
    model = VisionTransformer(
        patch_size=14,
        embed_dim=1280,
        depth=32,
        num_heads=16,
        mlp_ratio=4,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        **kwargs,
    )
    return model
