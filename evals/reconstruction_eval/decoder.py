"""
ViT Decoder for Representation Autoencoder (RAE) reconstruction evaluation.

Takes frozen encoder patch tokens and reconstructs the original image.
Architecture follows the MAE decoder / RAE protocol: linear projection,
positional embedding, transformer blocks, and pixel-prediction head.
"""

import torch
import torch.nn as nn

from src.models.utils.modules import Block
from src.models.utils.pos_embs import get_2d_sincos_pos_embed
from src.utils.tensors import trunc_normal_


class ViTDecoder(nn.Module):
    """
    Vision Transformer decoder for image reconstruction from patch tokens.

    Parameters
    ----------
    encoder_embed_dim : int
        Embedding dimension of the frozen encoder.
    decoder_embed_dim : int
        Internal embedding dimension for the decoder.
    depth : int
        Number of transformer blocks in the decoder.
    num_heads : int
        Number of attention heads per block.
    mlp_ratio : float
        MLP hidden dimension ratio.
    patch_size : int
        Patch size used by the encoder.
    img_size : int
        Input image resolution (assumed square).
    in_chans : int
        Number of image channels (3 for RGB).
    init_std : float
        Standard deviation for weight initialization.
    use_sdpa : bool
        Whether to use scaled dot-product attention.
    """

    def __init__(
        self,
        encoder_embed_dim=768,
        decoder_embed_dim=512,
        depth=6,
        num_heads=16,
        mlp_ratio=4.0,
        patch_size=16,
        img_size=224,
        in_chans=3,
        init_std=0.02,
        use_sdpa=True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.img_size = img_size
        self.in_chans = in_chans
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size**2

        # Project encoder tokens to decoder dimension
        self.embed_proj = nn.Linear(encoder_embed_dim, decoder_embed_dim, bias=True)

        # Fixed 2D sincos positional embedding
        pos_embed = get_2d_sincos_pos_embed(decoder_embed_dim, self.grid_size)
        self.pos_embed = nn.Parameter(
            torch.from_numpy(pos_embed).float().unsqueeze(0),
            requires_grad=False,
        )

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=decoder_embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=True,
                    use_sdpa=use_sdpa,
                )
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(decoder_embed_dim)

        # Pixel prediction head
        self.head = nn.Linear(decoder_embed_dim, patch_size**2 * in_chans)

        self._init_weights(init_std)

    def _init_weights(self, init_std):
        # Project and head layers
        trunc_normal_(self.embed_proj.weight, std=init_std)
        nn.init.zeros_(self.embed_proj.bias)
        trunc_normal_(self.head.weight, std=init_std)
        nn.init.zeros_(self.head.bias)

        # Transformer blocks
        for blk in self.blocks:
            for name, p in blk.named_parameters():
                if p.dim() > 1:
                    trunc_normal_(p, std=init_std)
                elif "bias" in name:
                    nn.init.zeros_(p)

    def unpatchify(self, x):
        """
        Convert patch predictions to image.

        Parameters
        ----------
        x : torch.Tensor
            Shape (B, N, patch_size^2 * in_chans).

        Returns
        -------
        torch.Tensor
            Shape (B, in_chans, H, W).
        """
        p = self.patch_size
        c = self.in_chans
        h = w = self.grid_size
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = x.permute(0, 5, 1, 3, 2, 4)  # (B, C, h, p, w, p)
        x = x.reshape(x.shape[0], c, h * p, w * p)
        return x

    def forward(self, patch_tokens):
        """
        Reconstruct image from encoder patch tokens.

        Parameters
        ----------
        patch_tokens : torch.Tensor
            Shape (B, N_patches, encoder_embed_dim). Should NOT include CLS
            or register tokens — strip prefix tokens before calling.

        Returns
        -------
        torch.Tensor
            Reconstructed image, shape (B, 3, H, W).
        """
        # Project to decoder dimension
        x = self.embed_proj(patch_tokens)

        # Add positional embedding
        x = x + self.pos_embed

        # Transformer blocks
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)

        # Predict pixels per patch
        x = self.head(x)

        # Reshape to image
        x = self.unpatchify(x)
        return x
