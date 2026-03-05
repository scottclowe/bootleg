"""
CaPI EncoderDecoder model implementation.

Simplified from the official implementation at:
https://github.com/facebookresearch/capi

Removes jaxtyping type hints and omegaconf dependencies while preserving
the model architecture for inference.
"""

import logging
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)


class Mlp(nn.Module):
    """MLP block with GELU activation."""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        mlp_ratio=4,
        bias=False,
    ):
        super().__init__()
        if hidden_features is None:
            assert mlp_ratio is not None
            hidden_features = int(in_features * mlp_ratio)
        else:
            assert mlp_ratio is None
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=bias)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


def rotate_half(x):
    """Rotate half the hidden dims for RoPE."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class Rope(nn.Module):
    """Rotary Position Embedding for 2D coordinates."""

    def __init__(self, dim, max_freq=7, min_freq=7e-4):
        super().__init__()
        self.dim = dim
        self.max_freq = max_freq
        self.min_freq = min_freq
        self.freqs = nn.Parameter(torch.empty(2, self.dim))

    def _device_weight_init(self):
        # Create freqs in 1d
        freqs_1d = self.max_freq * (self.max_freq / self.min_freq) ** torch.linspace(0, -1, self.dim // 4)
        # duplicate freqs for rotation pairs of channels
        freqs_1d = torch.cat([freqs_1d, freqs_1d])
        # First half of channels do x, second half do y
        freqs_2d = torch.zeros(2, self.dim)
        freqs_2d[0, : self.dim // 2] = freqs_1d
        freqs_2d[1, -self.dim // 2 :] = freqs_1d
        # it's an angular freq here
        self.freqs.data.copy_(freqs_2d * 2 * torch.pi)

    def forward(self, x, coords):
        angle = coords @ self.freqs
        return x * angle.cos() + rotate_half(x) * angle.sin()


class Attention(nn.Module):
    """Multi-head attention with RoPE positional embeddings."""

    def __init__(
        self,
        dim,
        num_heads,
        qkv_bias=False,
        proj_bias=False,
        context_dim=None,
        rope_kwargs=None,
    ):
        super().__init__()
        if rope_kwargs is None:
            rope_kwargs = {}
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        context_dim = context_dim or dim

        self.q_proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.k_proj = nn.Linear(context_dim, dim, bias=qkv_bias)
        self.v_proj = nn.Linear(context_dim, dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)
        self.rope = Rope(dim=self.head_dim, **rope_kwargs)

    def forward(self, x, coords, context=None, context_coords=None):
        if context is None or context_coords is None:
            context = x
            context_coords = coords
        b, n_q, d = x.shape
        b, n_k, _ = context.shape
        h = self.num_heads

        q = self.q_proj(x).reshape(b, n_q, h, d // h).transpose(1, 2)
        k = self.k_proj(context).reshape(b, n_k, h, d // h).transpose(1, 2)
        v = self.v_proj(context).reshape(b, n_k, h, d // h).transpose(1, 2)
        q = self.rope(q, coords[:, None, :, :])
        k = self.rope(k, context_coords[:, None, :, :])
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape([b, n_q, d])
        x = self.proj(x)
        return x


class NaiveResidual(nn.Module):
    """Residual connection with stochastic depth."""

    def __init__(self, drop_prob, norm, fn):
        super().__init__()
        self.norm = norm
        self.fn = fn
        self.keep_prob = 1 - drop_prob

    def forward(self, x, **kwargs):
        fn_out = self.fn(self.norm(x), **kwargs)
        if self.keep_prob == 1.0 or not self.training:
            return x + fn_out
        mask = fn_out.new_empty(x.shape[0]).bernoulli_(self.keep_prob)[:, None, None]
        return x + fn_out * mask / self.keep_prob


class EfficientResidual(NaiveResidual):
    """Efficient residual connection with batch-wise stochastic depth."""

    def forward(self, x, **kwargs):
        if self.keep_prob == 1.0 or not self.training:
            return x + self.fn(self.norm(x), **kwargs)
        b, _, _ = x.shape
        n_keep = max(int(b * self.keep_prob), 1)
        indices = torch.randperm(b, device=x.device)[:n_keep]
        for k, v in kwargs.items():
            if v is not None:
                kwargs[k] = v[indices]
        return torch.index_add(
            x,
            dim=0,
            source=self.fn(self.norm(x[indices]), **kwargs),
            index=indices,
            alpha=b / n_keep,
        )


class Block(nn.Module):
    """Transformer block with attention and MLP."""

    def __init__(
        self,
        dim,
        drop_path,
        norm_layer,
        context_dim,
        drop_path_type="efficient",
        attn_kwargs=None,
    ):
        super().__init__()
        if attn_kwargs is None:
            attn_kwargs = {}
        residual_module = {
            "naive": NaiveResidual,
            "efficient": EfficientResidual,
        }[drop_path_type]
        self.residual1 = residual_module(
            drop_path,
            norm_layer(dim),
            Attention(
                dim,
                context_dim=context_dim,
                **attn_kwargs,
            ),
        )
        self.residual2 = residual_module(
            drop_path,
            norm_layer(dim),
            Mlp(in_features=dim),
        )

    def forward(self, x, context=None, coords=None, context_coords=None):
        x = self.residual1(
            x,
            context=context,
            coords=coords,
            context_coords=context_coords,
        )
        x = self.residual2(x)
        return x


class Transformer(nn.Module):
    """Stack of transformer blocks."""

    def __init__(
        self,
        embed_dim,
        norm_layer,
        depth,
        drop_path_rate,
        context_dim=None,
        block_kwargs=None,
    ):
        super().__init__()
        if block_kwargs is None:
            block_kwargs = {}
        self.embed_dim = embed_dim
        self.n_blocks = depth

        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    drop_path=drop_path_rate,
                    norm_layer=norm_layer,
                    context_dim=context_dim,
                    **block_kwargs,
                )
                for i in range(depth)
            ],
        )

    def forward(self, x, return_layers, contexts=None, coords=None, context_coords=None):
        outputs = {}
        if 0 in return_layers:
            outputs[0] = x
        for blk_idx, blk in enumerate(self.blocks):
            context = contexts[blk_idx] if contexts is not None else None
            x = blk(
                x,
                context=context,
                coords=coords,
                context_coords=context_coords,
            )
            if blk_idx + 1 in return_layers:
                outputs[blk_idx + 1] = x
        return outputs


class EncoderDecoder(nn.Module):
    """
    CaPI EncoderDecoder model.

    Uses RoPE positional embeddings and register tokens for vision tasks.

    Parameters
    ----------
    patch_size : int, default=14
        Size of image patches.
    in_chans : int, default=3
        Number of input channels.
    norm_layer_type : str, default="RMSNorm"
        Type of normalization layer.
    n_registers : int, default=16
        Number of register tokens.
    register_coordinates : str, default="edge"
        How to place register coordinates ("edge" or "zeros").
    scale_reg_to_visible : bool, default=True
        Whether to scale register coordinates to visible patch range.
    transformers_kwargs : dict, optional
        Common kwargs for both encoder and decoder transformers.
    encoder_kwargs : dict, optional
        Kwargs specific to encoder transformer.
    decoder_kwargs : dict, optional
        Kwargs specific to decoder transformer.
    norm_layer_kwargs : dict, optional
        Kwargs for norm layers.
    final_norm_kwargs : dict, optional
        Kwargs for final norm layers.
    out_layer : int, default=-1
        Which encoder layer to output from.
    """

    def __init__(
        self,
        patch_size=14,
        in_chans=3,
        norm_layer_type="RMSNorm",
        n_registers=16,
        register_coordinates="edge",
        scale_reg_to_visible=True,
        transformers_kwargs=None,
        encoder_kwargs=None,
        decoder_kwargs=None,
        norm_layer_kwargs=None,
        final_norm_kwargs=None,
        out_layer=-1,
    ):
        super().__init__()
        if transformers_kwargs is None:
            transformers_kwargs = {}
        if encoder_kwargs is None:
            encoder_kwargs = {}
        if decoder_kwargs is None:
            decoder_kwargs = {}
        if norm_layer_kwargs is None:
            norm_layer_kwargs = {"eps": 1e-5}
        if final_norm_kwargs is None:
            final_norm_kwargs = {"elementwise_affine": False}

        self.patch_size = patch_size
        self.num_prefix_tokens = self.n_registers = n_registers
        self.register_coordinates = register_coordinates
        self.scale_reg_to_visible = scale_reg_to_visible

        norm_layer = partial(getattr(torch.nn, norm_layer_type), **norm_layer_kwargs)
        self.encoder = Transformer(
            **transformers_kwargs,
            **encoder_kwargs,
            norm_layer=norm_layer,
        )
        self.decoder = Transformer(
            **transformers_kwargs,
            **decoder_kwargs,
            context_dim=self.encoder.embed_dim,
            norm_layer=norm_layer,
        )
        self.embed_dim = self.encoder.embed_dim
        self.pred_dim = self.decoder.embed_dim
        self.n_blocks = len(self.encoder.blocks)
        self.out_layer = out_layer % (len(self.encoder.blocks) + 1)

        self.mask_token = nn.Parameter(torch.empty(1, self.decoder.embed_dim))
        self.registers = nn.Parameter(torch.empty(1, n_registers, self.encoder.embed_dim))
        self.patch_embed = nn.Conv2d(in_chans, self.encoder.embed_dim, kernel_size=patch_size, stride=patch_size)
        self.enc_norm = norm_layer(self.embed_dim, **final_norm_kwargs)
        self.dec_norm = norm_layer(self.decoder.embed_dim, **final_norm_kwargs)
        logger.debug(f"Created {type(self).__name__}: {self}")

    def init_weights(self):
        self.patch_embed.reset_parameters()
        w = self.patch_embed.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.normal_(self.registers, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)
        self.apply(_init_weights)
        return self

    def prepare_tokens_and_drop(self, x, visible_indices):
        b, _, h, w = x.shape
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        # compute coord for ropes
        coord_x = torch.linspace(0, 1, h // self.patch_size, device=x.device, dtype=x.dtype)
        coord_y = torch.linspace(0, 1, w // self.patch_size, device=x.device, dtype=x.dtype)
        coords_all = torch.cartesian_prod(coord_x, coord_y)
        # Mask out
        coords_all = coords_all[None].expand(b, -1, -1)
        if visible_indices is not None:
            coords = coords_all.flatten(0, 1)[visible_indices].reshape(b, -1, 2)
            x = x.flatten(0, 1)[visible_indices].reshape(b, -1, self.embed_dim)
        else:
            coords = coords_all
        # add reg
        if self.register_coordinates == "zeros":
            reg_coords = torch.zeros(b, self.n_registers, 2, device=x.device, dtype=x.dtype)
        elif self.register_coordinates == "edge":
            reg_coords = self.get_edge_coordinates(self.n_registers, x.dtype, x.device).expand(b, -1, -1)
        else:
            raise ValueError(self.register_coordinates)
        if self.scale_reg_to_visible:
            mi, ma = coords.min(dim=1, keepdim=True).values, coords.max(dim=1, keepdim=True).values
            reg_coords = mi + reg_coords * (ma - mi)
        x = torch.cat([self.registers.expand(b, -1, -1), x], dim=1)
        coords = torch.cat([reg_coords, coords], dim=1)
        return x, coords, coords_all

    def get_edge_coordinates(self, n, dtype, device):
        side = n // 4
        assert n == 4 * side
        reg_coords = torch.zeros(1, n, 2, dtype=dtype, device=device)
        c = torch.arange(side, dtype=dtype, device=device) / side
        reg_coords[:, 0 * side : 1 * side, 0] = c
        reg_coords[:, 0 * side : 1 * side, 1] = 0
        reg_coords[:, 1 * side : 2 * side, 0] = 1
        reg_coords[:, 1 * side : 2 * side, 1] = c
        reg_coords[:, 2 * side : 3 * side, 0] = 1 - c
        reg_coords[:, 2 * side : 3 * side, 1] = 1
        reg_coords[:, 3 * side : 4 * side, 0] = 0
        reg_coords[:, 3 * side : 4 * side, 1] = 1 - c
        return reg_coords

    def forward_features(self, x, visible_indices, predict_indices, enc_layer, dec_layer):
        b, _, _, _ = x.shape
        # prepare and drop
        x, coords_enc, coords_all = self.prepare_tokens_and_drop(x, visible_indices)
        # these are the layers we need
        enc_layers = {enc_layer}
        if dec_layer is not None:
            enc_layers.add(len(self.encoder.blocks))
        # encoder fwd
        encoder_outputs = self.encoder(x, coords=coords_enc, return_layers=enc_layers)
        encoder_outputs = {k: self.enc_norm(v) for k, v in encoder_outputs.items()}
        # decoder fwd
        if dec_layer is not None:
            # if predict_indices is None, we use all positions
            coords_dec = coords_all.flatten(0, 1)[predict_indices].reshape(b, -1, 2)
            decoder_outputs = self.decoder(
                self.mask_token[None].expand(*coords_dec.shape[:2], -1),
                contexts=[encoder_outputs[len(self.encoder.blocks)]] * self.decoder.n_blocks,
                coords=coords_dec,
                context_coords=coords_enc,
                return_layers={dec_layer},
            )
            dec_out = self.dec_norm(decoder_outputs[dec_layer])
        else:
            dec_out = None
        logger.debug(f"Taking layer {enc_layer}")
        enc_out = encoder_outputs[enc_layer]
        return (enc_out, dec_out)

    def forward(self, x, use_decoder=True):
        """
        Forward pass for evaluation.

        Parameters
        ----------
        x : Tensor
            Input images of shape (B, C, H, W).
        use_decoder : bool, default=True
            Whether to run the decoder. If False, skips the 12-layer decoder
            to save memory, and global_repr will be None.

        Returns
        -------
        global_repr : Tensor or None
            Global representation of shape (B, D), or None if use_decoder=False.
        registers : Tensor
            Register tokens of shape (B, K, D).
        feature_map : Tensor
            Spatial features of shape (B, H', W', D).
        """
        b, _, h, w = x.shape
        dec_layer = 1 if use_decoder else None
        # uses `indices=None` to get all positions
        enc_out, dec_out = self.forward_features(x, None, None, enc_layer=self.out_layer, dec_layer=dec_layer)
        global_repr = dec_out.mean(dim=1) if dec_out is not None else None
        registers = enc_out[:, : self.num_prefix_tokens]
        feature_map = enc_out[:, self.num_prefix_tokens :].reshape(
            b,
            h // self.patch_size,
            w // self.patch_size,
            self.embed_dim,
        )
        return (global_repr, registers, feature_map)


def _init_weights(m, xavier_gain=1):
    """Initialize weights following official JAX ViT."""
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight, gain=xavier_gain)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, (nn.LayerNorm, nn.RMSNorm)) and m.elementwise_affine:
        nn.init.constant_(m.weight, 1.0)
        if hasattr(m, "bias") and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    if hasattr(m, "_device_weight_init"):
        m._device_weight_init()


# Default config for ViT-L/14 (matches official CaPI pretrained models)
VITL14_CONFIG = {
    "patch_size": 14,
    "n_registers": 16,
    "register_coordinates": "edge",
    "norm_layer_type": "RMSNorm",
    "transformers_kwargs": {
        "embed_dim": 1024,
        "drop_path_rate": 0.0,  # Set to 0 for inference
        "block_kwargs": {
            "attn_kwargs": {
                "num_heads": 16,
            },
        },
    },
    "encoder_kwargs": {
        "depth": 24,
    },
    "decoder_kwargs": {
        "depth": 12,
    },
}


def create_vitl14_model():
    """Create a ViT-L/14 CaPI model with default config."""
    return EncoderDecoder(**VITL14_CONFIG)
