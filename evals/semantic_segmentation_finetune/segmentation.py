import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import trunc_normal_

from src.models.utils.modules import Block


def init_weights(m):
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


class LinearSegmentationHead(nn.Module):
    """Simple per-patch linear segmentation head (~58k params for ViT-S/ADE20K at scale_factor=1)."""

    def __init__(self, n_cls, patch_size, d_encoder, num_prefix=1, scale_factor=1):
        super().__init__()
        self.patch_size = patch_size
        self.n_cls = n_cls
        self.num_prefix = num_prefix
        self.scale_factor = scale_factor
        self.norm = nn.LayerNorm(d_encoder)
        self.head = nn.Linear(d_encoder, n_cls * scale_factor**2)
        self.apply(init_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def forward(self, x, im_size):
        H, W = im_size
        GS = H // self.patch_size
        if self.num_prefix > 0:
            x = x[:, self.num_prefix :]
        x = self.norm(x)
        x = self.head(x)
        s = self.scale_factor
        if s > 1:
            x = rearrange(x, "b (h w) (sh sw n) -> b n (h sh) (w sw)", h=GS, sh=s, sw=s)
        else:
            x = rearrange(x, "b (h w) n -> b n h w", h=GS)
        return x


class MLPSegmentationHead(nn.Module):
    """Per-patch MLP segmentation head: LayerNorm -> Linear -> GELU -> Linear, applied to each patch token on its own.

    Like ``LinearSegmentationHead`` it never mixes tokens (no attention), so whatever it decodes at sub-patch resolution
    (``scale_factor > 1``) must be carried by the token itself; unlike it, that information need not be *linearly*
    decodable. Comparing the two at matched ``scale_factor`` therefore separates "absent from the token" from "present
    but nonlinear". ~0.8M params for ViT-S/ADE20K at scale_factor=1 with the default ``mlp_ratio=4``.
    """

    def __init__(self, n_cls, patch_size, d_encoder, num_prefix=1, scale_factor=1, mlp_ratio=4.0):
        super().__init__()
        self.patch_size = patch_size
        self.n_cls = n_cls
        self.num_prefix = num_prefix
        self.scale_factor = scale_factor
        self.hidden_dim = int(round(d_encoder * mlp_ratio))
        self.norm = nn.LayerNorm(d_encoder)
        self.fc1 = nn.Linear(d_encoder, self.hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(self.hidden_dim, n_cls * scale_factor**2)
        self.apply(init_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return set()

    def forward(self, x, im_size):
        H, W = im_size
        GS = H // self.patch_size
        if self.num_prefix > 0:
            x = x[:, self.num_prefix :]
        x = self.fc2(self.act(self.fc1(self.norm(x))))
        s = self.scale_factor
        if s > 1:
            x = rearrange(x, "b (h w) (sh sw n) -> b n (h sh) (w sw)", h=GS, sh=s, sw=s)
        else:
            x = rearrange(x, "b (h w) n -> b n h w", h=GS)
        return x


class CosineSegmentationHead(nn.Module):
    """Cosine-similarity segmentation head with learnable class prototypes.

    ~205k params for ViT-S/ADE20K at scale_factor=1.
    """

    def __init__(self, n_cls, patch_size, d_encoder, num_prefix=1, scale_factor=1):
        super().__init__()
        self.patch_size = patch_size
        self.n_cls = n_cls
        self.num_prefix = num_prefix
        self.scale_factor = scale_factor
        self.scale = d_encoder**-0.5

        self.norm = nn.LayerNorm(d_encoder)
        self.proj = nn.Linear(d_encoder, d_encoder * scale_factor**2)
        self.cls_tokens = nn.Parameter(self.scale * torch.randn(1, n_cls, d_encoder))
        self.mask_norm = nn.LayerNorm(n_cls)

        self.apply(init_weights)
        trunc_normal_(self.cls_tokens, std=0.02)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"cls_tokens"}

    def forward(self, x, im_size):
        H, W = im_size
        GS = H // self.patch_size
        s = self.scale_factor
        if self.num_prefix > 0:
            x = x[:, self.num_prefix :]

        x = self.norm(x)
        x = self.proj(x)
        if s > 1:
            x = rearrange(x, "b (h w) (sh sw d) -> b (h sh w sw) d", h=GS, sh=s, sw=s)
        x = x / x.norm(dim=-1, keepdim=True)

        cls_seg_feat = self.cls_tokens / self.cls_tokens.norm(dim=-1, keepdim=True)

        masks = x @ cls_seg_feat.squeeze(0).t()
        masks = self.mask_norm(masks)
        masks = rearrange(masks, "b (h w) n -> b n h w", h=GS * s)
        return masks


class MaskTransformer(nn.Module):
    def __init__(
        self,
        n_cls,
        patch_size,
        d_encoder,
        n_layers,
        num_heads,
        d_model,
        mlp_ratio=4.0,
        drop_path_rate=0.0,
        dropout=0.0,
        num_prefix=1,
        remove_prefix_first=True,
        scale_factor=1,
    ):
        super().__init__()
        self.d_encoder = d_encoder
        self.patch_size = patch_size
        self.n_layers = n_layers
        self.n_cls = n_cls
        self.d_model = d_model
        self.mlp_ratio = mlp_ratio
        self.scale = d_model**-0.5
        self.num_prefix = num_prefix
        self.remove_prefix_first = remove_prefix_first
        self.scale_factor = scale_factor

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, n_layers)]
        self.blocks = nn.ModuleList(
            [
                Block(d_model, num_heads, mlp_ratio=mlp_ratio, drop=dropout, attn_drop=dropout, drop_path=dpr[i])
                for i in range(n_layers)
            ]
        )

        self.cls_tokens = nn.Parameter(torch.randn(1, n_cls, d_model))
        self.proj_dec = nn.Linear(d_encoder, d_model)

        self.proj_patch = nn.Parameter(self.scale * torch.randn(d_model, d_model * scale_factor**2))
        self.proj_classes = nn.Parameter(self.scale * torch.randn(d_model, d_model))

        self.decoder_norm = nn.LayerNorm(d_model)
        self.mask_norm = nn.LayerNorm(n_cls)

        self.init_weights()

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"cls_tokens"}

    def init_weights(self):
        self.apply(init_weights)
        trunc_normal_(self.cls_tokens, std=0.02)

    def forward(self, x, im_size):
        H, W = im_size
        GS = H // self.patch_size
        s = self.scale_factor

        if self.num_prefix > 0 and self.remove_prefix_first:
            x = x[:, self.num_prefix :]

        x = self.proj_dec(x)

        if self.n_layers == 0:
            # No transformer blocks — patches and class tokens don't interact,
            # so process them independently (avoids unnecessary concat/split).
            x = self.decoder_norm(x)
            patches = x @ self.proj_patch
            if s > 1:
                patches = rearrange(patches, "b (h w) (sh sw d) -> b (h sh w sw) d", h=GS, sh=s, sw=s)
            patches = patches / patches.norm(dim=-1, keepdim=True)

            cls_seg_feat = self.decoder_norm(self.cls_tokens) @ self.proj_classes
            cls_seg_feat = cls_seg_feat / cls_seg_feat.norm(dim=-1, keepdim=True)

            masks = patches @ cls_seg_feat.squeeze(0).t()
            masks = self.mask_norm(masks)
            masks = rearrange(masks, "b (h w) n -> b n h w", h=GS * s)
            return masks

        cls_tokens = self.cls_tokens.expand(x.size(0), -1, -1)
        x = torch.cat((x, cls_tokens), 1)
        for blk in self.blocks:
            x = blk(x)

        if self.num_prefix > 0 and not self.remove_prefix_first:
            x = x[:, self.num_prefix :]

        x = self.decoder_norm(x)

        patches, cls_seg_feat = x[:, : -self.n_cls], x[:, -self.n_cls :]
        patches = patches @ self.proj_patch
        if s > 1:
            patches = rearrange(patches, "b (h w) (sh sw d) -> b (h sh w sw) d", h=GS, sh=s, sw=s)
        cls_seg_feat = cls_seg_feat @ self.proj_classes

        patches = patches / patches.norm(dim=-1, keepdim=True)
        cls_seg_feat = cls_seg_feat / cls_seg_feat.norm(dim=-1, keepdim=True)

        masks = patches @ cls_seg_feat.transpose(1, 2)
        masks = self.mask_norm(masks)
        masks = rearrange(masks, "b (h w) n -> b n h w", h=GS * s)

        return masks


def _linear_interp_matrix(n_in, n_out, device):
    """(n_in, n_out) matrix whose product with a length-n_in signal is F.interpolate(mode="linear") to n_out."""
    eye = torch.eye(n_in, device=device, dtype=torch.float32).unsqueeze(1)
    return F.interpolate(eye, size=n_out, mode="linear", align_corners=False).squeeze(1)


def upsample_bilinear(x, size):
    """Exact equivalent of ``F.interpolate(x, size, mode="bilinear", align_corners=False)``, as two matmuls.

    Bilinear resizing is separable, so it equals ``A_h^T @ x @ A_w`` with the 1-D linear-interpolation matrices built
    by F.interpolate itself (same weights to ~1e-13 in float64). The point is the backward pass: F.interpolate's
    backward scatters every output gradient into the low-res input with atomic adds, which contend badly when a 14x14
    or 7x7 logit map is upsampled to 224x224 (it was ~85% of the step time of a 7-head frozen probe, more for ResNets'
    stride 32). A matmul backward has no such contention (~7x faster per step for ViT/16, ~15x for ResNet).
    Computed in float32, which is also what F.interpolate returns under bf16 autocast.
    """
    h_out, w_out = size
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        a_h = _linear_interp_matrix(x.shape[-2], h_out, x.device)
        a_w = _linear_interp_matrix(x.shape[-1], w_out, x.device)
        return torch.einsum("bchw,hH,wW->bcHW", x, a_h, a_w)


def padding(im, patch_size, fill_value=0):
    # make the image sizes divisible by patch_size
    H, W = im.size(2), im.size(3)
    pad_h, pad_w = 0, 0
    if H % patch_size > 0:
        pad_h = patch_size - (H % patch_size)
    if W % patch_size > 0:
        pad_w = patch_size - (W % patch_size)
    im_padded = im
    if pad_h > 0 or pad_w > 0:
        im_padded = F.pad(im, (0, pad_w, 0, pad_h), value=fill_value)
    return im_padded


def unpadding(y, target_size):
    H, W = target_size
    H_pad, W_pad = y.size(2), y.size(3)
    # crop predictions on extra pixels coming from padding
    extra_h = H_pad - H
    extra_w = W_pad - W
    if extra_h > 0:
        y = y[:, :, :-extra_h]
    if extra_w > 0:
        y = y[:, :, :, :-extra_w]
    return y


class Segmenter(nn.Module):
    def __init__(
        self,
        encoder,
        decoder=None,
        n_cls=150,
        patch_size=16,
        num_prefix=1,
        remove_prefix_first=True,
    ):
        super().__init__()
        self.n_cls = n_cls
        self.patch_size = patch_size
        self.num_prefix = num_prefix
        self.encoder = encoder
        if decoder is None:
            decoder = MaskTransformer(
                n_cls=n_cls,
                patch_size=patch_size,
                d_encoder=encoder.embed_dim,
                n_layers=4,
                num_heads=encoder.num_heads,
                d_model=encoder.embed_dim,
                mlp_ratio=4.0,
                drop_path_rate=0.1,
                dropout=0.1,
                num_prefix=num_prefix,
                remove_prefix_first=remove_prefix_first,
            )
        self.decoder = decoder

    @torch.jit.ignore
    def no_weight_decay(self):
        def append_prefix_no_weight_decay(prefix, module):
            return {prefix + x for x in module.no_weight_decay()}

        nwd_params = append_prefix_no_weight_decay("encoder.", self.encoder).union(
            append_prefix_no_weight_decay("decoder.", self.decoder)
        )
        return nwd_params

    def forward(self, im):
        H_ori, W_ori = im.size(2), im.size(3)
        im = padding(im, self.patch_size)
        H, W = im.size(2), im.size(3)

        x = self.encoder.forward_features(im)

        masks = self.decoder(x, (H, W))

        masks = F.interpolate(masks.contiguous(), size=(H, W), mode="bilinear")
        masks = unpadding(masks, (H_ori, W_ori))

        return masks
