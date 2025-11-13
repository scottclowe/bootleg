import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from timm.models.layers import trunc_normal_

from src.models.utils.modules import Block
from src.models.utils.pos_embs import get_2d_sincos_pos_embed


def init_weights(m):
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.LayerNorm):
        nn.init.constant_(m.bias, 0)
        nn.init.constant_(m.weight, 1.0)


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
        grid_size=(32, 32),
        num_prefix=1,
        remove_prefix_first=True,
        use_pos_embed=False,
    ):
        super().__init__()
        self.d_encoder = d_encoder
        self.patch_size = patch_size
        self.n_layers = n_layers
        self.n_cls = n_cls
        self.d_model = d_model
        self.mlp_ratio = mlp_ratio
        self.scale = d_model**-0.5
        self.grid_size = grid_size
        self.num_prefix = num_prefix
        self.remove_prefix_first = remove_prefix_first

        self.proj_dec = nn.Linear(d_encoder, d_model)

        if use_pos_embed:
            num_patches = grid_size[0] * grid_size[1]
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, d_model), requires_grad=False)
        else:
            self.pos_embed = None

        self.cls_emb = nn.Parameter(torch.randn(1, n_cls, d_model))

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, n_layers)]
        self.blocks = nn.ModuleList(
            [
                Block(d_model, num_heads, mlp_ratio=mlp_ratio, drop=dropout, attn_drop=dropout, drop_path=dpr[i])
                for i in range(n_layers)
            ]
        )

        self.proj_patch = nn.Parameter(self.scale * torch.randn(d_model, d_model))
        self.proj_classes = nn.Parameter(self.scale * torch.randn(d_model, d_model))

        self.decoder_norm = nn.LayerNorm(d_model)
        self.mask_norm = nn.LayerNorm(n_cls)

        self.init_weights()

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"cls_emb"}

    def init_weights(self):
        self.apply(init_weights)
        trunc_normal_(self.cls_emb, std=0.02)
        if self.pos_embed is not None:
            self._init_pos_embed(self.pos_embed.data)  # sincos pos-embed

    def _init_pos_embed(self, pos_embed):
        embed_dim = pos_embed.size(-1)
        grid_size = self.grid_size[0]
        sincos = get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False)
        pos_embed.copy_(torch.from_numpy(sincos).float().unsqueeze(0))

    def forward(self, x, im_size):
        H, W = im_size
        GS = H // self.patch_size

        removed_prefix = False
        if self.num_prefix > 0 and self.remove_prefix_first:
            x = x[:, self.num_prefix :]
            removed_prefix = True

        x = self.proj_dec(x)

        if self.pos_embed is not None:
            if self.num_prefix > 0 and not removed_prefix:
                x_prefix = x[:, : self.num_prefix]
                x = x[:, self.num_prefix :]
            x += self.pos_embed
            if self.num_prefix > 0 and not removed_prefix:
                x = torch.cat((x_prefix, x), 1)

        cls_emb = self.cls_emb.expand(x.size(0), -1, -1)
        x = torch.cat((x, cls_emb), 1)
        for blk in self.blocks:
            x = blk(x)

        if self.num_prefix > 0 and not removed_prefix:
            x = x[:, self.num_prefix :]

        x = self.decoder_norm(x)

        patches, cls_seg_feat = x[:, : -self.n_cls], x[:, -self.n_cls :]
        patches = patches @ self.proj_patch
        cls_seg_feat = cls_seg_feat @ self.proj_classes

        patches = patches / patches.norm(dim=-1, keepdim=True)
        cls_seg_feat = cls_seg_feat / cls_seg_feat.norm(dim=-1, keepdim=True)

        masks = patches @ cls_seg_feat.transpose(1, 2)
        masks = self.mask_norm(masks)
        masks = rearrange(masks, "b (h w) n -> b n h w", h=int(GS))

        return masks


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

        masks = F.interpolate(masks, size=(H, W), mode="bilinear")
        masks = unpadding(masks, (H_ori, W_ori))

        return masks
