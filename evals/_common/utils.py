import torch.nn.functional as F
from einops import rearrange


def resample_abs_pos_embed(
    posemb,
    new_size,
    old_size,
    interpolation="bicubic",
    antialias=True,
):
    # code from timm: https://github.com/huggingface/pytorch-image-models/blob/main/timm/layers/pos_embed.py

    if new_size[0] == old_size[0] and new_size[1] == old_size[1]:
        return posemb

    # do the interpolation
    posemb = rearrange(posemb, "b (h w) c -> b c h w", h=old_size[0], w=old_size[1])
    posemb = F.interpolate(posemb, size=new_size, mode=interpolation, antialias=antialias)
    posemb = rearrange(posemb, "b c h w -> b (h w) c")

    return posemb
