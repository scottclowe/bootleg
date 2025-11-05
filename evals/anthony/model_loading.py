import timm
from mae_vit import vit_base_patch16
import torch
from einops import rearrange
import torch.nn.functional as F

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
    posemb = F.interpolate(
        posemb, size=new_size, mode=interpolation, antialias=antialias
    )
    posemb = rearrange(posemb, "b c h w -> b (h w) c")

    return posemb

def get_encoder(model_name):
    if model_name == "crossmae":
        encoder = vit_base_patch16(img_size=512)
        weights = torch.load(
            "~/scott_weights/imagenet-mae-cross-vitb-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui.pth",
            weights_only=False,
            map_location="cpu"
        )['model']
        cls_pos_embed = weights["pos_embed"][:, :1, :]
        weights["pos_embed"] = resample_abs_pos_embed(
            posemb=weights["pos_embed"][:, 1:, :],
            new_size=(32, 32),
            old_size=(14, 14),
        )  # weights of interpolated pos embeddings
        weights["pos_embed"] = torch.cat([
            cls_pos_embed,
            weights["pos_embed"]
        ], dim=1)
        encoder.load_state_dict(weights, strict=False)
        num_prefix = 1  # only use a CLS token
    else:
        print(f"model name: {model_name} not implemented")
        exit()


    return encoder, num_prefix