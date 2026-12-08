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

import torch


def apply_masks(x, masks, cat_dim=0, stack=False):
    """
    :param x: tensor of shape [..., N (num-patches), D (feature-dim)]
    :param masks: list of tensors shaped [..., N_out] containing indices of patches in [N] to keep
    """
    all_x = []
    for m in masks:
        sz = [-1] * m.ndim
        sz.append(x.size(-1))
        mask_keep = m.unsqueeze(-1).expand(*sz)
        all_x.append(torch.gather(x, dim=-2, index=mask_keep))
    if cat_dim is None:
        return all_x
    if stack:
        return torch.stack(all_x, dim=cat_dim)
    return torch.cat(all_x, dim=cat_dim)


@torch.no_grad()
def mask_distance_weights(masks_ctx, masks_pred, grid_width):
    """
    Weight each context token by its proximity to the nearest masked token.

    This is the distance weighting of V-JEPA 2.1's context loss (Mur-Labadia et al., 2026,
    arXiv:2603.14482, Sec. 3): lambda_i = lambda / sqrt(d_min(i, M)), where d_min is the Euclidean
    distance, in patches, from context token i to the closest token in the prediction mask M.

    :param masks_ctx: tensor [B, N_ctx] of flattened (row-major) patch indices of context tokens
    :param masks_pred: tensor [B, N_pred] of flattened patch indices of the paired prediction mask
    :param grid_width: number of patches along the width of the patch grid
    :returns: tensor [B, N_ctx] of weights 1 / sqrt(d_min), in (0, 1]
    """
    pos_ctx = torch.stack([masks_ctx // grid_width, masks_ctx % grid_width], dim=-1).float()
    pos_pred = torch.stack([masks_pred // grid_width, masks_pred % grid_width], dim=-1).float()
    d_min = torch.cdist(pos_ctx, pos_pred).amin(dim=-1)
    # Context and prediction masks are disjoint in V-JEPA 2.1, so d_min >= 1 there. Clamp so an
    # overlapping token (allow_overlap=True) gets the maximum weight instead of an infinite one.
    return d_min.clamp_min(1.0).rsqrt()
