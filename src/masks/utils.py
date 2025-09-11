# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import torch


def apply_masks(x, masks):
    """
    :param x: tensor of shape [B (batch-size), N (num-patches), D (feature-dim)]
    :param masks: list of tensors shaped [B, N_out] containing indices of patches in [N] to keep
    """
    all_x = []
    for m in masks:
        sz = [-1] * m.ndim
        sz.append(x.size(-1))
        mask_keep = m.unsqueeze(-1).expand(*sz)
        all_x.append(torch.gather(x, dim=1, index=mask_keep))
    return torch.cat(all_x, dim=0)
