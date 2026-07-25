# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

"""LARS optimizer for I-JEPA-style linear probing.

Layer-wise Adaptive Rate Scaling (You et al., 2017), as used by VISSL and MAE
for large-batch linear evaluation of frozen features. This matches the optimizer
I-JEPA (Assran et al., CVPR 2023, Appendix A.2) uses for its ImageNet-1k linear
evaluation ("Following MAE, we use the LARS optimizer with a batch-size of 16384").

One-dimensional parameters (biases and normalization scales/shifts) are excluded
from both weight decay and the LARS trust-ratio adaptation, following the standard
`exclude_bias_and_norm` convention (VISSL) / the `p.ndim <= 1` check (MAE).

Reference: facebookresearch/mae `util/lars.py`.
"""

import torch


class LARS(torch.optim.Optimizer):
    """LARS optimizer with bias/norm exclusion (MAE/VISSL linear-probe recipe)."""

    def __init__(self, params, lr=0.0, weight_decay=0.0, momentum=0.9, trust_coefficient=0.001):
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "momentum": momentum,
            "trust_coefficient": trust_coefficient,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                dp = p.grad
                if dp is None:
                    continue

                # Exclude 1-D params (bias, norm) from weight decay + LARS adaptation.
                if p.ndim > 1:
                    dp = dp.add(p, alpha=g["weight_decay"])
                    param_norm = torch.norm(p)
                    update_norm = torch.norm(dp)
                    one = torch.ones_like(param_norm)
                    q = torch.where(
                        param_norm > 0.0,
                        torch.where(
                            update_norm > 0.0,
                            (g["trust_coefficient"] * param_norm / update_norm),
                            one,
                        ),
                        one,
                    )
                    dp = dp.mul(q)

                param_state = self.state[p]
                if "mu" not in param_state:
                    param_state["mu"] = torch.zeros_like(p)
                mu = param_state["mu"]
                mu.mul_(g["momentum"]).add_(dp)
                p.add_(mu, alpha=-g["lr"])
