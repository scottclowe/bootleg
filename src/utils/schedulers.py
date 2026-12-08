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

import math
from typing import Optional

import torch


class WarmupCosineSchedule(object):

    def __init__(
        self, optimizer, warmup_steps, lr_start, lr_ref, T_max, last_epoch=-1, lr_final=0.0, warmup_mode="linear"
    ):
        self.optimizer = optimizer
        self.lr_start = lr_start
        self.lr_ref = lr_ref
        self.lr_final = lr_final
        self.warmup_steps = warmup_steps
        self.warmup_mode = warmup_mode
        self.T_max = T_max
        self._step = 0.0

    def step(self):
        self._step += 1
        if self._step < self.warmup_steps:
            progress = float(self._step) / float(max(1, self.warmup_steps))
            if self.warmup_mode == "linear":
                new_lr = self.lr_start + progress * (self.lr_ref - self.lr_start)
            elif self.warmup_mode == "cosine":
                new_lr = self.lr_start + (self.lr_ref - self.lr_start) * 0.5 * (1.0 - math.cos(math.pi * progress))
            else:
                raise ValueError(f"Unrecognized warmup shape: {self.warmup_mode}")
        else:
            # -- progress after warmup
            progress = min(1.0, float(self._step - self.warmup_steps) / float(max(1, self.T_max - self.warmup_steps)))
            new_lr = max(
                self.lr_final,
                self.lr_final + (self.lr_ref - self.lr_final) * 0.5 * (1.0 + math.cos(math.pi * progress)),
            )

        for group in self.optimizer.param_groups:
            group["lr"] = new_lr * group.get("lr_scale", 1.0)

        return new_lr


class CosineWDSchedule(object):

    def __init__(self, optimizer, wd_ref, T_max, wd_final=0.0, wd_start=None, warmup_steps=0, warmup_mode="linear"):
        self.optimizer = optimizer
        self.wd_start = wd_ref if wd_start is None else wd_start
        self.wd_ref = wd_ref
        self.wd_final = wd_final
        self.warmup_steps = warmup_steps
        self.warmup_mode = warmup_mode
        self.T_max = T_max
        self._step = 0.0

    def step(self):
        self._step += 1
        if self._step < self.warmup_steps:
            progress = float(self._step) / float(max(1, self.warmup_steps))
            if self.warmup_mode == "linear":
                new_wd = self.wd_start + progress * (self.wd_ref - self.wd_start)
            elif self.warmup_mode == "cosine":
                new_wd = self.wd_start + (self.wd_ref - self.wd_start) * 0.5 * (1.0 - math.cos(math.pi * progress))
            else:
                raise ValueError(f"Unrecognized warmup shape: {self.warmup_mode}")
        else:
            # -- progress after warmup
            progress = min(1.0, float(self._step - self.warmup_steps) / float(max(1, self.T_max - self.warmup_steps)))
            new_wd = self.wd_final + (self.wd_ref - self.wd_final) * 0.5 * (1.0 + math.cos(math.pi * progress))
            if self.wd_final <= self.wd_ref:
                new_wd = max(self.wd_final, new_wd)
            else:
                new_wd = min(self.wd_final, new_wd)

        for group in self.optimizer.param_groups:
            if group.get("WD_exclude", False):
                group["weight_decay"] = 0.0
            else:
                group["weight_decay"] = new_wd
        return new_wd


class MomentumSchedule(object):

    def __init__(self, mom_ref, mom_final, T_max, mom_start=None, warmup_steps=0, interpolation="linear"):
        self.warmup_steps = warmup_steps
        self.mom_start = mom_ref if mom_start is None else mom_start
        self.mom_ref = mom_ref
        self.mom_final = mom_final
        self.warmup_steps = warmup_steps
        self.T_max = T_max - warmup_steps
        self._step = 0.0
        self.interpolation = interpolation

    def step(self):
        if self._step < self.warmup_steps:
            progress = float(self._step) / float(max(1, self.warmup_steps))
            if self.interpolation == "linear":
                new_mom = self.mom_start + progress * (self.mom_ref - self.mom_start)
            elif self.interpolation == "logarithmic":
                log_keep_rate = math.log(1.0 - self.mom_start) + progress * (
                    math.log(1.0 - self.mom_ref) - math.log(1.0 - self.mom_start)
                )
                new_mom = 1.0 - math.exp(log_keep_rate)
            else:
                raise ValueError(f"Unrecognized momuntum interpolation: {self.interpolation}")
        else:
            progress = min(1.0, float(self._step - self.warmup_steps) / float(max(1, self.T_max)))
            if self.interpolation == "linear":
                new_mom = self.mom_ref + progress * (self.mom_final - self.mom_ref)
            elif self.interpolation == "logarithmic":
                log_keep_rate = math.log(1.0 - self.mom_ref) + progress * (
                    math.log(1.0 - self.mom_final) - math.log(1.0 - self.mom_ref)
                )
                new_mom = 1.0 - math.exp(log_keep_rate)
            else:
                raise ValueError(f"Unrecognized momuntum interpolation: {self.interpolation}")

        self._step += 1
        return new_mom


@torch.no_grad()
def update_ema_decoupled(
    online_model: torch.nn.Module,
    ema_model: torch.nn.Module,
    w_keep: float,
    w_update: Optional[float] = None,
    eps: float = 1e-8,
    resolution: str = "per_output",
    decoupled_1d: Optional[bool] = None,
):
    r"""
    Updates teacher parameters using Decoupled EMA.

    Parameters
    ----------
    online_model : torch.nn.Module
        The active training model.

    ema_model : torch.nn.Module
        The EMA model.

    w_keep : float
        The keep-rate of the EMA.

    w_update : float, optional
        The update-rate. Default: (1 - w_keep).

    resolution : str, default='per_output'

        - 'global': Normalize the entire tensor (one magnitude scalar per layer).
        - 'per_output': Normalize per output neuron/channel (row-wise).
            Matches bias granularity.

    decoupled_1d : bool, optional
        If True, applies decoupled EMA to 1D tensors (biases, LayerNorm).
        If False, uses standard EMA for 1D tensors.
        Default: True if resolution is "global", False if "per_output".
    """
    if w_update is None:
        w_update = 1.0 - w_keep
    if decoupled_1d is None:
        decoupled_1d = resolution == "global"

    online_params = dict(online_model.named_parameters())

    for name, ema_param in ema_model.named_parameters():
        if name not in online_params:
            continue

        online_param = online_params[name]

        if online_param.requires_grad is False:
            # Skip parameter if it is frozen
            continue

        # --- 1. Determine Strategy ---
        is_high_dim = ema_param.ndim >= 2

        if not is_high_dim and not decoupled_1d:
            # Standard EMA for biases/scalars if decoupled_1d is False
            ema_param.data.mul_(w_keep).add_(online_param.data, alpha=w_update)
            continue

        # --- 2. Determine dimensions for norm
        # If 'per_output', we keep dim 0 (output channels) and reduce the rest.
        # If 'global', we reduce everything.
        if resolution == "per_output" and is_high_dim:
            # For Linear (Out, In): reduce dim 1
            # For Conv2d (Out, In, H, W): reduce dims 1, 2, 3
            reduce_dims = list(range(1, ema_param.ndim))
        else:
            # Reduce all dimensions for a single global scalar
            reduce_dims = list(range(ema_param.ndim))

        # --- 3. Decoupled Update ---

        # Get data
        t_data = ema_param.data
        s_data = online_param.data

        # Calculate magnitudes (keepdim=True ensures broadcasting works)
        t_norm = torch.linalg.vector_norm(t_data, dim=reduce_dims, keepdim=True)
        s_norm = torch.linalg.vector_norm(s_data, dim=reduce_dims, keepdim=True)

        # Extract directions
        t_dir = t_data / (t_norm + eps)
        s_dir = s_data / (s_norm + eps)

        # EMA the magnitude
        new_norm = w_keep * t_norm + w_update * s_norm

        # EMA the direction
        mixed_dir = w_keep * t_dir + w_update * s_dir

        # Re-normalize direction
        # (We must re-calculate norm on the mixed vector using same dims)
        mixed_dir_norm = torch.linalg.vector_norm(mixed_dir, dim=reduce_dims, keepdim=True)
        new_dir = mixed_dir / (mixed_dir_norm + eps)

        # Combine
        ema_param.data.copy_(new_norm * new_dir)
