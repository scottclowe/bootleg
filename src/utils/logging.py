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

import functools
import logging
import math
import subprocess
import sys
from collections import defaultdict

import torch

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def log_git_info():
    """Log the current git commit, branch, and dirty status."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL).strip()
        dirty_flag = " (dirty)" if dirty else ""
        logger.info(f"Git: {commit} on {branch}{dirty_flag}")
    except Exception:
        pass


def gpu_timer(closure, log_timings=True):
    """Helper to time gpu-time to execute closure()"""
    log_timings = log_timings and torch.cuda.is_available()

    elapsed_time = -1.0
    if log_timings:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()

    result = closure()

    if log_timings:
        end.record()
        torch.cuda.synchronize()
        elapsed_time = start.elapsed_time(end)

    return result, elapsed_time


class CSVLogger(object):

    def __init__(self, fname, *argv):
        self.fname = fname
        self.types = []
        # -- print headers
        with open(self.fname, "+a") as f:
            for i, v in enumerate(argv, 1):
                self.types.append(v[0])
                if i < len(argv):
                    print(v[1], end=",", file=f)
                else:
                    print(v[1], end="\n", file=f)

    def log(self, *argv):
        with open(self.fname, "+a") as f:
            for i, tv in enumerate(zip(self.types, argv), 1):
                end = "," if i < len(argv) else "\n"
                print(tv[0] % tv[1], end=end, file=f)


class AverageMeter(object):
    """computes and stores the average and current value"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.max = float("-inf")
        self.min = float("inf")
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        try:
            self.max = max(val, self.max)
            self.min = min(val, self.min)
        except Exception:
            pass
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def _classify_block_component(param_name):
    """Classify a block parameter into its component category.

    Returns a short name like "qkv", "attn_proj", "fc1", "fc2",
    or falls back to the sub-path after "blocks.{N}.".
    """
    if "attn.qkv" in param_name:
        return "qkv"
    if "attn.proj" in param_name:
        return "attn_proj"
    if "mlp.fc1" in param_name:
        return "fc1"
    if "mlp.fc2" in param_name:
        return "fc2"
    # Fallback: use the part after "blocks.{N}."
    parts = param_name.split(".", 2)
    return parts[2].replace(".weight", "") if len(parts) > 2 else param_name


def weight_logger(named_params, measure_grad=False, verbose=False):
    stats = AverageMeter()
    stats.first_layer = None
    stats.last_layer = None
    per_block = defaultdict(dict)  # block_idx -> {component_name: norm}
    all_norms = []  # (name, norm) pairs for verbose output and std
    for n, p in named_params:
        if n.endswith(".bias") or len(p.shape) == 1:
            continue
        if measure_grad and p.grad is None:
            continue
        _data = p.grad.data if measure_grad else p.data
        norm = float(torch.norm(_data))
        stats.update(norm)
        all_norms.append((n, norm))
        if "qkv" in n:
            stats.last_layer = norm
            if stats.first_layer is None:
                stats.first_layer = norm
        # Per-block per-component tracking
        parts = n.split(".")
        if parts[0] == "blocks" and len(parts) >= 3:
            block_idx = int(parts[1])
            component = _classify_block_component(n)
            per_block[block_idx][component] = norm
    stats.per_block = dict(per_block)
    # Compute std across all parameter norms
    if len(all_norms) > 1:
        mean = stats.avg
        variance = sum((x - mean) ** 2 for _, x in all_norms) / len(all_norms)
        stats.std = math.sqrt(variance)
    else:
        stats.std = 0.0
    if stats.first_layer is None or stats.last_layer is None:
        stats.first_layer = stats.last_layer = 0.0
    if verbose:
        kind = "Gradient" if measure_grad else "Weight"
        fmt = (lambda v: f"{v:.5E}") if measure_grad else (lambda v: f"{v:7.3f}")
        lines = [f"{n:32s} : {fmt(norm)}" for n, norm in all_norms]
        msg = f"{kind} statistics"
        msg += "\n  " + "\n  ".join(lines)
        msg += "\n  ------------------------------------------"
        msg += f"\n  Average: {stats.avg}"
        msg += f"\n  Std    : {stats.std}"
        msg += f"\n  Min    : {stats.min}"
        msg += f"\n  Max    : {stats.max}"
        logger.info(msg)
    return stats


grad_logger = functools.partial(weight_logger, measure_grad=True)


@torch.no_grad()
def compute_activation_stats(x):
    """Compute sparsity/kurtosis statistics for activation vectors.

    Measures how "one-hot-like" the feature vectors are. After LayerNorm,
    one-hot-like vectors have high kurtosis and large max absolute values.

    Parameters
    ----------
    x : torch.Tensor
        Tensor with feature dimension last (..., D).

    Returns
    -------
    dict
        kurtosis : float
            Excess kurtosis per vector, averaged across all vectors.
            For LN'd vectors (mean=0, var=1): kurtosis = mean(x^4) - 3.
            Gaussian=0, one-hot of dim D = D-3.
        mean_max_abs : float
            Mean of per-vector max absolute value.
            Gaussian(0,1) of dim D: expected ~sqrt(2 ln D).
            One-hot of dim D after LN: sqrt(D).
        top1_frac : float
            Top-1 concentration: mean fraction of squared L2 norm in the
            single largest-magnitude element.
            Uniform: 1/D.  One-hot: ~1.0.
        norm_mean : float
            Mean L2 norm across all vectors.
        norm_std : float
            Standard deviation of L2 norms across all vectors.
    """
    x_flat = x.reshape(-1, x.shape[-1])
    x_sq = x_flat * x_flat

    # Excess kurtosis per vector, averaged across all vectors.
    kurtosis = x_sq.square().mean(dim=-1).mean() - 3.0

    # Mean of per-vector max absolute value.
    mean_max_abs = x_flat.abs().max(dim=-1).values.mean()

    # Top-1 concentration: mean fraction of squared L2 norm in the
    # single largest-magnitude element.
    l2_sq = x_sq.sum(dim=-1).clamp(min=1e-8)
    top1_frac = (x_sq.max(dim=-1).values / l2_sq).mean()

    # L2 vector norms.
    norms = l2_sq.sqrt()
    norm_mean = norms.mean()
    norm_std = norms.std()

    return {
        "kurtosis": float(kurtosis),
        "mean_max_abs": float(mean_max_abs),
        "top1_frac": float(top1_frac),
        "norm_mean": float(norm_mean),
        "norm_std": float(norm_std),
    }
