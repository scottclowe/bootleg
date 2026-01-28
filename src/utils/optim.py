"""Optimizer utilities including gradient clipping methods."""

import numpy as np
import torch


def compute_grad_norm(parameters):
    """
    Compute the L2 norm of gradients for given parameters.

    Parameters
    ----------
    parameters : iterable of torch.nn.Parameter
        Model parameters with gradients.

    Returns
    -------
    float
        Total L2 norm of all gradients.
    """
    total_norm_sq = 0.0
    for p in parameters:
        if p.grad is not None:
            total_norm_sq += p.grad.data.norm(2).item() ** 2
    return total_norm_sq**0.5


def adaptive_clip_grad(parameters, clip_factor=0.01, eps=1e-3):
    """
    Adaptive Gradient Clipping (AGC) from NFNet paper.

    Clips gradients based on the ratio of gradient norm to parameter norm.
    For each parameter, if ||g|| > clip_factor * ||W||, scales g accordingly.

    Parameters
    ----------
    parameters : iterable of torch.nn.Parameter
        Model parameters to clip.
    clip_factor : float, default=0.01
        Clipping threshold λ. Gradients are clipped when
        ||g|| > clip_factor * ||W||.
    eps : float, default=1e-3
        Small constant for numerical stability.

    Returns
    -------
    float
        Total gradient norm before clipping.

    References
    ----------
    Brock et al. "High-Performance Large-Scale Image Recognition Without
    Normalization" (2021). https://arxiv.org/abs/2102.06171
    """
    parameters = list(parameters)
    total_norm_sq = 0.0

    for p in parameters:
        if p.grad is None:
            continue
        param_norm = p.data.norm(2)
        grad_norm = p.grad.data.norm(2)
        total_norm_sq += grad_norm.item() ** 2

        max_norm = param_norm * clip_factor
        clip_coef = max_norm / (grad_norm + eps)

        if clip_coef < 1:
            p.grad.data.mul_(clip_coef)

    return total_norm_sq**0.5


def autoclip_grad(parameters, grad_history, percentile=10, history_size=1000):
    """
    AutoClip: Adaptive gradient clipping based on gradient norm history.

    Tracks observed gradient norms and clips at a percentile of the history.
    This allows the clipping threshold to adapt automatically during training.

    Parameters
    ----------
    parameters : iterable of torch.nn.Parameter
        Model parameters to clip.
    grad_history : list
        Mutable list storing gradient norm history. Modified in-place.
    percentile : float, default=10
        Percentile of gradient history to use as clipping threshold.
        Lower values are more aggressive (e.g., 10 clips at 10th percentile).
    history_size : int, default=1000
        Maximum number of gradient norms to keep in history.
        Older values are discarded when exceeded.

    Returns
    -------
    float
        Gradient norm before clipping.

    References
    ----------
    Seetharaman et al. "AutoClip: Adaptive Gradient Clipping for Source
    Separation Networks" (MLSP 2020). https://arxiv.org/abs/2007.14469
    """
    parameters = list(parameters)

    # Compute current gradient norm
    grad_norm = compute_grad_norm(parameters)

    # Update history (with size limit)
    grad_history.append(grad_norm)
    if len(grad_history) > history_size:
        grad_history.pop(0)

    # Compute clip threshold from history
    clip_value = np.percentile(grad_history, percentile)

    # Apply clipping
    torch.nn.utils.clip_grad_norm_(parameters, max_norm=clip_value)

    return grad_norm
