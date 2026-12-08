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

import os
from logging import getLogger

import torch
import torch.distributed as dist

logger = getLogger()


def init_distributed(port=None, rank_and_world_size=(None, None)):

    if port is not None:
        pass
    elif "MASTER_PORT" in os.environ:
        port = int(os.environ.get("MASTER_PORT"))
    elif "SLURM_JOB_ID" in os.environ:
        # Use SLURM_JOB_ID to create a unique port number
        port = 49152 + (int(os.environ["SLURM_JOB_ID"]) % 16384)
    else:
        port = 40113

    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(), dist.get_rank()

    rank, world_size = rank_and_world_size
    os.environ["MASTER_ADDR"] = "localhost"

    if (rank is None) or (world_size is None):
        try:
            world_size = int(os.environ["SLURM_NTASKS"])
            rank = int(os.environ["SLURM_PROCID"])
            os.environ["MASTER_ADDR"] = os.environ["HOSTNAME"]
        except Exception:
            logger.info("SLURM vars not set (distributed training not available)")
            world_size, rank = 1, 0
            return world_size, rank

    try:
        os.environ["MASTER_PORT"] = str(port)
        torch.distributed.init_process_group(backend="nccl", world_size=world_size, rank=rank)
    except Exception as e:
        world_size, rank = 1, 0
        logger.info(f"distributed training not available {e}")

    return world_size, rank


class AllGather(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        if dist.is_available() and dist.is_initialized() and (dist.get_world_size() > 1):
            x = x.contiguous()
            outputs = [torch.zeros_like(x) for _ in range(dist.get_world_size())]
            dist.all_gather(outputs, x)
            return torch.cat(outputs, 0)
        return x

    @staticmethod
    def backward(ctx, grads):
        if dist.is_available() and dist.is_initialized() and (dist.get_world_size() > 1):
            s = (grads.shape[0] // dist.get_world_size()) * dist.get_rank()
            e = (grads.shape[0] // dist.get_world_size()) * (dist.get_rank() + 1)
            grads = grads.contiguous()
            dist.all_reduce(grads)
            return grads[s:e]
        return grads


class AllReduceSum(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        if dist.is_available() and dist.is_initialized() and (dist.get_world_size() > 1):
            x = x.contiguous()
            dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grads):
        return grads


class AllReduce(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        if dist.is_available() and dist.is_initialized() and (dist.get_world_size() > 1):
            x = x.contiguous() / dist.get_world_size()
            dist.all_reduce(x)
        return x

    @staticmethod
    def backward(ctx, grads):
        return grads


def trim_distributed_sampler_padding(gathered, num_real, world_size=None, dim=0):
    """Drop ``DistributedSampler(shuffle=False, drop_last=False)`` padding
    from a rank-major all-gather output.

    Padding semantics
    -----------------
    Under ``shuffle=False, drop_last=False``, ``DistributedSampler`` extends
    the global index list with ``total_pad = total_size - N`` wraparound
    indices and then splits with **stride** ``W`` (rank ``r`` receives every
    ``W``-th index starting from ``r``). The padding therefore lands at the
    *last* slot of ranks ``[N % W, W) = [W - total_pad, W)`` -- those ranks
    each carry one duplicate sample as their final entry; the other ranks
    are entirely real.

    After ``concat_all_gather`` (rank-major), padding sits at *interior*
    positions ``(r + 1) * B - 1`` for ``r in [W - n_pad, W)``, where ``B``
    is the per-rank slice size in this gather and
    ``n_pad = B * W - num_real`` is the number of padding entries present.
    Naive truncation ``gathered[:num_real]`` therefore drops real samples
    from the genuinely-last rank while keeping padding from earlier ranks
    whenever ``n_pad > 1``.

    Two patterns covered
    --------------------
    - End-of-loop gather: each rank's full local slice is gathered once
      (``B = num_per_rank``, ``num_real = total_size``).
    - Per-batch gather: callers gather one batch at a time. Non-last batches
      hit the no-op fast path (``num_real == B * W``); only the last batch
      carries padding, with the same placement rule applied using
      ``B = batch_size``.

    Parameters
    ----------
    gathered : torch.Tensor
        Rank-major all-gather output along ``dim`` (e.g. the result of
        :func:`concat_all_gather`).
    num_real : int
        Number of real (non-padding) samples that should remain along
        ``dim``.
    world_size : int, optional
        Number of distributed ranks. Defaults to ``dist.get_world_size()``
        when distributed is initialized, otherwise 1.
    dim : int, default=0
        Dimension along which the gather was concatenated.

    Returns
    -------
    torch.Tensor
        ``gathered`` with padding samples removed; size ``num_real`` along
        ``dim``.
    """
    bw = gathered.size(dim)
    if num_real == bw:
        return gathered
    if world_size is None:
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    n_pad = bw - num_real
    if not 0 < n_pad < world_size:
        raise ValueError(
            f"trim_distributed_sampler_padding: invalid n_pad={n_pad} "
            f"(gather_size={bw}, num_real={num_real}, world_size={world_size}). "
            "Expected 0 < n_pad < world_size for shuffle=False, drop_last=False."
        )
    if bw % world_size != 0:
        raise ValueError(
            f"trim_distributed_sampler_padding: gather size {bw} is not divisible "
            f"by world_size {world_size}; cannot infer per-rank slice size."
        )
    b = bw // world_size
    keep = torch.ones(bw, dtype=torch.bool, device=gathered.device)
    for r in range(world_size - n_pad, world_size):
        keep[(r + 1) * b - 1] = False
    if dim == 0:
        return gathered[keep]
    return gathered.index_select(dim, torch.nonzero(keep, as_tuple=False).squeeze(-1))


def concat_all_gather(tensor, dim=0, **kwargs):
    r"""
    Gather a tensor over all processes and concatenate them into one.

    Similar to :func:`torch.distributed.all_gather`, except this function
    concatenates the result into a single tensor instead of a list of tensors.

    Parameters
    ----------
    tensor : torch.Tensor
        The distributed tensor on the current process.
    dim : int, default=0
        The dimension to concatenate the gathered tensors.
    group : ProcessGroup, optional
        The process group to work on. If ``None``, the default process group
        will be used.
    async_op : bool, default=False
        Whether this op should be an async op.

    Returns
    -------
    gathered_tensor : torch.Tensor
        The contents of ``tensor`` from every distributed process, gathered
        together. None of the entries support a gradient.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return tensor
    world_size = dist.get_world_size()
    if world_size == 1:
        return tensor
    tensors_gather = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(tensors_gather, tensor, **kwargs)
    output = torch.cat(tensors_gather, dim=dim)
    return output
