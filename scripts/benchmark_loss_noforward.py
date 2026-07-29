#!/usr/bin/env python
"""Isolated benchmark of MSELossNoForward against F.mse_loss.

Times the loss stage alone -- no dataloader, no encoder, no collectives -- so
the result is free of the hardware and architecture confounds that make the
wandb training runs incomparable.

Runs the full 2x2 over {mse_loss, mse_loss_no_forward} x {decompose False,
True}. The second factor matters because src/train.py:319 defaults
``decompose_loss_every_step`` to ``loss_name != "mse_loss_no_forward"``, so
flipping the loss in a config silently flips the decomposition too, and an
A/B over the config alone cannot say which change did the work.

Each arm replicates the corresponding branch of ``generalized_loss_fn``
(src/train.py:966) in its single-GPU form:

  mse_loss    / False : F.mse_loss(z, h)                      -> backward
  mse_loss    / True  : F.mse_loss(z, h, reduction="none")
                        -> unflatten -> mean -> mean          -> backward
                        plus error = z - h, min/max
  no_forward  / False : MSELossNoForward.apply(z, h)          -> backward
  no_forward  / True  : the above, plus a no_grad F.mse_loss(reduction="none")
                        and the same reshape/error-bound tail

Default shape is the ViT-S/16 4-target setting from configs/test_2ep_timing.yaml:
batch 2048 over 8 GPUs (256/GPU) x 4 pred masks = 1024, ~32 tokens per pred
mask at pred_mask_scale [0.16, 0.183], and 4 x 384 = 1536 concatenated target
features. For any other config, read the exact shape off the training log line
``predictor output shape.....: torch.Size([...])`` emitted at iteration 0.

Example
-------
    python scripts/benchmark_loss_noforward.py
    python scripts/benchmark_loss_noforward.py --shape 1024 32 3072   # ViT-B, 4 targets
"""

import argparse
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.loss_functions import MSELossNoForward  # noqa: E402


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def make_arm(z, h, loss_name, decompose, num_pred_masks, num_target_groups):
    """Return a closure replicating one branch of generalized_loss_fn.

    The closure does the forward only; the caller times the backward
    separately. Tensors are allocated by the caller so that allocation cost
    stays out of the timed region.
    """

    def step():
        # Keep references alive exactly as train.py does: error_bounds and
        # loss_components outlive loss_fn and are only consumed after backward.
        keepalive = []
        if loss_name == "mse_loss_no_forward":
            dummy = MSELossNoForward.apply(z, h)
            if decompose:
                with torch.no_grad():
                    loss = F.mse_loss(z, h, reduction="none")
            else:
                loss = None
        else:
            loss = F.mse_loss(z, h, reduction="none" if decompose else "mean")
            dummy = None

        if decompose:
            loss = loss.unflatten(0, (num_target_groups, num_pred_masks // num_target_groups, -1))
            loss = loss.mean(dim=tuple(range(1, loss.ndim - 1)))
            keepalive.append(loss.detach().clone())
            loss = loss.mean()
            error = z - h
            keepalive.append((error.min(), error.max()))

        return (dummy if dummy is not None else loss), keepalive

    return step


def time_arm(step, z, device, warmup, iters):
    """Return (median_fwd_ms, median_bwd_ms, peak_activation_MiB)."""
    for _ in range(warmup):
        z.grad = None
        out, _ka = step()
        out.backward()
    z.grad = None
    _sync(device)

    base_mem = 0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_mem = torch.cuda.memory_allocated()

    fwd_ms, bwd_ms = [], []
    for _ in range(iters):
        z.grad = None
        _sync(device)
        t0 = time.perf_counter()
        out, keepalive = step()
        _sync(device)
        t1 = time.perf_counter()
        out.backward()
        _sync(device)
        t2 = time.perf_counter()
        fwd_ms.append((t1 - t0) * 1e3)
        bwd_ms.append((t2 - t1) * 1e3)
        del keepalive

    peak = float("nan")
    if device.type == "cuda":
        peak = (torch.cuda.max_memory_allocated() - base_mem) / 1024**2
    return statistics.median(fwd_ms), statistics.median(bwd_ms), peak


def check_gradients(z, h, dtype, device):
    """MSELossNoForward's analytic backward must match autograd's."""
    z_a = z.detach().clone().requires_grad_(True)
    z_b = z.detach().clone().requires_grad_(True)
    F.mse_loss(z_a, h).backward()
    MSELossNoForward.apply(z_b, h).backward()
    if z_a.grad is None or z_b.grad is None:
        sys.exit("ERROR: no gradient produced")
    max_abs = (z_a.grad.float() - z_b.grad.float()).abs().max().item()
    scale = z_a.grad.float().abs().max().item()
    rel = max_abs / scale if scale > 0 else 0.0
    tol = {torch.bfloat16: 1e-2, torch.float16: 1e-3, torch.float32: 1e-6}[dtype]
    ok = rel <= tol
    print(
        f"gradient check : max|d_mse - d_nofwd| = {max_abs:.3e}, relative = {rel:.3e}  [{'OK' if ok else 'MISMATCH'}]"
    )
    if not ok:
        sys.exit(f"ERROR: gradients differ by more than tol={tol:.1e}; the comparison would be meaningless")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--shape",
        type=int,
        nargs=3,
        default=[1024, 32, 1536],
        metavar=("BATCH", "TOKENS", "FEATURES"),
        help="predictor output shape; default is ViT-S/16, 4 targets, 256/GPU x 4 pred masks",
    )
    p.add_argument("--num-pred-masks", type=int, default=4)
    p.add_argument("--num-target-groups", type=int, default=1)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]

    B, T, D = args.shape
    if B % args.num_pred_masks:
        sys.exit(f"ERROR: batch {B} is not divisible by num_pred_masks {args.num_pred_masks}")

    n_elem = B * T * D
    mib = n_elem * dtype.itemsize / 1024**2
    gpu = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""
    print(f"device : {device}{gpu}   torch {torch.__version__}")
    print(f"shape  : ({B}, {T}, {D}) = {n_elem:,} elements, {mib:.1f} MiB per tensor, dtype {args.dtype}")
    print(f"masks  : num_pred_masks={args.num_pred_masks} num_target_groups={args.num_target_groups}")
    print(f"timing : warmup={args.warmup} iters={args.iters}, median reported\n")

    h = torch.randn(B, T, D, device=device, dtype=dtype)
    z = torch.randn(B, T, D, device=device, dtype=dtype, requires_grad=True)

    check_gradients(z, h, dtype, device)
    print()

    arms = [
        ("mse_loss", False),
        ("mse_loss", True),
        ("mse_loss_no_forward", False),
        ("mse_loss_no_forward", True),
    ]

    results = {}
    for loss_name, decompose in arms:
        step = make_arm(z, h, loss_name, decompose, args.num_pred_masks, args.num_target_groups)
        results[(loss_name, decompose)] = time_arm(step, z, device, args.warmup, args.iters)

    hdr = (
        f"{'loss':22s} {'decomp':>7s} {'fwd (ms)':>9s} {'bwd (ms)':>9s}"
        f" {'total (ms)':>11s} {'peak (MiB)':>11s} {'vs base':>9s}"
    )
    print(hdr)
    print("-" * len(hdr))
    base_total = sum(results[("mse_loss", True)][:2])
    for loss_name, decompose in arms:
        f_ms, b_ms, mem = results[(loss_name, decompose)]
        total = f_ms + b_ms
        delta = f"{100 * (total / base_total - 1):+.1f}%" if base_total > 0 else "-"
        print(f"{loss_name:22s} {str(decompose):>7s} {f_ms:9.3f} {b_ms:9.3f} {total:11.3f} {mem:11.1f} {delta:>9s}")

    print(
        "\nBaseline for 'vs base' is (mse_loss, decompose=True) -- the pairing a\n"
        "config-level A/B actually produces, since train.py couples the two flags.\n"
        "Compare rows 1 vs 3 to isolate the loss change at fixed decomposition.\n"
        "This is the loss stage only: scale by its share of step time to get the\n"
        "end-to-end effect."
    )


if __name__ == "__main__":
    main()
