#!/usr/bin/env python3
"""Compute seen rate, target rate, and adjacency statistics for mask configs.

Outputs values suitable for hardcoding in notebooks/tabulate_revised.ipynb.

Usage:
    python scripts/compute_mask_rate_stats.py [--n-batches 10000] [--batch-size 256]
"""
import argparse
import os
import sys
import time

# Ensure repo root is on sys.path so `src` is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from src.masks.multiblock import MaskCollator

STAT_KEYS = [
    "seen_rate",
    "target_rate",
    "n_cardinal",
    "frac_cardinal",
    "frac_cardinal_uniq",
    "n_diag_only",
    "frac_diag_only",
    "frac_diag_only_uniq",
    "n_target_uniq",
]


def compute_mask_rate_stats(
    pred_mask_scale,
    num_pred_masks,
    aspect_ratio=(0.667, 1.5),
    n_batches=10000,
    batch_size=256,
    input_size=224,
    patch_size=16,
):
    """Compute mean and std of seen rate, target rate, and adjacency stats.

    Adjacency stats measure how many target (predicted) patches border a
    seen (encoder-visible) patch. Two variants are reported:

    - **cardinal**: target patch shares an edge (up/down/left/right) with a
      seen patch.
    - **diag_only**: target patch shares only a corner (diagonal) with a seen
      patch (i.e. *not* cardinally adjacent).

    For each, counts and fractions are computed relative to both non-unique
    target patches (sum of per-mask lengths, matching ``target_rate``) and
    unique target patches (distinct grid positions across all pred masks).

    All statistics are computed per-sample and then averaged.

    Returns
    -------
    dict
        Mapping from stat name to ``(mean, std)`` tuple.
    """
    H = W = input_size // patch_size
    tok_len = H * W
    collator = MaskCollator(
        input_size=(input_size, input_size),
        patch_size=patch_size,
        pred_mask_scale=pred_mask_scale,
        enc_mask_scale=(0.85, 1.0),
        aspect_ratio=aspect_ratio,
        nenc=1,
        npred=num_pred_masks,
        min_keep=10,
        allow_overlap=False,
        fix_size_bug=True,
        fix_place_bug=True,
        decorrelate_rng=True,
        conditional_hw=True,
        alternating_orientation=True,
        log_uniform_aspect_ratio=True,
        truncation_method="side-random-flip",
        world_size=1,
        rank=0,
        seed=0,
    )
    batch = [torch.zeros(3, 1, 1) for _ in range(batch_size)]

    # Running sum / sum-of-squares for online mean/var
    N = 0
    sums = dict.fromkeys(STAT_KEYS, 0.0)
    sumsqs = dict.fromkeys(STAT_KEYS, 0.0)

    for _i in range(n_batches):
        _, masks_enc, masks_pred = collator(batch)
        B = batch_size

        # -- Existing rates (same for all samples due to truncation) --
        enc_len = masks_enc[0].shape[1]
        pred_len_total = sum(m.shape[1] for m in masks_pred)
        seen_rate_val = enc_len / tok_len
        target_rate_val = pred_len_total / tok_len

        # -- Build seen grid (B, H, W) --
        seen_flat = torch.zeros(B, tok_len, dtype=torch.bool)
        for enc_mask in masks_enc:
            seen_flat.scatter_(1, enc_mask.long(), True)
        seen_2d = seen_flat.view(B, H, W)

        # -- Build unique target grid (B, H, W) --
        target_flat = torch.zeros(B, tok_len, dtype=torch.bool)
        for pred_mask in masks_pred:
            target_flat.scatter_(1, pred_mask.long(), True)
        target_2d = target_flat.view(B, H, W)

        n_target_uniq = target_flat.sum(dim=1).float()  # (B,)

        # -- Adjacency via padded seen grid --
        padded = F.pad(seen_2d.float(), (1, 1, 1, 1), value=0)  # (B, H+2, W+2)

        cardinal_any = (
            (padded[:, 0:H, 1 : W + 1] > 0)
            | (padded[:, 2 : H + 2, 1 : W + 1] > 0)
            | (padded[:, 1 : H + 1, 0:W] > 0)
            | (padded[:, 1 : H + 1, 2 : W + 2] > 0)
        )  # (B, H, W)

        diag_any = (
            (padded[:, 0:H, 0:W] > 0)
            | (padded[:, 0:H, 2 : W + 2] > 0)
            | (padded[:, 2 : H + 2, 0:W] > 0)
            | (padded[:, 2 : H + 2, 2 : W + 2] > 0)
        )  # (B, H, W)

        diag_only = diag_any & ~cardinal_any  # (B, H, W)

        # -- Unique-target adjacency --
        n_cardinal_uniq = (target_2d & cardinal_any).view(B, -1).sum(dim=1).float()
        n_diag_only_uniq = (target_2d & diag_only).view(B, -1).sum(dim=1).float()
        frac_cardinal_uniq = n_cardinal_uniq / n_target_uniq
        frac_diag_only_uniq = n_diag_only_uniq / n_target_uniq

        # -- Non-unique target adjacency (count per pred-mask slot) --
        cardinal_flat = cardinal_any.view(B, -1)
        diag_only_flat = diag_only.view(B, -1)

        n_cardinal_nu = torch.zeros(B)
        n_diag_only_nu = torch.zeros(B)
        for pred_mask in masks_pred:
            n_cardinal_nu += cardinal_flat.gather(1, pred_mask.long()).sum(dim=1).float()
            n_diag_only_nu += diag_only_flat.gather(1, pred_mask.long()).sum(dim=1).float()

        frac_cardinal_nu = n_cardinal_nu / pred_len_total
        frac_diag_only_nu = n_diag_only_nu / pred_len_total

        # -- Accumulate running sums --
        vals = {
            "seen_rate": torch.full((B,), seen_rate_val),
            "target_rate": torch.full((B,), target_rate_val),
            "n_cardinal": n_cardinal_nu,
            "frac_cardinal": frac_cardinal_nu,
            "frac_cardinal_uniq": frac_cardinal_uniq,
            "n_diag_only": n_diag_only_nu,
            "frac_diag_only": frac_diag_only_nu,
            "frac_diag_only_uniq": frac_diag_only_uniq,
            "n_target_uniq": n_target_uniq,
        }
        for k in STAT_KEYS:
            v = vals[k].double()
            sums[k] += v.sum().item()
            sumsqs[k] += (v * v).sum().item()
        N += B

    results = {}
    for k in STAT_KEYS:
        mean = sums[k] / N
        var = sumsqs[k] / N - mean * mean
        results[k] = (mean, max(var, 0.0) ** 0.5)
    return results


CONFIGS = [
    # (name, num_pred_masks, pred_mask_scale, aspect_ratio)
    # -- Pred scale ablation --
    ("predscale080", 4, (0.128, 0.1464), (0.667, 1.5)),
    ("predscale090", 4, (0.144, 0.1647), (0.667, 1.5)),
    ("base", 4, (0.160, 0.183), (0.667, 1.5)),
    ("predscale110", 4, (0.176, 0.2013), (0.667, 1.5)),
    ("predscale120", 4, (0.192, 0.2196), (0.667, 1.5)),
    # -- Num masks ablation --
    ("1mask", 1, (0.575, 0.726), (0.667, 1.5)),
    ("2masks", 2, (0.281, 0.432), (0.667, 1.5)),
    ("3masks", 3, (0.196, 0.254), (0.667, 1.5)),
    # base (already above)
    ("5masks", 5, (0.126, 0.168), (0.667, 1.5)),
    ("6masks", 6, (0.109, 0.138), (0.667, 1.5)),
    ("8masks", 8, (0.083, 0.111), (0.667, 1.5)),
    # -- Aspect ratio ablation --
    ("asp1", 4, (0.160, 0.183), (1.0, 1.0)),
    # base (already above)
    ("asp2", 4, (0.160, 0.183), (0.5, 2.0)),
    ("asp3", 4, (0.160, 0.183), (0.333, 3.0)),
]


def fmt_stat(mean, std):
    """Format a (mean, std) pair."""
    return f"({mean:.4f}, {std:.4f})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-batches", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()

    print(f"Settings: n_batches={args.n_batches}, batch_size={args.batch_size}")
    print()

    all_results = {}
    t0 = time.time()
    for name, K, scale, ar in CONFIGS:
        t1 = time.time()
        r = compute_mask_rate_stats(
            pred_mask_scale=scale,
            num_pred_masks=K,
            aspect_ratio=ar,
            n_batches=args.n_batches,
            batch_size=args.batch_size,
        )
        elapsed = time.time() - t1
        all_results[name] = r
        print(f"{name:15s}  seen={fmt_stat(*r['seen_rate'])}  target={fmt_stat(*r['target_rate'])}  [{elapsed:.1f}s]")
        print(
            f"  adj_cardinal:  n={fmt_stat(*r['n_cardinal'])}"
            f"  frac={fmt_stat(*r['frac_cardinal'])}"
            f"  frac_uniq={fmt_stat(*r['frac_cardinal_uniq'])}"
        )
        print(
            f"  adj_diag_only: n={fmt_stat(*r['n_diag_only'])}"
            f"  frac={fmt_stat(*r['frac_diag_only'])}"
            f"  frac_uniq={fmt_stat(*r['frac_diag_only_uniq'])}"
        )
        print(f"  n_target_uniq={fmt_stat(*r['n_target_uniq'])}")
        sys.stdout.flush()

    total = time.time() - t0
    print(f"\nTotal: {total:.0f}s ({total / 60:.1f} min)")

    # Print in a format ready to paste into the notebook
    print("\n" + "=" * 70)
    print("Values for notebooks/tabulate_revised.ipynb:")
    print("=" * 70)
    for name, r in all_results.items():
        sm, ss = r["seen_rate"]
        tm, ts = r["target_rate"]
        print(f'    "{name}": seen_rate=({sm:.4f}, {ss:.4f}), target_rate=({tm:.4f}, {ts:.4f}),')

    print("\n" + "=" * 70)
    print("Adjacency statistics:")
    print("=" * 70)
    hdr = (
        f"{'config':15s}  {'cardinal_n':>14s}  {'cardinal_frac':>14s}  {'cardinal_uniq':>14s}"
        f"  {'diag_n':>14s}  {'diag_frac':>14s}  {'diag_uniq':>14s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, r in all_results.items():
        print(
            f"{name:15s}"
            f"  {fmt_stat(*r['n_cardinal']):>14s}"
            f"  {fmt_stat(*r['frac_cardinal']):>14s}"
            f"  {fmt_stat(*r['frac_cardinal_uniq']):>14s}"
            f"  {fmt_stat(*r['n_diag_only']):>14s}"
            f"  {fmt_stat(*r['frac_diag_only']):>14s}"
            f"  {fmt_stat(*r['frac_diag_only_uniq']):>14s}"
        )


if __name__ == "__main__":
    main()
