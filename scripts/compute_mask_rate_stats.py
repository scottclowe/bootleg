#!/usr/bin/env python3
"""Compute seen rate, target rate, and adjacency statistics for a mask config.

Reads a single YAML config file and computes mask statistics, saving:
- A summary text file with mean, std, min, max per stat
- A CSV file with per-batch means for flexible downstream analysis

Usage:
    python scripts/compute_mask_rate_stats.py configs/pretrain/path/to/config.yaml
    python scripts/compute_mask_rate_stats.py configs/pretrain/path/to/config.yaml --n-batches 1000
    python scripts/compute_mask_rate_stats.py configs/pretrain/path/to/config.yaml -o mask_stats/n1000/
"""
import argparse
import csv
import os
import sys
import time

# Ensure repo root is on sys.path so `src` is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
import yaml

STAT_KEYS = [
    "seen_rate",
    "target_rate",
    "target_rate_unique",
    "n_cardinal",
    "frac_cardinal",
    "frac_cardinal_uniq",
    "n_diag_only",
    "frac_diag_only",
    "frac_diag_only_uniq",
    "n_target_uniq",
]


def make_collator_from_config(config):
    """Create a MaskCollator from a parsed YAML config dict.

    Mirrors the mask collator construction in src/train.py.

    Parameters
    ----------
    config : dict
        Parsed YAML config with ``mask``, ``data``, and ``meta`` sections.

    Returns
    -------
    collator : MaskCollator
        The mask collator instance.
    input_size : int
        Crop size from the config.
    patch_size : int
        Patch size from the config.
    """
    mask_cfg = config["mask"]
    crop_size = config["data"].get("crop_size", 224)
    patch_size = mask_cfg["patch_size"]
    seed = config["meta"].get("seed", 0)

    strategy = mask_cfg.get("strategy", "multiblock")

    if strategy == "multiblock":
        from src.masks.multiblock import MaskCollator

        collator = MaskCollator(
            input_size=(crop_size, crop_size),
            patch_size=patch_size,
            pred_mask_scale=mask_cfg["pred_mask_scale"],
            enc_mask_scale=mask_cfg.get("enc_mask_scale", (0.85, 1.0)),
            aspect_ratio=mask_cfg["aspect_ratio"],
            nenc=mask_cfg.get("num_enc_masks", 1),
            npred=mask_cfg.get("num_pred_masks", 4),
            min_keep=mask_cfg.get("min_keep", 10),
            allow_overlap=mask_cfg.get("allow_overlap", False),
            fix_size_bug=mask_cfg.get("fix_size_bug", True),
            fix_place_bug=mask_cfg.get("fix_place_bug", True),
            decorrelate_rng=mask_cfg.get("decorrelate_rng", False),
            conditional_hw=mask_cfg.get("conditional_hw", False),
            alternating_orientation=mask_cfg.get("alternating_orientation", False),
            log_uniform_aspect_ratio=mask_cfg.get("log_uniform_aspect_ratio", False),
            truncation_method=mask_cfg.get("truncation_method", "last"),
            world_size=1,
            rank=0,
            seed=seed,
        )
    elif strategy == "random":
        from src.masks.random import MaskCollator

        collator = MaskCollator(
            input_size=(crop_size, crop_size),
            patch_size=patch_size,
            ratio=mask_cfg["mask_out_ratio"],
            world_size=1,
            rank=0,
            seed=seed,
        )
    elif strategy == "inverseblock":
        from src.masks.inverseblock import MaskCollator

        collator = MaskCollator(
            input_size=(crop_size, crop_size),
            patch_size=patch_size,
            block_size=mask_cfg.get("block_size", 3),
            mask_ratio=mask_cfg.get("mask_ratio", 0.8),
            mask_prob_adjust=mask_cfg.get("mask_prob_adjust", 0.07),
            num_masks=mask_cfg.get("num_masks", 1),
            world_size=1,
            rank=0,
            seed=seed,
        )
    elif strategy == "colornoise":
        from src.masks.colornoise import MaskCollator

        collator = MaskCollator(
            color=mask_cfg.get("noise_color", "green"),
            ratio=mask_cfg["mask_out_ratio"],
            input_size=(crop_size, crop_size),
            patch_size=patch_size,
            noise_data_path=mask_cfg.get("noise_data_path"),
            world_size=1,
            rank=0,
            seed=seed,
        )
    elif strategy == "cyclic":
        from src.masks.cyclic import MaskCollator

        collator = MaskCollator(
            input_size=(crop_size, crop_size),
            patch_size=patch_size,
            mask_ratio=mask_cfg.get("mask_ratio", (0.7, 0.8)),
            aspect_ratio=mask_cfg.get("aspect_ratio", (0.5, 2.0)),
            log_uniform_aspect_ratio=mask_cfg.get("log_uniform_aspect_ratio", True),
            use_inverse_block=mask_cfg.get("use_inverse_block", True),
            roll=mask_cfg.get("roll", True),
            world_size=1,
            rank=0,
            seed=seed,
        )
    elif strategy == "vjepa":
        from src.masks.vjepa import MaskCollator

        collator = MaskCollator(
            input_size=(crop_size, crop_size),
            patch_size=patch_size,
            num_blocks=mask_cfg.get("num_blocks", 10),
            spatial_scale=mask_cfg.get("spatial_scale", (0.15, 0.15)),
            aspect_ratio=mask_cfg.get("aspect_ratio", (0.75, 1.5)),
            max_keep=mask_cfg.get("max_keep", None),
            world_size=1,
            rank=0,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown mask strategy: {strategy}")

    return collator, crop_size, patch_size


def compute_mask_rate_stats(
    collator,
    input_size=224,
    patch_size=16,
    n_batches=10000,
    batch_size=256,
):
    """Compute per-batch means of seen rate, target rate, and adjacency stats.

    Adjacency stats measure how many target (predicted) patches border a
    seen (encoder-visible) patch. Two variants are reported:

    - **cardinal**: target patch shares an edge (up/down/left/right) with a
      seen patch.
    - **diag_only**: target patch shares only a corner (diagonal) with a seen
      patch (i.e. *not* cardinally adjacent).

    For each, counts and fractions are computed relative to both non-unique
    target patches (sum of per-mask lengths, matching ``target_rate``) and
    unique target patches (distinct grid positions across all pred masks).

    ``target_rate`` is the non-unique sum of mask lengths divided by the
    total number of tokens.  ``target_rate_unique`` is the fraction of
    distinct token positions that appear in at least one pred mask.

    Per-sample statistics are averaged within each batch, and the per-batch
    means are returned for downstream aggregation.

    Parameters
    ----------
    collator : MaskCollator
        A pre-built mask collator instance.
    input_size : int
        Spatial size of the input image.
    patch_size : int
        Patch size for the ViT.
    n_batches : int
        Number of batches to sample.
    batch_size : int
        Number of samples per batch.

    Returns
    -------
    batch_stats : list of dict
        Length-``n_batches`` list; each dict maps stat key to the batch mean.
    """
    H = W = input_size // patch_size
    tok_len = H * W
    batch = [torch.zeros(3, 1, 1) for _ in range(batch_size)]

    batch_stats = []

    for _i in range(n_batches):
        _, masks_enc, masks_pred = collator(batch)
        # B may differ from batch_size when collator repeats samples (e.g.
        # inverseblock with num_masks > 1 returns B * num_masks rows).
        B = masks_enc[0].shape[0]

        # -- Non-unique target rate (sum of mask lengths / tok_len) --
        pred_len_total = sum(m.shape[1] for m in masks_pred)
        target_rate_val = pred_len_total / tok_len

        # -- Build seen grid (B, H, W) via unique scatter --
        seen_flat = torch.zeros(B, tok_len, dtype=torch.bool)
        for enc_mask in masks_enc:
            seen_flat.scatter_(1, enc_mask.long(), True)
        seen_2d = seen_flat.view(B, H, W)
        seen_rate = seen_flat.sum(dim=1).float() / tok_len  # (B,)

        # -- Build unique target grid (B, H, W) --
        target_flat = torch.zeros(B, tok_len, dtype=torch.bool)
        for pred_mask in masks_pred:
            target_flat.scatter_(1, pred_mask.long(), True)
        target_2d = target_flat.view(B, H, W)

        n_target_uniq = target_flat.sum(dim=1).float()  # (B,)
        target_rate_unique = n_target_uniq / tok_len  # (B,)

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

        # -- Per-sample values --
        vals = {
            "seen_rate": seen_rate,
            "target_rate": torch.full((B,), target_rate_val),
            "target_rate_unique": target_rate_unique,
            "n_cardinal": n_cardinal_nu,
            "frac_cardinal": frac_cardinal_nu,
            "frac_cardinal_uniq": frac_cardinal_uniq,
            "n_diag_only": n_diag_only_nu,
            "frac_diag_only": frac_diag_only_nu,
            "frac_diag_only_uniq": frac_diag_only_uniq,
            "n_target_uniq": n_target_uniq,
        }

        # Store per-batch means
        batch_stats.append({k: vals[k].mean().item() for k in STAT_KEYS})

    return batch_stats


def summarize_batch_stats(batch_stats):
    """Compute mean, std, min, max from per-batch means.

    Parameters
    ----------
    batch_stats : list of dict
        Per-batch means from ``compute_mask_rate_stats``.

    Returns
    -------
    dict
        Mapping from stat key to ``(mean, std, min, max)`` tuple.
    """
    results = {}
    for k in STAT_KEYS:
        values = np.array([b[k] for b in batch_stats])
        results[k] = (
            float(values.mean()),
            float(values.std(ddof=0)),
            float(values.min()),
            float(values.max()),
        )
    return results


def fmt_stat(mean, std, vmin=None, vmax=None):
    """Format a stat tuple."""
    if vmin is not None:
        return f"({mean:.6f}, {std:.6f}, {vmin:.6f}, {vmax:.6f})"
    return f"({mean:.6f}, {std:.6f})"


def write_results(results, output_path, config_path, n_batches, batch_size):
    """Write summary results to a text file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write("# Mask rate statistics\n")
        f.write(f"# Config: {config_path}\n")
        f.write(f"# Settings: n_batches={n_batches}, batch_size={batch_size}\n")
        f.write(f"# N_samples={n_batches * batch_size}\n")
        f.write("#\n")
        f.write("# Each line: key = (mean, std, min, max)\n")
        f.write("\n")
        for k in STAT_KEYS:
            mean, std, vmin, vmax = results[k]
            f.write(f"{k} = {fmt_stat(mean, std, vmin, vmax)}\n")


def write_csv(batch_stats, csv_path, config_path, n_batches, batch_size):
    """Write per-batch means to a CSV file."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["batch"] + STAT_KEYS)
        writer.writeheader()
        for i, row in enumerate(batch_stats):
            writer.writerow({"batch": i, **row})


def main():
    parser = argparse.ArgumentParser(description="Compute mask rate statistics from a YAML config file.")
    parser.add_argument(
        "config",
        type=str,
        help="Path to a YAML config file (e.g. configs/pretrain/.../foo.yaml)",
    )
    parser.add_argument("--n-batches", type=int, default=10000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=None,
        help="Directory for output text files (default: mask_stats/n{n_batches}/)",
    )
    args = parser.parse_args()

    if args.output_dir is None:
        args.output_dir = os.path.join("mask_stats", f"n{args.n_batches}")

    config_path = args.config
    if not os.path.isfile(config_path):
        print(f"Error: config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    config_basename = os.path.splitext(os.path.basename(config_path))[0]
    output_path = os.path.join(args.output_dir, f"{config_basename}.txt")
    csv_path = os.path.join(args.output_dir, f"{config_basename}.csv")

    strategy = config["mask"].get("strategy", "multiblock")
    print(f"Config: {config_path}")
    print(f"Strategy: {strategy}")
    print(f"Settings: n_batches={args.n_batches}, batch_size={args.batch_size}")
    print(f"Output: {output_path}")
    print()

    collator, crop_size, patch_size = make_collator_from_config(config)

    t0 = time.time()
    batch_stats = compute_mask_rate_stats(
        collator,
        input_size=crop_size,
        patch_size=patch_size,
        n_batches=args.n_batches,
        batch_size=args.batch_size,
    )
    elapsed = time.time() - t0

    results = summarize_batch_stats(batch_stats)

    # Print summary
    print(f"  seen_rate      = {fmt_stat(*results['seen_rate'])}")
    print(f"  target_rate    = {fmt_stat(*results['target_rate'])}")
    print(f"  target_rate_uq = {fmt_stat(*results['target_rate_unique'])}")
    print(f"  n_target_uniq  = {fmt_stat(*results['n_target_uniq'])}")
    print(
        f"  adj_cardinal:  n={fmt_stat(*results['n_cardinal'])}"
        f"  frac={fmt_stat(*results['frac_cardinal'])}"
        f"  frac_uniq={fmt_stat(*results['frac_cardinal_uniq'])}"
    )
    print(
        f"  adj_diag_only: n={fmt_stat(*results['n_diag_only'])}"
        f"  frac={fmt_stat(*results['frac_diag_only'])}"
        f"  frac_uniq={fmt_stat(*results['frac_diag_only_uniq'])}"
    )
    print(f"  [{elapsed:.1f}s]")

    write_results(results, output_path, config_path, args.n_batches, args.batch_size)
    write_csv(batch_stats, csv_path, config_path, args.n_batches, args.batch_size)
    print(f"\nSaved to {output_path}")
    print(f"Saved to {csv_path}")


if __name__ == "__main__":
    main()
