#!/usr/bin/env python3
"""Update wandb config lr values for existing fine-tuning runs.

Converts base learning rate convention from bs/1024 to bs/256 by dividing
lr_ref, lr_start, and lr_final values by 4.

Only updates runs that have not already been converted (checks for a
sentinel key `lr_base_bs` in the config).

Usage:
    python scripts/update_wandb_ft_lr.py [--dry-run] [--entity ENTITY] [--project PROJECT]
"""

import argparse

import wandb

LR_KEYS = ["lr_ref", "lr_start", "lr_final", "ref_lr", "start_lr", "final_lr", "lr"]
OLD_BASE_BS = 1024
NEW_BASE_BS = 256


def update_run(run, dry_run=False):
    """Update lr config values for a single run. Returns True if updated."""
    config = run.config

    # Skip if already converted
    old_base_bs = config.get("lr_base_bs", OLD_BASE_BS)
    if old_base_bs == NEW_BASE_BS:
        return False

    scale_factor = NEW_BASE_BS / old_base_bs  # 0.25

    # Find classifiers in config
    classifiers = config.get("classifiers")
    if not classifiers:
        return False

    # Check if any lr values need updating
    changed = False
    for clf in classifiers:
        for key in LR_KEYS:
            if key in clf and clf[key] != 0.0:
                old_val = clf[key]
                new_val = old_val * scale_factor
                clf[key] = new_val
                print(f"  {key}: {old_val} -> {new_val}")
                changed = True

    if not changed:
        # All lr values are 0.0, just set the sentinel
        pass

    if dry_run:
        print("  [DRY RUN] Would update config")
        return True

    config["lr_base_bs"] = NEW_BASE_BS
    run.config = config
    run.update()
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Print changes without applying them")
    parser.add_argument("--entity", default=None, help="wandb entity (default: your default entity)")
    parser.add_argument("--project", default="bootleg", help="wandb project name")
    args = parser.parse_args()

    api = wandb.Api()
    entity = args.entity or api.default_entity

    runs = api.runs(
        f"{entity}/{args.project}",
        filters={"jobType": "finetune"},
    )

    print(f"Found {len(runs)} fine-tuning runs in {entity}/{args.project}")

    updated = 0
    skipped = 0
    for run in runs:
        print(f"\n{run.name} ({run.id}) [{run.state}]")

        if run.config.get("lr_base_bs") == NEW_BASE_BS:
            print("  Already converted, skipping")
            skipped += 1
            continue

        if update_run(run, dry_run=args.dry_run):
            updated += 1
        else:
            print("  No classifiers config found, skipping")
            skipped += 1

    action = "Would update" if args.dry_run else "Updated"
    print(f"\n{action} {updated} runs, skipped {skipped}")


if __name__ == "__main__":
    main()
