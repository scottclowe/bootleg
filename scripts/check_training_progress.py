#!/usr/bin/env python3
"""
Check training progress across all checkpoint directories.

Finds all *-latest.pth.tar checkpoint files, reads the saved epoch and
total requested epochs from the embedded config, and reports progress.

Usage:
    python scripts/check_training_progress.py [ROOT_DIR]

ROOT_DIR defaults to the current working directory.
"""

import glob
import os
import re
import sys
from datetime import datetime

import torch


def sizeof_fmt(num):
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num) < 1024:
            return f"{num:.1f} {unit}"
        num /= 1024
    return f"{num:.1f} TB"


def get_mtime_str(path):
    """Return human-readable modification time of a file."""
    mtime = os.path.getmtime(path)
    return datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M")


def load_checkpoint_metadata(path):
    """Load only the metadata we need from a checkpoint file.

    Returns dict with epoch, total_epochs, loss, batch_size, world_size,
    or None if loading fails.
    """
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        return {"error": str(e)}

    result = {}
    result["epoch"] = ckpt.get("epoch")
    result["loss"] = ckpt.get("loss")
    result["batch_size"] = ckpt.get("batch_size")
    result["world_size"] = ckpt.get("world_size")

    config = ckpt.get("config", {})
    opt = config.get("optimization", {})
    result["total_epochs"] = opt.get("epochs")

    logging_cfg = config.get("logging", {})
    result["write_tag"] = logging_cfg.get("write_tag")

    return result


def find_latest_checkpoints(root):
    """Find all *-latest.pth.tar files under root, recursively."""
    pattern = os.path.join(root, "**", "*-latest.pth.tar")
    return sorted(glob.glob(pattern, recursive=True))


def find_epoch_checkpoints(directory, write_tag=None):
    """Find all epoch checkpoint files in a directory, return sorted epoch numbers."""
    if write_tag:
        pattern = os.path.join(directory, f"{write_tag}-ep*.pth.tar")
    else:
        pattern = os.path.join(directory, "*-ep*.pth.tar")
    epoch_files = glob.glob(pattern)
    epochs = []
    for f in epoch_files:
        m = re.search(r"-ep(\d+)\.pth\.tar$", f)
        if m:
            epochs.append(int(m.group(1)))
    return sorted(epochs)


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()
    root = os.path.abspath(root)

    print(f"Scanning for training checkpoints under: {root}")
    print()

    latest_files = find_latest_checkpoints(root)

    if not latest_files:
        print("No *-latest.pth.tar checkpoint files found.")
        return

    # Group by status
    completed = []
    in_progress = []
    errors = []

    for path in latest_files:
        relpath = os.path.relpath(path, root)
        directory = os.path.dirname(path)
        mtime = get_mtime_str(path)
        size = sizeof_fmt(os.path.getsize(path))

        meta = load_checkpoint_metadata(path)

        if "error" in meta:
            errors.append((relpath, mtime, size, meta["error"]))
            continue

        epoch = meta["epoch"]
        total = meta["total_epochs"]
        loss = meta["loss"]
        write_tag = meta["write_tag"]

        # Find periodic epoch checkpoints in same directory
        saved_epochs = find_epoch_checkpoints(directory, write_tag)

        entry = {
            "relpath": relpath,
            "dir": os.path.relpath(directory, root),
            "mtime": mtime,
            "size": size,
            "epoch": epoch,
            "total": total,
            "loss": loss,
            "saved_epochs": saved_epochs,
        }

        if total is not None and epoch is not None and epoch >= total:
            completed.append(entry)
        else:
            in_progress.append(entry)

    # Print in-progress / incomplete first (most useful)
    if in_progress:
        print(f"{'='*80}")
        print(f"  IN PROGRESS / INCOMPLETE ({len(in_progress)})")
        print(f"{'='*80}")
        print()
        for e in in_progress:
            epoch = e["epoch"]
            total = e["total"]
            if epoch is not None and total is not None and total > 0:
                pct = epoch / total * 100
                bar_len = 30
                filled = int(bar_len * epoch / total)
                bar = "#" * filled + "-" * (bar_len - filled)
                progress = f"{epoch}/{total} ({pct:.0f}%) [{bar}]"
            elif epoch is not None and total is not None:
                progress = f"{epoch}/{total}"
            elif epoch is not None:
                progress = f"{epoch}/? epochs"
            else:
                progress = "unknown"

            print(f"  {e['dir']}/")
            print(f"    Progress:  {progress}")
            if e["loss"] is not None:
                print(f"    Last loss: {e['loss']:.4f}")
            if e["saved_epochs"]:
                print(f"    Saved epochs: {e['saved_epochs']}")
            print(f"    Modified:  {e['mtime']}    Size: {e['size']}")
            print()

    # Print completed
    if completed:
        print(f"{'='*80}")
        print(f"  COMPLETED ({len(completed)})")
        print(f"{'='*80}")
        print()
        for e in completed:
            print(f"  {e['dir']}/")
            print(f"    Progress:  {e['epoch']}/{e['total']} (done)")
            if e["loss"] is not None:
                print(f"    Last loss: {e['loss']:.4f}")
            if e["saved_epochs"]:
                print(f"    Saved epochs: {e['saved_epochs']}")
            print(f"    Modified:  {e['mtime']}    Size: {e['size']}")
            print()

    # Print errors
    if errors:
        print(f"{'='*80}")
        print(f"  ERRORS ({len(errors)})")
        print(f"{'='*80}")
        print()
        for relpath, mtime, size, err in errors:
            print(f"  {relpath}")
            print(f"    Error: {err}")
            print(f"    Modified: {mtime}    Size: {size}")
            print()

    # Summary
    print(f"{'='*80}")
    print("SUMMARY")
    print(f"  Completed:   {len(completed)}")
    print(f"  In progress: {len(in_progress)}")
    if errors:
        print(f"  Errors:      {len(errors)}")
    print(f"  Total:       {len(latest_files)}")


if __name__ == "__main__":
    main()
