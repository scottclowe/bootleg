#!/usr/bin/env python3
"""
Check training progress across all checkpoint directories.

Finds all *-latest.pth.tar checkpoint files, reads the saved epoch and
total requested epochs from the embedded config, and reports progress.

Usage:
    python scripts/check_training_progress.py [ROOT_DIR]
    python scripts/check_training_progress.py --type pretrain [ROOT_DIR]
    python scripts/check_training_progress.py --type eval [ROOT_DIR]

ROOT_DIR defaults to the current working directory.
"""

import argparse
import glob
import os
import platform
import re
import shutil
import subprocess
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
        ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    except Exception as e:
        return {"error": str(e)}

    result = {}
    result["epoch"] = ckpt.get("epoch")
    result["loss"] = ckpt.get("loss")
    result["batch_size"] = ckpt.get("batch_size")
    result["world_size"] = ckpt.get("world_size")

    config = ckpt.get("config", {})
    opt = config.get("optimization", {})
    result["total_epochs"] = opt.get("epochs") or opt.get("num_epochs")

    logging_cfg = config.get("logging", {})
    result["write_tag"] = logging_cfg.get("write_tag")

    result["is_eval"] = "eval_name" in config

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


def get_squeue_jobs():
    """Query squeue for the current user's jobs.

    Returns a dict mapping job_name -> list of {job_id, state, time, nodes, nodelist}.
    SLURM job names match the config filename (without extension), which is also
    the checkpoint directory basename (see main_distributed.py:165).
    Returns an empty dict if squeue is not available.
    """
    if not shutil.which("squeue"):
        return {}
    try:
        result = subprocess.run(
            ["squeue", "-u", os.environ.get("USER", ""), "-o", "%j|%i|%T|%M|%D|%R", "--noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return {}
    except (subprocess.TimeoutExpired, OSError):
        return {}

    jobs = {}
    for line in result.stdout.strip().splitlines():
        parts = line.strip().split("|", 5)
        if len(parts) < 6:
            continue
        name, job_id, state, elapsed, nodes, nodelist = parts
        jobs.setdefault(name, []).append(
            {
                "job_id": job_id,
                "state": state,
                "time": elapsed,
                "nodes": nodes,
                "nodelist": nodelist,
            }
        )
    return jobs


SLURM_STATE_PRIORITY = {
    "RUNNING": 0,
    "COMPLETING": 1,
    "CONFIGURING": 2,
    "PENDING": 3,
    "REQUEUED": 4,
    "SUSPENDED": 5,
}


def lookup_slurm_status(dir_basename, squeue_jobs):
    """Look up SLURM status for a checkpoint directory.

    The SLURM job name matches the config filename (= checkpoint dir basename).
    When multiple jobs match (e.g. same config queued with different resources),
    the status is determined by the highest-priority state (RUNNING > PENDING).
    Returns (status_str, details_list) where status_str is one of:
      "RUNNING", "PENDING", "NOT RUNNING", or None if squeue unavailable.
    """
    if squeue_jobs is None:
        return None, []

    matching = squeue_jobs.get(dir_basename, [])
    if not matching:
        return "NOT RUNNING", []
    # Pick the most important state: RUNNING > COMPLETING > PENDING > etc.
    best = min(matching, key=lambda j: SLURM_STATE_PRIORITY.get(j["state"], 99))
    return best["state"], matching


def get_cluster_name():
    """Detect the current cluster name from environment or hostname."""
    # CC_CLUSTER is set on DRAC clusters (available on login and compute nodes)
    cluster = os.environ.get("CC_CLUSTER")
    if cluster:
        return cluster
    # Fall back to hostname
    return platform.node()


def parse_args():
    parser = argparse.ArgumentParser(description="Check training progress across checkpoint directories.")
    parser.add_argument("root", nargs="?", default=os.getcwd(), help="Root directory to scan (default: cwd)")
    parser.add_argument(
        "--type",
        "-t",
        choices=["all", "pretrain", "eval"],
        default="all",
        help="Show only pretrain runs, only eval runs, or all (default: all)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    root = os.path.abspath(args.root)
    run_filter = args.type

    cluster = get_cluster_name()
    print(f"Cluster: {cluster}")
    print(f"Scanning for training checkpoints under: {root}")
    print()

    # Query SLURM for running/queued jobs
    squeue_jobs = get_squeue_jobs()
    has_squeue = bool(squeue_jobs) or shutil.which("squeue") is not None
    if has_squeue:
        total_jobs = sum(len(v) for v in squeue_jobs.values())
        print(f"SLURM: found {total_jobs} job(s) for current user")
    else:
        print("SLURM: squeue not available, skipping job status checks")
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

        # Filter by run type
        is_eval = meta["is_eval"]
        if run_filter == "pretrain" and is_eval:
            continue
        if run_filter == "eval" and not is_eval:
            continue

        epoch = meta["epoch"]
        total = meta["total_epochs"]
        loss = meta["loss"]
        write_tag = meta["write_tag"]

        # Find periodic epoch checkpoints in same directory
        saved_epochs = find_epoch_checkpoints(directory, write_tag)

        dir_rel = os.path.relpath(directory, root)
        dir_basename = os.path.basename(directory)

        # Look up SLURM job status
        slurm_status, slurm_jobs_list = lookup_slurm_status(dir_basename, squeue_jobs if has_squeue else None)

        entry = {
            "relpath": relpath,
            "dir": dir_rel,
            "dir_basename": dir_basename,
            "mtime": mtime,
            "size": size,
            "epoch": epoch,
            "total": total,
            "loss": loss,
            "saved_epochs": saved_epochs,
            "slurm_status": slurm_status,
            "slurm_jobs": slurm_jobs_list,
        }

        if total is not None and epoch is not None and epoch >= total:
            completed.append(entry)
        else:
            in_progress.append(entry)

    def format_progress(e):
        epoch = e["epoch"]
        total = e["total"]
        if epoch is not None and total is not None and total > 0:
            pct = epoch / total * 100
            bar_len = 30
            filled = int(bar_len * epoch / total)
            bar = "#" * filled + "-" * (bar_len - filled)
            return f"{epoch}/{total} ({pct:.0f}%) [{bar}]"
        elif epoch is not None and total is not None:
            return f"{epoch}/{total}"
        elif epoch is not None:
            return f"{epoch}/? epochs"
        return "unknown"

    def print_entry(e, status=None):
        print(f"  {e['dir']}/")
        if status:
            print(f"    Status:    {status} on {cluster}")
        print(f"    Progress:  {format_progress(e)}")
        if e["loss"] is not None:
            print(f"    Last loss: {e['loss']:.4f}")
        if e["saved_epochs"]:
            print(f"    Saved epochs: {e['saved_epochs']}")
        if e.get("slurm_jobs"):
            for job in e["slurm_jobs"]:
                j = job
                print(
                    f"    SLURM:     {j['state']} (job {j['job_id']}, {j['time']},"
                    f" {j['nodes']} node(s), {j['nodelist']})"
                )
        print(f"    Modified:  {e['mtime']}    Size: {e['size']}")
        print()

    # Sub-categorise incomplete checkpoints by SLURM status
    running = [e for e in in_progress if e["slurm_status"] in ("RUNNING", "COMPLETING", "CONFIGURING")]
    queued = [e for e in in_progress if e["slurm_status"] in ("PENDING", "REQUEUED", "SUSPENDED")]
    not_running = [e for e in in_progress if e["slurm_status"] == "NOT RUNNING"]
    other_slurm = [
        e
        for e in in_progress
        if e["slurm_status"] is not None and e not in running and e not in queued and e not in not_running
    ]
    not_running.extend(other_slurm)  # Treat unexpected states as not-running

    if has_squeue and (running or queued or not_running):
        if not_running:
            print(f"{'='*80}")
            print(f"  NOT RUNNING — incomplete and no SLURM job found ({len(not_running)})")
            print(f"{'='*80}")
            print()
            for e in not_running:
                print_entry(e, status="NOT RUNNING")

        if queued:
            print(f"{'='*80}")
            print(f"  QUEUED — waiting in SLURM queue ({len(queued)})")
            print(f"{'='*80}")
            print()
            for e in queued:
                print_entry(e, status="QUEUED")

        if running:
            print(f"{'='*80}")
            print(f"  RUNNING — active SLURM job ({len(running)})")
            print(f"{'='*80}")
            print()
            for e in running:
                print_entry(e, status="RUNNING")
    elif in_progress:
        print(f"{'='*80}")
        print(f"  IN PROGRESS / INCOMPLETE ({len(in_progress)})")
        print(f"{'='*80}")
        print()
        for e in in_progress:
            print_entry(e, status="INCOMPLETE")

    # Print completed
    if completed:
        print(f"{'='*80}")
        print(f"  COMPLETED ({len(completed)})")
        print(f"{'='*80}")
        print()
        for e in completed:
            print_entry(e, status="COMPLETED")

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
    print(f"  Completed:    {len(completed)}")
    if has_squeue and in_progress:
        print(f"  Running:      {len(running)}")
        print(f"  Queued:       {len(queued)}")
        print(f"  Not running:  {len(not_running)}")
    else:
        print(f"  Incomplete:   {len(in_progress)}")
    if errors:
        print(f"  Errors:       {len(errors)}")
    print(f"  Total:        {len(latest_files)}")


if __name__ == "__main__":
    main()
