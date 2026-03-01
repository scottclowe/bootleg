#!/usr/bin/env python3
"""Look up SLURM jobs in slogs directories and print their eval/pretrain config and checkpoint info.

Given one or more job IDs, finds the corresponding submitit pickle files,
deserializes them, and prints the key information needed to relaunch the job.

Usage:
    python scripts/lookup_job.py 2300769
    python scripts/lookup_job.py 2300769 2300770 2300771
"""

import argparse
import os
import pickle
import re
import sys


class _FallbackUnpickler(pickle.Unpickler):
    """Unpickler that creates stub classes for missing modules (e.g. src.*, __main__.Trainer)."""

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ModuleNotFoundError, AttributeError):
            cls = type(name, (), {
                "__setstate__": lambda self, state: self.__dict__.update(state) if isinstance(state, dict) else None,
            })
            cls.__module__ = module
            cls.__qualname__ = name
            return cls


def find_job_dir(job_id, root):
    """Search all slogs* directories under root for job_<job_id>/."""
    for entry in sorted(os.listdir(root)):
        if not entry.startswith("slogs"):
            continue
        candidate = os.path.join(root, entry, f"job_{job_id}")
        if os.path.isdir(candidate):
            return candidate
    return None


def parse_sbatch_params(submission_sh_path):
    """Extract key SLURM parameters from the submission.sh file."""
    params = {}
    key_map = {
        "--partition": "partition",
        "--time": "time",
        "--nodes": "nodes",
        "--ntasks-per-node": "tasks_per_node",
        "--cpus-per-task": "cpus_per_task",
        "--gres": "gres",
        "--mem": "mem",
        "--mem-per-gpu": "mem_per_gpu",
        "--account": "account",
        "--qos": "qos",
        "--job-name": "job_name",
    }
    try:
        with open(submission_sh_path) as f:
            for line in f:
                line = line.strip()
                if not line.startswith("#SBATCH"):
                    continue
                # Parse #SBATCH --key=value or #SBATCH --key value
                m = re.match(r"#SBATCH\s+(\S+?)(?:=|\s+)(\S+)", line)
                if m:
                    key, value = m.group(1), m.group(2)
                    if key in key_map:
                        params[key_map[key]] = value
    except FileNotFoundError:
        pass
    return params


def lookup_job(job_id, root):
    """Look up a single job and return a dict of its info."""
    job_dir = find_job_dir(job_id, root)
    if job_dir is None:
        return {"job_id": job_id, "error": "Job directory not found in any slogs* directory"}

    slogs_dir = os.path.basename(os.path.dirname(job_dir))

    # Load the submitted pickle
    pkl_path = os.path.join(job_dir, f"{job_id}_submitted.pkl")
    if not os.path.exists(pkl_path):
        return {"job_id": job_id, "slogs_dir": slogs_dir, "error": "submitted.pkl not found"}

    try:
        with open(pkl_path, "rb") as f:
            obj = _FallbackUnpickler(f).load()
    except Exception as e:
        return {"job_id": job_id, "slogs_dir": slogs_dir, "error": f"Failed to load pickle: {e}"}

    trainer = obj.function
    info = {"job_id": job_id, "slogs_dir": slogs_dir}

    # Parse SLURM params from submission script
    submission_sh = os.path.join(job_dir, f"{job_id}_submission.sh")
    info["sbatch"] = parse_sbatch_params(submission_sh)

    # Detect whether this is a pretrain or eval job
    if hasattr(trainer, "eval_name"):
        # Eval job (from evals/main_distributed.py)
        info["job_type"] = "eval"
        info["eval_name"] = trainer.eval_name
        info["config_file"] = trainer.args_eval.get("config_file")
        info["pretrained_checkpoint"] = trainer.pretrained_checkpoint
        info["third_party_checkpoint"] = trainer.third_party_checkpoint

        # Extract pretrain folder/checkpoint from the eval config
        pretrain = trainer.args_eval.get("pretrain", {})
        info["pretrain_folder"] = pretrain.get("folder")
        info["pretrain_checkpoint"] = pretrain.get("checkpoint")

        # Check for probe_checkpoint (older jobs)
        if hasattr(trainer, "probe_checkpoint"):
            info["probe_checkpoint"] = trainer.probe_checkpoint

    elif hasattr(trainer, "fname"):
        # Pretrain job (from main_distributed.py)
        info["job_type"] = "pretrain"
        info["config_file"] = trainer.fname
        info["load_model"] = trainer.load_model
        info["fork_path"] = getattr(trainer, "fork_path", None)

    else:
        info["job_type"] = "unknown"
        info["attrs"] = [a for a in dir(trainer) if not a.startswith("_")]

    return info


def format_relaunch_cmd(info):
    """Generate a relaunch command from job info."""
    if "error" in info:
        return None

    sbatch = info.get("sbatch", {})
    parts = []

    if info["job_type"] == "eval":
        parts.append("python evals/main_distributed.py")
        # Find the original config YAML path
        config_file = info.get("config_file", "")
        # Try to find the actual YAML file
        config_yaml = _find_eval_config(config_file)
        parts.append(f"  --fname {config_yaml}")
        parts.append(f"  --folder {info['slogs_dir']}")

        # Use pretrained_checkpoint, falling back to probe_checkpoint (older jobs)
        checkpoint = info.get("pretrained_checkpoint") or info.get("probe_checkpoint")
        if checkpoint:
            parts.append(f"  --pretrained-checkpoint {checkpoint}")
        if info.get("third_party_checkpoint"):
            parts.append(f"  --third-party-checkpoint {info['third_party_checkpoint']}")

    elif info["job_type"] == "pretrain":
        parts.append("python main_distributed.py")
        parts.append(f"  --fname {info['config_file']}")
        parts.append(f"  --folder {info['slogs_dir']}")
        if info.get("load_model"):
            parts.append(f"  --resume-from {info['load_model']}")
        if info.get("fork_path"):
            parts.append(f"  --fork-from {info['fork_path']}")
    else:
        return None

    # Add SLURM parameters
    if sbatch.get("partition"):
        parts.append(f"  --partition {sbatch['partition']}")
    if sbatch.get("nodes"):
        parts.append(f"  --nodes {sbatch['nodes']}")
    if sbatch.get("tasks_per_node"):
        parts.append(f"  --tasks-per-node {sbatch['tasks_per_node']}")
    if sbatch.get("time"):
        parts.append(f"  --time {sbatch['time']}")
    if sbatch.get("cpus_per_task"):
        parts.append(f"  --cpus-per-task {sbatch['cpus_per_task']}")
    if sbatch.get("gres"):
        parts.append(f"  --gres {sbatch['gres']}")
    if sbatch.get("mem"):
        parts.append(f"  --mem {sbatch['mem']}")
    elif sbatch.get("mem_per_gpu"):
        parts.append(f"  --mem-per-gpu {sbatch['mem_per_gpu']}")
    if sbatch.get("account"):
        parts.append(f"  --account {sbatch['account']}")
    if sbatch.get("qos"):
        parts.append(f"  --qos {sbatch['qos']}")

    return " \\\n".join(parts)


def _find_eval_config(config_stem):
    """Try to find the YAML config file for an eval config stem."""
    # Search common eval config directories
    candidates = [
        f"configs/evals/{config_stem}.yaml",
        f"configs/{config_stem}.yaml",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    # If not found, return the stem with a note
    return f"configs/evals/{config_stem}.yaml"


def print_job_info(info):
    """Print formatted job info."""
    job_id = info["job_id"]
    print(f"{'=' * 72}")
    print(f"Job ID: {job_id}")

    if "error" in info:
        print(f"  ERROR: {info['error']}")
        return

    print(f"  Slogs dir:  {info['slogs_dir']}")
    print(f"  Job type:   {info['job_type']}")

    if info["job_type"] == "eval":
        print(f"  Eval name:  {info['eval_name']}")
        print(f"  Config:     {info.get('config_file')}")
        if info.get("pretrained_checkpoint"):
            print(f"  Checkpoint: {info['pretrained_checkpoint']}")
        if info.get("third_party_checkpoint"):
            print(f"  3rd-party:  {info['third_party_checkpoint']}")
        if info.get("pretrain_folder"):
            print(f"  Pretrain folder:     {info['pretrain_folder']}")
        if info.get("pretrain_checkpoint"):
            print(f"  Pretrain checkpoint: {info['pretrain_checkpoint']}")
        if info.get("probe_checkpoint"):
            print(f"  Probe checkpoint:    {info['probe_checkpoint']}")

    elif info["job_type"] == "pretrain":
        print(f"  Config:     {info['config_file']}")
        print(f"  Resuming:   {info.get('load_model')}")
        if info.get("fork_path"):
            print(f"  Fork from:  {info['fork_path']}")

    # Print SLURM params
    sbatch = info.get("sbatch", {})
    if sbatch:
        slurm_parts = []
        for key in ["partition", "nodes", "tasks_per_node", "time", "cpus_per_task", "gres", "mem", "mem_per_gpu", "account", "qos"]:
            if key in sbatch:
                slurm_parts.append(f"{key}={sbatch[key]}")
        if slurm_parts:
            print(f"  SLURM:      {', '.join(slurm_parts)}")

    # Print relaunch command
    cmd = format_relaunch_cmd(info)
    if cmd:
        print(f"\n  Relaunch command:")
        print(f"    {cmd}")


def main():
    parser = argparse.ArgumentParser(
        description="Look up SLURM jobs in slogs directories and print their config and checkpoint info."
    )
    parser.add_argument("job_ids", nargs="+", help="One or more SLURM job IDs to look up")
    parser.add_argument(
        "--root",
        default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        help="Root directory containing slogs* directories (default: repo root)",
    )
    parser.add_argument(
        "--cmd-only",
        action="store_true",
        help="Only print the relaunch commands, one per line",
    )
    args = parser.parse_args()

    for job_id in args.job_ids:
        info = lookup_job(job_id, args.root)
        if args.cmd_only:
            cmd = format_relaunch_cmd(info)
            if cmd:
                print(cmd)
                print()
            else:
                print(f"# Job {job_id}: {info.get('error', 'could not generate command')}", file=sys.stderr)
        else:
            print_job_info(info)
            print()


if __name__ == "__main__":
    main()
