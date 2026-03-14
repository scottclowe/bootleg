"""GPU and node diagnostic utilities for wandb logging."""

import logging
import os
import socket
import subprocess

import torch

logger = logging.getLogger(__name__)


def log_gpu_diagnostics(device=None):
    """Log GPU properties, NCCL config, and node identity to wandb config.

    Call after wandb.init(). Logs GPU hardware info, NCCL environment variables,
    SLURM node identity, and nvidia-smi startup state to wandb config for
    post-hoc diagnosis of cluster slowdowns.

    Parameters
    ----------
    device : torch.device, optional
        The CUDA device to query. Defaults to cuda:0.

    Returns
    -------
    hostname : str
        The hostname of the current node (for use in per-step logging).
    """
    import wandb

    hostname = socket.gethostname()
    gpu_info = {"node/hostname": hostname}

    if device is None:
        device = torch.device("cuda:0")

    try:
        props = torch.cuda.get_device_properties(device)
        gpu_info.update(
            {
                "gpu/name": props.name,
                "gpu/total_memory_gb": round(props.total_memory / 1024**3, 2),
                "gpu/sm_count": props.multi_processor_count,
                "gpu/compute_capability": f"{props.major}.{props.minor}",
            }
        )
    except Exception as e:
        logger.warning("Failed to get CUDA device properties: %s", e)
    try:
        gpu_info["nccl/version"] = ".".join(str(x) for x in torch.cuda.nccl.version())
    except Exception:
        pass
    for nccl_key in [
        "NCCL_MIN_NCHANNELS",
        "NCCL_MAX_NCHANNELS",
        "NCCL_ALGO",
        "NCCL_BUFFSIZE",
        "NCCL_NET_GDR_LEVEL",
        "NCCL_DEBUG",
    ]:
        gpu_info[f"nccl/{nccl_key}"] = os.environ.get(nccl_key, "unset")
    gpu_info["node/slurm_nodelist"] = os.environ.get("SLURM_NODELIST", "")
    gpu_info["node/slurm_localid"] = os.environ.get("SLURM_LOCALID", "")
    gpu_info["node/slurm_job_id"] = os.environ.get("SLURM_JOB_ID", "")
    gpu_info["node/slurm_cluster"] = os.environ.get("SLURM_CLUSTER_NAME", "")
    try:
        smi = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=clocks.max.sm,clocks.max.mem,power.limit,temperature.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if smi.returncode == 0:
            gpu_info["gpu/nvidia_smi_startup"] = smi.stdout.strip()
    except Exception:
        pass
    # -- PCIe link info (detect link degradation)
    try:
        smi_pcie = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max",
                "--format=csv,noheader,nounits",
                f"--id={int(os.environ.get('SLURM_LOCALID', '0'))}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if smi_pcie.returncode == 0:
            vals = [v.strip() for v in smi_pcie.stdout.strip().split(",")]
            if len(vals) >= 4:
                gpu_info["gpu/pcie_gen"] = f"{vals[0]}/{vals[1]}"
                gpu_info["gpu/pcie_width"] = f"{vals[2]}/{vals[3]}"
    except Exception:
        pass
    # -- CPU frequency diagnostics (detect CPU throttling)
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") as f:
            gpu_info["cpu/startup_freq_mhz"] = int(f.read().strip()) / 1000
    except Exception:
        pass
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq") as f:
            gpu_info["cpu/max_freq_mhz"] = int(f.read().strip()) / 1000
    except Exception:
        pass
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as f:
            gpu_info["cpu/scaling_governor"] = f.read().strip()
    except Exception:
        pass
    logger.warning("GPU/node diagnostics: %s", gpu_info)
    wandb.config.update(gpu_info, allow_val_change=True)
    return hostname
