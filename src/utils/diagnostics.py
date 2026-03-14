"""GPU and node diagnostic utilities for wandb logging."""

import logging
import os
import socket
import subprocess

import torch

logger = logging.getLogger(__name__)


def bind_to_gpu_numa():
    """Bind the current process to the NUMA node of its assigned GPU.

    On multi-socket machines, GPUs are physically attached to one NUMA node.
    If SLURM assigns CPU cores on a different NUMA node, every kernel launch
    and PCIe DMA crosses the inter-socket interconnect, causing ~3x slowdown
    on compute-bound workloads.

    Call early in each worker process, after CUDA_VISIBLE_DEVICES is set but
    before any CUDA operations.  Falls back silently if NUMA info or ctypes
    is unavailable.
    """
    try:
        import ctypes
        import ctypes.util

        gpu_id = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])

        # Get PCI bus ID for this GPU
        smi = subprocess.run(
            ["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader", f"--id={gpu_id}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if smi.returncode != 0:
            return
        pci_bus = smi.stdout.strip().lower().replace("0000:", "")

        # Read GPU's NUMA node from sysfs
        numa_path = f"/sys/bus/pci/devices/{pci_bus}/numa_node"
        with open(numa_path) as f:
            gpu_numa = int(f.read().strip())
        if gpu_numa < 0:
            return  # NUMA info not available

        # Check if we're already on the right NUMA node
        try:
            numactl = subprocess.run(
                ["numactl", "--show"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if numactl.returncode == 0:
                for line in numactl.stdout.splitlines():
                    if line.startswith("nodebind:"):
                        current_nodes = line.split(":", 1)[1].strip().split()
                        if current_nodes == [str(gpu_numa)]:
                            return  # already correctly bound
        except Exception:
            pass

        # Bind to GPU's NUMA node using libnuma
        libnuma_path = ctypes.util.find_library("numa")
        if not libnuma_path:
            return
        libnuma = ctypes.CDLL(libnuma_path)

        if libnuma.numa_available() < 0:
            return

        # numa_run_on_node binds the current thread; numa_set_preferred sets memory policy
        libnuma.numa_run_on_node(gpu_numa)
        libnuma.numa_set_preferred(gpu_numa)

        logging.getLogger(__name__).info("Bound process to NUMA node %d (GPU PCI bus %s)", gpu_numa, pci_bus)
    except Exception as e:
        logging.getLogger(__name__).debug("NUMA binding skipped: %s", e)


# Module-level state for pynvml initialization
_nvml_handle = None


def _get_nvml_handle():
    """Get or initialize the pynvml handle for the local GPU."""
    global _nvml_handle
    if _nvml_handle is not None:
        return _nvml_handle
    try:
        import pynvml

        pynvml.nvmlInit()
        _nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("SLURM_LOCALID", "0")))
    except Exception:
        _nvml_handle = None
    return _nvml_handle


def collect_hardware_metrics():
    """Collect GPU, CPU, and PCIe metrics for the current node.

    Returns a dict of metric_name -> value suitable for adding to a wandb
    log_dict.  Keys use short names (no wandb prefix) so the caller can
    prepend whatever prefix they need.

    Silently returns partial results if some metrics are unavailable.
    """
    metrics = {}

    # -- GPU metrics via pynvml (preferred, no subprocess overhead)
    handle = _get_nvml_handle()
    if handle is not None:
        import pynvml

        try:
            metrics["gpu/temperature"] = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            metrics["gpu/clock_sm_mhz"] = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
            metrics["gpu/power_w"] = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
            _util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            metrics["gpu/utilization_pct"] = _util.gpu
            metrics["gpu/clock_mem_mhz"] = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
        except Exception:
            pass
        # Clock throttle reasons
        try:
            metrics["gpu/throttle_reasons"] = pynvml.nvmlDeviceGetCurrentClocksEventReasons(handle)
        except AttributeError:
            try:
                metrics["gpu/throttle_reasons"] = pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle)
            except Exception:
                pass
        except Exception:
            pass
        # PCIe link
        try:
            metrics["gpu/pcie_gen"] = pynvml.nvmlDeviceGetCurrPcieLinkGeneration(handle)
            metrics["gpu/pcie_width"] = pynvml.nvmlDeviceGetCurrPcieLinkWidth(handle)
        except Exception:
            pass

    # -- Fallback: nvidia-smi subprocess (if pynvml failed entirely)
    if "gpu/temperature" not in metrics:
        try:
            _smi = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks.mem",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if _smi.returncode == 0:
                _vals = _smi.stdout.strip().split(", ")
                if len(_vals) >= 2:
                    metrics["gpu/temperature"] = int(_vals[0])
                    metrics["gpu/clock_sm_mhz"] = int(_vals[1])
                if len(_vals) >= 5:
                    metrics["gpu/power_w"] = float(_vals[2])
                    metrics["gpu/utilization_pct"] = int(_vals[3])
                    metrics["gpu/clock_mem_mhz"] = int(_vals[4])
        except Exception:
            pass

    # -- CPU frequency
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") as _f:
            metrics["cpu/freq_mhz"] = int(_f.read().strip()) / 1000
    except Exception:
        pass

    # -- CUDA memory
    try:
        metrics["gpu/memory_allocated_mb"] = torch.cuda.memory_allocated() / 1024**2
        metrics["gpu/memory_reserved_mb"] = torch.cuda.memory_reserved() / 1024**2
        metrics["gpu/max_memory_allocated_mb"] = torch.cuda.max_memory_allocated() / 1024**2
    except Exception:
        pass

    return metrics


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
    # -- BIOS/firmware versions (detect node-level hardware differences)
    for sysfs_key, config_key in [
        ("bios_version", "node/bios_version"),
        ("bios_date", "node/bios_date"),
        ("board_name", "node/board_name"),
        ("board_version", "node/board_version"),
        ("product_name", "node/product_name"),
    ]:
        try:
            with open(f"/sys/class/dmi/id/{sysfs_key}") as f:
                gpu_info[config_key] = f.read().strip()
        except Exception:
            pass
    try:
        smi_vbios = subprocess.run(
            ["nvidia-smi", "--query-gpu=vbios_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if smi_vbios.returncode == 0:
            gpu_info["gpu/vbios_version"] = smi_vbios.stdout.strip().replace("\n", "; ")
    except Exception:
        pass
    # -- CPU microcode/stepping (detect silicon revision differences)
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("stepping"):
                    gpu_info["cpu/stepping"] = int(line.split(":")[1].strip())
                elif line.startswith("microcode"):
                    gpu_info["cpu/microcode"] = line.split(":")[1].strip()
                if "cpu/stepping" in gpu_info and "cpu/microcode" in gpu_info:
                    break
    except Exception:
        pass
    # -- Memory config
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    gpu_info["node/mem_total_gb"] = round(int(line.split()[1]) / 1024**2, 1)
                    break
    except Exception:
        pass
    # -- GPU PCI bus and NUMA affinity (detect cross-NUMA GPU access)
    try:
        smi_pci = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=pci.bus_id",
                "--format=csv,noheader",
                f"--id={int(os.environ.get('SLURM_LOCALID', '0'))}",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if smi_pci.returncode == 0:
            pci_bus = smi_pci.stdout.strip()
            gpu_info["gpu/pci_bus"] = pci_bus
            # Read the NUMA node for this GPU from sysfs
            pci_addr = pci_bus.lower().replace("0000:", "")
            numa_path = f"/sys/bus/pci/devices/{pci_addr}/numa_node"
            try:
                with open(numa_path) as f:
                    gpu_info["gpu/numa_node"] = int(f.read().strip())
            except Exception:
                pass
    except Exception:
        pass
    try:
        cpu_affinity = os.sched_getaffinity(0)
        gpu_info["process/cpu_cores"] = f"{min(cpu_affinity)}-{max(cpu_affinity)}"
        gpu_info["process/n_cpu_cores"] = len(cpu_affinity)
    except Exception:
        pass
    try:
        numactl = subprocess.run(
            ["numactl", "--show"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if numactl.returncode == 0:
            for line in numactl.stdout.splitlines():
                if line.startswith("nodebind:"):
                    gpu_info["process/numa_nodes"] = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass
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
