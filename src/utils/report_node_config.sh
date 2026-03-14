#!/bin/bash

echo "========================================================================"
echo "-------- Reporting SLURM configuration ---------------------------------"
date
echo ""
echo "SLURM_CLUSTER_NAME      = $SLURM_CLUSTER_NAME"        # Name of the cluster on which the job is executing.
echo "SLURM_JOB_QOS           = $SLURM_JOB_QOS"             # Quality Of Service (QOS) of the job allocation.
echo "SLURM_JOB_ID            = $SLURM_JOB_ID"              # The ID of the job allocation.
echo "SLURM_RESTART_COUNT     = $SLURM_RESTART_COUNT"       # The number of times the job has been restarted.
if [ "$SLURM_ARRAY_TASK_COUNT" != "" ]; then
    echo ""
    echo "SLURM_ARRAY_JOB_ID      = $SLURM_ARRAY_JOB_ID"        # Job array's master job ID number.
    echo "SLURM_ARRAY_TASK_COUNT  = $SLURM_ARRAY_TASK_COUNT"    # Total number of tasks in a job array.
    echo "SLURM_ARRAY_TASK_ID     = $SLURM_ARRAY_TASK_ID"       # Job array ID (index) number.
    echo "SLURM_ARRAY_TASK_MAX    = $SLURM_ARRAY_TASK_MAX"      # Job array's maximum ID (index) number.
    echo "SLURM_ARRAY_TASK_STEP   = $SLURM_ARRAY_TASK_STEP"     # Job array's index step size.
fi;
echo ""
echo "SLURM_JOB_NUM_NODES     = $SLURM_JOB_NUM_NODES"       # Total number of nodes in the job's resource allocation.
echo "SLURM_JOB_NODELIST      = $SLURM_JOB_NODELIST"        # List of nodes allocated to the job.
echo "SLURM_TASKS_PER_NODE    = $SLURM_TASKS_PER_NODE"      # Number of tasks to be initiated on each node.
echo "SLURM_NTASKS            = $SLURM_NTASKS"              # Number of tasks to spawn.
echo "SLURM_PROCID            = $SLURM_PROCID"              # The MPI rank (or relative process ID) of the current process
echo ""
echo "SLURM_GPUS_ON_NODE      = $SLURM_GPUS_ON_NODE"        # Number of allocated GPUs per node.
echo "SLURM_CPUS_ON_NODE      = $SLURM_CPUS_ON_NODE"        # Number of allocated CPUs per node.
echo "SLURM_CPUS_PER_GPU      = $SLURM_CPUS_PER_GPU"        # Number of CPUs requested per GPU. Only set if the --cpus-per-gpu option is specified.
echo "SLURM_MEM_PER_GPU       = $SLURM_MEM_PER_GPU"         # Memory per allocated GPU. Only set if the --mem-per-gpu option is specified.
echo ""
if [[ "$SLURM_TMPDIR" != "" ]];
then
    echo ""
    echo "SLURM_TMPDIR            = $SLURM_TMPDIR"
    echo ""
    echo "Contents of $SLURM_TMPDIR"
    ls -lh "$SLURM_TMPDIR"
    echo ""
fi;
# Print disk usage report, to catch errors due to lack of file space.
echo "------------------------------------"
echo "df -h:"
# Print header, then sort the rows alphabetically by mount point
df -h --output=target,pcent,size,used,avail,source | head -n 1
df -h --output=target,pcent,size,used,avail,source | tail -n +2 | sort -h
echo ""
echo "-------- Reporting environment configuration ---------------------------"
date
echo ""
echo "pwd:"
pwd
echo ""
echo "which python:"
which python
echo ""
echo "python version:"
python --version
echo ""
echo "which conda:"
which conda || echo "No conda"
echo ""
echo "conda info:"
conda info || echo "No conda"
echo ""
echo "which pip:"
which pip || echo "No pip"
echo ""
echo "which nvcc:"
which nvcc || echo "No nvcc"
echo ""
echo "nvcc version:"
nvcc --version || echo "No nvcc"
echo ""
echo "nvidia-smi:"
nvidia-smi || echo "No nvidia-smi"
echo ""
echo "nvidia-smi topo -m"
nvidia-smi topo -m || echo "No nvidia-smi"
echo ""
echo "nvidia-smi --query-gpu=index,name --format=csv"
nvidia-smi --query-gpu=index,name --format=csv || echo "No nvidia-smi"
echo ""
echo "nvidia-smi -q -d POWER,PERFORMANCE,CLOCK,ECC"
nvidia-smi -q -d POWER,PERFORMANCE,CLOCK,ECC || echo "No nvidia-smi"
echo ""
echo "nvidia-smi PCIe link and power:"
nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,power.draw,power.limit,clocks.current.sm,clocks.max.sm,clocks.current.memory,clocks.max.memory,clocks_event_reasons.active --format=csv 2>/dev/null || echo "No nvidia-smi or unsupported query"
echo ""
echo "numactl --show"
numactl --show || echo "No numactl"
echo ""
echo "-------- Reporting CPU frequency configuration --------------------------"
date
echo ""
echo "CPU frequency governor:"
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "N/A"
echo ""
echo "CPU frequency driver:"
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_driver 2>/dev/null || echo "N/A"
echo ""
echo "CPU frequency limits (kHz): min / cur / max"
CPU_MIN=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq 2>/dev/null || echo "N/A")
CPU_CUR=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq 2>/dev/null || echo "N/A")
CPU_MAX=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq 2>/dev/null || echo "N/A")
CPU_HW_MIN=$(cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_min_freq 2>/dev/null || echo "N/A")
CPU_HW_MAX=$(cat /sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq 2>/dev/null || echo "N/A")
echo "  scaling:  $CPU_MIN / $CPU_CUR / $CPU_MAX"
echo "  hw:       $CPU_HW_MIN / - / $CPU_HW_MAX"
echo ""
echo "Per-CPU current frequencies (kHz):"
paste /sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq 2>/dev/null \
    | tr '\t' '\n' | sort -n | uniq -c | sort -rn || echo "N/A"
echo ""
echo "Available governors:"
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_available_governors 2>/dev/null || echo "N/A"
echo ""
echo "cpupower frequency-info (cpu0):"
cpupower -c 0 frequency-info 2>/dev/null || echo "No cpupower"
echo ""
echo "torch info:"
python -c "import torch; print(f'pytorch={torch.__version__}, cuda={torch.cuda.is_available()}, gpus={torch.cuda.device_count()}')"
python -c "import torch; print(str(torch.ones(1, device=torch.device('cuda')))); print('able to use cuda')"
echo ""
echo "-------- Reporting NCCL configuration ----------------------------------"
echo ""
echo "NCCL_MIN_NCHANNELS      = $NCCL_MIN_NCHANNELS"
echo "NCCL_MAX_NCHANNELS      = $NCCL_MAX_NCHANNELS"
echo "NCCL_ALGO               = $NCCL_ALGO"
echo "NCCL_BUFFSIZE           = $NCCL_BUFFSIZE"
echo "NCCL_NET_GDR_LEVEL      = $NCCL_NET_GDR_LEVEL"
echo "NCCL_DEBUG              = $NCCL_DEBUG"
echo ""
echo "========================================================================"
echo ""
