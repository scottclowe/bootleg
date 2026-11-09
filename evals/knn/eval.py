"""
Standalone kNN evaluation on full ImageNet-1k train/val sets.

Extracts pre-norm features from the encoder, applies multiple pooling
strategies (CLS token, patch average), and runs kNN classification at
several k values.

Follows the feature-extraction-only eval pattern (like OOD detection):
no probe classifiers, just encoder -> features -> kNN.

Per-(layer, pool) classification results are checkpointed so a SLURM
preemption can resume without re-running already-completed kNN units.
Features themselves are NOT checkpointed — for all-blocks extraction
the cached feature set runs to tens of GB, so re-extracting on resume
is the better trade-off. Pre-empt is triggered via
``check_time_and_requeue`` after each (layer, pool) classify unit.

Adaptive layer grouping: when ``target_layers`` spans many layers
(e.g. ``"all"`` for ViT-L gives 26 layers × ~5 GB each), holding all
features at once would OOM the per-rank CPU RAM budget. Instead, we
split layers into groups sized to fit available RAM and iterate Phase
1/2/3 per group: extract train/val features for the group, classify,
free, move on. The trade-off is repeated dataloader passes (one pair
of train+val passes per group). Groups are sized as large as RAM
allows, balancing dataloader cost against memory pressure.
"""

import os

try:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
except Exception:
    pass

try:
    from src.utils.diagnostics import bind_to_gpu_numa

    bind_to_gpu_numa()
except Exception:
    pass

import ctypes
import gc
import logging
import pprint
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from evals._common.helper import init_model
from evals._common.third_party import load_pretrained_model as load_third_party_model
from evals.ood_detection.feature_extraction import get_layer_names_for_model
from evals.scaffold import check_time_and_requeue
from src.datasets.image_dataset import make_image_dataloader
from src.knn import (
    _get_num_cls_tokens,
    extract_features,
    knn_classify,
    make_knn_eval_transform,
)
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import init_distributed

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)


def _infer_embed_dim(encoder):
    """Best-effort lookup of an encoder's embed dim from common attribute names."""
    inner = getattr(encoder, "model", None)
    for obj in (encoder, inner):
        if obj is None:
            continue
        for attr in ("embed_dim", "hidden_dim", "num_features", "feature_dim"):
            v = getattr(obj, attr, None)
            if isinstance(v, int) and v > 0:
                return v
    return None


def _expected_pool_names(encoder):
    """Pool names that ``_pool_features`` will produce for this encoder."""
    num_cls = _get_num_cls_tokens(encoder)
    if num_cls > 0:
        return ["patch_avg", "cls"]
    return ["patch_avg"]


def _slurm_mem_per_node_bytes():
    """Read SLURM_MEM_PER_NODE (in MB) and convert to bytes; ``None`` if unset."""
    v = os.environ.get("SLURM_MEM_PER_NODE")
    if v and v.isdigit() and int(v) > 0:
        return int(v) * 1024 * 1024
    return None


def _read_cgroup_value(filename_v2, filename_v1, treat_as_limit=True):
    """Read a cgroup file value (v2 path then v1 path).

    Walks ``/proc/self/cgroup`` to find this process's cgroup, then opens
    ``/sys/fs/cgroup<path>/<filename_v2>`` (unified) or
    ``/sys/fs/cgroup/memory<path>/<filename_v1>`` (v1). Returns the
    integer in the file, or ``None`` if missing/unreadable. When
    ``treat_as_limit=True`` the v2 sentinel value ``"max"`` (or any
    near-maxint) is treated as "no limit" and returns ``None``.
    """
    sentinel_no_limit = 1 << 60
    try:
        with open("/proc/self/cgroup") as f:
            cgroup_lines = f.readlines()
    except Exception:
        return None

    # cgroup v2 unified hierarchy: lines look like "0::/path"
    for line in cgroup_lines:
        parts = line.strip().split(":", 2)
        if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
            cgpath = parts[2].strip()
            path = "/sys/fs/cgroup" + cgpath + "/" + filename_v2
            try:
                with open(path) as f2:
                    raw = f2.read().strip()
                    if raw.isdigit():
                        n = int(raw)
                        if treat_as_limit and n >= sentinel_no_limit:
                            return None
                        return n
            except Exception:
                pass
            break  # v2 detected; don't fall through to v1

    # cgroup v1: lines like "N:memory:/path"
    for line in cgroup_lines:
        parts = line.strip().split(":", 2)
        if len(parts) == 3 and "memory" in parts[1].split(","):
            cgpath = parts[2].strip()
            path = "/sys/fs/cgroup/memory" + cgpath + "/" + filename_v1
            try:
                with open(path) as f2:
                    raw = f2.read().strip()
                    if raw.isdigit():
                        n = int(raw)
                        if treat_as_limit and n >= sentinel_no_limit:
                            return None
                        return n
            except Exception:
                pass
            break

    return None


def _cgroup_memory_limit_bytes():
    """Read this process's cgroup memory limit (v2 then v1).

    Inside a Slurm job (or Docker / k8s), the cgroup limit is the real
    ceiling — the node may have far more total RAM but the kernel will
    OOM-kill us at this number. ``None`` means no limit set or no cgroup.
    """
    return _read_cgroup_value("memory.max", "memory.limit_in_bytes", treat_as_limit=True)


def _cgroup_memory_current_bytes():
    """Read this process's cgroup current memory usage (v2 then v1).

    Reflects ALL memory accounted to the cgroup right now: anonymous
    pages, dataloader worker RSS, pinned buffers, and reclaimable page
    cache. ``(limit - current)`` is the actually-available headroom and
    is far more accurate than ``(limit - constant_overhead)`` because
    the unaccounted overhead (workers, pin buffer, page cache) is highly
    runtime-dependent.
    """
    return _read_cgroup_value("memory.current", "memory.usage_in_bytes", treat_as_limit=False)


def _process_rss_bytes():
    """Return the current process's resident set size in bytes (own RSS only)."""
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024  # kB → B
    except Exception:
        pass
    return None


def _malloc_trim():
    """Ask glibc to release free memory back to the OS.

    Python's ``gc.collect()`` only reclaims Python objects — glibc may
    keep the freed memory in its arenas for reuse, leaving RSS high
    even though no live tensors remain. ``malloc_trim(0)`` tells glibc
    to actually release. Best-effort; silently no-ops on platforms
    without glibc.
    """
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _log_memory_state(label, log=None):
    """Log RSS, cgroup current, and cgroup limit at a checkpoint in the run.

    Cheap to call (a few file reads) so we sprinkle this through the
    main loop to make memory pressure visible — when the next OOM
    happens the user can see exactly which phase blew up rather than
    inferring it from a kernel log line.
    """
    if log is None:
        log = logger
    rss = _process_rss_bytes()
    cg_cur = _cgroup_memory_current_bytes()
    cg_lim = _cgroup_memory_limit_bytes()
    slurm_lim = _slurm_mem_per_node_bytes()
    parts = []
    if rss is not None:
        parts.append(f"rss={rss / 1e9:.1f}")
    if cg_cur is not None:
        parts.append(f"cg.cur={cg_cur / 1e9:.1f}")
    limit = cg_lim if cg_lim is not None else slurm_lim
    if limit is not None:
        if cg_cur is not None:
            parts.append(f"cg.free={(limit - cg_cur) / 1e9:.1f}")
        parts.append(f"limit={limit / 1e9:.1f}")
    if parts:
        log.info(f"[mem:{label}] " + " ".join(parts) + " GB")


def _read_memory_budget_bytes():
    """Best-effort estimate of CPU RAM budget for this process, in bytes.

    Tries (in order):
      1. ``SLURM_MEM_PER_NODE`` — most reliable inside a Slurm allocation.
      2. cgroup memory limit — works in any cgroup-isolated environment.
      3. ``psutil.virtual_memory().available`` / ``/proc/meminfo`` —
         node-level free RAM, an *over*estimate inside Slurm but the
         only signal available outside one.

    Returns ``(bytes, source_str)`` or ``(None, None)``.
    """
    v = _slurm_mem_per_node_bytes()
    if v is not None:
        return v, "slurm"

    v = _cgroup_memory_limit_bytes()
    if v is not None:
        return v, "cgroup"

    try:
        import psutil

        return int(psutil.virtual_memory().available), "psutil"
    except Exception:
        pass
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024, "meminfo"  # kB -> B
    except Exception:
        pass
    return None, None


def _ranks_per_node():
    """Number of distributed ranks sharing this node's RAM (best-effort).

    Tries (in order):
      1. ``SLURM_NTASKS_PER_NODE`` / ``LOCAL_WORLD_SIZE`` — direct.
      2. ``SLURM_TASKS_PER_NODE`` — Slurm-provided list, may have form
         ``"8"`` or ``"8(x2),4"``; first count is the local rank's node.
      3. ``SLURM_NTASKS // SLURM_NNODES`` — uniform fallback.
      4. distributed world_size — single-node assumption.
      5. 1.
    """
    for var in ("SLURM_NTASKS_PER_NODE", "LOCAL_WORLD_SIZE"):
        v = os.environ.get(var)
        if v and v.isdigit() and int(v) > 0:
            return int(v)
    v = os.environ.get("SLURM_TASKS_PER_NODE")
    if v:
        first = v.split(",")[0].split("(")[0].strip()
        if first.isdigit() and int(first) > 0:
            return int(first)
    n_tasks = os.environ.get("SLURM_NTASKS")
    n_nodes = os.environ.get("SLURM_NNODES")
    if n_tasks and n_nodes and n_tasks.isdigit() and n_nodes.isdigit() and int(n_nodes) > 0:
        return max(1, int(n_tasks) // int(n_nodes))
    if dist.is_available() and dist.is_initialized():
        return max(1, dist.get_world_size())
    return 1


def _estimate_layer_groups(
    encoder,
    target_layers,
    train_size,
    val_size,
    override=None,
    safety_factor=0.5,
    fallback_overhead_bytes=48 * 1024**3,
    # Features are L2-normalised float32 (F.normalize runs in fp32 even under
    # bf16 autocast), so 4 bytes/element. The old value of 2 halved the
    # estimate, which OOM'd ViT-B all-blocks at 120 GB once CLS was pooled too.
    bytes_per_element=4,
    device=None,
):
    """Split ``target_layers`` into groups sized to fit per-rank CPU RAM.

    Each (layer, pool) feature tensor for the *full* train+val set is
    held in CPU memory simultaneously after ``concat_all_gather`` (which
    replicates the gathered tensor on every rank, so per-rank RAM equals
    the full feature-set size). Multiple ranks per node share the same
    physical RAM, so the per-rank budget is ``free_node / ranks_per_node``.

    The free budget comes from a runtime measurement: ``free_node =
    cgroup_limit - cgroup_current``. We read ``memory.current`` to see
    how much RAM the cgroup is *already* using (anonymous + pinned +
    page cache + dataloader workers + model + ...) and only count the
    actually-available headroom toward the feature budget. This is far
    more reliable than ``(limit - constant_overhead)`` because the
    overhead is highly runtime-dependent: e.g. the page cache for tar
    reads can occupy tens of GB on a node with no swap pressure, and
    DataLoader workers with ``num_workers=16`` can hold ~30 GB across
    their copy-on-write parent state.

    When ``cgroup.current`` is unreadable (no cgroup, or the path
    layout is unusual), we fall back to ``(limit - fallback_overhead)``
    using a large 32 GB conservative subtraction.

    On top of the free budget, ``safety_factor`` (default 0.5) accounts
    for transient peaks: the ``torch.cat`` peak inside
    ``extract_features`` (bounded to one layer/pool by the pop-as-we-go
    pattern in ``src/knn.py``) and the multi-rank all-gather peak. The
    pre-existing limit was 0.4 with a 16 GB constant overhead, which
    still OOM'd for ViT-B all-blocks at IN-1k inside a 120 GB
    allocation — the runtime measurement should fit much tighter.

    Re-call this function between groups with ``previous_n_per_group``
    to shrink subsequent groups if the first group's actual peak was
    larger than predicted.

    All ranks compute the same answer because we ``all_reduce(MIN)`` the
    free budget — without this, ranks could disagree on group sizes
    and call ``extract_features`` with different layer sets, deadlocking.
    """
    n_layers = len(target_layers)
    if n_layers == 0:
        return [], {"n_per_group": 0, "source": "empty"}

    if override is not None and int(override) > 0:
        n_per_group = min(int(override), n_layers)
        groups = [target_layers[i : i + n_per_group] for i in range(0, n_layers, n_per_group)]
        return groups, {"n_per_group": n_per_group, "source": "override"}

    embed_dim = _infer_embed_dim(encoder)
    if embed_dim is None:
        groups = [[layer] for layer in target_layers]
        return groups, {"n_per_group": 1, "source": "fallback (no embed_dim)"}

    n_pools = len(_expected_pool_names(encoder))
    bytes_per_layer = int((train_size + val_size) * embed_dim * n_pools * bytes_per_element)

    limit_bytes, limit_source = _read_memory_budget_bytes()
    cg_current = _cgroup_memory_current_bytes()

    # ``psutil`` and ``meminfo`` already report *available* RAM (post-usage),
    # so don't double-subtract ``cgroup.current`` from them. Only the hard
    # ceilings (Slurm allocation, cgroup memory.max) need the subtraction.
    has_hard_ceiling = limit_source in ("slurm", "cgroup")

    if limit_bytes is not None:
        if has_hard_ceiling:
            # Use ``max(cg.current, fallback_overhead)`` for the subtraction:
            # before dataloader workers spawn, ``cg.current`` is just the
            # parent process (~2-3 GB) and would over-promise. The static
            # fallback (~32 GB) covers expected worker + pin_buffer + page
            # cache headroom. Once workers are up (subsequent re-estimates),
            # ``cg.current`` is the larger and accurately reflects reality.
            already_used = cg_current if cg_current is not None else 0
            sub = max(already_used, fallback_overhead_bytes)
            free_node = max(0, limit_bytes - sub)
            free_source = f"{limit_source}-{'cur' if sub == already_used else 'static'}"
        else:
            free_node = limit_bytes  # already net-free (psutil/meminfo)
            free_source = limit_source
    else:
        free_node = None
        free_source = None

    if free_node is not None and dist.is_available() and dist.is_initialized():
        # Take the minimum across ranks so all agree on the budget.
        red_device = (
            device
            if device is not None
            else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        )
        t = torch.tensor([free_node], dtype=torch.long, device=red_device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        free_node = int(t.item())

    rpn = _ranks_per_node()
    if free_node is None or bytes_per_layer <= 0:
        n_per_group = n_layers
        free_per_rank = None
        budget_per_rank = None
    else:
        # Per-rank free budget = free_node / ranks_per_node, then apply
        # safety factor for transient peaks during torch.cat / all-gather.
        free_per_rank = free_node // max(1, rpn)
        budget_per_rank = int(safety_factor * free_per_rank)
        n_per_group = max(1, min(n_layers, budget_per_rank // bytes_per_layer))

    groups = [target_layers[i : i + n_per_group] for i in range(0, n_layers, n_per_group)]
    return groups, {
        "n_per_group": n_per_group,
        "bytes_per_layer": bytes_per_layer,
        "limit_bytes": limit_bytes,
        "cgroup_current_bytes": cg_current,
        "free_node_bytes": free_node,
        "free_per_rank_bytes": free_per_rank,
        "budget_per_rank_bytes": budget_per_rank,
        "fallback_overhead_bytes": fallback_overhead_bytes,
        "safety_factor": safety_factor,
        "ranks_per_node": rpn,
        "embed_dim": embed_dim,
        "n_pools": n_pools,
        "limit_source": limit_source,
        "budget_source": free_source,
        "source": "auto",
    }


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
):
    """
    Main entry point for standalone kNN evaluation.
    """
    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # Handle checkpoint overrides
    if third_party_checkpoint is not None:
        logger.info(f"Using third-party checkpoint: {third_party_checkpoint}")
        args_eval.setdefault("pretrain", {})
        args_eval["pretrain"]["folder"] = os.path.join(str(third_party_checkpoint), pretrained_checkpoint or "")
        args_eval["pretrain"]["checkpoint"] = pretrained_checkpoint or ""
    elif pretrained_checkpoint is not None:
        logger.info(f"Using pretrained checkpoint: {pretrained_checkpoint}")
        pretrain_folder, ckp_fname = os.path.split(pretrained_checkpoint)
        args_eval.setdefault("pretrain", {})
        args_eval["pretrain"]["folder"] = pretrain_folder
        args_eval["pretrain"]["checkpoint"] = ckp_fname

    # -- PRETRAIN
    args_pretrain = args_eval.setdefault("pretrain", {})
    checkpoint_key = args_pretrain["checkpoint_key"] = args_pretrain.get("checkpoint_key", "target_encoder")
    model_name = args_pretrain.get("model_name", None)
    patch_size = args_pretrain.get("patch_size", None)
    cls_tokens = args_pretrain.get("cls_tokens", None)
    reg_tokens = args_pretrain.get("reg_tokens", None)
    pretrain_folder = args_pretrain.get("folder", "")
    ckp_fname = args_pretrain.get("checkpoint", "")
    use_sdpa = args_pretrain["use_sdpa"] = args_pretrain.get("use_sdpa", True)
    pretrained_path = os.path.join(pretrain_folder, ckp_fname) if pretrain_folder and ckp_fname else None

    # -- DATA
    args_data = args_eval.setdefault("data", {})
    num_workers = args_data["num_workers"] = args_data.get("num_workers", 16)
    root_path = args_data["root_path"] = args_data.get("root_path", "~/datasets/")
    image_folder = args_data["image_folder"] = args_data.get("image_folder", "imagenet/")
    resolution = args_data["resolution"] = args_data.get("resolution", 224)
    normalization = args_data["normalization"] = args_data.get("normalization", None)

    # -- KNN CONFIG
    args_knn = args_eval.setdefault("knn", {})
    nb_knn = args_knn["nb_knn"] = args_knn.get("nb_knn", [1, 5, 10, 20, 50, 100, 200, 500])
    temperature = args_knn["temperature"] = args_knn.get("temperature", 0.07)
    # target_layers: list of encoder layer names to extract (e.g.
    # ["block5.out", "block11.out", "final"]) or a string sentinel
    # ("all", "quartiles", "final_only") that resolves at runtime against
    # the loaded encoder's depth — lets one config cover ViT-S/B/L/H without
    # per-arch duplication. Default ["final"] keeps backward compat with
    # single-layer kNN runs.
    target_layers_raw = args_knn.get("target_layers", ["final"])
    if isinstance(target_layers_raw, str):
        target_layers = args_knn["target_layers"] = target_layers_raw
    else:
        target_layers = args_knn["target_layers"] = list(target_layers_raw)
    # Optional manual override for adaptive layer-grouping. ``None`` (default)
    # means auto-size based on available CPU RAM. Set to a positive int to
    # force a fixed group size (e.g. 1 for one-layer-per-pass, len(target_layers)
    # for everything-at-once).
    layers_per_group_override = args_knn["layers_per_group"] = args_knn.get("layers_per_group", None)

    # -- OPTIMIZATION (batch size for feature extraction, AMP)
    args_opt = args_eval.setdefault("optimization", {})
    total_batch_size = args_opt["batch_size"] = args_opt.get("batch_size", 256)
    use_bfloat16 = args_opt["use_bfloat16"] = args_opt.get("use_bfloat16", True)

    # -- ENCODER OVERWRITE ARGS
    args_encoder = args_eval.setdefault("encoder", {})
    drop_path_rate = args_encoder["drop_path_rate"] = args_encoder.get("drop_path_rate", 0.0)

    # -- LOGGING
    args_logging = args_eval.setdefault("logging", {})
    eval_tag = args_logging["tag"] = args_logging.get("tag", args_eval.get("tag", None))
    use_wandb = args_logging["use_wandb"] = args_logging.get("use_wandb", False)
    keep_checkpoint = args_logging["keep_checkpoint"] = args_logging.get("keep_checkpoint", False)

    if eval_tag is None and args_eval.get("config_file") is not None:
        config_filename = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
        eval_tag = args_logging["tag"] = config_filename

    # Random seed
    global_seed = args_eval["seed"] = args_eval.get("seed", 0)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    # ----------------------------------------------------------------------- #

    try:
        mp.set_start_method("spawn")
    except Exception:
        pass

    if not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    world_size, rank = init_distributed()
    if world_size > 1 and not dist.is_initialized():
        raise RuntimeError(
            "DDP requested (world_size > 1) but torch.distributed is not initialized. "
            "Run with torchrun or set up distributed manually."
        )
    if total_batch_size % world_size != 0:
        raise ValueError(f"Total batch size {total_batch_size} must be divisible by world size {world_size}")
    batch_size = total_batch_size // world_size
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    if rank > 0:
        logger.setLevel(logging.WARNING)
        use_wandb = False

    # -- Initialize encoder. The kNN eval relies on the layer-name contract
    # ("final" => post-norm, "blockN.out" => pre-norm), so we never replace
    # the encoder's final norm with Identity — request "block{N-1}.out"
    # explicitly via target_layers when pre-norm features are wanted.
    if third_party_checkpoint is not None:
        encoder, pretraining_info = load_third_party_model(
            model_type=third_party_checkpoint,
            model_name=pretrained_checkpoint or ckp_fname,
            img_size=resolution,
            device=device,
            checkpoint_key=checkpoint_key,
        )
    else:
        encoder, pretraining_info = init_model(
            crop_size=resolution,
            device=device,
            pretrained=pretrained_path,
            model_name=model_name,
            patch_size=patch_size,
            cls_tokens=cls_tokens,
            reg_tokens=reg_tokens,
            drop_path_rate=drop_path_rate,
            checkpoint_key=checkpoint_key,
            use_sdpa=use_sdpa,
        )

    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    # Resolve target_layers sentinel against the loaded encoder's depth so a
    # single config (e.g. target_layers: "all") works for ViT-S/B/L/H.
    if isinstance(target_layers, str):
        resolved = get_layer_names_for_model(encoder, selection=target_layers)
        logger.info(f"Resolved target_layers={target_layers!r} -> {resolved}")
        target_layers = args_knn["target_layers"] = resolved

    # -- Create data loaders (full train and val sets, no subsetting)
    transform = make_knn_eval_transform(resolution, normalization)

    # Full IN-1k train set as gallery (training=True for train split, drop_last=False)
    # Shuffle in DistributedSampler doesn't matter since we gather all features.
    # ``copy_data=False``: the eval reads each image exactly once per group,
    # so the background copy of the ~140 GB tar to ``$SLURM_TMPDIR`` is
    # wasted work *and* counts against the cgroup (tmpfs allocation, or
    # page cache for the staged file), which has caused 275 GB allocations
    # to OOM during all-blocks ViT-L extraction.
    train_dataset, train_loader, _ = make_image_dataloader(
        dataset_name="ImageNet1k",
        transform=transform,
        batch_size=batch_size,
        num_workers=num_workers,
        world_size=world_size,
        rank=rank,
        root_path=root_path,
        image_folder=image_folder,
        training=True,
        drop_last=False,
        persistent_workers=False,
        copy_data=False,
    )
    train_size = len(train_dataset)
    logger.info(f"kNN gallery: {train_size} train samples")

    # Full IN-1k val set as query
    val_dataset, val_loader, _ = make_image_dataloader(
        dataset_name="ImageNet1k",
        transform=transform,
        batch_size=batch_size,
        num_workers=num_workers,
        world_size=world_size,
        rank=rank,
        root_path=root_path,
        image_folder=image_folder,
        training=False,
        drop_last=False,
        persistent_workers=False,
        copy_data=False,
    )
    val_size = len(val_dataset)
    logger.info(f"kNN query: {val_size} val samples")

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "knn/") if pretrain_folder else "knn/"
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    os.makedirs(folder, exist_ok=True)

    # -- Progress checkpoint for resume across SLURM requeues.
    # Saves only completed kNN results (per (layer, pool)) plus the wandb
    # run id. Features are NOT cached: with all-blocks extraction, the
    # combined train+val feature set runs into tens of GB, so re-extracting
    # on resume is the right trade-off.
    progress_pretrained_checkpoint = os.path.join(folder, "knn-checkpoint.pth.tar")
    resume_checkpoint = resume_preempt or args_eval.get("resume_checkpoint", False)
    saved_state = None
    if resume_checkpoint and os.path.exists(progress_pretrained_checkpoint):
        # Sanity-check size: a results-only checkpoint is at most a few MB.
        # Anything larger is a stale feature-laden checkpoint from before
        # we stopped caching features — refuse to load it (would consume
        # tens of GB of RAM) and start fresh.
        ckpt_size = os.path.getsize(progress_pretrained_checkpoint)
        if ckpt_size > 100 * 1024 * 1024:
            logger.warning(
                f"Progress checkpoint at {progress_pretrained_checkpoint} is "
                f"{ckpt_size / 1e9:.1f} GB — likely a stale feature-laden "
                "checkpoint from a prior code version. Ignoring it and "
                "starting fresh; delete the file to silence this warning."
            )
        else:
            logger.info(f"Loading progress checkpoint from {progress_pretrained_checkpoint}")
            saved_state = torch.load(progress_pretrained_checkpoint, map_location="cpu")
            # results is nested {layer: {pool: {...}}} so flatten for the log line.
            completed_units = sorted(
                f"{layer}/{pool}" for layer, pools in saved_state.get("results", {}).items() for pool in pools.keys()
            )
            logger.info(f"  Completed classify (layer, pool) units: {completed_units}")

    # Synchronize all ranks before wandb.init to prevent timeout issues.
    if dist.is_initialized():
        dist.barrier()

    # -- wandb
    wandb_run_id = None
    if use_wandb:
        import wandb

        pretrain_folder_name = os.path.basename(pretrain_folder.rstrip("/")) if pretrain_folder else ""
        ckp_stem = os.path.splitext(os.path.splitext(ckp_fname)[0])[0] if ckp_fname else ""
        pretrain_id = pretrain_folder_name
        if not pretrain_id:
            pretrain_id = ckp_stem
        elif ckp_stem and len(ckp_stem) > len(pretrain_id) and ckp_stem.startswith(pretrain_id):
            pretrain_id = ckp_stem
        if eval_tag and pretrain_id:
            wandb_run_name = f"{eval_tag}__{pretrain_id}"
        else:
            wandb_run_name = eval_tag or "knn"
        # Reuse wandb run ID from progress checkpoint if available (allows
        # resuming the same wandb run across different SLURM job IDs).
        wandb_run_id = saved_state.get("run_id", None) if saved_state else None
        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "knn", eval_tag] if eval_tag else ["eval", "knn"]
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            "dir": folder,
            "job_type": "knn",
            "tags": tags,
            "resume": "allow" if resume_checkpoint else "never",
            "settings": wandb.Settings(init_timeout=120),
        }
        wandb.init(**wandb_args)
        log_gpu_diagnostics()

    # ===================================================================== #
    # KNN EVALUATION
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting kNN evaluation")
    logger.info("=" * 60)

    # Restore phase state from checkpoint (or start fresh). Only "results"
    # are cached across requeues — features are re-extracted from scratch.
    results = saved_state.get("results", {}) if saved_state else {}
    durations = (saved_state.get("durations", None) if saved_state else None) or {
        "dataloader": 0.0,
        "encoder": 0.0,
        "classify": 0.0,
    }

    def save_progress(extra=None):
        if rank != 0:
            return
        state = {
            "results": results,
            "durations": durations,
            "run_id": wandb_run_id,
        }
        if extra:
            state.update(extra)
        safe_torch_save(state, progress_pretrained_checkpoint)
        logger.info(f"Progress checkpoint saved to {progress_pretrained_checkpoint}")

    # -- Plan adaptive layer grouping. Hold all layers' features at once
    # would OOM the per-rank CPU RAM budget for all-blocks ViT-L (~140 GB).
    # We split target_layers into groups sized so each group's combined
    # train+val feature dict fits in available RAM, then iterate Phase
    # 1/2/3 per group. Cost: one extra pair of dataloader passes per group.
    #
    # The plan is *re-estimated before every group* using the current
    # cgroup memory.current reading: this is the only signal that
    # accounts for the dataloader workers' RSS, pinned-memory buffers,
    # and tar page cache that have accumulated since the previous plan.
    # When the first group's actual overhead is larger than predicted,
    # the next group naturally shrinks and avoids OOM.
    expected_pools = _expected_pool_names(encoder)

    def _log_group_plan(group_info, layer_groups, label):
        if rank != 0:
            return
        bpl = group_info.get("bytes_per_layer")
        free_pr = group_info.get("free_per_rank_bytes")
        budget_pr = group_info.get("budget_per_rank_bytes")
        logger.info(
            f"Adaptive layer grouping ({label}): "
            f"{len(layer_groups)} group(s), "
            f"layers/group={group_info.get('n_per_group')}, "
            f"source={group_info.get('source')}"
        )
        if bpl is not None:
            logger.info(
                f"  per-layer footprint ~{bpl / 1e9:.2f} GB "
                f"(N={train_size + val_size}, D={group_info.get('embed_dim')}, "
                f"pools={group_info.get('n_pools')}, bf16)"
            )
        sf = group_info.get("safety_factor")
        cg_cur = group_info.get("cgroup_current_bytes")
        if budget_pr is not None and free_pr is not None:
            limit_b = group_info.get("limit_bytes") or 0
            cg_cur_str = f"cg.current={cg_cur / 1e9:.1f} GB, " if cg_cur is not None else ""
            logger.info(
                f"  per-rank feature budget ~{budget_pr / 1e9:.2f} GB "
                f"(limit={limit_b / 1e9:.1f} GB [{group_info.get('limit_source')}], "
                f"{cg_cur_str}"
                f"free/rank={free_pr / 1e9:.1f} GB, "
                f"ranks/node={group_info.get('ranks_per_node')}, "
                f"safety={int((sf or 0) * 100)}%, "
                f"budget_source={group_info.get('budget_source')})"
            )

    _log_memory_state("eval-start")

    remaining_layers = list(target_layers)
    completed_groups_layers = []  # for logging only
    group_idx = 0

    while remaining_layers:
        # Re-estimate before each group: the first call sees pre-extraction
        # memory pressure, subsequent calls see the post-cleanup steady state
        # (dataloader workers + page cache + lingering allocator cache).
        layer_groups, group_info = _estimate_layer_groups(
            encoder,
            remaining_layers,
            train_size,
            val_size,
            override=layers_per_group_override,
            device=device,
        )
        _log_group_plan(group_info, layer_groups, label=f"group {group_idx + 1}+")
        group = layer_groups[0]

        # Skip groups already fully complete in the resume checkpoint.
        # A (layer, pool) is "done" if it's recorded in ``results``;
        # a layer is "done" when all expected pool variants are present.
        all_done = all(layer in results and all(pool in results[layer] for pool in expected_pools) for layer in group)
        if all_done:
            logger.info(f"Group {group_idx + 1} ({group}): all (layer, pool) units already complete, skipping.")
            remaining_layers = remaining_layers[len(group) :]
            completed_groups_layers.append(group)
            group_idx += 1
            continue

        # -- Phase 1: extract train (gallery) features for this group.
        _log_memory_state(f"g{group_idx + 1}.pre-extract-train")
        logger.info(
            f"Group {group_idx + 1} Phase 1/3: extracting train features "
            f"({train_size} samples) from layers = {group}..."
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat16):
            train_features_dict, dur = extract_features(
                encoder, train_loader, device, total_size=train_size, target_layers=group
            )
        durations["dataloader"] += dur["dataloader"]
        durations["encoder"] += dur["encoder"]
        if dist.is_initialized():
            dist.barrier()
        _log_memory_state(f"g{group_idx + 1}.post-extract-train")

        # -- Phase 2: extract val (query) features for this group.
        logger.info(
            f"Group {group_idx + 1} Phase 2/3: extracting val features "
            f"({val_size} samples) from layers = {group}..."
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat16):
            val_features_dict, dur = extract_features(
                encoder, val_loader, device, total_size=val_size, target_layers=group
            )
        durations["dataloader"] += dur["dataloader"]
        durations["encoder"] += dur["encoder"]
        if dist.is_initialized():
            dist.barrier()
        _log_memory_state(f"g{group_idx + 1}.post-extract-val")

        # -- Phase 3: kNN classification per (layer, pool) for this group.
        layer_names = [layer for layer in group if layer in train_features_dict]
        missing_layers = sorted(set(group) - set(layer_names))
        if missing_layers:
            logger.warning(f"Layers not produced by extractor: {missing_layers}")
        logger.info(f"Group {group_idx + 1} Phase 3/3: classifying layers = {layer_names}")

        for layer_name in layer_names:
            train_pools = train_features_dict[layer_name]
            val_pools = val_features_dict[layer_name]
            pool_names = sorted(train_pools.keys())
            results.setdefault(layer_name, {})

            for pool_name in pool_names:
                if pool_name in results[layer_name]:
                    logger.info(f"  Skipping ({layer_name}, {pool_name}) — loaded from checkpoint")
                    # Free these tensors anyway since we won't use them.
                    del train_pools[pool_name]
                    del val_pools[pool_name]
                    continue
                t_phase = time.time()
                train_features, train_labels = train_pools[pool_name]
                test_features, test_labels = val_pools[pool_name]
                logger.info(
                    f"  [{layer_name}/{pool_name}]: train {tuple(train_features.shape)}, "
                    f"test {tuple(test_features.shape)}"
                )

                pool_results = knn_classify(
                    train_features=train_features,
                    train_labels=train_labels,
                    test_features=test_features,
                    test_labels=test_labels,
                    nb_knn=nb_knn,
                    T=temperature,
                    device=device,
                    chunk_size=batch_size,
                )
                # Best over all k values
                pool_results["best"] = {
                    "top1": max(m["top1"] for m in pool_results.values()),
                    "top5": max(m["top5"] for m in pool_results.values()),
                }
                results[layer_name][pool_name] = pool_results
                durations["classify"] += time.time() - t_phase

                if rank == 0:
                    for k, metrics in sorted((k, m) for k, m in pool_results.items() if k != "best"):
                        logger.info(
                            f"    [{layer_name}/{pool_name}] k={k:3d}: "
                            f"top1={metrics['top1']:.2f}%, top5={metrics['top5']:.2f}%"
                        )
                    best = pool_results["best"]
                    logger.info(
                        f"    [{layer_name}/{pool_name}] best: " f"top1={best['top1']:.2f}%, top5={best['top5']:.2f}%"
                    )

                # Free the consumed (layer, pool) tensors to bound peak RAM
                # while later layers still wait their turn.
                del train_pools[pool_name]
                del val_pools[pool_name]

                save_progress()
                if dist.is_initialized():
                    dist.barrier()
                if check_time_and_requeue(timeout, time.time() - t_phase, use_wandb, rank, logger):
                    return

        # Drop the group's feature dicts before extracting the next group,
        # so peak RAM is bounded by one group's footprint, not the running sum.
        del train_features_dict, val_features_dict
        gc.collect()
        # glibc keeps freed memory in arenas by default — explicitly trim
        # so the kernel sees the released pages and the next group's
        # cgroup.current re-estimate is accurate.
        _malloc_trim()
        _log_memory_state(f"g{group_idx + 1}.post-cleanup")

        remaining_layers = remaining_layers[len(group) :]
        completed_groups_layers.append(group)
        group_idx += 1

    durations["total"] = durations["dataloader"] + durations["encoder"] + durations["classify"]

    # -- Print summary
    if rank == 0:
        logger.info("=" * 80)
        logger.info("kNN Results Summary")
        logger.info("=" * 80)
        for layer_name, layer_results in results.items():
            for pool_name, pool_results in layer_results.items():
                for k, metrics in sorted((k, m) for k, m in pool_results.items() if k != "best"):
                    logger.info(
                        f"  {layer_name}/{pool_name} k={k}: "
                        f"top1={metrics['top1']:.2f}%, top5={metrics['top5']:.2f}%"
                    )
                best = pool_results["best"]
                logger.info(f"  {layer_name}/{pool_name} best: " f"top1={best['top1']:.2f}%, top5={best['top5']:.2f}%")

    # -- Write CSV results
    if rank == 0:
        csv_file = os.path.join(folder, "knn_results.csv")
        with open(csv_file, "w") as f:
            f.write("layer,pool,k,top1,top5\n")
            for layer_name, layer_results in results.items():
                for pool_name, pool_results in layer_results.items():
                    for k, metrics in sorted((k, m) for k, m in pool_results.items() if k != "best"):
                        f.write(f"{layer_name},{pool_name},{k}," f"{metrics['top1']:.4f},{metrics['top5']:.4f}\n")
                    best = pool_results["best"]
                    f.write(f"{layer_name},{pool_name},best,{best['top1']:.4f},{best['top5']:.4f}\n")
        logger.info(f"Results written to {csv_file}")

    # -- Log to wandb. Keys: kNN/{layer}/{pool}/{k_str}/{top1,top5}.
    if use_wandb:
        log_dict = {
            "kNN/duration": durations["total"],
            "kNN/duration/dataloader": durations["dataloader"],
            "kNN/duration/encoder": durations["encoder"],
            "kNN/duration/classify": durations["classify"],
        }
        for layer_name, layer_results in results.items():
            for pool_name, pool_results in layer_results.items():
                for k_val, metrics in pool_results.items():
                    k_str = f"k{k_val}" if isinstance(k_val, int) else k_val
                    log_dict[f"kNN/{layer_name}/{pool_name}/{k_str}/top1"] = metrics["top1"]
                    log_dict[f"kNN/{layer_name}/{pool_name}/{k_str}/top5"] = metrics["top5"]
        wandb.log(log_dict)
        wandb.finish()

    # -- Clean up progress checkpoint on successful completion
    if rank == 0 and os.path.exists(progress_pretrained_checkpoint):
        if keep_checkpoint:
            logger.info(f"Keeping progress checkpoint: {progress_pretrained_checkpoint}")
        else:
            os.remove(progress_pretrained_checkpoint)
            logger.info(f"Removed progress checkpoint: {progress_pretrained_checkpoint}")
