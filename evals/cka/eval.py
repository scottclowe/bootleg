"""
Representation similarity evaluation: linear CKA + RSA jointly.

Computes both a linear CKA matrix and a Spearman-of-RDMs RSA matrix between
representations from different layers of one or two encoders. Both are
basis-invariant on each side, so cross-architecture / cross-method
comparisons work without alignment. Reporting both is the standard
practice (e.g. Kornblith et al. 2019) since CKA and RSA disagree for some
network pairs — CKA captures second-order kernel structure, RSA captures
the rank order of pairwise distances.

Single-model mode (default): pass `pretrain` only. Results are square
symmetric layer-vs-layer matrices from one encoder, useful for
understanding how hidden self-distillation (Bootleg) reshapes the
representation geometry compared to I-JEPA or MAE.

Cross-model mode: also pass `pretrain_b` (and optionally
`cka.target_layers_b`) in the YAML. Results are (len(target_layers),
len(target_layers_b)) matrices; the symmetry shortcut is disabled and the
diagonal-=-1 sanity check is skipped.

Layer extraction uses each encoder's `forward_layers` (in-house ViT and
third-party wrappers in `evals/_common/` both expose it), so any
combination of in-house / timm / torchvision encoders works.
"""

import json
import logging
import os
import pprint
import random
import time

import numpy as np
import torch
import torch.multiprocessing as mp
import torchvision.transforms as transforms

from evals._common.alignment import compute_rdm, linear_cka, rsa_from_rdms
from evals._common.helper import init_model
from evals._common.third_party import load_pretrained_model as load_third_party_model
from src.datasets.image_dataset import make_image_dataloader
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import init_distributed
from src.utils.standardization import apply_standardization

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)

DEFAULT_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def _load_encoder(args_pretrain, third_party_override, device, resolution):
    """Build an encoder from a `pretrain` config block.

    Returns
    -------
    encoder : nn.Module
    info : dict (pretraining_info from the loader)
    num_prefix_tokens : int
    model_name, patch_size : str, int (resolved from checkpoint config if needed)
    pretrain_folder : str (used for output paths and run identifier)
    third_party_kind : str or None (e.g. "dinov2", "supervised", or None for in-house)
    """
    third_party_kind = third_party_override or args_pretrain.get("third_party")
    checkpoint_key = args_pretrain.get("checkpoint_key", "target_encoder")
    pretrain_folder = args_pretrain.get("folder", "")
    ckp_fname = args_pretrain.get("checkpoint", "")
    use_sdpa = args_pretrain.get("use_sdpa", True)
    model_name = args_pretrain.get("model_name", None)
    patch_size = args_pretrain.get("patch_size", None)
    cls_tokens = args_pretrain.get("cls_tokens", None)
    reg_tokens = args_pretrain.get("reg_tokens", None)

    if third_party_kind is not None:
        if str(third_party_kind).lower() == "supervised":
            from evals._common.supervised import (
                load_pretrained_model as load_supervised_model,
            )

            encoder, info = load_supervised_model(
                model_name=ckp_fname or "vit_base_patch16_224.augreg_in21k_ft_in1k",
                img_size=resolution,
                drop_path=0.0,
                device=device,
            )
        else:
            encoder, info = load_third_party_model(
                model_type=third_party_kind,
                model_name=ckp_fname,
                img_size=resolution,
                device=device,
                checkpoint_key=checkpoint_key,
            )
    else:
        pretrained_path = os.path.join(pretrain_folder, ckp_fname) if pretrain_folder and ckp_fname else None
        encoder, info = init_model(
            crop_size=resolution,
            device=device,
            pretrained=pretrained_path,
            model_name=model_name,
            patch_size=patch_size,
            cls_tokens=cls_tokens,
            reg_tokens=reg_tokens,
            checkpoint_key=checkpoint_key,
            use_sdpa=use_sdpa,
        )

    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    cfg = (info or {}).get("config", {}) if isinstance(info, dict) else {}
    if model_name is None:
        model_name = cfg.get("meta", {}).get("model_name", model_name)
    if patch_size is None:
        patch_size = cfg.get("mask", {}).get("patch_size", patch_size)
    if cls_tokens is None:
        cls_tokens = cfg.get("meta", {}).get("cls_tokens", 0) or 0
    if reg_tokens is None:
        reg_tokens = cfg.get("meta", {}).get("reg_tokens", 0) or 0
    num_prefix_tokens = (cls_tokens or 0) + (reg_tokens or 0)

    return encoder, info, num_prefix_tokens, model_name, patch_size, pretrain_folder, third_party_kind


def _run_identifier(pretrain_folder, third_party_kind, ckp_fname):
    """Short identifier for use in wandb run names."""
    if third_party_kind is not None:
        base = ckp_fname or pretrain_folder or str(third_party_kind)
    else:
        base = pretrain_folder or ckp_fname
    return os.path.basename(str(base).rstrip("/")) or str(third_party_kind or "model")


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
) -> dict:
    """
    Main entry point for CKA evaluation. Single-model when ``pretrain_b`` is
    absent from the config, cross-model when it's present.
    """
    t_start = time.time()

    # CLI override applies to model A only; model B is YAML-only.
    if third_party_checkpoint is not None:
        logger.info(
            f"Using third-party checkpoint override (model A): "
            f"{third_party_checkpoint} with checkpoint {pretrained_checkpoint}"
        )
        args_eval.setdefault("pretrain", {})
        args_eval["pretrain"]["folder"] = os.path.join(str(third_party_checkpoint), pretrained_checkpoint or "")
        args_eval["pretrain"]["checkpoint"] = pretrained_checkpoint or ""
    elif pretrained_checkpoint is not None:
        logger.info(f"Using pretrained checkpoint override (model A): {pretrained_checkpoint}")
        pretrain_folder, ckp_fname = os.path.split(pretrained_checkpoint)
        args_eval.setdefault("pretrain", {})
        args_eval["pretrain"]["folder"] = pretrain_folder
        args_eval["pretrain"]["checkpoint"] = ckp_fname

    # ----------------------------------------------------------------------- #
    # Config
    # ----------------------------------------------------------------------- #
    args_pretrain_a = args_eval["pretrain"]
    args_pretrain_b = args_eval.get("pretrain_b")  # optional

    args_data = args_eval["data"]
    num_workers = args_data["num_workers"] = args_data.get("num_workers", 8)
    root_path = args_data["root_path"]
    image_folder = args_data.get("image_folder", "imagenet/")
    resolution = args_data["resolution"] = args_data.get("resolution", 224)
    batch_size = args_data["batch_size"] = args_data.get("batch_size", 64)
    num_samples = args_data["num_samples"] = args_data.get("num_samples", 10000)
    normalization = args_data["normalization"] = args_data.get("normalization", None)
    persistent_workers = args_data["persistent_workers"] = args_data.get("persistent_workers", True)

    args_cka = args_eval["cka"] = args_eval.get("cka", {})
    target_layers_a = args_cka["target_layers"] = args_cka.get(
        "target_layers",
        ["block0.out", "block3.out", "block6.out", "block9.out", "block11.out", "final"],
    )
    target_layers_b = args_cka.get("target_layers_b", None)
    standardization = args_cka["standardization"] = args_cka.get("standardization", "noop")
    include_prefix_tokens = args_cka["include_prefix_tokens"] = args_cka.get("include_prefix_tokens", False)
    save_matrices = args_cka["save_matrices"] = args_cka.get("save_matrices", True)
    rsa_max_stimuli = args_cka["rsa_max_stimuli"] = args_cka.get("rsa_max_stimuli", 2000)

    args_opt = args_eval["optimization"] = args_eval.get("optimization", {})
    use_bfloat16 = args_opt["use_bfloat16"] = args_opt.get("use_bfloat16", True)
    amp_dtype = torch.bfloat16 if use_bfloat16 else None

    args_logging = args_eval["logging"] = args_eval.get("logging", {})
    eval_tag = args_logging["tag"] = args_logging.get("tag", None)
    use_wandb = args_logging["use_wandb"] = args_logging.get("use_wandb", False)
    if eval_tag is None and args_eval.get("config_file") is not None:
        config_filename = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
        eval_tag = args_logging["tag"] = config_filename

    global_seed = args_eval.get("seed", 0)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    try:
        mp.set_start_method("spawn")
    except Exception:
        pass

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")

    world_size, rank = init_distributed()
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    if rank > 0:
        logger.setLevel(logging.WARNING)
        use_wandb = False

    # ----------------------------------------------------------------------- #
    # Encoders (one or two)
    # ----------------------------------------------------------------------- #
    encoder_a, info_a, prefix_a, model_name_a, patch_a, folder_a, tp_a = _load_encoder(
        args_pretrain_a, third_party_checkpoint, device, resolution
    )
    args_eval["pretrain"]["model_name"] = model_name_a
    args_eval["pretrain"]["patch_size"] = patch_a

    cross_model = args_pretrain_b is not None
    if cross_model:
        encoder_b, info_b, prefix_b, model_name_b, patch_b, folder_b, tp_b = _load_encoder(
            args_pretrain_b, None, device, resolution
        )
        args_eval["pretrain_b"]["model_name"] = model_name_b
        args_eval["pretrain_b"]["patch_size"] = patch_b
        if target_layers_b is None:
            target_layers_b = target_layers_a
            args_cka["target_layers_b"] = target_layers_b
    else:
        encoder_b = encoder_a
        info_b = info_a
        prefix_b = prefix_a
        model_name_b = model_name_a
        patch_b = patch_a
        folder_b = folder_a
        tp_b = tp_a
        target_layers_b = target_layers_a

    grid_size_a = resolution // (patch_a or 16)
    logger.info(f"Model A: {model_name_a} ({grid_size_a}x{grid_size_a} grid, prefix tokens={prefix_a})")
    if cross_model:
        grid_size_b = resolution // (patch_b or 16)
        logger.info(f"Model B: {model_name_b} ({grid_size_b}x{grid_size_b} grid, prefix tokens={prefix_b})")
    logger.info(f"Cross-model={cross_model}")

    # ----------------------------------------------------------------------- #
    # Output directory & wandb
    # ----------------------------------------------------------------------- #
    folder = os.path.join(folder_a, "cka/") if folder_a else "cka/"
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if rank == 0:
        os.makedirs(folder, exist_ok=True)

    if use_wandb:
        import wandb

        ckp_a = args_pretrain_a.get("checkpoint", "")
        id_a = _run_identifier(folder_a, tp_a, ckp_a)
        if cross_model:
            ckp_b = args_pretrain_b.get("checkpoint", "")
            id_b = _run_identifier(folder_b, tp_b, ckp_b)
            wandb_run_name = f"{eval_tag}__{id_a}__vs__{id_b}"
        else:
            wandb_run_name = f"{eval_tag}__{id_a}"
        wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
        if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
            wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "cka", eval_tag] if eval_tag else ["eval", "cka"]
        if cross_model:
            tags.append("cross_model")
        extra_config = {"slurm_cluster": os.environ.get("SLURM_CLUSTER_NAME", "")}
        if isinstance(info_a, dict):
            if "run_id" in info_a:
                extra_config["pretrain_id"] = info_a["run_id"]
            if "epoch" in info_a:
                extra_config["pretrain_epoch"] = info_a["epoch"]
        if cross_model and isinstance(info_b, dict):
            if "run_id" in info_b:
                extra_config["pretrain_id_b"] = info_b["run_id"]
            if "epoch" in info_b:
                extra_config["pretrain_epoch_b"] = info_b["epoch"]
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, **extra_config),
            "dir": folder,
            "job_type": "cka",
            "tags": tags,
            "resume": "allow" if resume_preempt else "never",
            "settings": wandb.Settings(init_timeout=120),
        }
        try:
            wandb.init(**wandb_args)
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
            use_wandb = False
        if use_wandb:
            log_gpu_diagnostics()

    # ----------------------------------------------------------------------- #
    # Dataloader (shared across models — same images for both encoders)
    # ----------------------------------------------------------------------- #
    dataloader = make_dataloader(
        root_path=root_path,
        image_folder=image_folder,
        resolution=resolution,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        normalization=normalization,
        persistent_workers=persistent_workers,
    )

    # ----------------------------------------------------------------------- #
    # Extract embeddings
    # ----------------------------------------------------------------------- #
    logger.info(f"Extracting embeddings from model A ({len(target_layers_a)} layers)...")
    embeddings_a = extract_embeddings(
        encoder=encoder_a,
        dataloader=dataloader,
        target_layers=target_layers_a,
        device=device,
        amp_dtype=amp_dtype,
        num_samples=num_samples,
        include_prefix_tokens=include_prefix_tokens,
        num_prefix_tokens=prefix_a,
        standardization=standardization,
    )

    if cross_model:
        logger.info(f"Extracting embeddings from model B ({len(target_layers_b)} layers)...")
        embeddings_b = extract_embeddings(
            encoder=encoder_b,
            dataloader=dataloader,
            target_layers=target_layers_b,
            device=device,
            amp_dtype=amp_dtype,
            num_samples=num_samples,
            include_prefix_tokens=include_prefix_tokens,
            num_prefix_tokens=prefix_b,
            standardization=standardization,
        )
    else:
        embeddings_b = embeddings_a

    # ----------------------------------------------------------------------- #
    # Similarity matrices (CKA + RSA). Symmetry shortcut only when both
    # sides are the same model with the same layer list.
    # ----------------------------------------------------------------------- #
    symmetric = (not cross_model) and target_layers_a == target_layers_b
    logger.info("Computing CKA matrix...")
    cka_matrix = compute_cka_matrix(embeddings_a, target_layers_a, embeddings_b, target_layers_b, symmetric=symmetric)
    logger.info("Computing RSA matrix...")
    rsa_matrix = compute_rsa_matrix(
        embeddings_a,
        target_layers_a,
        embeddings_b,
        target_layers_b,
        symmetric=symmetric,
        max_stimuli=rsa_max_stimuli,
        seed=global_seed,
    )

    # Sanity checks (diagonal-=-1 only meaningful in single-model mode)
    if not cross_model:
        for name, mat in (("CKA", cka_matrix), ("RSA", rsa_matrix)):
            diag = torch.diag(mat)
            if not torch.allclose(diag, torch.ones_like(diag), atol=1e-4):
                logger.warning(f"{name} diagonal is not all 1.0: {diag}")
    cka_min, cka_max = cka_matrix.min().item(), cka_matrix.max().item()
    if cka_min < -1e-5 or cka_max > 1.0 + 1e-5:
        logger.warning(f"CKA values out of expected range [0, 1]: [{cka_min}, {cka_max}]")
    rsa_min, rsa_max = rsa_matrix.min().item(), rsa_matrix.max().item()
    if rsa_min < -1.0 - 1e-5 or rsa_max > 1.0 + 1e-5:
        logger.warning(f"RSA values out of expected range [-1, 1]: [{rsa_min}, {rsa_max}]")

    # ----------------------------------------------------------------------- #
    # Summary statistics (parallel for CKA and RSA)
    # ----------------------------------------------------------------------- #
    n_samples_used = embeddings_a[target_layers_a[0]].shape[0]
    cka_stats = _summarize_matrix(cka_matrix, target_layers_a, target_layers_b, cross_model)
    rsa_stats = _summarize_matrix(rsa_matrix, target_layers_a, target_layers_b, cross_model)
    summary_stats = {
        "num_samples": n_samples_used,
        "processing_time": time.time() - t_start,
        "cka": cka_stats,
        "rsa": rsa_stats,
    }
    results = {
        "cka_matrix": cka_matrix,
        "rsa_matrix": rsa_matrix,
        "target_layers_a": target_layers_a,
        "target_layers_b": target_layers_b,
        "cross_model": cross_model,
        "num_samples": n_samples_used,
        "summary_stats": summary_stats,
    }

    # ----------------------------------------------------------------------- #
    # Logging + save
    # ----------------------------------------------------------------------- #
    if use_wandb:
        log_matrix_to_wandb(cka_matrix, target_layers_a, target_layers_b, cka_stats, cross_model, "CKA", "Linear CKA")
        log_matrix_to_wandb(
            rsa_matrix, target_layers_a, target_layers_b, rsa_stats, cross_model, "RSA", "RSA (Spearman)"
        )

    if rank == 0 and save_matrices:
        npz_path = os.path.join(folder, "results.npz")
        np.savez(
            npz_path,
            cka_matrix=cka_matrix.cpu().numpy(),
            rsa_matrix=rsa_matrix.cpu().numpy(),
            target_layers_a=target_layers_a,
            target_layers_b=target_layers_b,
            cross_model=cross_model,
            num_samples=n_samples_used,
        )
        logger.info(f"Saved CKA + RSA matrices to {npz_path}")

        json_path = os.path.join(folder, "results.json")
        with open(json_path, "w") as f:
            json.dump({"summary_stats": summary_stats, "config": args_eval}, f, indent=2)
        logger.info(f"Saved summary to {json_path}")

    if use_wandb:
        import wandb

        wandb.finish(exit_code=0)

    return results


def extract_embeddings(
    encoder,
    dataloader,
    target_layers,
    device,
    amp_dtype,
    num_samples,
    include_prefix_tokens,
    num_prefix_tokens,
    standardization,
):
    """Extract per-layer embeddings.

    Uses ``forward_layers``, which is supported by both the in-house ViT and
    the third-party wrappers under ``evals/_common/``.
    """
    embeddings = {layer: [] for layer in target_layers}
    samples_collected = 0

    use_amp = amp_dtype is not None
    if not use_amp:
        amp_dtype = torch.float32

    base = encoder.module if hasattr(encoder, "module") else encoder
    if not hasattr(base, "forward_layers"):
        raise RuntimeError(
            f"Encoder {type(base).__name__} does not implement forward_layers(); "
            "cross-model CKA needs the unified forward_layers API."
        )

    with torch.no_grad():
        for batch_idx, data in enumerate(dataloader):
            if num_samples is not None and samples_collected >= num_samples:
                break

            imgs = data[0].to(device, non_blocking=True)
            bsz = imgs.shape[0]
            if num_samples is not None:
                remaining = num_samples - samples_collected
                if bsz > remaining:
                    imgs = imgs[:remaining]
                    bsz = remaining

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                outputs = base.forward_layers(imgs, layers=set(target_layers))

            for layer_name in target_layers:
                if layer_name not in outputs:
                    raise KeyError(
                        f"Layer '{layer_name}' not produced by forward_layers; " f"available: {sorted(outputs.keys())}"
                    )
                emb = outputs[layer_name]
                if emb.dim() == 3 and not include_prefix_tokens and num_prefix_tokens > 0:
                    emb = emb[:, num_prefix_tokens:]
                [emb] = apply_standardization([emb], standardization)
                embeddings[layer_name].append(emb.cpu())

            samples_collected += bsz
            if batch_idx % 50 == 0:
                logger.info(f"Processed {samples_collected} samples...")

    for layer_name in target_layers:
        embeddings[layer_name] = torch.cat(embeddings[layer_name], dim=0)
    logger.info(f"Extracted embeddings for {samples_collected} samples")
    return embeddings


def compute_cka_matrix(embeddings_a, layers_a, embeddings_b=None, layers_b=None, symmetric=True):
    """Pairwise linear CKA between layer embeddings.

    When ``embeddings_b is None`` (or matches ``embeddings_a`` and layers
    match), produces a square symmetric matrix. Otherwise returns a
    rectangular (len(layers_a), len(layers_b)) matrix with no symmetry
    shortcut.

    Token-as-sample flatten: ``(N, T, D) -> (N*T, D)``. CKA's basis
    invariance means the per-token kernel structure is what we compare.
    """
    if embeddings_b is None:
        embeddings_b = embeddings_a
        layers_b = layers_a
    if layers_b is None:
        layers_b = layers_a

    flat_a = {name: embeddings_a[name].reshape(-1, embeddings_a[name].shape[-1]).float() for name in layers_a}
    flat_b = {name: embeddings_b[name].reshape(-1, embeddings_b[name].shape[-1]).float() for name in layers_b}

    n_a, n_b = len(layers_a), len(layers_b)
    cka = torch.zeros(n_a, n_b, dtype=torch.float32)

    for i, name_i in enumerate(layers_a):
        logger.info(f"  CKA row {i + 1}/{n_a}: {name_i}")
        for j, name_j in enumerate(layers_b):
            if symmetric and j < i:
                cka[i, j] = cka[j, i]
            else:
                cka[i, j] = linear_cka(flat_a[name_i], flat_b[name_j])
    return cka


def compute_rsa_matrix(
    embeddings_a,
    layers_a,
    embeddings_b=None,
    layers_b=None,
    symmetric=True,
    max_stimuli=2000,
    seed=0,
):
    """Pairwise RSA (Spearman of (1-Pearson) RDMs) between layer embeddings.

    Stimulus-as-sample flatten: ``(N, T, D) -> (N, T*D)``. RSA compares
    the geometry of pairwise *stimulus* distances, so each row of the
    flattened matrix must be one stimulus.

    Pre-builds one RDM per (side, layer) over a shared subsample of
    stimuli, then takes Spearman on each pair — O(L_a + L_b) RDMs instead
    of O(L_a * L_b).
    """
    if embeddings_b is None:
        embeddings_b = embeddings_a
        layers_b = layers_a
    if layers_b is None:
        layers_b = layers_a

    n_stim = embeddings_a[layers_a[0]].shape[0]
    if embeddings_b[layers_b[0]].shape[0] != n_stim:
        raise ValueError(
            f"RSA requires matching stimulus counts on both sides: " f"{n_stim} vs {embeddings_b[layers_b[0]].shape[0]}"
        )

    if n_stim > max_stimuli:
        rng = np.random.default_rng(seed)
        idx = rng.choice(n_stim, size=max_stimuli, replace=False)
    else:
        idx = np.arange(n_stim)

    def _stim_flatten(emb):
        return emb[idx].reshape(idx.shape[0], -1).float().numpy()

    rdm_a = {name: compute_rdm(_stim_flatten(embeddings_a[name])) for name in layers_a}
    if symmetric and embeddings_b is embeddings_a and layers_b == layers_a:
        rdm_b = rdm_a
    else:
        rdm_b = {name: compute_rdm(_stim_flatten(embeddings_b[name])) for name in layers_b}

    n_a, n_b = len(layers_a), len(layers_b)
    rsa = torch.zeros(n_a, n_b, dtype=torch.float32)

    for i, name_i in enumerate(layers_a):
        logger.info(f"  RSA row {i + 1}/{n_a}: {name_i}")
        for j, name_j in enumerate(layers_b):
            if symmetric and j < i:
                rsa[i, j] = rsa[j, i]
            elif symmetric and i == j:
                rsa[i, j] = 1.0
            else:
                rsa[i, j] = rsa_from_rdms(rdm_a[name_i], rdm_b[name_j])
    return rsa


def _summarize_matrix(matrix, layers_a, layers_b, cross_model):
    """Compute scalar summary statistics for a similarity matrix.

    Returns the same keys regardless of the metric (CKA / RSA) so the
    downstream wandb logger can iterate uniformly. Cross-model and
    single-model shapes get different summaries because the off-diagonal
    notion only makes sense for square symmetric matrices.
    """
    mat = matrix.cpu().numpy()
    stats = {
        "matrix_mean": float(np.mean(mat)),
        "matrix_std": float(np.std(mat)),
    }
    if cross_model:
        stats["max"] = float(mat.max())
        i_max, j_max = np.unravel_index(int(mat.argmax()), mat.shape)
        stats["argmax_layer_a"] = layers_a[i_max]
        stats["argmax_layer_b"] = layers_b[j_max]
        stats["best_layer_b_per_a"] = {layers_a[i]: layers_b[int(mat[i].argmax())] for i in range(mat.shape[0])}
    else:
        n = mat.shape[0]
        if n > 1:
            mask = ~np.eye(n, dtype=bool)
            stats["mean_off_diagonal"] = float(mat[mask].mean())
            stats["mean_adjacent"] = float(np.mean([mat[i, i + 1] for i in range(n - 1)]))
            stats["first_last"] = float(mat[0, n - 1])
    return stats


def log_matrix_to_wandb(matrix, target_layers_a, target_layers_b, summary_stats, cross_model, prefix, title):
    """Log a similarity matrix (CKA or RSA) and its scalar stats to wandb.

    ``prefix`` is the wandb namespace ("CKA", "RSA"); ``title`` is the
    heatmap caption. CKA values live in [0, 1]; RSA in [-1, 1] — we set
    the colour-scale floor accordingly.
    """
    import matplotlib.pyplot as plt
    import wandb

    mat_np = matrix.cpu().numpy()

    table_data = [[target_layers_a[i]] + mat_np[i].tolist() for i in range(len(target_layers_a))]
    table = wandb.Table(columns=["layer_a"] + list(target_layers_b), data=table_data)
    wandb.log({f"{prefix}/matrix/table": table})

    vmin = -1.0 if mat_np.min() < 0.0 else 0.0
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(target_layers_b) + 4), max(6, 0.5 * len(target_layers_a) + 4)))
    im = ax.imshow(mat_np, cmap="viridis", vmin=vmin, vmax=1, aspect="auto")
    ax.set_xticks(range(len(target_layers_b)))
    ax.set_yticks(range(len(target_layers_a)))
    ax.set_xticklabels(target_layers_b, rotation=45, ha="right")
    ax.set_yticklabels(target_layers_a)
    ax.set_xlabel("model B layer" if cross_model else "layer")
    ax.set_ylabel("model A layer" if cross_model else "layer")
    ax.set_title(title + (" (cross-model)" if cross_model else ""))
    plt.colorbar(im)
    plt.tight_layout()
    try:
        wandb.log({f"{prefix}/matrix/heatmap": wandb.Image(fig)})
    except OSError:
        logger.warning(f"Failed to log {prefix} heatmap (disk full?)")
    plt.close(fig)

    for key, value in summary_stats.items():
        if isinstance(value, (int, float)):
            wandb.log({f"{prefix}/{key}": value})


def make_dataloader(
    root_path,
    image_folder,
    resolution,
    batch_size,
    world_size,
    rank,
    num_workers=8,
    normalization=None,
    persistent_workers=True,
):
    """Create a dataloader for extracting embeddings."""
    if normalization is None:
        normalization = DEFAULT_NORMALIZATION

    transform = transforms.Compose(
        [
            transforms.Resize(size=int(np.round(resolution * 256 / 224))),
            transforms.CenterCrop(size=resolution),
            transforms.ToTensor(),
            transforms.Normalize(normalization[0], normalization[1]),
        ]
    )

    _, data_loader, _ = make_image_dataloader(
        dataset_name="ImageNet-1k",
        transform=transform,
        batch_size=batch_size,
        num_workers=num_workers,
        world_size=world_size,
        rank=rank,
        root_path=root_path,
        image_folder=image_folder,
        training=False,
        drop_last=False,
        persistent_workers=persistent_workers,
    )
    return data_loader
