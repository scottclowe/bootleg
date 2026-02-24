"""
Standalone kNN evaluation on full ImageNet-1k train/val sets.

Extracts pre-norm features from the encoder, applies multiple pooling
strategies (CLS token, patch average), and runs kNN classification at
several k values.

Follows the feature-extraction-only eval pattern (like OOD detection):
no probe classifiers, just encoder → features → kNN.
"""

import os
import time

try:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
except Exception:
    pass

import logging
import pprint
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from evals._common.helper import init_model
from evals._common.third_party import load_pretrained_model as load_third_party_model
from src.datasets.image_dataset import make_image_dataloader
from src.knn import extract_features, knn_classify, make_knn_eval_transform
from src.utils.distributed import init_distributed

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)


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
        args_eval["pretrain"]["folder"] = str(third_party_checkpoint)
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
    nb_knn = args_knn["nb_knn"] = args_knn.get("nb_knn", [1, 5, 10, 20, 50, 100, 200])
    temperature = args_knn["temperature"] = args_knn.get("temperature", 0.07)
    knn_batch_size = args_knn["batch_size"] = args_knn.get("batch_size", 256)

    # -- OPTIMIZATION (for AMP)
    args_opt = args_eval.setdefault("optimization", {})
    args_opt["batch_size"] = args_opt.get("batch_size", 256)
    use_bfloat16 = args_opt["use_bfloat16"] = args_opt.get("use_bfloat16", True)

    # -- ENCODER OVERWRITE ARGS
    args_encoder = args_eval.setdefault("encoder", {})
    drop_path_rate = args_encoder["drop_path_rate"] = args_encoder.get("drop_path_rate", 0.0)

    # -- LOGGING
    args_logging = args_eval.setdefault("logging", {})
    eval_tag = args_logging["tag"] = args_logging.get("tag", args_eval.get("tag", None))
    use_wandb = args_logging["use_wandb"] = args_logging.get("use_wandb", False)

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
    # Use knn-specific batch size for feature extraction
    batch_size = knn_batch_size
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    if rank > 0:
        logger.setLevel(logging.ERROR)
        use_wandb = False

    # -- Initialize encoder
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

    # -- Create data loaders (full train and val sets, no subsetting)
    transform = make_knn_eval_transform(resolution, normalization)

    # Full IN-1k train set as gallery (training=True for train split, drop_last=False)
    # Shuffle in DistributedSampler doesn't matter since we gather all features.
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
    )
    val_size = len(val_dataset)
    logger.info(f"kNN query: {val_size} val samples")

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "knn/") if pretrain_folder else "knn/"
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    os.makedirs(folder, exist_ok=True)

    # Synchronize all ranks before wandb.init to prevent timeout issues.
    if dist.is_initialized():
        dist.barrier()

    # -- wandb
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
        wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
        if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
            wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "knn", eval_tag] if eval_tag else ["eval", "knn"]
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": args_eval,
            "dir": folder,
            "job_type": "knn",
            "tags": tags,
            "resume": "allow" if resume_preempt else "never",
            "settings": wandb.Settings(init_timeout=120),
        }
        wandb.init(**wandb_args)

    # ===================================================================== #
    # KNN EVALUATION
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting kNN evaluation")
    logger.info("=" * 60)

    t_start = time.time()
    durations = {"dataloader": 0.0, "encoder": 0.0, "classify": 0.0}

    # Extract features
    logger.info("Extracting train (gallery) features...")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat16):
        train_features_dict, train_dur = extract_features(encoder, train_loader, device, total_size=train_size)
        logger.info("Extracting val (query) features...")
        val_features_dict, val_dur = extract_features(encoder, val_loader, device, total_size=val_size)

    durations["dataloader"] = train_dur["dataloader"] + val_dur["dataloader"]
    durations["encoder"] = train_dur["encoder"] + val_dur["encoder"]

    # Run kNN classification for each pool type
    pool_names = sorted(train_features_dict.keys())
    logger.info(f"Pool types: {pool_names}")

    t_classify_start = time.time()
    results = {}
    for pool_name in pool_names:
        train_features, train_labels = train_features_dict[pool_name]
        val_features, val_labels = val_features_dict[pool_name]
        logger.info(f"kNN [{pool_name}]: train {train_features.shape}, val {val_features.shape}")

        pool_results = knn_classify(
            train_features=train_features,
            train_labels=train_labels,
            test_features=val_features,
            test_labels=val_labels,
            nb_knn=nb_knn,
            T=temperature,
            device=device,
        )
        results[pool_name] = pool_results

        if rank == 0:
            for k, metrics in sorted(pool_results.items()):
                logger.info(f"kNN [{pool_name}]: k={k}, top1={metrics['top1']:.2f}%, top5={metrics['top5']:.2f}%")

    durations["classify"] = time.time() - t_classify_start
    durations["total"] = time.time() - t_start
    logger.info(
        f"kNN evaluation completed in {durations['total']:.1f}s "
        f"(dataloader={durations['dataloader']:.1f}s, encoder={durations['encoder']:.1f}s, "
        f"classify={durations['classify']:.1f}s)"
    )

    # -- Print summary
    if rank == 0:
        logger.info("=" * 80)
        logger.info("kNN Results Summary")
        logger.info("=" * 80)
        for pool_name, pool_results in results.items():
            for k, metrics in sorted(pool_results.items()):
                logger.info(f"  {pool_name} k={k}: top1={metrics['top1']:.2f}%, top5={metrics['top5']:.2f}%")

    # -- Write CSV results
    if rank == 0:
        csv_file = os.path.join(folder, "knn_results.csv")
        with open(csv_file, "w") as f:
            f.write("pool,k,top1,top5\n")
            for pool_name, pool_results in results.items():
                for k, metrics in sorted(pool_results.items()):
                    f.write(f"{pool_name},{k},{metrics['top1']:.4f},{metrics['top5']:.4f}\n")
        logger.info(f"Results written to {csv_file}")

    # -- Log to wandb
    if use_wandb:
        log_dict = {
            "kNN/duration": durations["total"],
            "kNN/duration/dataloader": durations["dataloader"],
            "kNN/duration/encoder": durations["encoder"],
            "kNN/duration/classify": durations["classify"],
        }
        for pool_name, pool_results in results.items():
            for k, metrics in sorted(pool_results.items()):
                log_dict[f"kNN/{pool_name}/k{k}/top1"] = metrics["top1"]
                log_dict[f"kNN/{pool_name}/k{k}/top5"] = metrics["top5"]
        wandb.log(log_dict)
        wandb.finish()
