"""
Domain generalization evaluation using leave-one-domain-out protocol.

For DomainBed benchmarks (PACS, VLCS, OfficeHome, TerraIncognita):
- For each domain, hold it out as the test set
- Train a linear probe on the remaining domains
- Evaluate on the held-out domain
- Report average accuracy across all leave-one-out splits
"""

import os
import time

_GLOBAL_T0 = time.time()

try:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
except Exception:
    pass

try:
    from src.utils.diagnostics import bind_to_gpu_numa

    bind_to_gpu_numa()
except Exception:
    pass

import logging
import random

import numpy as np
import torch
import torch.multiprocessing as mp
import torchvision.transforms as transforms
from torch.nn.parallel import DistributedDataParallel

from evals._common.helper import init_model
from evals._common.third_party import load_pretrained_model as load_third_party_model
from evals.image_classification_frozen.eval import (
    init_opt,
)
from src.datasets.api import DOMAINBED_DATASETS, fetch_domainbed_datasets
from src.models.classifiers import make_classifier_head
from src.utils.checkpoint import safe_torch_save
from src.utils.diagnostics import log_gpu_diagnostics
from src.utils.distributed import (
    concat_all_gather,
    init_distributed,
    trim_distributed_sampler_padding,
)

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

DEFAULT_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def make_transforms(resolution, training=False, normalization=None, crop_scale=(0.08, 1.0)):
    """Create train or eval transforms."""
    if normalization is None:
        normalization = DEFAULT_NORMALIZATION
    if training:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(resolution, scale=crop_scale),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(normalization[0], normalization[1]),
            ]
        )
    else:
        return transforms.Compose(
            [
                transforms.Resize(size=int(np.round(resolution * 256 / 224))),
                transforms.CenterCrop(size=resolution),
                transforms.ToTensor(),
                transforms.Normalize(normalization[0], normalization[1]),
            ]
        )


def train_and_evaluate_split(
    encoder,
    classifier_template_kwargs,
    train_dataset,
    test_dataset,
    device,
    world_size,
    rank,
    num_classes,
    cls_tokens,
    reg_tokens,
    batch_size,
    num_workers,
    num_epochs,
    amp_dtype,
    use_grad_scaler,
    global_seed,
):
    """
    Train a probe on train_dataset and evaluate on test_dataset.

    Returns
    -------
    test_acc : float
        Top-1 accuracy on the test dataset (best across classifiers).
    per_classifier_accs : list of float
        Top-1 accuracy per classifier.
    """
    use_amp = amp_dtype is not None
    if amp_dtype is None:
        amp_dtype_use = torch.float32
    else:
        amp_dtype_use = amp_dtype

    # Create fresh classifiers for this split
    classifiers = []
    classifiers_kwargs = []
    for ckwargs in classifier_template_kwargs:
        classifier, classifier_codes = make_classifier_head(
            classifier_type=ckwargs["classifier_type"],
            ckwargs=ckwargs,
            encoder=encoder,
            num_cls_tokens=cls_tokens,
            num_reg_tokens=reg_tokens,
            num_classes=num_classes,
        )
        if classifier is None:
            continue
        classifier_type, classifier_type_sh, classifier_code = classifier_codes
        ckwargs_copy = dict(ckwargs)
        ckwargs_copy["classifier_type"] = classifier_type
        ckwargs_copy["classifier_type_sh"] = classifier_type_sh
        classifier = classifier.to(device)
        classifiers.append(classifier)
        classifiers_kwargs.append(ckwargs_copy)

    if not classifiers:
        return 0.0, []

    # Create data loaders
    train_sampler = torch.utils.data.distributed.DistributedSampler(
        train_dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=global_seed
    )
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        sampler=train_sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=False,
    )

    test_sampler = torch.utils.data.distributed.DistributedSampler(
        test_dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        sampler=test_sampler,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=False,
    )

    ipe = len(train_loader)
    if ipe == 0:
        return 0.0, [0.0] * len(classifiers)

    # Initialize optimizers
    optimizers, scalers, schedulers, wd_schedulers = init_opt(
        classifiers=classifiers,
        opt_kwargs=classifiers_kwargs,
        iterations_per_epoch=ipe,
        num_epochs=num_epochs,
        use_grad_scaler=use_grad_scaler,
    )

    criterion = torch.nn.CrossEntropyLoss()

    encoder_kwargs = {}
    if hasattr(encoder, "module") and hasattr(encoder.module, "reg_tokens") or hasattr(encoder, "reg_tokens"):
        encoder_kwargs["remove_reg_tokens"] = False

    # Sentinel files detect NCCL abort (SIGABRT) during DDP init.
    from src.slurm_node_tracker import ddp_init_sentinel

    with ddp_init_sentinel():
        classifiers_ddp = [DistributedDataParallel(c, static_graph=True, bucket_cap_mb=100) for c in classifiers]

    # Training loop
    for epoch in range(num_epochs):
        train_sampler.set_epoch(epoch)
        for c in classifiers_ddp:
            c.train()

        for _itr, (imgs, labels) in enumerate(train_loader):
            [s.step() for s in schedulers]
            [wds.step() for wds in wd_schedulers]

            with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                with torch.no_grad():
                    features = encoder(imgs, **encoder_kwargs)

                outputs = [c(features) for c in classifiers_ddp]

            losses = [criterion(o, labels) for o in outputs]

            if scalers is not None:
                [s.scale(l).backward() for s, l in zip(scalers, losses)]
                [s.step(o) for s, o in zip(scalers, optimizers)]
                [s.update() for s in scalers]
            else:
                [loss.backward() for loss in losses]
                [o.step() for o in optimizers]
            [o.zero_grad() for o in optimizers]

    # Evaluation on held-out domain
    for c in classifiers:
        c.eval()

    dataset_length = len(test_dataset)
    running_total_samples = 0
    total_correct = [0 for _ in classifiers]
    total_seen = 0

    with torch.no_grad():
        for imgs, labels in test_loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                features = encoder(imgs, **encoder_kwargs)
                outputs = [c(features) for c in classifiers]

            for ci, output in enumerate(outputs):
                preds = output.max(dim=1).indices

                if world_size > 1:
                    all_preds = concat_all_gather(preds.unsqueeze(0), dim=1).squeeze(0)
                    all_labels = concat_all_gather(labels)
                else:
                    all_preds = preds
                    all_labels = labels

                real_samples = min(len(all_labels), dataset_length - running_total_samples)
                all_preds = trim_distributed_sampler_padding(all_preds, real_samples, world_size)
                all_labels = trim_distributed_sampler_padding(all_labels, real_samples, world_size)

                total_correct[ci] += int(all_preds.eq(all_labels).sum())

            running_total_samples += real_samples
            total_seen += real_samples

    per_classifier_accs = [100.0 * c / max(total_seen, 1) for c in total_correct]
    best_acc = max(per_classifier_accs) if per_classifier_accs else 0.0
    return best_acc, per_classifier_accs


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
):

    if third_party_checkpoint is not None:
        args_eval["pretrain"]["folder"] = os.path.join(str(third_party_checkpoint), pretrained_checkpoint)
        args_eval["pretrain"]["checkpoint"] = pretrained_checkpoint
    elif pretrained_checkpoint is not None:
        pretrain_folder, ckp_fname = os.path.split(pretrained_checkpoint)
        args_eval["pretrain"]["folder"] = pretrain_folder
        args_eval["pretrain"]["checkpoint"] = ckp_fname

    # -- PRETRAIN
    args_pretrain = args_eval["pretrain"]
    checkpoint_key = args_pretrain["checkpoint_key"] = args_pretrain.get("checkpoint_key", "target_encoder")
    model_name = args_pretrain.get("model_name", None)
    patch_size = args_pretrain.get("patch_size", None)
    cls_tokens = args_pretrain.get("cls_tokens", None)
    reg_tokens = args_pretrain.get("reg_tokens", None)
    pretrain_folder = args_pretrain["folder"]
    ckp_fname = args_pretrain["checkpoint"]
    use_sdpa = args_pretrain["use_sdpa"] = args_pretrain.get("use_sdpa", True)
    eval_in_chans = args_pretrain.get("eval_in_chans", None)
    adapt_patch_embed = args_pretrain.get("adapt_patch_embed", None)
    pretrained_path = os.path.join(pretrain_folder, ckp_fname)

    # -- DATA
    args_data = args_eval["data"]
    num_workers = args_data["num_workers"]
    root_path = args_data["root_path"]
    resolution = args_data["resolution"] = args_data.get("resolution", 224)
    crop_scale = args_data["crop_scale"] = args_data.get("crop_scale", (0.08, 1.0))
    normalization = args_data["normalization"] = args_data.get("normalization", None)

    # -- DOMAIN GENERALIZATION CONFIG
    args_dg = args_eval.get("domain_generalization", {})
    dg_dataset = args_dg.get("dataset", "pacs")
    dg_dataset_key = dg_dataset.lower().replace("-", "").replace("_", "").replace(" ", "")

    if dg_dataset_key not in DOMAINBED_DATASETS:
        raise ValueError(f"Unknown DomainBed dataset: {dg_dataset}. Valid: {list(DOMAINBED_DATASETS.keys())}")

    dg_info = DOMAINBED_DATASETS[dg_dataset_key]
    num_classes = dg_info["num_classes"]
    domains = dg_info["domains"]

    # -- OPTIMIZATION
    args_opt = args_eval["optimization"]
    total_batch_size = args_opt["batch_size"]
    num_epochs = args_opt["num_epochs"]
    use_bfloat16 = args_opt["use_bfloat16"]
    if use_bfloat16 == "bfloat16" or use_bfloat16 is torch.bfloat16:
        amp_dtype = torch.bfloat16
    elif use_bfloat16:
        amp_dtype = torch.float16
    else:
        amp_dtype = None
    use_grad_scaler = args_opt.get("use_grad_scaler", False)
    classifiers_kwargs = args_eval["classifiers"] = args_eval.get("classifiers", args_opt.get("multihead_kwargs"))

    # -- ENCODER
    args_eval.setdefault("encoder", {})
    drop_path_rate = args_eval["encoder"].get("drop_path_rate", 0.0)
    remove_final_norm = args_eval["encoder"].get("remove_final_norm", False)

    global_seed = args_eval.get("seed", 0)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    # -- LOGGING
    args_logging = args_eval["logging"]
    eval_tag = args_logging["tag"] = args_logging.get("tag", args_eval.get("tag", None))
    use_wandb = args_logging["wandb"] = args_logging.get("use_wandb", False)

    if eval_tag is None and args_eval.get("config_file") is not None:
        config_filename = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
        eval_tag = args_logging["tag"] = config_filename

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
    batch_size = total_batch_size // world_size
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    if rank > 0:
        logger.setLevel(logging.WARNING)
        use_wandb = False

    # -- Initialize encoder
    if third_party_checkpoint is not None:
        encoder, pretraining_info = load_third_party_model(
            model_type=third_party_checkpoint,
            model_name=pretrained_checkpoint,
            img_size=resolution,
            device=device,
            checkpoint_key=checkpoint_key,
        )
        if remove_final_norm:
            is_post_norm = getattr(encoder, "layer_norm_first", True) is False
            if not is_post_norm:
                encoder.norm = torch.nn.Identity()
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
            remove_final_norm=remove_final_norm,
            checkpoint_key=checkpoint_key,
            use_sdpa=use_sdpa,
            in_chans=eval_in_chans,
            adapt_patch_embed=adapt_patch_embed,
        )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    if model_name is None:
        model_name = pretraining_info["config"]["meta"]["model_name"]
    if patch_size is None:
        patch_size = pretraining_info["config"]["mask"]["patch_size"]
    if cls_tokens is None:
        cls_tokens = pretraining_info["config"]["meta"].get("cls_tokens", 0)
    if reg_tokens is None:
        reg_tokens = pretraining_info["config"]["meta"].get("reg_tokens", 0)

    # -- Setup output directory
    folder = os.path.join(pretrain_folder, "domain_generalization/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    os.makedirs(folder, exist_ok=True)

    # -- wandb
    if use_wandb:
        import wandb

        wandb_run_name = f"{eval_tag}__" + os.path.basename(pretrain_folder.strip("/"))
        wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
        if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
            wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        wandb.init(
            project="bootleg",
            name=wandb_run_name,
            id=wandb_run_id,
            config=dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            dir=folder,
            job_type="domain_generalization",
            tags=["eval", "domain_generalization", dg_dataset, eval_tag],
            resume="never",
            settings=wandb.Settings(init_timeout=120),
        )
        log_gpu_diagnostics()

    # -- Load per-domain datasets
    train_transform = make_transforms(resolution, training=True, normalization=normalization, crop_scale=crop_scale)
    eval_transform = make_transforms(resolution, training=False, normalization=normalization)

    domain_datasets_train = fetch_domainbed_datasets(dg_dataset, root=root_path, transform=train_transform)
    domain_datasets_eval = fetch_domainbed_datasets(dg_dataset, root=root_path, transform=eval_transform)

    # ===================================================================== #
    # Leave-one-domain-out evaluation
    # ===================================================================== #

    all_results = {}
    split_accs = []

    for held_out_domain in domains:
        logger.info("=" * 60)
        logger.info(f"Leave-one-out: held-out domain = {held_out_domain}")
        logger.info("=" * 60)

        # Build training set from all domains except held-out
        train_domains = [d for d in domains if d != held_out_domain]
        train_datasets = [domain_datasets_train[d] for d in train_domains]
        train_dataset = torch.utils.data.ConcatDataset(train_datasets)

        # Test set is the held-out domain
        test_dataset = domain_datasets_eval[held_out_domain]

        logger.info(f"  Train domains: {train_domains} ({len(train_dataset)} samples)")
        logger.info(f"  Test domain: {held_out_domain} ({len(test_dataset)} samples)")

        best_acc, per_classifier_accs = train_and_evaluate_split(
            encoder=encoder,
            classifier_template_kwargs=classifiers_kwargs,
            train_dataset=train_dataset,
            test_dataset=test_dataset,
            device=device,
            world_size=world_size,
            rank=rank,
            num_classes=num_classes,
            cls_tokens=cls_tokens,
            reg_tokens=reg_tokens,
            batch_size=batch_size,
            num_workers=num_workers,
            num_epochs=num_epochs,
            amp_dtype=amp_dtype,
            use_grad_scaler=use_grad_scaler,
            global_seed=global_seed,
        )

        all_results[held_out_domain] = {
            "best_acc": best_acc,
            "per_classifier_accs": per_classifier_accs,
        }
        split_accs.append(best_acc)
        logger.info(f"  {held_out_domain} -> best acc: {best_acc:.2f}%")

    # Compute average across splits
    avg_acc = np.mean(split_accs) if split_accs else 0.0
    logger.info("=" * 60)
    logger.info(f"Average leave-one-out accuracy on {dg_dataset}: {avg_acc:.2f}%")
    for domain, result in all_results.items():
        logger.info(f"  {domain}: {result['best_acc']:.2f}%")
    logger.info("=" * 60)

    # Save results
    if rank == 0:
        results_file = os.path.join(folder, f"domain_gen_{dg_dataset}_r{rank}.csv")
        with open(results_file, "w") as f:
            f.write("held_out_domain,best_acc,per_classifier_accs\n")
            for domain, result in all_results.items():
                accs_str = ";".join(f"{a:.4f}" for a in result["per_classifier_accs"])
                f.write(f"{domain},{result['best_acc']:.4f},{accs_str}\n")
            f.write(f"average,{avg_acc:.4f},\n")
        logger.info(f"Results written to {results_file}")

        save_dict = {
            "dataset": dg_dataset,
            "results": all_results,
            "average_acc": avg_acc,
            "config": args_eval,
        }
        safe_torch_save(save_dict, os.path.join(folder, f"domain_gen_{dg_dataset}_results.pth.tar"))

    if use_wandb:
        log_dict = {
            f"DomainGen/{dg_dataset}/average_acc": avg_acc,
        }
        for domain, result in all_results.items():
            log_dict[f"DomainGen/{dg_dataset}/{domain}/best_acc"] = result["best_acc"]
        wandb.log(log_dict)
        wandb.finish(exit_code=0)
