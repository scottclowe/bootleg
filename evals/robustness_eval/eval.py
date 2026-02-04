"""
Robustness evaluation: train probe on clean ImageNet, evaluate on shifted test sets.

Evaluates a frozen pretrained encoder on:
- ImageNet-1k (clean validation)
- ImageNet-V2 (reproduction shift)
- ImageNet-R (rendition shift, 200 classes)
- ImageNet-Sketch (sketch domain shift)
- ImageNet-A (natural adversarial examples, 200 classes)
- ImageNet-C (15 corruption types x 5 severities)

Reports top-1 accuracy on each shifted set and mCE for ImageNet-C.
"""

import os
import time

_GLOBAL_T0 = time.time()

try:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
except Exception:
    pass

import logging
import pprint
import random

import numpy as np
import torch
import torch.multiprocessing as mp
import torchvision.transforms as transforms
from torch.nn.parallel import DistributedDataParallel

from evals._common.helper import init_model, load_checkpoint
from evals._common.third_party import load_pretrained_model as load_third_party_model
from evals.image_classification_frozen.eval import (
    init_opt,
    run_one_epoch,
)
from src.datasets.api import IMAGENET_C_CORRUPTION_TYPES
from src.datasets.image_dataset import make_image_dataloader
from src.models.classifiers import make_classifier_head
from src.utils.distributed import concat_all_gather, init_distributed
from src.utils.logging import CSVLogger

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)

DEFAULT_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

# AlexNet error rates on ImageNet-C for mCE normalization
# From https://github.com/hendrycks/robustness (Hendrycks & Dietterich, 2019)
ALEXNET_ERRORS = {
    "gaussian_noise": 0.886428,
    "shot_noise": 0.894468,
    "impulse_noise": 0.922640,
    "defocus_blur": 0.819880,
    "glass_blur": 0.826268,
    "motion_blur": 0.786120,
    "zoom_blur": 0.798360,
    "snow": 0.866816,
    "frost": 0.826572,
    "fog": 0.819324,
    "brightness": 0.564592,
    "contrast": 0.853204,
    "elastic_transform": 0.646056,
    "pixelate": 0.717840,
    "jpeg_compression": 0.606500,
}

# ImageNet-R and ImageNet-A use a 200-class subset of ImageNet-1k.
# These are the ImageNet class indices that map to the 200 classes.
# fmt: off
IMAGENET_R_CLASS_INDICES = [
    1, 2, 4, 6, 8, 9, 11, 13, 22, 23, 26, 29, 31, 39, 47, 63, 71, 76, 79, 84,
    90, 94, 96, 97, 99, 100, 105, 107, 113, 122, 125, 130, 132, 144, 145, 147,
    148, 150, 151, 155, 160, 163, 171, 172, 178, 187, 195, 199, 203, 207, 208,
    219, 231, 232, 234, 235, 242, 245, 247, 250, 251, 254, 259, 260, 263, 265,
    267, 269, 276, 277, 281, 288, 289, 291, 292, 293, 296, 299, 301, 308, 309,
    310, 311, 314, 315, 319, 323, 327, 330, 334, 335, 337, 338, 340, 341, 344,
    347, 353, 355, 361, 362, 365, 366, 367, 368, 372, 388, 390, 393, 397, 401,
    407, 413, 414, 425, 428, 430, 435, 437, 441, 447, 448, 457, 462, 463, 469,
    470, 471, 474, 480, 487, 488, 492, 496, 514, 516, 528, 530, 539, 542, 543,
    549, 552, 557, 561, 562, 569, 572, 573, 575, 579, 589, 606, 607, 609, 614,
    626, 627, 640, 641, 642, 643, 658, 668, 677, 682, 684, 687, 701, 704, 719,
    736, 746, 749, 752, 758, 763, 765, 768, 773, 774, 776, 779, 780, 786, 792,
    797, 802, 803, 804, 813, 815, 820, 823, 831, 833, 835, 839, 845, 847, 850,
    859, 862, 870, 879, 880, 888, 890, 897, 900, 907, 913, 924, 932, 933, 934,
    937, 943, 945, 947, 951, 954, 956, 957, 959, 971, 972, 980, 981, 984, 986,
    987, 988,
]

IMAGENET_A_CLASS_INDICES = [
    6, 11, 13, 15, 17, 22, 23, 27, 30, 37, 39, 42, 47, 50, 57, 70, 71, 76, 79,
    89, 90, 94, 96, 97, 99, 105, 107, 108, 110, 113, 124, 125, 130, 132, 143,
    144, 150, 151, 207, 234, 235, 254, 277, 283, 287, 291, 295, 298, 301, 306,
    307, 308, 309, 310, 311, 313, 314, 315, 317, 319, 323, 324, 326, 327, 330,
    334, 335, 336, 347, 361, 363, 372, 378, 386, 397, 400, 401, 402, 404, 407,
    411, 416, 417, 420, 425, 428, 430, 437, 438, 445, 456, 457, 461, 462, 470,
    472, 483, 486, 488, 492, 496, 514, 516, 528, 530, 539, 542, 543, 549, 552,
    557, 561, 562, 569, 572, 573, 575, 579, 589, 606, 607, 609, 614, 626, 627,
    640, 641, 642, 643, 658, 668, 677, 682, 684, 687, 701, 704, 719, 736, 746,
    749, 752, 758, 763, 765, 768, 773, 774, 776, 779, 780, 786, 792, 797, 802,
    803, 804, 813, 815, 820, 823, 831, 833, 835, 839, 845, 847, 850, 859, 862,
    870, 879, 880, 888, 890, 897, 900, 907, 913, 924, 932, 933, 934, 937, 943,
    945, 947, 951, 954, 956, 957, 959, 971, 972, 980, 981, 984, 986, 987, 988,
]
# fmt: on


def make_eval_transform(resolution, normalization=None):
    """Create evaluation transform (resize + center crop + normalize)."""
    if normalization is None:
        normalization = DEFAULT_NORMALIZATION
    return transforms.Compose(
        [
            transforms.Resize(size=int(np.round(resolution * 256 / 224))),
            transforms.CenterCrop(size=resolution),
            transforms.ToTensor(),
            transforms.Normalize(normalization[0], normalization[1]),
        ]
    )


def evaluate_dataset(
    encoder,
    classifiers,
    device,
    dataset_name,
    root_path,
    image_folder,
    resolution,
    batch_size,
    world_size,
    rank,
    num_workers,
    amp_dtype,
    normalization=None,
    class_indices=None,
):
    """
    Evaluate encoder + classifiers on a single dataset.

    Parameters
    ----------
    class_indices : list of int, optional
        If provided, only evaluate on predictions for these ImageNet-1k class indices.
        Used for ImageNet-R (200 classes) and ImageNet-A (200 classes) where the
        dataset only contains a subset of ImageNet-1k classes.

    Returns
    -------
    top1_accs : list of float
        Top-1 accuracy for each classifier.
    """
    if amp_dtype is None:
        amp_dtype = torch.float32
        use_amp = False
    else:
        use_amp = True

    transform = make_eval_transform(resolution, normalization)

    _, data_loader, _ = make_image_dataloader(
        dataset_name=dataset_name,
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

    encoder.eval()
    for c in classifiers:
        c.eval()

    encoder_kwargs = {}
    if hasattr(encoder, "module") and hasattr(encoder.module, "reg_tokens") or hasattr(encoder, "reg_tokens"):
        encoder_kwargs["remove_reg_tokens"] = False

    dataset_length = len(data_loader.dataset)
    running_total_samples = 0
    total_correct = [0 for _ in classifiers]
    total_seen = 0

    with torch.no_grad():
        for _itr, data in enumerate(data_loader):
            imgs, labels = data[0], data[1]
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                features = encoder(imgs, **encoder_kwargs)
                outputs = [c(features) for c in classifiers]

            for ci, output in enumerate(outputs):
                if class_indices is not None:
                    # Restrict predictions to the relevant class indices
                    output = output[:, class_indices]
                preds = output.max(dim=1).indices

                if world_size > 1:
                    all_preds = concat_all_gather(preds.unsqueeze(0), dim=1).squeeze(0)
                    all_labels = concat_all_gather(labels)
                else:
                    all_preds = preds
                    all_labels = labels

                real_samples = min(len(all_labels), dataset_length - running_total_samples)
                all_preds = all_preds[:real_samples]
                all_labels = all_labels[:real_samples]

                total_correct[ci] += int(all_preds.eq(all_labels).sum())

            real_samples = min(len(all_labels), dataset_length - running_total_samples)
            running_total_samples += real_samples
            total_seen += real_samples

    top1_accs = [100.0 * c / total_seen for c in total_correct]
    return top1_accs


def main(args_eval, resume_preempt=False, timeout=None, pretrained_checkpoint=None, third_party_checkpoint=None):

    if third_party_checkpoint is not None:
        logger.info(
            f"Using third-party checkpoint override: {third_party_checkpoint} with checkpoint {pretrained_checkpoint}"
        )
        args_eval["pretrain"]["folder"] = os.path.join(str(third_party_checkpoint), pretrained_checkpoint)
        args_eval["pretrain"]["checkpoint"] = pretrained_checkpoint
    elif pretrained_checkpoint is not None:
        logger.info(f"Using pretrained checkpoint override: {pretrained_checkpoint}")
        pretrain_folder, ckp_fname = os.path.split(pretrained_checkpoint)
        args_eval["pretrain"]["folder"] = pretrain_folder
        args_eval["pretrain"]["checkpoint"] = ckp_fname

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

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
    dataset_name = args_data["dataset_name"]
    num_classes = args_data["num_classes"]
    root_path = args_data["root_path"]
    image_folder = args_data.get("image_folder", None)
    resolution = args_data["resolution"] = args_data.get("resolution", args_data.get("crop_size", 224))
    crop_scale = args_data["crop_scale"] = args_data.get("crop_scale", (0.08, 1.0))
    auto_augment = args_data["auto_augment"] = args_data.get("auto_augment", False)
    interpolation = args_data["interpolation"] = args_data.get("interpolation", "bilinear")
    re_prob = args_data["re_prob"] = args_data.get("re_prob", 0.0)
    normalization = args_data["normalization"] = args_data.get("normalization", None)
    persistent_workers = args_data["persistent_workers"] = args_data.get("persistent_workers", True)
    use_multi_epochs_loader = args_data["use_multi_epochs_loader"] = args_data.get("use_multi_epochs_loader", False)
    random_rotation_90 = args_data["random_rotation_90"] = args_data.get("random_rotation_90", False)

    # -- ROBUSTNESS EVAL CONFIG
    args_robustness = args_eval.get("robustness", {})
    eval_datasets = args_robustness.get(
        "eval_datasets",
        ["imagenet-v2", "imagenet-r", "imagenet-sketch", "imagenet-a"],
    )
    eval_imagenet_c = args_robustness.get("eval_imagenet_c", True)
    imagenet_c_severities = args_robustness.get("imagenet_c_severities", [1, 2, 3, 4, 5])

    # -- OPTIMIZATION
    args_opt = args_eval["optimization"]
    total_batch_size = args_opt["batch_size"]
    num_epochs = args_opt["num_epochs"]
    use_bfloat16 = args_opt["use_bfloat16"]
    use_grad_scaler_default = False
    if use_bfloat16 == "bfloat16":
        amp_dtype = args_opt["use_bfloat16"] = torch.bfloat16
    elif use_bfloat16:
        if use_bfloat16 != "float16":
            msg = "Defaulting to using AMP with float16 for legacy reasons."
            logger.warning(msg)
        amp_dtype = args_opt["use_bfloat16"] = torch.float16
        use_grad_scaler_default = True
    else:
        amp_dtype = None
    use_grad_scaler = args_opt["use_grad_scaler"] = args_opt.get("use_grad_scaler", use_grad_scaler_default)
    args_opt["label_smoothing"] = args_opt.get("label_smoothing", 0.0)
    args_opt["mixup"] = args_opt.get("mixup", 0.0)
    args_opt["cutmix"] = args_opt.get("cutmix", 0.0)
    classifiers_kwargs = args_eval["classifiers"] = args_eval.get("classifiers", args_opt.get("multihead_kwargs"))

    # -- ENCODER OVERWRITE ARGS
    args_eval.setdefault("encoder", {})
    drop_path_rate = args_eval["encoder"]["drop_path_rate"] = args_eval["encoder"].get("drop_path_rate", 0.0)
    remove_final_norm = args_eval["encoder"]["remove_final_norm"] = args_eval["encoder"].get("remove_final_norm", False)

    global_seed = args_eval.get("seed", 0)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    resume_checkpoint = args_eval.get("resume_checkpoint", False) or resume_preempt
    r_file = args_eval.get("read_checkpoint", None)

    # -- LOGGING
    args_logging = args_eval["logging"]
    eval_tag = args_logging["tag"] = args_logging.get("tag", args_eval.get("tag", None))
    write_tag = "robustness"
    use_wandb = args_logging["wandb"] = args_logging.get("use_wandb", False)

    if eval_tag is not None:
        pass
    elif args_eval.get("config_file") is not None:
        config_filename = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
        eval_tag = args_logging["tag"] = config_filename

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
    if total_batch_size % world_size != 0:
        raise ValueError(f"Total batch size {total_batch_size} must be divisible by world size {world_size}")
    batch_size = total_batch_size // world_size
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    if rank > 0:
        logger.setLevel(logging.ERROR)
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
            if is_post_norm:
                logger.warning("Skipping remove_final_norm for POST-norm model")
            else:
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
        model_name = args_eval["pretrain"]["model_name"] = pretraining_info["config"]["meta"]["model_name"]
    if patch_size is None:
        patch_size = args_eval["pretrain"]["patch_size"] = pretraining_info["config"]["mask"]["patch_size"]
    if cls_tokens is None:
        cls_tokens = args_eval["pretrain"]["cls_tokens"] = pretraining_info["config"]["meta"].get("cls_tokens", 0)
    if reg_tokens is None:
        reg_tokens = args_eval["pretrain"]["reg_tokens"] = pretraining_info["config"]["meta"].get("reg_tokens", 0)

    # -- init classifiers
    classifiers = []
    classifiers_kwargs_use = []
    for ckwargs in classifiers_kwargs:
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
        ckwargs["classifier_type"] = classifier_type
        ckwargs["classifier_type_sh"] = classifier_type_sh

        classifier = classifier.to(device)
        classifiers.append(classifier)

        lr_code = f"{ckwargs['lr_ref']}"
        if ckwargs.get("lr_start") is not None and ckwargs["lr_start"] != ckwargs["lr_ref"]:
            lr_code = f"{ckwargs['lr_start']},{lr_code}"
        if ckwargs.get("lr_final") is not None and ckwargs["lr_final"] != ckwargs["lr_ref"]:
            lr_code = f"{lr_code},{ckwargs['lr_final']}"
        wd_code = f"{ckwargs['wd_ref']}"
        if ckwargs.get("start_wd") is not None and ckwargs["start_wd"] != ckwargs["wd_ref"]:
            wd_code = f"{ckwargs['start_wd']},{wd_code}"
        if ckwargs.get("wd_final") is not None and ckwargs["wd_final"] != ckwargs["wd_ref"]:
            wd_code = f"{wd_code},{ckwargs['wd_final']}"
        classifier_code = f"{classifier_code}_lr{lr_code}_wd{wd_code}_wu{ckwargs['warmup']}"
        ckwargs["classifier_code"] = classifier_code
        classifiers_kwargs_use.append(ckwargs)

    classifiers_kwargs = classifiers_kwargs_use
    logger.info(f"Using {len(classifiers)} classifiers")

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "robustness_eval/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
    log_file = os.path.join(folder, f"{write_tag}_r{rank}.csv")
    latest_path = os.path.join(folder, f"{write_tag}-latest.pth.tar")

    # Check for existing checkpoint (from probe training phase)
    possible_ckpt_paths = []
    if resume_checkpoint:
        possible_ckpt_paths.append(latest_path)
    if r_file is not None:
        r_file = os.path.join(folder, r_file)
        possible_ckpt_paths.append(r_file)
    load_model = False
    load_path = None
    for possible_ckpt_path in possible_ckpt_paths:
        if os.path.exists(possible_ckpt_path):
            load_model = True
            load_path = possible_ckpt_path
            logger.info(f"Will load checkpoint from {possible_ckpt_path}")
            break

    start_epoch = 0
    if load_model:
        checkpoint = torch.load(load_path, map_location=torch.device("cpu"))
        start_epoch = checkpoint["epoch"]

    random.seed(global_seed + rank + start_epoch * world_size)
    np.random.seed(global_seed + rank + start_epoch * world_size)
    torch.manual_seed(global_seed + rank + start_epoch * world_size)

    # ===================================================================== #
    # PHASE 1: Train probe on clean ImageNet-1k
    # ===================================================================== #

    from evals.image_classification_frozen.eval import make_dataloader

    train_loader = make_dataloader(
        dataset_name=dataset_name,
        root_path=root_path,
        resolution=resolution,
        crop_scale=crop_scale,
        auto_augment=auto_augment,
        interpolation=interpolation,
        re_prob=re_prob,
        image_folder=image_folder,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        training=True,
        normalization=normalization,
        use_multi_epochs_loader=use_multi_epochs_loader,
        epoch=start_epoch,
        seed=global_seed,
        random_rotation_90=random_rotation_90,
    )
    val_loader = make_dataloader(
        dataset_name=dataset_name,
        root_path=root_path,
        resolution=resolution,
        image_folder=image_folder,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        training=False,
        normalization=normalization,
        use_multi_epochs_loader=use_multi_epochs_loader,
    )
    ipe = len(train_loader)
    logger.info(f"Dataloader created... iterations per epoch: {ipe}")

    optimizers, scalers, schedulers, wd_schedulers = init_opt(
        classifiers=classifiers,
        opt_kwargs=classifiers_kwargs,
        iterations_per_epoch=ipe,
        num_epochs=num_epochs,
        use_grad_scaler=use_grad_scaler,
    )

    criterion = torch.nn.CrossEntropyLoss()

    if rank == 0:
        csv_logger = CSVLogger(log_file, ("%d", "epoch"), ("%.5f", "train"), ("%.5f", "val"))

    wandb_run_id = None
    if load_model:
        _, classifiers, optimizers, scalers, start_epoch, wandb_run_id = load_checkpoint(
            encoder=None,
            classifiers=classifiers,
            opt=optimizers,
            scalers=scalers,
            checkpoint=checkpoint,
        )
        for _ in range(start_epoch * ipe):
            [s.step() for s in schedulers]
            [wds.step() for wds in wd_schedulers]

    # -- wandb
    if use_wandb:
        import wandb

        wandb_run_name = f"{eval_tag}__" + os.path.basename(pretrain_folder.strip("/"))
        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "robustness_eval", eval_tag]
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": args_eval,
            "dir": folder,
            "job_type": "robustness",
            "tags": tags,
        }
        if start_epoch == 0:
            wandb_args["resume"] = "never"
        elif wandb_run_id is not None:
            wandb_args["resume"] = "must"
        wandb.init(**wandb_args)

    def save_checkpoint(epoch, robustness_results=None):
        all_classifier_dicts = [c.state_dict() for c in classifiers]
        all_opt_dicts = [o.state_dict() for o in optimizers]
        save_dict = {
            "classifiers": all_classifier_dicts,
            "opt": all_opt_dicts,
            "scaler": None if scalers is None else [s.state_dict() for s in scalers],
            "epoch": epoch,
            "batch_size": batch_size,
            "world_size": world_size,
            "config": args_eval,
            "run_id": wandb_run_id,
        }
        if robustness_results is not None:
            save_dict["robustness_results"] = robustness_results
        if rank == 0:
            torch.save(save_dict, latest_path)

    classifiers_ddp = [DistributedDataParallel(classifier, static_graph=True) for classifier in classifiers]

    # Train probe
    for epoch in range(start_epoch, num_epochs):
        logger.info("Epoch %d" % (epoch + 1))
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        random.seed(global_seed + rank + epoch * world_size)
        np.random.seed(global_seed + rank + epoch * world_size)
        torch.manual_seed(global_seed + rank + epoch * world_size)

        train_acc, total_batches = run_one_epoch(
            device=device,
            training=True,
            encoder=encoder,
            classifiers=classifiers_ddp,
            scalers=scalers,
            optimizers=optimizers,
            schedulers=schedulers,
            wd_schedulers=wd_schedulers,
            data_loader=train_loader,
            amp_dtype=amp_dtype,
            finetuning=False,
            criterion=criterion,
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            classifiers_kwargs=classifiers_kwargs,
            wandb_prefix="Robustness",
        )

        val_acc, _ = run_one_epoch(
            device=device,
            training=False,
            encoder=encoder,
            classifiers=classifiers_ddp,
            scalers=scalers,
            optimizers=optimizers,
            schedulers=schedulers,
            wd_schedulers=wd_schedulers,
            data_loader=val_loader,
            amp_dtype=amp_dtype,
            finetuning=False,
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            total_batches=total_batches,
            classifiers_kwargs=classifiers_kwargs,
            wandb_prefix="Robustness",
        )

        logger.info("[%5d] train: %.3f%% val: %.3f%%" % (epoch + 1, train_acc, val_acc))
        if rank == 0:
            csv_logger.log(epoch + 1, train_acc, val_acc)
        save_checkpoint(epoch + 1)

    # ===================================================================== #
    # PHASE 2: Evaluate on shifted test sets
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting robustness evaluation on shifted test sets")
    logger.info("=" * 60)

    # Use the unwrapped classifiers (not DDP) for evaluation
    for c in classifiers:
        c.eval()

    robustness_results = {}
    robustness_csv_file = os.path.join(folder, f"robustness_results_r{rank}.csv")

    # Evaluate on clean ImageNet val (already done above, but re-evaluate with the final model)
    clean_accs = evaluate_dataset(
        encoder=encoder,
        classifiers=classifiers,
        device=device,
        dataset_name=dataset_name,
        root_path=root_path,
        image_folder=image_folder,
        resolution=resolution,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        amp_dtype=amp_dtype,
        normalization=normalization,
    )
    robustness_results["imagenet_clean"] = clean_accs
    logger.info(f"ImageNet clean: {[f'{a:.2f}%' for a in clean_accs]}")

    # Evaluate on shifted test sets
    for eval_ds in eval_datasets:
        ds_key = eval_ds.lower().replace("-", "").replace("_", "")

        # Determine class indices for subset evaluation
        class_indices = None
        if ds_key in ["imagenetr", "imagenetrendition"]:
            class_indices = IMAGENET_R_CLASS_INDICES
        elif ds_key == "imageneta":
            class_indices = IMAGENET_A_CLASS_INDICES

        try:
            accs = evaluate_dataset(
                encoder=encoder,
                classifiers=classifiers,
                device=device,
                dataset_name=eval_ds,
                root_path=root_path,
                image_folder=None,
                resolution=resolution,
                batch_size=batch_size,
                world_size=world_size,
                rank=rank,
                num_workers=num_workers,
                amp_dtype=amp_dtype,
                normalization=normalization,
                class_indices=class_indices,
            )
            robustness_results[eval_ds] = accs
            logger.info(f"{eval_ds}: {[f'{a:.2f}%' for a in accs]}")
        except Exception as e:
            logger.warning(f"Failed to evaluate {eval_ds}: {e}")

    # Evaluate on ImageNet-C
    if eval_imagenet_c:
        corruption_errors = {}  # {corruption_type: {severity: [error_rates]}}
        for corruption_type in IMAGENET_C_CORRUPTION_TYPES:
            corruption_errors[corruption_type] = {}
            for severity in imagenet_c_severities:
                ds_name = f"ImageNet-C-{corruption_type}-{severity}"
                ds_key = f"imagenetc{corruption_type.replace('_', '')}{severity}"
                try:
                    accs = evaluate_dataset(
                        encoder=encoder,
                        classifiers=classifiers,
                        device=device,
                        dataset_name=ds_key,
                        root_path=root_path,
                        image_folder=None,
                        resolution=resolution,
                        batch_size=batch_size,
                        world_size=world_size,
                        rank=rank,
                        num_workers=num_workers,
                        amp_dtype=amp_dtype,
                        normalization=normalization,
                    )
                    errors = [100.0 - a for a in accs]
                    corruption_errors[corruption_type][severity] = errors
                    robustness_results[f"imagenet_c_{corruption_type}_{severity}"] = accs
                    logger.info(f"ImageNet-C {corruption_type} sev={severity}: {[f'{a:.2f}%' for a in accs]}")
                except Exception as e:
                    logger.warning(f"Failed to evaluate ImageNet-C {corruption_type} sev={severity}: {e}")

        # Compute mCE (mean Corruption Error) for each classifier
        num_classifiers = len(classifiers)
        mce_per_classifier = [[] for _ in range(num_classifiers)]
        per_corruption_ce = {}

        for corruption_type in IMAGENET_C_CORRUPTION_TYPES:
            if corruption_type not in corruption_errors or not corruption_errors[corruption_type]:
                continue

            alexnet_err = ALEXNET_ERRORS.get(corruption_type, 1.0)

            for ci in range(num_classifiers):
                # Average error across severities for this corruption
                sev_errors = []
                for severity in imagenet_c_severities:
                    if severity in corruption_errors[corruption_type]:
                        sev_errors.append(corruption_errors[corruption_type][severity][ci])
                if sev_errors:
                    mean_error = np.mean(sev_errors) / 100.0  # Convert to fraction
                    ce = mean_error / alexnet_err
                    mce_per_classifier[ci].append(ce)

                    if ci == 0:
                        per_corruption_ce[corruption_type] = ce

        mce_values = [np.mean(mce_list) * 100.0 if mce_list else float("nan") for mce_list in mce_per_classifier]
        robustness_results["mCE"] = mce_values
        logger.info(f"mCE: {[f'{v:.2f}' for v in mce_values]}")

        # Log per-corruption CE
        for ct, ce in per_corruption_ce.items():
            logger.info(f"  CE({ct}): {ce * 100:.2f}")

    # Save results
    save_checkpoint(num_epochs, robustness_results=robustness_results)

    # Write results CSV
    if rank == 0:
        with open(robustness_csv_file, "w") as f:
            f.write("dataset,classifier_idx,accuracy\n")
            for ds_name, accs in robustness_results.items():
                if isinstance(accs, list):
                    for ci, acc in enumerate(accs):
                        f.write(f"{ds_name},{ci},{acc:.4f}\n")
        logger.info(f"Results written to {robustness_csv_file}")

    # Log to wandb
    if use_wandb:
        log_dict = {}
        for ds_name, accs in robustness_results.items():
            if isinstance(accs, list):
                for ci, acc in enumerate(accs):
                    maybe_code = "" if len(classifiers_kwargs) == 1 else f"/{classifiers_kwargs[ci]['classifier_code']}"
                    log_dict[f"Robustness/{ds_name}{maybe_code}/top1"] = acc
                # Best across classifiers
                log_dict[f"Robustness/{ds_name}/best_top1"] = max(accs)
        wandb.log(log_dict, step=total_batches)
        wandb.finish(exit_code=0)
