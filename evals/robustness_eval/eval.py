"""
Robustness evaluation: evaluate pretrained probes on shifted test sets.

Evaluates a frozen pretrained encoder with pretrained classifier heads on:
- ImageNet-1k (clean validation)
- ImageNet-V2 (reproduction shift)
- ImageNet-R (rendition shift, 200 classes)
- ImageNet-Sketch (sketch domain shift)
- ImageNet-A (natural adversarial examples, 200 classes)
- ImageNet-C (15 corruption types x 5 severities)

Reports top-1 accuracy on each shifted set and mCE for ImageNet-C.

For each classifier type, reports:
- Best accuracy across all heads of that type
- Accuracy of the head that was best on IN-1k val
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
import torch.distributed as dist
import torch.multiprocessing as mp
import torchvision.transforms as transforms

from evals._common.helper import init_model
from evals._common.third_party import load_pretrained_model as load_third_party_model
from src.datasets.api import IMAGENET_C_CORRUPTION_TYPES
from src.datasets.image_dataset import make_image_dataloader
from src.models.classifiers import make_classifier_head
from src.utils.distributed import concat_all_gather, init_distributed

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)

DEFAULT_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

# AlexNet error rates on ImageNet-C for mCE normalization (mean across 5 severities)
# Source: https://github.com/hendrycks/robustness/issues/10
ALEXNET_ERRORS = {
    # Original 15 corruptions (Hendrycks & Dietterich, ICLR 2019)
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
    # Extra corruptions
    "speckle_noise": 0.845388,
    "gaussian_blur": 0.787108,
    "spatter": 0.717512,
    "saturate": 0.658248,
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


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
    probe_checkpoint=None,
):
    # ----------------------------------------------------------------------- #
    # Load probe checkpoint first to infer/validate encoder path
    # ----------------------------------------------------------------------- #

    probe_checkpoint_path = probe_checkpoint or args_eval.get("probe_checkpoint")
    if probe_checkpoint_path is None:
        raise ValueError("--probe-checkpoint is required. Provide a path to a trained probe checkpoint.")
    logger.info(f"Loading probe checkpoint from: {probe_checkpoint_path}")

    probe_ckpt = torch.load(probe_checkpoint_path, map_location="cpu")
    probe_config = probe_ckpt.get("config", {})
    probe_pretrain = probe_config.get("pretrain", {})

    # Detect if this is a fine-tuned checkpoint (has encoder weights) vs frozen probe (no encoder)
    is_finetuned = "encoder" in probe_ckpt
    if is_finetuned:
        logger.info("Detected fine-tuned checkpoint (contains encoder weights)")

    # For frozen probes, we need to load encoder from pretrain checkpoint
    # For fine-tuned models, encoder is in the checkpoint itself
    if not is_finetuned:
        # Infer model name from probe config when using third-party checkpoint
        if third_party_checkpoint is not None and pretrained_checkpoint is None:
            pretrained_checkpoint = probe_pretrain.get("checkpoint")
            if pretrained_checkpoint:
                logger.info(f"Inferred model name from probe config: {pretrained_checkpoint}")
            else:
                raise ValueError(
                    "--third-party-checkpoint requires --pretrained-checkpoint (model name), "
                    "and probe config does not contain checkpoint info."
                )

        # Infer encoder checkpoint from probe config if not provided
        if pretrained_checkpoint is None and third_party_checkpoint is None:
            probe_folder = probe_pretrain.get("folder")
            probe_ckp = probe_pretrain.get("checkpoint")
            if probe_folder and probe_ckp:
                pretrained_checkpoint = os.path.join(probe_folder, probe_ckp)
                logger.info(f"Inferred encoder checkpoint from probe config: {pretrained_checkpoint}")
            else:
                raise ValueError(
                    "No --pretrained-checkpoint provided and probe checkpoint does not contain encoder path. "
                    "Please provide --pretrained-checkpoint explicitly."
                )

        # Validate encoder checkpoint matches probe config if both are provided
        if pretrained_checkpoint is not None and probe_pretrain:
            probe_encoder_path = os.path.join(
                probe_pretrain.get("folder", ""),
                probe_pretrain.get("checkpoint", ""),
            )
            # Normalize paths for comparison
            cli_path = os.path.normpath(os.path.expanduser(pretrained_checkpoint))
            probe_path = os.path.normpath(os.path.expanduser(probe_encoder_path))
            if cli_path != probe_path:
                raise ValueError(
                    f"Encoder checkpoint mismatch!\n"
                    f"  --pretrained-checkpoint: {cli_path}\n"
                    f"  Probe was trained with:  {probe_path}\n"
                    f"Use the same encoder the probe was trained on, or omit --pretrained-checkpoint to auto-infer."
                )

    # Validate checkpoint_key matches probe config if specified in eval config
    eval_checkpoint_key = args_eval.get("pretrain", {}).get("checkpoint_key")
    probe_checkpoint_key = probe_pretrain.get("checkpoint_key")
    if eval_checkpoint_key is not None and probe_checkpoint_key is not None:
        if eval_checkpoint_key != probe_checkpoint_key:
            raise ValueError(
                f"checkpoint_key mismatch!\n"
                f"  Eval config specifies: {eval_checkpoint_key}\n"
                f"  Probe was trained with: {probe_checkpoint_key}\n"
                f"Remove checkpoint_key from eval config to inherit from probe checkpoint."
            )

    # Now apply the checkpoint overrides
    args_eval.setdefault("pretrain", {})
    if third_party_checkpoint is not None:
        logger.info(
            f"Using third-party checkpoint override: {third_party_checkpoint} with checkpoint {pretrained_checkpoint}"
        )
        args_eval["pretrain"]["folder"] = os.path.join(str(third_party_checkpoint), pretrained_checkpoint)
        args_eval["pretrain"]["checkpoint"] = pretrained_checkpoint
    elif pretrained_checkpoint is not None:
        logger.info(f"Using pretrained checkpoint: {pretrained_checkpoint}")
        pretrain_folder, ckp_fname = os.path.split(pretrained_checkpoint)
        args_eval["pretrain"]["folder"] = pretrain_folder
        args_eval["pretrain"]["checkpoint"] = ckp_fname

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- PRETRAIN
    # Inherit checkpoint_key and use_sdpa from probe config if not specified in eval config
    args_pretrain = args_eval["pretrain"]
    checkpoint_key = args_pretrain["checkpoint_key"] = args_pretrain.get(
        "checkpoint_key", probe_pretrain.get("checkpoint_key", "target_encoder")
    )
    model_name = args_pretrain.get("model_name", None)
    patch_size = args_pretrain.get("patch_size", None)
    cls_tokens = args_pretrain.get("cls_tokens", None)
    reg_tokens = args_pretrain.get("reg_tokens", None)
    pretrain_folder = args_pretrain["folder"]
    ckp_fname = args_pretrain["checkpoint"]
    use_sdpa = args_pretrain["use_sdpa"] = args_pretrain.get("use_sdpa", probe_pretrain.get("use_sdpa", True))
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
    normalization = args_data["normalization"] = args_data.get("normalization", None)

    # -- ROBUSTNESS EVAL CONFIG
    args_robustness = args_eval.get("robustness", {})
    eval_datasets = args_robustness["eval_datasets"] = args_robustness.get(
        "eval_datasets",
        ["imagenet-v2", "imagenet-r", "imagenet-sketch", "imagenet-a", "imagenet-c"],
    )
    imagenet_c_severities = args_robustness.get("imagenet_c_severities", [1, 2, 3, 4, 5])

    # -- OPTIMIZATION (only for AMP dtype and batch size)
    args_opt = args_eval.get("optimization", {})
    total_batch_size = args_opt.get("batch_size", 256)
    amp_dtype = args_opt.get("use_bfloat16", None)
    if amp_dtype == "float16":
        amp_dtype = torch.float16
    elif amp_dtype:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None

    # Get classifiers config from probe checkpoint if not specified in eval config
    classifiers_kwargs = args_eval.get("classifiers", [])
    if not classifiers_kwargs:
        classifiers_kwargs = probe_config.get("classifiers", [])

    # -- ENCODER OVERWRITE ARGS
    args_eval.setdefault("encoder", {})
    drop_path_rate = args_eval["encoder"]["drop_path_rate"] = args_eval["encoder"].get("drop_path_rate", 0.0)
    remove_final_norm = args_eval["encoder"]["remove_final_norm"] = args_eval["encoder"].get("remove_final_norm", False)

    global_seed = args_eval.get("seed", 0)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    # -- LOGGING
    args_logging = args_eval.get("logging", {})
    eval_tag = args_logging["tag"] = args_logging.get("tag", args_eval.get("tag", None))
    write_tag = "robustness"
    use_wandb = args_logging.get("use_wandb", False)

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
    if not classifiers_kwargs:
        raise ValueError(
            "No classifiers configuration found. Specify in eval config or ensure probe checkpoint contains config."
        )

    # -- Initialize encoder
    if is_finetuned:
        # For fine-tuned checkpoints, load encoder from the checkpoint itself
        from src.models import vision_transformer as vit

        # Get architecture parameters from the fine-tune config's pretrain section
        ft_pretrain = probe_pretrain
        ft_meta = probe_config.get("meta", ft_pretrain)  # Fallback to pretrain for older configs

        # Build encoder args from checkpoint config
        encoder_model_name = model_name or ft_meta.get("model_name") or ft_pretrain.get("model_name")
        encoder_args = {
            "img_size": resolution,
            "patch_size": patch_size or ft_pretrain.get("patch_size"),
            "cls_tokens": (
                cls_tokens if cls_tokens is not None else ft_meta.get("cls_tokens", ft_pretrain.get("cls_tokens", 0))
            ),
            "reg_tokens": (
                reg_tokens if reg_tokens is not None else ft_meta.get("reg_tokens", ft_pretrain.get("reg_tokens", 0))
            ),
            "use_rope": ft_meta.get("use_rope", ft_pretrain.get("use_rope", False)),
            "use_layer_scale": ft_meta.get("use_layer_scale", ft_pretrain.get("use_layer_scale", False)),
            "use_sdpa": use_sdpa,
            "drop_path_rate": drop_path_rate,
        }
        if eval_in_chans is not None:
            encoder_args["in_chans"] = eval_in_chans

        logger.info(f"Creating encoder {encoder_model_name} from fine-tuned checkpoint config")
        encoder = vit.__dict__[encoder_model_name](**encoder_args)

        # Load encoder weights from checkpoint
        encoder_state_dict = probe_ckpt["encoder"]
        encoder_state_dict = {k.replace("module.", ""): v for k, v in encoder_state_dict.items()}
        msg = encoder.load_state_dict(encoder_state_dict, strict=True)
        logger.info(f"Loaded encoder weights from fine-tuned checkpoint with msg: {msg}")

        if remove_final_norm:
            encoder.norm = torch.nn.Identity()

        encoder.to(device)
        pretraining_info = {
            "epoch": probe_ckpt.get("epoch", 0),
            "config": probe_config,
            "run_id": probe_ckpt.get("run_id", None),
        }
    elif third_party_checkpoint is not None:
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

    # Extract model info from pretraining_info if not already set
    # For pretrain checkpoints: config has "meta" and "mask" sections
    # For fine-tuned checkpoints: config is an eval config with "pretrain" section
    pt_config = pretraining_info.get("config", {})
    if "meta" in pt_config:
        # Pretrain config structure
        config_meta = pt_config["meta"]
        config_mask = pt_config.get("mask", {})
    else:
        # Fine-tune eval config structure - use pretrain section
        config_meta = pt_config.get("pretrain", {})
        config_mask = config_meta

    if model_name is None:
        model_name = args_eval["pretrain"]["model_name"] = config_meta.get("model_name")
    if patch_size is None:
        patch_size = args_eval["pretrain"]["patch_size"] = config_mask.get("patch_size")
    if cls_tokens is None:
        cls_tokens = args_eval["pretrain"]["cls_tokens"] = config_meta.get("cls_tokens", 0)
    if reg_tokens is None:
        reg_tokens = args_eval["pretrain"]["reg_tokens"] = config_meta.get("reg_tokens", 0)

    # -- Initialize classifiers and load weights from probe checkpoint
    classifiers = []
    classifiers_kwargs_use = []
    classifier_state_dicts = probe_ckpt["classifiers"]

    if len(classifiers_kwargs) != len(classifier_state_dicts):
        raise ValueError(
            f"Mismatch between classifier configs ({len(classifiers_kwargs)}) "
            f"and checkpoint state dicts ({len(classifier_state_dicts)}). "
            f"Ensure the eval config matches the probe checkpoint."
        )

    for ci, ckwargs in enumerate(classifiers_kwargs):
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

        # Load pretrained weights
        classifier.load_state_dict(classifier_state_dicts[ci], strict=True)
        classifier = classifier.to(device)
        classifier.eval()
        classifiers.append(classifier)

        # Build classifier code for identification
        lr_code = f"{ckwargs.get('lr_ref', 0)}"
        if ckwargs.get("lr_start") is not None and ckwargs["lr_start"] != ckwargs.get("lr_ref"):
            lr_code = f"{ckwargs['lr_start']},{lr_code}"
        if ckwargs.get("lr_final") is not None and ckwargs["lr_final"] != ckwargs.get("lr_ref"):
            lr_code = f"{lr_code},{ckwargs['lr_final']}"
        wd_code = f"{ckwargs.get('wd_ref', 0)}"
        if ckwargs.get("start_wd") is not None and ckwargs["start_wd"] != ckwargs.get("wd_ref"):
            wd_code = f"{ckwargs['start_wd']},{wd_code}"
        if ckwargs.get("wd_final") is not None and ckwargs["wd_final"] != ckwargs.get("wd_ref"):
            wd_code = f"{wd_code},{ckwargs['wd_final']}"
        classifier_code = f"{classifier_code}_lr{lr_code}_wd{wd_code}_wu{ckwargs.get('warmup', 0)}"
        ckwargs["classifier_code"] = classifier_code
        classifiers_kwargs_use.append(ckwargs)

    classifiers_kwargs = classifiers_kwargs_use
    logger.info(f"Loaded {len(classifiers)} classifiers from probe checkpoint")

    # -- log/checkpointing paths
    # Use probe checkpoint directory as base (not pretrain folder) since there can be
    # multiple probes per pretrained checkpoint
    probe_folder = os.path.dirname(probe_checkpoint_path)
    folder = os.path.join(probe_folder, "robustness_eval/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

    # Synchronize all ranks before wandb.init to prevent timeout issues.
    # wandb.init can block for a long time on rank 0, causing other ranks to timeout
    # when they try collective operations.
    if dist.is_initialized():
        dist.barrier()

    # -- wandb
    wandb_run_id = None
    if use_wandb:
        import wandb

        # Include probe folder name in wandb run name to distinguish between different probes
        probe_folder_name = os.path.basename(probe_folder.rstrip("/"))
        pretrain_folder_name = os.path.basename(pretrain_folder.rstrip("/"))
        wandb_run_name = f"{eval_tag}__{probe_folder_name}__{pretrain_folder_name}"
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
            "resume": "never",
            "settings": wandb.Settings(init_timeout=120),
        }
        wandb.init(**wandb_args)

    # ===================================================================== #
    # ROBUSTNESS EVALUATION
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting robustness evaluation on shifted test sets")
    logger.info("=" * 60)

    # Get unique classifier types
    classifier_types = sorted({ck["classifier_type"] for ck in classifiers_kwargs})

    # ===================================================================== #
    # Step 1: Evaluate on clean IN-1k val to find best head per type
    # ===================================================================== #

    logger.info("Evaluating on clean ImageNet-1k validation set...")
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

    # Find IN-1k-best head per classifier type
    in1k_best_per_type = {}  # {type: (best_acc, best_idx, classifier_code)}
    for idx, (ckwargs, acc) in enumerate(zip(classifiers_kwargs, clean_accs)):
        ctype = ckwargs["classifier_type"]
        if ctype not in in1k_best_per_type or acc > in1k_best_per_type[ctype][0]:
            in1k_best_per_type[ctype] = (acc, idx, ckwargs["classifier_code"])

    logger.info("IN-1k best heads per type:")
    for ctype, (acc, _idx, code) in in1k_best_per_type.items():
        logger.info(f"  {ctype}: {acc:.2f}% ({code})")

    # ===================================================================== #
    # Step 2: Evaluate on robustness datasets with dual tracking
    # ===================================================================== #

    # Results structure: {dataset: {ctype: {best_acc, best_head, in1k_best_acc, in1k_best_head}}}
    robustness_results = {}

    # Add clean results
    robustness_results["imagenet_clean"] = {}
    for ctype in classifier_types:
        type_indices = [i for i, ck in enumerate(classifiers_kwargs) if ck["classifier_type"] == ctype]
        type_accs = [clean_accs[i] for i in type_indices]
        best_idx_in_type = type_accs.index(max(type_accs))
        best_idx = type_indices[best_idx_in_type]
        robustness_results["imagenet_clean"][ctype] = {
            "best_acc": type_accs[best_idx_in_type],
            "best_head": classifiers_kwargs[best_idx]["classifier_code"],
            "in1k_best_acc": in1k_best_per_type[ctype][0],
            "in1k_best_head": in1k_best_per_type[ctype][2],
        }

    # Evaluate on shifted test sets
    for eval_ds in eval_datasets:
        ds_key = eval_ds.lower().replace("-", "").replace("_", "")

        # Determine class indices for subset evaluation
        class_indices = None
        if ds_key in ["imagenetr", "imagenetrendition"]:
            class_indices = IMAGENET_R_CLASS_INDICES
        elif ds_key == "imageneta":
            class_indices = IMAGENET_A_CLASS_INDICES
        elif ds_key == "imagenetc":
            continue

        try:
            logger.info(f"Evaluating on {eval_ds}...")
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

            # Track per-type metrics
            robustness_results[eval_ds] = {}
            for ctype in classifier_types:
                type_indices = [i for i, ck in enumerate(classifiers_kwargs) if ck["classifier_type"] == ctype]
                type_accs = [accs[i] for i in type_indices]

                # Best on this dataset
                best_idx_in_type = type_accs.index(max(type_accs))
                best_idx = type_indices[best_idx_in_type]
                best_acc = type_accs[best_idx_in_type]
                best_code = classifiers_kwargs[best_idx]["classifier_code"]

                # IN-1k-best head's performance on this dataset
                in1k_best_idx = in1k_best_per_type[ctype][1]
                in1k_best_acc = accs[in1k_best_idx]
                in1k_best_code = in1k_best_per_type[ctype][2]

                robustness_results[eval_ds][ctype] = {
                    "best_acc": best_acc,
                    "best_head": best_code,
                    "in1k_best_acc": in1k_best_acc,
                    "in1k_best_head": in1k_best_code,
                }

            logger.info(f"{eval_ds}: {[f'{a:.2f}%' for a in accs]}")
        except Exception as e:
            logger.warning(f"Failed to evaluate {eval_ds}: {e}")

    # Evaluate on ImageNet-C
    if "imagenet-c" in eval_datasets:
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

                    # Store per-severity results
                    result_key = f"imagenet_c_{corruption_type}_{severity}"
                    robustness_results[result_key] = {}
                    for ctype in classifier_types:
                        type_indices = [i for i, ck in enumerate(classifiers_kwargs) if ck["classifier_type"] == ctype]
                        type_accs = [accs[i] for i in type_indices]
                        best_idx_in_type = type_accs.index(max(type_accs))
                        best_idx = type_indices[best_idx_in_type]
                        in1k_best_idx = in1k_best_per_type[ctype][1]
                        robustness_results[result_key][ctype] = {
                            "best_acc": type_accs[best_idx_in_type],
                            "best_head": classifiers_kwargs[best_idx]["classifier_code"],
                            "in1k_best_acc": accs[in1k_best_idx],
                            "in1k_best_head": in1k_best_per_type[ctype][2],
                        }

                    logger.info(f"ImageNet-C {corruption_type} sev={severity}: {[f'{a:.2f}%' for a in accs]}")
                except Exception as e:
                    logger.warning(f"Failed to evaluate ImageNet-C {corruption_type} sev={severity}: {e}")

        # Compute CE (Corruption Error) for each corruption type and classifier type
        mce_per_type = {ctype: {"best": [], "in1k_best": []} for ctype in classifier_types}
        robustness_results["CE"] = {}  # Per-corruption CE values

        for corruption_type in IMAGENET_C_CORRUPTION_TYPES:
            if corruption_type not in corruption_errors or not corruption_errors[corruption_type]:
                continue

            alexnet_err = ALEXNET_ERRORS.get(corruption_type, 1.0)
            robustness_results["CE"][corruption_type] = {}

            for ctype in classifier_types:
                type_indices = [i for i, ck in enumerate(classifiers_kwargs) if ck["classifier_type"] == ctype]
                in1k_best_idx = in1k_best_per_type[ctype][1]

                # Best head per severity for this corruption
                best_sev_errors = []
                in1k_best_sev_errors = []
                for severity in imagenet_c_severities:
                    if severity in corruption_errors[corruption_type]:
                        sev_errors = corruption_errors[corruption_type][severity]
                        type_errors = [sev_errors[i] for i in type_indices]
                        best_sev_errors.append(min(type_errors))  # Best = lowest error
                        in1k_best_sev_errors.append(sev_errors[in1k_best_idx])

                if best_sev_errors:
                    mean_best_error = np.mean(best_sev_errors) / 100.0
                    ce_best = mean_best_error / alexnet_err
                    mce_per_type[ctype]["best"].append(ce_best)

                    mean_in1k_error = np.mean(in1k_best_sev_errors) / 100.0
                    ce_in1k = mean_in1k_error / alexnet_err
                    mce_per_type[ctype]["in1k_best"].append(ce_in1k)

                    # Store per-corruption CE
                    robustness_results["CE"][corruption_type][ctype] = {
                        "best": ce_best * 100.0,
                        "in1k_best": ce_in1k * 100.0,
                    }

        # Store mCE results
        robustness_results["mCE"] = {}
        for ctype in classifier_types:
            mce_best = np.mean(mce_per_type[ctype]["best"]) * 100.0 if mce_per_type[ctype]["best"] else float("nan")
            mce_in1k = (
                np.mean(mce_per_type[ctype]["in1k_best"]) * 100.0 if mce_per_type[ctype]["in1k_best"] else float("nan")
            )
            robustness_results["mCE"][ctype] = {
                "best": mce_best,
                "in1k_best": mce_in1k,
            }
            logger.info(f"mCE ({ctype}, best): {mce_best:.2f}")
            logger.info(f"mCE ({ctype}, in1k-best): {mce_in1k:.2f}")

    # ===================================================================== #
    # Output results
    # ===================================================================== #

    # Print summary table
    if rank == 0:
        logger.info("=" * 100)
        logger.info("Robustness Evaluation Results")
        logger.info("=" * 100)
        header = (
            f"{'Dataset':<20} | {'Type':<12} | {'Best Acc':>10} | {'Best Head':<25} | "
            f"{'IN1k-Best Acc':>13} | {'IN1k-Best Head':<25}"
        )
        logger.info(header)
        logger.info("-" * 100)

        for ds_name in ["imagenet_clean"] + eval_datasets:
            if ds_name not in robustness_results:
                continue
            for ctype in classifier_types:
                if ctype not in robustness_results[ds_name]:
                    continue
                r = robustness_results[ds_name][ctype]
                best_head_short = r["best_head"][:25] if len(r["best_head"]) > 25 else r["best_head"]
                in1k_head_short = r["in1k_best_head"][:25] if len(r["in1k_best_head"]) > 25 else r["in1k_best_head"]
                row = (
                    f"{ds_name:<20} | {ctype:<12} | {r['best_acc']:>9.2f}% | {best_head_short:<25} | "
                    f"{r['in1k_best_acc']:>12.2f}% | {in1k_head_short:<25}"
                )
                logger.info(row)

        # Print mCE summary
        if "mCE" in robustness_results:
            logger.info("-" * 100)
            for ctype in classifier_types:
                if ctype in robustness_results["mCE"]:
                    mce = robustness_results["mCE"][ctype]
                    logger.info(f"mCE ({ctype}, best): {mce['best']:.2f}")
                    logger.info(f"mCE ({ctype}, in1k-best): {mce['in1k_best']:.2f}")

    # Write CSV results
    if rank == 0:
        robustness_csv_file = os.path.join(folder, f"{write_tag}_results_r0.csv")
        with open(robustness_csv_file, "w") as f:
            f.write("dataset,classifier_type,best_acc,best_head,in1k_best_acc,in1k_best_head\n")
            for ds_name, ds_results in robustness_results.items():
                if ds_name in ("mCE", "CE"):
                    continue
                if not isinstance(ds_results, dict):
                    continue
                for ctype, metrics in ds_results.items():
                    if not isinstance(metrics, dict) or "best_acc" not in metrics:
                        continue
                    f.write(
                        f"{ds_name},{ctype},{metrics['best_acc']:.4f},{metrics['best_head']},"
                        f"{metrics['in1k_best_acc']:.4f},{metrics['in1k_best_head']}\n"
                    )

            # Write per-corruption CE values
            if "CE" in robustness_results:
                for corruption_type, ce_by_type in robustness_results["CE"].items():
                    for ctype, ce_metrics in ce_by_type.items():
                        f.write(f"CE_{corruption_type}_best,{ctype},{ce_metrics['best']:.4f},,,\n")
                        f.write(f"CE_{corruption_type}_in1k_best,{ctype},{ce_metrics['in1k_best']:.4f},,,\n")

            # Write mCE as separate rows
            if "mCE" in robustness_results:
                for ctype, mce_metrics in robustness_results["mCE"].items():
                    f.write(f"mCE_best,{ctype},{mce_metrics['best']:.4f},,,\n")
                    f.write(f"mCE_in1k_best,{ctype},{mce_metrics['in1k_best']:.4f},,,\n")

        logger.info(f"Results written to {robustness_csv_file}")

    # Log to wandb
    if use_wandb:
        log_dict = {}
        for ds_name, ds_results in robustness_results.items():
            if ds_name == "mCE":
                for ctype, mce_metrics in ds_results.items():
                    log_dict[f"Robustness/mCE/{ctype}/best"] = mce_metrics["best"]
                    log_dict[f"Robustness/mCE/{ctype}/in1k_best"] = mce_metrics["in1k_best"]
                continue
            if ds_name == "CE":
                # Log per-corruption CE values
                for corruption_type, ce_by_type in ds_results.items():
                    for ctype, ce_metrics in ce_by_type.items():
                        log_dict[f"Robustness/CE/{corruption_type}/{ctype}/best"] = ce_metrics["best"]
                        log_dict[f"Robustness/CE/{corruption_type}/{ctype}/in1k_best"] = ce_metrics["in1k_best"]
                continue
            if not isinstance(ds_results, dict):
                continue
            for ctype, metrics in ds_results.items():
                if not isinstance(metrics, dict) or "best_acc" not in metrics:
                    continue
                log_dict[f"Robustness/{ds_name}/{ctype}/best_top1"] = metrics["best_acc"]
                log_dict[f"Robustness/{ds_name}/{ctype}/in1k_best_top1"] = metrics["in1k_best_acc"]
        wandb.log(log_dict)
        wandb.finish(exit_code=0)

    logger.info("Robustness evaluation complete!")
