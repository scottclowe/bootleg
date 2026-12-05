"""
Robustness evaluation: evaluate frozen probes or fine-tuned models on shifted test sets.

Supports two checkpoint types:
- Frozen probe checkpoints: encoder loaded separately from pretrain checkpoint (inferred from config)
- Fine-tuned checkpoints: encoder weights included in the checkpoint itself

Evaluates on:
- ImageNet-1k (clean validation)
- ImageNet-V2 (reproduction shift)
- ImageNet-R (rendition shift, 200 classes)
- ImageNet-Sketch (sketch domain shift)
- ImageNet-A (natural adversarial examples, 200 classes)
- ImageNet-C (19 corruption types x 5 severities)

Reports top-1 accuracy on each shifted set and mCE for ImageNet-C.

For each classifier type, reports:
- Best accuracy across all heads of that type
- Accuracy of the head that was best on IN-1k val
"""

import os
import time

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
import pprint
import random

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torchvision.transforms as transforms

from evals._common.helper import (
    init_model,
    keep_final_norm_for_legacy_checkpoint,
    relativize_pretrain_folder,
    remove_final_norm_,
)
from evals._common.third_party import load_pretrained_model as load_third_party_model
from evals.scaffold import check_time_and_requeue, verify_checkpoint_complete
from src.datasets.api import IMAGENET_C_CORRUPTION_TYPES
from src.datasets.image_dataset import make_image_dataloader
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
# Source: https://github.com/hendrycks/imagenet-r/blob/master/eval.py
# fmt: off
IMAGENET_R_CLASS_INDICES = [
    1, 2, 4, 6, 8, 9, 11, 13, 22, 23, 26, 29, 31, 39, 47, 63, 71, 76, 79, 84,
    90, 94, 96, 97, 99, 100, 105, 107, 113, 122, 125, 130, 132, 144, 145, 147,
    148, 150, 151, 155, 160, 161, 162, 163, 171, 172, 178, 187, 195, 199, 203,
    207, 208, 219, 231, 232, 234, 235, 242, 245, 247, 250, 251, 254, 259, 260,
    263, 265, 267, 269, 276, 277, 281, 288, 289, 291, 292, 293, 296, 299, 301,
    308, 309, 310, 311, 314, 315, 319, 323, 327, 330, 334, 335, 337, 338, 340,
    341, 344, 347, 353, 355, 361, 362, 365, 366, 367, 368, 372, 388, 390, 393,
    397, 401, 407, 413, 414, 425, 428, 430, 435, 437, 441, 447, 448, 457, 462,
    463, 469, 470, 471, 472, 476, 483, 487, 515, 546, 555, 558, 570, 579, 583,
    587, 593, 594, 596, 609, 613, 617, 621, 629, 637, 657, 658, 701, 717, 724,
    763, 768, 774, 776, 779, 780, 787, 805, 812, 815, 820, 824, 833, 847, 852,
    866, 875, 883, 889, 895, 907, 928, 931, 932, 933, 934, 936, 937, 943, 945,
    947, 948, 949, 951, 953, 954, 957, 963, 965, 967, 980, 981, 983, 988,
]

# Source: https://github.com/hendrycks/natural-adv-examples/blob/master/eval.py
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


class BuiltinClassifier(torch.nn.Module):
    """Wraps a third-party model's built-in classification head for direct evaluation.

    Calls ``encoder.forward_head(features)`` which applies the model's classification
    pipeline. Works with both timm (SupervisedViTWrapper) and torchvision
    (TorchvisionViTWrapper) models.

    Input is ``(B, seq_len, D)`` features from ``forward_features()``, output is ``(B, num_classes)``.
    """

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, features):
        return self.encoder.forward_head(features)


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
                all_preds = trim_distributed_sampler_padding(all_preds, real_samples, world_size)
                all_labels = trim_distributed_sampler_padding(all_labels, real_samples, world_size)

                total_correct[ci] += int(all_preds.eq(all_labels).sum())

            running_total_samples += real_samples
            total_seen += real_samples

    top1_accs = [100.0 * c / total_seen for c in total_correct]
    return top1_accs


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,  # Optional override, otherwise auto-detected
):
    # ----------------------------------------------------------------------- #
    # Load probe/fine-tuned checkpoint
    # ----------------------------------------------------------------------- #

    if pretrained_checkpoint is None:
        raise ValueError(
            "--pretrained-checkpoint is required. Provide a path to a trained probe or fine-tuned checkpoint."
        )

    # Detect direct model evaluation mode: third-party model type is specified
    # and pretrained_checkpoint is a model name rather than a file path.
    is_direct_model = third_party_checkpoint is not None and not os.path.isfile(pretrained_checkpoint)
    if is_direct_model:
        logger.info(f"Direct model evaluation mode: type={third_party_checkpoint}, model={pretrained_checkpoint}")

    if not is_direct_model:
        logger.info(f"Loading checkpoint from: {pretrained_checkpoint}")

        ckpt = torch.load(pretrained_checkpoint, map_location="cpu")
        ckpt_config = ckpt.get("config", {})
        ckpt_pretrain = ckpt_config.get("pretrain", {})

        if args_eval.setdefault("verify_checkpoint_complete", True):
            verify_checkpoint_complete(ckpt, pretrained_checkpoint, logger)

    if is_direct_model:
        is_finetuned = False
        ckpt = None
        ckpt_config = {}
        ckpt_pretrain = {}
        args_eval.setdefault("pretrain", {})
    else:
        # Detect if this is a fine-tuned checkpoint (has encoder weights) vs frozen probe (no encoder)
        is_finetuned = "encoder" in ckpt
        if is_finetuned:
            logger.info("Detected fine-tuned checkpoint (contains encoder weights)")

        # Auto-detect third-party model type from pretrain folder path
        # (applies to both fine-tuned and probe checkpoints)
        # Third-party checkpoints have folder like "dinov2/vit_base_patch14" or "mae/vit_base_patch16"
        # Our checkpoints have folder like "/path/to/pretrain/folder"
        encoder_folder = relativize_pretrain_folder(ckpt_pretrain.get("folder", ""))
        from evals._common.third_party import MODEL_TYPE_ALIASES

        folder_parts = encoder_folder.split("/") if encoder_folder else []
        if folder_parts and folder_parts[0].lower() in MODEL_TYPE_ALIASES:
            detected_third_party = folder_parts[0].lower()
            if third_party_checkpoint is None:
                third_party_checkpoint = detected_third_party
                logger.info(f"Auto-detected third-party model type: {third_party_checkpoint}")
            elif third_party_checkpoint.lower() != detected_third_party:
                logger.warning(
                    f"--third-party-checkpoint={third_party_checkpoint} overrides "
                    f"auto-detected type={detected_third_party}"
                )

        # For frozen probes, validate encoder path info
        if not is_finetuned:
            encoder_ckp = ckpt_pretrain.get("checkpoint", "")
            if not encoder_folder or not encoder_ckp:
                raise ValueError(
                    "Checkpoint does not contain encoder path info (corrupted or incompatible checkpoint)."
                )

        # Validate checkpoint_key matches checkpoint config if specified in eval config
        eval_checkpoint_key = args_eval.get("pretrain", {}).get("checkpoint_key")
        ckpt_checkpoint_key = ckpt_pretrain.get("checkpoint_key")
        if eval_checkpoint_key is not None and ckpt_checkpoint_key is not None:
            if eval_checkpoint_key != ckpt_checkpoint_key:
                raise ValueError(
                    f"checkpoint_key mismatch!\n"
                    f"  Eval config specifies: {eval_checkpoint_key}\n"
                    f"  Checkpoint was trained with: {ckpt_checkpoint_key}\n"
                    f"Remove checkpoint_key from eval config to inherit from checkpoint."
                )

        # Apply pretrain config from checkpoint
        args_eval.setdefault("pretrain", {})
        args_eval["pretrain"]["folder"] = relativize_pretrain_folder(ckpt_pretrain.get("folder", ""))
        if not is_finetuned:
            args_eval["pretrain"]["checkpoint"] = ckpt_pretrain.get("checkpoint", "")
            encoder_path = f"{args_eval['pretrain']['folder']}/{args_eval['pretrain']['checkpoint']}"
            logger.info(f"Using encoder from checkpoint config: {encoder_path}")

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- PRETRAIN
    # Inherit checkpoint_key and use_sdpa from probe config if not specified in eval config
    args_pretrain = args_eval["pretrain"]
    checkpoint_key = args_pretrain["checkpoint_key"] = args_pretrain.get(
        "checkpoint_key", ckpt_pretrain.get("checkpoint_key", "target_encoder")
    )
    model_name = args_pretrain.get("model_name", None)
    patch_size = args_pretrain.get("patch_size", None)
    cls_tokens = args_pretrain.get("cls_tokens", None)
    reg_tokens = args_pretrain.get("reg_tokens", None)
    pretrain_folder = args_pretrain.get("folder", "")
    ckp_fname = args_pretrain.get("checkpoint", "")
    use_sdpa = args_pretrain["use_sdpa"] = args_pretrain.get("use_sdpa", ckpt_pretrain.get("use_sdpa", True))
    eval_in_chans = args_pretrain.get("eval_in_chans", None)
    adapt_patch_embed = args_pretrain.get("adapt_patch_embed", None)
    pretrained_path = os.path.join(pretrain_folder, ckp_fname)

    # -- DATA
    args_data = args_eval["data"]
    num_workers = args_data["num_workers"]
    dataset_name = args_data["dataset_name"]
    num_classes = args_data["num_classes"]
    root_path = args_data["root_path"]
    image_folder = args_data["image_folder"] = args_data.get("image_folder", None)
    resolution = args_data["resolution"] = args_data.get("resolution", args_data.get("crop_size", 224))
    normalization = args_data["normalization"] = args_data.get("normalization", None)

    # -- ROBUSTNESS EVAL CONFIG
    args_robustness = args_eval.setdefault("robustness", {})
    eval_datasets = args_robustness["eval_datasets"] = args_robustness.get(
        "eval_datasets",
        ["imagenet-v2", "imagenet-r", "imagenet-sketch", "imagenet-a", "imagenet-c"],
    )
    imagenet_c_severities = args_robustness["imagenet_c_severities"] = args_robustness.get(
        "imagenet_c_severities", [1, 2, 3, 4, 5]
    )
    best_head_only = args_robustness["best_head_only"] = args_robustness.get("best_head_only", True)
    keep_checkpoint = args_robustness.get("keep_checkpoint", False)

    # -- OPTIMIZATION (only for AMP dtype and batch size)
    args_opt = args_eval.setdefault("optimization", {})
    total_batch_size = args_opt["batch_size"] = args_opt.get("batch_size", 256)
    amp_dtype = args_opt["use_bfloat16"] = args_opt.get("use_bfloat16", None)
    if amp_dtype == "float16":
        amp_dtype = torch.float16
    elif amp_dtype:
        amp_dtype = torch.bfloat16
    else:
        amp_dtype = None

    # Get classifiers config from probe checkpoint if not specified in eval config
    classifiers_kwargs = args_eval.get("classifiers", [])
    if not classifiers_kwargs:
        classifiers_kwargs = ckpt_config.get("classifiers", [])

    # -- ENCODER OVERWRITE ARGS
    args_eval.setdefault("encoder", {})
    drop_path_rate = args_eval["encoder"]["drop_path_rate"] = args_eval["encoder"].get("drop_path_rate", 0.0)
    # Inherit remove_final_norm from probe config if not specified in eval config
    probe_remove_final_norm = ckpt_config.get("encoder", {}).get("remove_final_norm", False)
    if "remove_final_norm" not in args_eval["encoder"] and probe_remove_final_norm:
        logger.info(f"Inherited remove_final_norm={probe_remove_final_norm} from probe config")
    remove_final_norm = args_eval["encoder"]["remove_final_norm"] = args_eval["encoder"].get(
        "remove_final_norm", probe_remove_final_norm
    )

    global_seed = args_eval["seed"] = args_eval.get("seed", 0)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    # -- LOGGING
    args_logging = args_eval.setdefault("logging", {})
    eval_tag = args_logging["tag"] = args_logging.get("tag", args_eval.get("tag", None))
    write_tag = "robustness"
    use_wandb = args_logging["use_wandb"] = args_logging.get("use_wandb", False)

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
        logger.setLevel(logging.WARNING)
        use_wandb = False
    if not classifiers_kwargs and not is_direct_model:
        raise ValueError(
            "No classifiers configuration found. Specify in eval config or ensure probe checkpoint contains config."
        )

    # -- Initialize encoder
    if is_direct_model:
        # Load third-party model with its built-in classification head
        encoder, pretraining_info = load_third_party_model(
            model_type=third_party_checkpoint,
            model_name=pretrained_checkpoint,
            img_size=resolution,
            device=device,
            checkpoint_key=checkpoint_key,
            num_classes=num_classes,
        )
        if remove_final_norm:
            # The built-in head was trained on the model's own normalised output; removing the norm would break it.
            # (Before 2026-12-05 the wrappers silently ignored the removal, so this keeps the old behaviour.)
            logger.warning("Ignoring remove_final_norm for a direct model: its built-in head needs the final norm")
    elif is_finetuned:
        # For fine-tuned checkpoints, load encoder from the checkpoint itself
        ft_pretrain = ckpt_pretrain
        ft_meta = ckpt_config.get("meta", ft_pretrain)  # Fallback to pretrain for older configs

        encoder_model_name = model_name or ft_meta.get("model_name") or ft_pretrain.get("model_name")

        if third_party_checkpoint is not None:
            # Fine-tuned third-party model: create architecture via third-party loader
            logger.info(
                f"Creating third-party encoder {encoder_model_name} (type={third_party_checkpoint}) "
                f"from fine-tuned checkpoint"
            )
            encoder, _ = load_third_party_model(
                model_type=third_party_checkpoint,
                model_name=encoder_model_name,
                img_size=resolution,
                device=device,
                checkpoint_key=checkpoint_key,
            )
            # NOTE: remove_final_norm is handled after loading the FT state dict below,
            # since the FT may have been trained with or without remove_final_norm.
        else:
            from src.models import vision_transformer as vit

            encoder_args = {
                "img_size": resolution,
                "patch_size": patch_size or ft_pretrain.get("patch_size"),
                "cls_tokens": (
                    cls_tokens
                    if cls_tokens is not None
                    else ft_meta.get("cls_tokens", ft_pretrain.get("cls_tokens", 0))
                ),
                "reg_tokens": (
                    reg_tokens
                    if reg_tokens is not None
                    else ft_meta.get("reg_tokens", ft_pretrain.get("reg_tokens", 0))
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

            # Apply remove_final_norm BEFORE loading state dict so the model
            # structure matches the checkpoint (which was saved without norm params).
            if remove_final_norm:
                remove_final_norm_(encoder)

        # Load fine-tuned weights (overriding pretrained weights for third-party models)
        encoder_state_dict = ckpt["encoder"]
        encoder_state_dict = {k.replace("module.", ""): v for k, v in encoder_state_dict.items()}

        if third_party_checkpoint is not None:
            # For third-party FT models, the checkpoint may have been trained with
            # or without remove_final_norm. Match model structure to the checkpoint
            # before loading, then apply remove_final_norm afterwards if needed.
            # A registered ``norm`` shows up in the state dict; the DINOv2 / Franca / CAPI wrappers alias it without
            # registering it, so for those the fine-tune's own config is the only record.
            if "norm" in encoder._modules:
                ft_removed_norm = "norm.weight" not in encoder_state_dict
            else:
                ft_removed_norm = bool(ckpt_config.get("encoder", {}).get("remove_final_norm", False))
            if ft_removed_norm:
                # FT was trained with remove_final_norm — remove norm from model to match
                remove_final_norm_(encoder)

        msg = encoder.load_state_dict(encoder_state_dict, strict=True)
        logger.info(f"Loaded encoder weights from fine-tuned checkpoint with msg: {msg}")

        if third_party_checkpoint is not None:
            if remove_final_norm:
                # Apply remove_final_norm after loading for third-party FT models
                remove_final_norm_(encoder)
            # A fine-tune from before the 2026-12-05 fix was trained with the norm in place (the wrapper ignored its
            # removal); keep it so the features match.
            keep_final_norm_for_legacy_checkpoint(encoder, ckpt)

        encoder.to(device)
        pretraining_info = {
            "epoch": ckpt.get("epoch", 0),
            "config": ckpt_config,
            "run_id": ckpt.get("run_id", None),
        }
    elif third_party_checkpoint is not None:
        encoder, pretraining_info = load_third_party_model(
            model_type=third_party_checkpoint,
            model_name=ckp_fname,
            img_size=resolution,
            device=device,
            checkpoint_key=checkpoint_key,
        )
        if remove_final_norm:
            remove_final_norm_(encoder)
            # Probe heads trained before the 2026-12-05 fix saw normalised features (the wrapper ignored the removal)
            keep_final_norm_for_legacy_checkpoint(encoder, ckpt)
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

    # -- Initialize classifiers
    if is_direct_model:
        # Use the model's built-in classification head
        builtin_classifier = BuiltinClassifier(encoder)
        builtin_classifier = builtin_classifier.to(device)
        builtin_classifier.eval()
        classifiers = [builtin_classifier]
        classifier_code = f"builtin_{pretrained_checkpoint}"
        classifiers_kwargs = [
            {
                "classifier_type": "builtin",
                "classifier_type_sh": "builtin",
                "classifier_code": classifier_code,
            }
        ]
        logger.info(f"Using built-in classification head: {classifier_code}")
    else:
        # Load weights from probe checkpoint
        classifiers = []
        classifiers_kwargs_use = []
        classifier_state_dicts = ckpt["classifiers"]

        sd_idx = 0  # Separate index for state dicts (skipped classifiers have no state dict)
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
                logger.info(f"Skipping classifier {ckwargs['classifier_type']} (not valid for this encoder)")
                continue

            if sd_idx >= len(classifier_state_dicts):
                raise ValueError(
                    f"More valid classifier configs than checkpoint state dicts ({len(classifier_state_dicts)}). "
                    f"Ensure the eval config matches the probe checkpoint."
                )

            classifier_type, classifier_type_sh, classifier_code = classifier_codes
            ckwargs["classifier_type"] = classifier_type
            ckwargs["classifier_type_sh"] = classifier_type_sh

            # Load pretrained weights (strip DDP "module." prefix if present)
            sd = classifier_state_dicts[sd_idx]
            sd = {k.replace("module.", ""): v for k, v in sd.items()}
            classifier.load_state_dict(sd, strict=True)
            sd_idx += 1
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

        if sd_idx != len(classifier_state_dicts):
            raise ValueError(
                f"Mismatch between valid classifier configs ({sd_idx}) "
                f"and checkpoint state dicts ({len(classifier_state_dicts)}). "
                f"Ensure the eval config matches the probe checkpoint."
            )

        logger.info(f"Loaded {len(classifiers)} classifiers from checkpoint")

    # -- log/checkpointing paths
    # Use checkpoint directory as base (not pretrain folder) since there can be
    # multiple probes/fine-tunes per pretrained checkpoint
    if is_direct_model:
        # For direct model evaluation, use logging folder or current directory
        ckpt_folder = args_logging.get("folder", ".")
        folder = os.path.join(ckpt_folder, "robustness_eval", pretrained_checkpoint)
    else:
        ckpt_folder = os.path.dirname(pretrained_checkpoint)
        folder = os.path.join(ckpt_folder, "robustness_eval/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

    # -- Checkpoint for resuming after preemption
    progress_pretrained_checkpoint = os.path.join(folder, "robustness-checkpoint.pth.tar")
    resume_checkpoint = resume_preempt or args_eval.get("resume_checkpoint", False)
    saved_state = None
    if resume_checkpoint and os.path.exists(progress_pretrained_checkpoint):
        logger.info(f"Loading progress checkpoint from {progress_pretrained_checkpoint}")
        saved_state = torch.load(progress_pretrained_checkpoint, map_location="cpu")
        logger.info(f"  Completed datasets: {saved_state.get('completed_datasets', [])}")
        logger.info(f"  Completed corruptions: {len(saved_state.get('completed_corruptions', []))}")

    def save_progress_checkpoint(state):
        if rank == 0:
            state = {**state, "run_id": wandb_run_id}
            safe_torch_save(state, progress_pretrained_checkpoint)
            logger.info(f"Progress checkpoint saved to {progress_pretrained_checkpoint}")

    # Synchronize all ranks before wandb.init to prevent timeout issues.
    # wandb.init can block for a long time on rank 0, causing other ranks to timeout
    # when they try collective operations.
    if dist.is_initialized():
        dist.barrier()

    # -- wandb
    wandb_run_id = None
    if use_wandb:
        import wandb

        # Include checkpoint folder name in wandb run name to distinguish between different checkpoints
        if is_direct_model:
            wandb_run_name = f"{eval_tag}__{pretrained_checkpoint}"
        else:
            ckpt_folder_name = os.path.basename(ckpt_folder.rstrip("/"))
            pretrain_folder_name = os.path.basename(pretrain_folder.rstrip("/"))
            wandb_run_name = f"{eval_tag}__{ckpt_folder_name}__{pretrain_folder_name}"
        # Reuse wandb run ID from progress checkpoint if available (allows
        # resuming the same wandb run across different SLURM job IDs).
        wandb_run_id = saved_state.get("run_id", None) if saved_state else None
        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "robustness_eval", eval_tag]
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            "dir": folder,
            "job_type": "robustness",
            "tags": tags,
            "resume": "allow" if resume_checkpoint else "never",
            "settings": wandb.Settings(init_timeout=120),
        }
        wandb.init(**wandb_args)
        log_gpu_diagnostics()

    # ===================================================================== #
    # ROBUSTNESS EVALUATION
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting robustness evaluation on shifted test sets")
    logger.info("=" * 60)

    # Get unique classifier types
    classifier_types = sorted({ck["classifier_type"] for ck in classifiers_kwargs})

    # Initialize state from checkpoint or fresh
    clean_accs = saved_state.get("clean_accs", None) if saved_state else None
    in1k_best_per_type = saved_state.get("in1k_best_per_type", None) if saved_state else None
    robustness_results = saved_state.get("robustness_results", {}) if saved_state else {}
    corruption_errors = saved_state.get("corruption_errors", {}) if saved_state else {}
    completed_datasets = set(saved_state.get("completed_datasets", [])) if saved_state else set()
    completed_corruptions = set()
    if saved_state:
        completed_corruptions = {tuple(x) for x in saved_state.get("completed_corruptions", [])}

    # ===================================================================== #
    # Step 1: Evaluate on clean IN-1k val to find best head per type
    # ===================================================================== #

    if clean_accs is not None:
        logger.info("Skipping clean IN-1k eval (loaded from checkpoint)")
    else:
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

        # Add clean results to robustness_results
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

        save_progress_checkpoint(
            {
                "clean_accs": clean_accs,
                "in1k_best_per_type": in1k_best_per_type,
                "robustness_results": robustness_results,
                "corruption_errors": corruption_errors,
                "completed_datasets": sorted(completed_datasets),
                "completed_corruptions": sorted(completed_corruptions),
            }
        )

    logger.info("IN-1k best heads per type:")
    for ctype, (acc, _idx, code) in in1k_best_per_type.items():
        logger.info(f"  {ctype}: {acc:.2f}% ({code})")

    # -- Optionally reduce to only the IN-1k-best head per type for shifted evals
    if best_head_only:
        best_indices = sorted({idx for _, idx, _ in in1k_best_per_type.values()})
        logger.info(f"best_head_only=True: using {len(best_indices)} heads (of {len(classifiers)}) for shifted evals")
        # Build index mapping: new position -> old position
        idx_old_to_new = {old: new for new, old in enumerate(best_indices)}
        rob_classifiers = [classifiers[i] for i in best_indices]
        rob_classifiers_kwargs = [classifiers_kwargs[i] for i in best_indices]
        # Remap in1k_best_per_type indices
        rob_in1k_best_per_type = {}
        for ctype, (acc, old_idx, code) in in1k_best_per_type.items():
            rob_in1k_best_per_type[ctype] = (acc, idx_old_to_new[old_idx], code)
    else:
        rob_classifiers = classifiers
        rob_classifiers_kwargs = classifiers_kwargs
        rob_in1k_best_per_type = in1k_best_per_type

    # ===================================================================== #
    # Step 2: Evaluate on robustness datasets with dual tracking
    # ===================================================================== #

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

        if eval_ds in completed_datasets:
            logger.info(f"Skipping {eval_ds} (loaded from checkpoint)")
            continue

        t_start_step = time.time()
        try:
            logger.info(f"Evaluating on {eval_ds}...")
            accs = evaluate_dataset(
                encoder=encoder,
                classifiers=rob_classifiers,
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
                type_indices = [i for i, ck in enumerate(rob_classifiers_kwargs) if ck["classifier_type"] == ctype]
                type_accs = [accs[i] for i in type_indices]

                # Best on this dataset
                best_idx_in_type = type_accs.index(max(type_accs))
                best_idx = type_indices[best_idx_in_type]
                best_acc = type_accs[best_idx_in_type]
                best_code = rob_classifiers_kwargs[best_idx]["classifier_code"]

                # IN-1k-best head's performance on this dataset
                in1k_best_idx = rob_in1k_best_per_type[ctype][1]
                in1k_best_acc = accs[in1k_best_idx]
                in1k_best_code = rob_in1k_best_per_type[ctype][2]

                robustness_results[eval_ds][ctype] = {
                    "best_acc": best_acc,
                    "best_head": best_code,
                    "in1k_best_acc": in1k_best_acc,
                    "in1k_best_head": in1k_best_code,
                }

            logger.info(f"{eval_ds}: {[f'{a:.2f}%' for a in accs]}")

            completed_datasets.add(eval_ds)
            save_progress_checkpoint(
                {
                    "clean_accs": clean_accs,
                    "in1k_best_per_type": in1k_best_per_type,
                    "robustness_results": robustness_results,
                    "corruption_errors": corruption_errors,
                    "completed_datasets": sorted(completed_datasets),
                    "completed_corruptions": sorted(completed_corruptions),
                }
            )
            t_step = time.time() - t_start_step
            if check_time_and_requeue(timeout, t_step, use_wandb, rank, logger):
                return
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            logger.warning(f"Failed to evaluate {eval_ds}: {e}")

    # Evaluate on ImageNet-C
    if "imagenet-c" in eval_datasets:
        for corruption_type in IMAGENET_C_CORRUPTION_TYPES:
            corruption_errors.setdefault(corruption_type, {})
            for severity in imagenet_c_severities:
                if (corruption_type, severity) in completed_corruptions:
                    logger.info(f"Skipping ImageNet-C {corruption_type} sev={severity} (loaded from checkpoint)")
                    continue
                ds_name = f"ImageNet-C-{corruption_type}-{severity}"
                ds_key = f"imagenetc{corruption_type.replace('_', '')}{severity}"
                t_start_step = time.time()
                try:
                    accs = evaluate_dataset(
                        encoder=encoder,
                        classifiers=rob_classifiers,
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
                        type_indices = [
                            i for i, ck in enumerate(rob_classifiers_kwargs) if ck["classifier_type"] == ctype
                        ]
                        type_accs = [accs[i] for i in type_indices]
                        best_idx_in_type = type_accs.index(max(type_accs))
                        best_idx = type_indices[best_idx_in_type]
                        in1k_best_idx = rob_in1k_best_per_type[ctype][1]
                        robustness_results[result_key][ctype] = {
                            "best_acc": type_accs[best_idx_in_type],
                            "best_head": rob_classifiers_kwargs[best_idx]["classifier_code"],
                            "in1k_best_acc": accs[in1k_best_idx],
                            "in1k_best_head": rob_in1k_best_per_type[ctype][2],
                        }

                    logger.info(f"ImageNet-C {corruption_type} sev={severity}: {[f'{a:.2f}%' for a in accs]}")

                    completed_corruptions.add((corruption_type, severity))
                    save_progress_checkpoint(
                        {
                            "clean_accs": clean_accs,
                            "in1k_best_per_type": in1k_best_per_type,
                            "robustness_results": robustness_results,
                            "corruption_errors": corruption_errors,
                            "completed_datasets": sorted(completed_datasets),
                            "completed_corruptions": sorted(completed_corruptions),
                        }
                    )
                    t_step = time.time() - t_start_step
                    if check_time_and_requeue(timeout, t_step, use_wandb, rank, logger):
                        return
                except torch.cuda.OutOfMemoryError:
                    raise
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
                type_indices = [i for i, ck in enumerate(rob_classifiers_kwargs) if ck["classifier_type"] == ctype]
                in1k_best_idx = rob_in1k_best_per_type[ctype][1]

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

    if not robustness_results and not corruption_errors:
        raise RuntimeError("Robustness evaluation produced no results. All datasets failed.")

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

    # Clean up progress checkpoint on successful completion
    if rank == 0 and os.path.exists(progress_pretrained_checkpoint):
        if keep_checkpoint:
            logger.info(f"Keeping progress checkpoint: {progress_pretrained_checkpoint}")
        else:
            os.remove(progress_pretrained_checkpoint)
            logger.info(f"Removed progress checkpoint: {progress_pretrained_checkpoint}")

    logger.info("Robustness evaluation complete!")
