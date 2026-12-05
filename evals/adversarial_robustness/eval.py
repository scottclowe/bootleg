"""
Adversarial robustness evaluation: evaluate frozen probes or third-party models
under gradient-based adversarial attacks.

Standard protocol for SSL models:
1. Freeze encoder, load trained linear probe
2. Evaluate clean accuracy to find best head per classifier type
3. Attack the full pipeline (encoder + probe) end-to-end

Supports FGSM, PGD, and AutoAttack via the torchattacks library.
Standard threat model: L-inf, eps=4/255.

For each classifier type, reports:
- Clean accuracy (on the evaluation subset)
- Robust accuracy under each attack
- Accuracy drop (clean - robust)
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
import pickle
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
from evals.robustness_eval.eval import BuiltinClassifier
from evals.scaffold import check_time_and_requeue, verify_checkpoint_complete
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


class NormalizingModel(torch.nn.Module):
    """Wraps encoder + classifier with normalization for adversarial attacks.

    Attack libraries (torchattacks, autoattack) operate on images in [0, 1] range.
    This wrapper applies ImageNet normalization inside the forward pass so that
    attacks compute gradients in the correct pixel space.

    Input: images in [0, 1] range
    Output: logits (B, num_classes)
    """

    def __init__(self, encoder, classifier, normalization, encoder_kwargs=None):
        super().__init__()
        self.encoder = encoder
        self.classifier = classifier
        self.register_buffer("mean", torch.tensor(normalization[0]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(normalization[1]).view(1, 3, 1, 1))
        self.encoder_kwargs = encoder_kwargs or {}

    def forward(self, x):
        x = (x - self.mean) / self.std
        features = self.encoder(x, **self.encoder_kwargs)
        return self.classifier(features)


def make_attack(model, attack_config):
    """Instantiate an adversarial attack from torchattacks.

    Parameters
    ----------
    model : nn.Module
        The NormalizingModel wrapper to attack.
    attack_config : dict
        Attack specification with at minimum a ``name`` key.
        Supported names: ``fgsm``, ``pgd``, ``autoattack``.

    Returns
    -------
    torchattacks.Attack
        The instantiated attack object.
    """
    name = attack_config["name"].lower()

    if name == "fgsm":
        try:
            import torchattacks
        except ImportError:
            raise ImportError("torchattacks is required for FGSM. Install with: pip install torchattacks")
        return torchattacks.FGSM(model, eps=attack_config.get("eps", 4 / 255))

    elif name == "pgd":
        try:
            import torchattacks
        except ImportError:
            raise ImportError("torchattacks is required for PGD. Install with: pip install torchattacks")
        return torchattacks.PGD(
            model,
            eps=attack_config.get("eps", 4 / 255),
            alpha=attack_config.get("alpha", 1 / 255),
            steps=attack_config.get("steps", 20),
            random_start=attack_config.get("random_start", True),
        )

    elif name == "autoattack":
        try:
            import torchattacks
        except ImportError:
            raise ImportError(
                "torchattacks is required for AutoAttack. Install with: pip install torchattacks autoattack"
            )
        return torchattacks.AutoAttack(
            model,
            norm=attack_config.get("norm", "Linf"),
            eps=attack_config.get("eps", 4 / 255),
            version=attack_config.get("version", "standard"),
            n_classes=attack_config.get("n_classes", 1000),
        )

    else:
        raise ValueError(f"Unknown attack: {name}. Supported: fgsm, pgd, autoattack")


def get_attack_name(attack_config):
    """Generate a human-readable name for an attack configuration."""
    name = attack_config["name"].lower()
    eps = attack_config.get("eps", 4 / 255)
    eps_str = f"{eps:.5f}".rstrip("0").rstrip(".")

    if name == "fgsm":
        return f"FGSM_eps{eps_str}"
    elif name == "pgd":
        steps = attack_config.get("steps", 20)
        alpha = attack_config.get("alpha", 1 / 255)
        alpha_str = f"{alpha:.5f}".rstrip("0").rstrip(".")
        return f"PGD_eps{eps_str}_alpha{alpha_str}_steps{steps}"
    elif name == "autoattack":
        version = attack_config.get("version", "standard")
        norm = attack_config.get("norm", "Linf")
        return f"AutoAttack_{norm}_{version}_eps{eps_str}"
    else:
        return name


def make_eval_transform_no_normalize(resolution):
    """Create evaluation transform WITHOUT normalization (for adversarial attacks).

    Normalization is applied inside NormalizingModel instead.
    """
    return transforms.Compose(
        [
            transforms.Resize(size=int(np.round(resolution * 256 / 224))),
            transforms.CenterCrop(size=resolution),
            transforms.ToTensor(),
        ]
    )


def make_eval_transform(resolution, normalization=None):
    """Create standard evaluation transform (resize + center crop + normalize)."""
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


def evaluate_clean(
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
    normalization=None,
    subset_indices=None,
):
    """
    Evaluate encoder + classifiers on clean data (no attacks).

    Parameters
    ----------
    subset_indices : list of int, optional
        If provided, evaluate only on these sample indices.

    Returns
    -------
    top1_accs : list of float
        Top-1 accuracy for each classifier.
    """
    transform = make_eval_transform(resolution, normalization)

    dataset, data_loader, _ = make_image_dataloader(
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

    if subset_indices is not None:
        subset = torch.utils.data.Subset(dataset, subset_indices)
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset=subset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )
        data_loader = torch.utils.data.DataLoader(
            subset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
        dataset_length = len(subset)
    else:
        dataset_length = len(dataset)

    encoder.eval()
    for c in classifiers:
        c.eval()

    encoder_kwargs = {}
    if hasattr(encoder, "module") and hasattr(encoder.module, "reg_tokens") or hasattr(encoder, "reg_tokens"):
        encoder_kwargs["remove_reg_tokens"] = False

    running_total_samples = 0
    total_correct = [0 for _ in classifiers]
    total_seen = 0

    with torch.no_grad():
        for _itr, data in enumerate(data_loader):
            imgs, labels = data[0], data[1]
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

    top1_accs = [100.0 * c / total_seen for c in total_correct]
    return top1_accs


def run_attack(
    attack_model,
    attack,
    data_loader,
    dataset_length,
    device,
    world_size,
    rank,
):
    """
    Run an adversarial attack on a dataset and compute robust accuracy.

    Parameters
    ----------
    attack_model : NormalizingModel
        The model wrapper (used for clean forward passes too).
    attack : torchattacks.Attack
        The attack object.
    data_loader : DataLoader
        Data loader with images in [0,1] range (no normalization in transform).
    dataset_length : int
        Total number of samples in the dataset (for padding handling).
    device : torch.device
        Device to use.
    world_size : int
        Number of distributed processes.
    rank : int
        Current process rank.

    Returns
    -------
    robust_acc : float
        Robust accuracy (percentage).
    clean_acc : float
        Clean accuracy on the same data (percentage).
    """
    attack_model.eval()

    running_total_samples = 0
    total_correct_clean = 0
    total_correct_robust = 0
    total_seen = 0

    for _itr, data in enumerate(data_loader):
        imgs, labels = data[0], data[1]
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Generate adversarial examples (this enables gradients internally)
        adv_imgs = attack(imgs, labels)

        # Evaluate on clean and adversarial images (no grad needed for inference)
        with torch.no_grad():
            clean_logits = attack_model(imgs)
            adv_logits = attack_model(adv_imgs)

        clean_preds = clean_logits.max(dim=1).indices
        adv_preds = adv_logits.max(dim=1).indices

        if world_size > 1:
            all_clean_preds = concat_all_gather(clean_preds.unsqueeze(0), dim=1).squeeze(0)
            all_adv_preds = concat_all_gather(adv_preds.unsqueeze(0), dim=1).squeeze(0)
            all_labels = concat_all_gather(labels)
        else:
            all_clean_preds = clean_preds
            all_adv_preds = adv_preds
            all_labels = labels

        real_samples = min(len(all_labels), dataset_length - running_total_samples)
        all_clean_preds = trim_distributed_sampler_padding(all_clean_preds, real_samples, world_size)
        all_adv_preds = trim_distributed_sampler_padding(all_adv_preds, real_samples, world_size)
        all_labels = trim_distributed_sampler_padding(all_labels, real_samples, world_size)

        total_correct_clean += int(all_clean_preds.eq(all_labels).sum())
        total_correct_robust += int(all_adv_preds.eq(all_labels).sum())
        running_total_samples += real_samples
        total_seen += real_samples

    clean_acc = 100.0 * total_correct_clean / total_seen
    robust_acc = 100.0 * total_correct_robust / total_seen

    return robust_acc, clean_acc


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
):
    # ----------------------------------------------------------------------- #
    # Load probe/fine-tuned checkpoint
    # ----------------------------------------------------------------------- #

    if pretrained_checkpoint is None:
        raise ValueError(
            "--pretrained-checkpoint is required. Provide a path to a trained probe "
            "or fine-tuned checkpoint, or a model name for direct third-party evaluation."
        )

    # Detect direct model evaluation mode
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
    else:
        ckpt = None
        ckpt_config = {}
        ckpt_pretrain = {}

    if is_direct_model:
        is_finetuned = False
        args_eval.setdefault("pretrain", {})
    else:
        is_finetuned = "encoder" in ckpt
        if is_finetuned:
            logger.info("Detected fine-tuned checkpoint (contains encoder weights)")

        # Auto-detect third-party model type from pretrain folder path
        # (applies to both fine-tuned and probe checkpoints)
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

        if not is_finetuned:
            encoder_ckp = ckpt_pretrain.get("checkpoint", "")
            if not encoder_folder or not encoder_ckp:
                raise ValueError(
                    "Checkpoint does not contain encoder path info (corrupted or incompatible checkpoint)."
                )

        # Validate checkpoint_key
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
    dataset_name = args_data["dataset_name"] = args_data.get("dataset_name", "ImageNet1k")
    num_classes = args_data["num_classes"]
    root_path = args_data["root_path"]
    image_folder = args_data["image_folder"] = args_data.get("image_folder", None)
    resolution = args_data["resolution"] = args_data.get("resolution", args_data.get("crop_size", 224))
    normalization = args_data["normalization"] = args_data.get("normalization", None)

    # -- ADVERSARIAL ROBUSTNESS CONFIG
    args_adv = args_eval.setdefault("adversarial_robustness", {})
    attacks_config = args_adv["attacks"] = args_adv.get("attacks", [{"name": "pgd", "eps": 4 / 255, "steps": 20}])
    subset_size = args_adv["subset_size"] = args_adv.get("subset_size", 5000)
    best_head_only = args_adv["best_head_only"] = args_adv.get("best_head_only", True)
    attack_batch_size = args_adv["attack_batch_size"] = args_adv.get("attack_batch_size", 64)

    # -- OPTIMIZATION (only for clean eval batch size)
    args_opt = args_eval.setdefault("optimization", {})
    total_batch_size = args_opt["batch_size"] = args_opt.get("batch_size", 256)

    # Get classifiers config from probe checkpoint if not specified in eval config
    classifiers_kwargs = args_eval.get("classifiers", [])
    if not classifiers_kwargs:
        classifiers_kwargs = ckpt_config.get("classifiers", [])

    # -- ENCODER OVERWRITE ARGS
    args_eval.setdefault("encoder", {})
    drop_path_rate = args_eval["encoder"]["drop_path_rate"] = args_eval["encoder"].get("drop_path_rate", 0.0)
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
    write_tag = "adversarial_robustness"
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
        ft_pretrain = ckpt_pretrain
        ft_meta = ckpt_config.get("meta", ft_pretrain)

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

    # Extract model info from pretraining_info
    pt_config = pretraining_info.get("config", {})
    if "meta" in pt_config:
        config_meta = pt_config["meta"]
        config_mask = pt_config.get("mask", {})
    else:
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
        classifiers = []
        classifiers_kwargs_use = []
        classifier_state_dicts = ckpt["classifiers"]

        sd_idx = 0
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

            # Strip DDP "module." prefix if present
            sd = {k.replace("module.", ""): v for k, v in classifier_state_dicts[sd_idx].items()}
            classifier.load_state_dict(sd, strict=True)
            sd_idx += 1
            classifier = classifier.to(device)
            classifier.eval()
            classifiers.append(classifier)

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
    if is_direct_model:
        ckpt_folder = args_logging.get("folder", ".")
        folder = os.path.join(ckpt_folder, "adversarial_robustness", pretrained_checkpoint)
    else:
        ckpt_folder = os.path.dirname(pretrained_checkpoint)
        folder = os.path.join(ckpt_folder, "adversarial_robustness/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)

    # -- Checkpoint for resuming after preemption
    progress_checkpoint_path = os.path.join(folder, "adversarial-robustness-checkpoint.pth.tar")
    resume_checkpoint = resume_preempt or args_eval.get("resume_checkpoint", False)
    saved_state = None
    if resume_checkpoint and os.path.exists(progress_checkpoint_path):
        logger.info(f"Loading progress checkpoint from {progress_checkpoint_path}")
        saved_state = torch.load(progress_checkpoint_path, map_location="cpu")
        logger.info(f"  Completed attacks: {saved_state.get('completed_attacks', [])}")

    def save_progress_checkpoint(state):
        if rank == 0:
            state = {**state, "run_id": wandb_run_id}
            safe_torch_save(state, progress_checkpoint_path)
            logger.info(f"Progress checkpoint saved to {progress_checkpoint_path}")

    # Synchronize all ranks before wandb.init
    if dist.is_initialized():
        dist.barrier()

    # -- wandb
    wandb_run_id = None
    if use_wandb:
        import wandb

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
        tags = ["eval", "adversarial_robustness", eval_tag]
        wandb_args = {
            "project": "bootleg",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            "dir": folder,
            "job_type": "adversarial_robustness",
            "tags": tags,
            "resume": "allow" if resume_checkpoint else "never",
            "settings": wandb.Settings(init_timeout=120),
        }
        wandb.init(**wandb_args)
        log_gpu_diagnostics()

    # ===================================================================== #
    # ADVERSARIAL ROBUSTNESS EVALUATION
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting adversarial robustness evaluation")
    logger.info("=" * 60)

    # Initialize state from checkpoint or fresh
    clean_accs = saved_state.get("clean_accs", None) if saved_state else None
    in1k_best_per_type = saved_state.get("in1k_best_per_type", None) if saved_state else None
    attack_results = saved_state.get("attack_results", {}) if saved_state else {}
    completed_attacks = set()
    if saved_state:
        completed_attacks = set(saved_state.get("completed_attacks", []))

    # ===================================================================== #
    # Step 1: Generate fixed subset indices
    # ===================================================================== #

    # Create a fixed random subset of the validation set
    rng = np.random.RandomState(global_seed)

    # Load dataset to get its length
    transform_tmp = make_eval_transform(resolution, normalization)
    dataset_tmp, _, _ = make_image_dataloader(
        dataset_name=dataset_name,
        transform=transform_tmp,
        batch_size=1,
        num_workers=0,
        world_size=1,
        rank=0,
        root_path=root_path,
        image_folder=image_folder,
        training=False,
        drop_last=False,
        persistent_workers=False,
    )
    total_samples = len(dataset_tmp)
    del dataset_tmp

    if subset_size is not None and subset_size < total_samples:
        subset_indices = sorted(rng.choice(total_samples, size=subset_size, replace=False).tolist())
        logger.info(f"Using subset of {len(subset_indices)}/{total_samples} validation images")
    else:
        subset_indices = None
        subset_size = total_samples
        logger.info(f"Using full validation set: {total_samples} images")

    # ===================================================================== #
    # Step 2: Evaluate clean accuracy to find best head per type
    # ===================================================================== #

    if clean_accs is not None:
        logger.info("Skipping clean evaluation (loaded from checkpoint)")
    else:
        logger.info("Evaluating clean accuracy on subset...")
        clean_accs = evaluate_clean(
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
            normalization=normalization,
            subset_indices=subset_indices,
        )

        # Find best head per classifier type
        in1k_best_per_type = {}
        for idx, (ckwargs, acc) in enumerate(zip(classifiers_kwargs, clean_accs)):
            ctype = ckwargs["classifier_type"]
            if ctype not in in1k_best_per_type or acc > in1k_best_per_type[ctype][0]:
                in1k_best_per_type[ctype] = (acc, idx, ckwargs["classifier_code"])

        save_progress_checkpoint(
            {
                "clean_accs": clean_accs,
                "in1k_best_per_type": in1k_best_per_type,
                "attack_results": attack_results,
                "completed_attacks": sorted(completed_attacks),
            }
        )

    logger.info("Best heads per type (clean accuracy on subset):")
    for ctype, (acc, _idx, code) in in1k_best_per_type.items():
        logger.info(f"  {ctype}: {acc:.2f}% ({code})")

    # -- Reduce to best head per type for attack evaluation
    if best_head_only:
        best_indices = sorted({idx for _, idx, _ in in1k_best_per_type.values()})
        logger.info(f"best_head_only=True: using {len(best_indices)} heads (of {len(classifiers)}) for attacks")
        idx_old_to_new = {old: new for new, old in enumerate(best_indices)}
        atk_classifiers = [classifiers[i] for i in best_indices]
        atk_classifiers_kwargs = [classifiers_kwargs[i] for i in best_indices]
        atk_best_per_type = {}
        for ctype, (acc, old_idx, code) in in1k_best_per_type.items():
            atk_best_per_type[ctype] = (acc, idx_old_to_new[old_idx], code)
    else:
        atk_classifiers = classifiers
        atk_classifiers_kwargs = classifiers_kwargs
        atk_best_per_type = in1k_best_per_type

    # ===================================================================== #
    # Step 3: Create attack data loader (no normalization in transform)
    # ===================================================================== #

    transform_no_norm = make_eval_transform_no_normalize(resolution)
    atk_dataset, _, _ = make_image_dataloader(
        dataset_name=dataset_name,
        transform=transform_no_norm,
        batch_size=1,
        num_workers=0,
        world_size=1,
        rank=0,
        root_path=root_path,
        image_folder=image_folder,
        training=False,
        drop_last=False,
        persistent_workers=False,
    )

    if subset_indices is not None:
        atk_dataset = torch.utils.data.Subset(atk_dataset, subset_indices)

    atk_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset=atk_dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False,
    )

    atk_loader = torch.utils.data.DataLoader(
        atk_dataset,
        batch_size=attack_batch_size,
        sampler=atk_sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    atk_dataset_length = len(atk_dataset)

    # ===================================================================== #
    # Step 4: Run adversarial attacks
    # ===================================================================== #

    # Determine encoder_kwargs for NormalizingModel
    encoder_kwargs = {}
    if hasattr(encoder, "module") and hasattr(encoder.module, "reg_tokens") or hasattr(encoder, "reg_tokens"):
        encoder_kwargs["remove_reg_tokens"] = False

    # Get normalization values
    norm_values = normalization if normalization is not None else DEFAULT_NORMALIZATION

    for attack_config in attacks_config:
        attack_name = get_attack_name(attack_config)

        for _ci, (atk_classifier, ckwargs) in enumerate(zip(atk_classifiers, atk_classifiers_kwargs)):
            ctype = ckwargs["classifier_type"]
            ccode = ckwargs["classifier_code"]
            result_key = f"{attack_name}__{ctype}__{ccode}"

            if result_key in completed_attacks:
                logger.info(f"Skipping {attack_name} on {ctype}/{ccode} (loaded from checkpoint)")
                continue

            logger.info(f"Running {attack_name} on {ctype}/{ccode}...")
            t0 = time.time()

            # Build attack model: encoder needs gradients for adversarial attacks
            for p in encoder.parameters():
                p.requires_grad = True

            attack_model = NormalizingModel(
                encoder=encoder,
                classifier=atk_classifier,
                normalization=norm_values,
                encoder_kwargs=encoder_kwargs,
            )
            attack_model = attack_model.to(device)
            attack_model.eval()

            # Instantiate the attack
            attack = make_attack(attack_model, attack_config)

            # Run attack
            robust_acc, clean_acc_atk = run_attack(
                attack_model=attack_model,
                attack=attack,
                data_loader=atk_loader,
                dataset_length=atk_dataset_length,
                device=device,
                world_size=world_size,
                rank=rank,
            )

            # Disable gradients again
            for p in encoder.parameters():
                p.requires_grad = False

            elapsed = time.time() - t0
            accuracy_drop = clean_acc_atk - robust_acc

            attack_results[result_key] = {
                "attack_name": attack_name,
                "attack_config": attack_config,
                "classifier_type": ctype,
                "classifier_code": ccode,
                "clean_acc": clean_acc_atk,
                "robust_acc": robust_acc,
                "accuracy_drop": accuracy_drop,
                "elapsed_seconds": elapsed,
            }

            logger.info(
                f"  {attack_name} | {ctype}/{ccode}: "
                f"clean={clean_acc_atk:.2f}%, robust={robust_acc:.2f}%, drop={accuracy_drop:.2f}% "
                f"({elapsed:.1f}s)"
            )

            completed_attacks.add(result_key)
            save_progress_checkpoint(
                {
                    "clean_accs": clean_accs,
                    "in1k_best_per_type": in1k_best_per_type,
                    "attack_results": attack_results,
                    "completed_attacks": sorted(completed_attacks),
                }
            )

            # Free memory between attacks
            del attack_model, attack
            torch.cuda.empty_cache()

            if check_time_and_requeue(timeout, elapsed, use_wandb, rank, logger):
                return

    # ===================================================================== #
    # Output results
    # ===================================================================== #

    if rank == 0:
        logger.info("=" * 110)
        logger.info("Adversarial Robustness Results")
        logger.info("=" * 110)
        header = (
            f"{'Attack':<45} | {'Type':<12} | {'Clean Acc':>10} | " f"{'Robust Acc':>10} | {'Drop':>8} | {'Time':>8}"
        )
        logger.info(header)
        logger.info("-" * 110)

        for _result_key, r in attack_results.items():
            atk_name_short = r["attack_name"][:45] if len(r["attack_name"]) > 45 else r["attack_name"]
            row = (
                f"{atk_name_short:<45} | {r['classifier_type']:<12} | {r['clean_acc']:>9.2f}% | "
                f"{r['robust_acc']:>9.2f}% | {r['accuracy_drop']:>7.2f}% | {r['elapsed_seconds']:>7.1f}s"
            )
            logger.info(row)

    # Write CSV results
    if rank == 0:
        csv_file = os.path.join(folder, f"{write_tag}_results_r0.csv")
        with open(csv_file, "w") as f:
            f.write("attack_name,classifier_type,classifier_code,clean_acc,robust_acc,accuracy_drop,elapsed_seconds\n")
            for _result_key, r in attack_results.items():
                f.write(
                    f"{r['attack_name']},{r['classifier_type']},{r['classifier_code']},"
                    f"{r['clean_acc']:.4f},{r['robust_acc']:.4f},{r['accuracy_drop']:.4f},"
                    f"{r['elapsed_seconds']:.1f}\n"
                )
        logger.info(f"Results written to {csv_file}")

    # Save full results to pickle
    if rank == 0:
        pickle_path = os.path.join(folder, f"{write_tag}_results.pkl")
        with open(pickle_path, "wb") as f:
            pickle.dump(
                {
                    "clean_accs": clean_accs,
                    "in1k_best_per_type": in1k_best_per_type,
                    "attack_results": attack_results,
                    "classifiers_kwargs": classifiers_kwargs if not best_head_only else atk_classifiers_kwargs,
                    "subset_size": subset_size,
                    "subset_indices": subset_indices,
                },
                f,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        logger.info(f"Full results saved to {pickle_path}")

    # Log to wandb
    if use_wandb:
        log_dict = {}
        for _result_key, r in attack_results.items():
            prefix = f"Adversarial/{r['attack_name']}/{r['classifier_type']}"
            log_dict[f"{prefix}/clean_acc"] = r["clean_acc"]
            log_dict[f"{prefix}/robust_acc"] = r["robust_acc"]
            log_dict[f"{prefix}/accuracy_drop"] = r["accuracy_drop"]

        wandb.log(log_dict)
        wandb.summary.update(log_dict)
        wandb.finish(exit_code=0)

    # Clean up progress checkpoint on successful completion
    if rank == 0 and os.path.exists(progress_checkpoint_path):
        os.remove(progress_checkpoint_path)
        logger.info(f"Removed progress checkpoint: {progress_checkpoint_path}")

    logger.info("Adversarial robustness evaluation complete!")

    return attack_results
