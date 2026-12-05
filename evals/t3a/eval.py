"""
T3A: Test-Time Classifier Adjustment for frozen features.

Implements T3A (Iwasawa & Matsuo, NeurIPS 2021) which adjusts the linear
classifier at test time using pseudo-prototype representations computed from
unlabeled test data. This is backpropagation-free and only modifies the
classifier weights.

Protocol:
1. Load a pretrained encoder + classifier from a probe checkpoint
2. For each shifted test set, apply T3A adjustment:
   a. Initialize class prototypes from the trained classifier weights
   b. For each test batch, compute features, predict with current prototypes,
      and update prototypes using high-confidence predictions
   c. Report accuracy with and without T3A adjustment

Supports all classifier head types (linear, cls, cls+reg, attentive, attpool, etc.)
simultaneously with a single encoder forward pass per batch.

Reference: https://openreview.net/forum?id=e_yvNqkJKAW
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
from evals.robustness_eval.eval import (
    IMAGENET_A_CLASS_INDICES,
    IMAGENET_R_CLASS_INDICES,
    BuiltinClassifier,
)
from evals.scaffold import check_time_and_requeue, verify_checkpoint_complete
from src.datasets.api import IMAGENET_C_CORRUPTION_TYPES
from src.datasets.image_dataset import make_image_dataloader
from src.models.attentive_pooler import AttentiveClassifier
from src.models.classifiers import CLSClassifier, make_classifier_head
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


class T3AClassifier(torch.nn.Module):
    """
    T3A: Test-Time Classifier Adjustment.

    Maintains a support set of pseudo-prototypes per class and computes
    predictions using nearest-centroid classification in feature space.

    Properly splits each classifier into ``(feature_fn, final_linear)`` so that
    T3A features match the pre-linear pipeline of each classifier type.

    Parameters
    ----------
    classifier : torch.nn.Module
        The trained classifier (e.g. Sequential, CLSClassifier, AttentiveClassifier).
    filter_k : int
        Number of top-k confident support samples to keep per class.
    """

    def __init__(self, classifier, filter_k=100, confidence_threshold=0.0):
        super().__init__()
        self.filter_k = filter_k
        self.confidence_threshold = confidence_threshold

        linear, feature_fn = self._split_classifier(classifier)
        if linear is None:
            raise ValueError(
                f"Could not split classifier of type {type(classifier).__name__} into (feature_fn, linear). "
                f"T3A is not supported for this classifier type."
            )

        self.num_classes = linear.weight.shape[0]
        self.embed_dim = linear.weight.shape[1]
        self.feature_fn = feature_fn

        # Initialize prototypes from the trained classifier weight
        w = linear.weight.data.clone()
        w = torch.nn.functional.normalize(w, dim=1)
        self.prototypes = w

        self.support_features = [[] for _ in range(self.num_classes)]
        self.support_confidences = [[] for _ in range(self.num_classes)]

        # Store reference to linear for reset
        self._linear_ref = linear

    @staticmethod
    def _split_classifier(classifier):
        """
        Split a classifier into (final_linear, feature_transform_fn).

        Returns (None, None) if the classifier type is not supported for T3A.

        Returns
        -------
        linear : nn.Linear or None
            The final linear classification layer.
        feature_fn : callable or None
            A callable that transforms encoder output to pre-linear features.
        """
        if isinstance(classifier, BuiltinClassifier):
            # BuiltinClassifier uses encoder.forward_head which is opaque; skip T3A
            return None, None

        if isinstance(classifier, AttentiveClassifier):
            # AttentiveClassifier: pooler produces (B, 1, D), squeeze to (B, D)
            pooler = classifier.pooler

            def attentive_feature_fn(encoder_features):
                return pooler(encoder_features).squeeze(1)

            return classifier.linear, attentive_feature_fn

        if isinstance(classifier, CLSClassifier):
            # CLSClassifier: extract CLS tokens, flatten, apply norm, then fc
            cls_tokens = classifier.cls_tokens
            norm = classifier.norm

            def cls_feature_fn(encoder_features):
                x = encoder_features[:, :cls_tokens]
                x = x.flatten(1)
                x = norm(x)
                return x

            return classifier.fc, cls_feature_fn

        if isinstance(classifier, torch.nn.Sequential):
            # Linear-type classifier: Sequential(AvgPoolDim1, [BN/LN], ..., Linear)
            children = list(classifier.children())
            if len(children) >= 2 and isinstance(children[-1], torch.nn.Linear):
                linear = children[-1]
                feature_fn = torch.nn.Sequential(*children[:-1])
                return linear, feature_fn

        # Fallback: try to find the last Linear layer and use global average pool
        linear = None
        for m in classifier.modules():
            if isinstance(m, torch.nn.Linear):
                linear = m
        if linear is not None:
            logger.warning(
                f"Unknown classifier type {type(classifier).__name__}: falling back to "
                f"global average pool for T3A features. Results may be suboptimal."
            )

            def fallback_feature_fn(encoder_features):
                if encoder_features.dim() == 3:
                    return encoder_features.mean(dim=1)
                return encoder_features

            return linear, fallback_feature_fn

        return None, None

    def predict(self, features):
        """
        Predict class labels using current prototypes (nearest centroid).

        Parameters
        ----------
        features : torch.Tensor
            Normalized features of shape [batch_size, embed_dim].

        Returns
        -------
        logits : torch.Tensor
            Cosine similarity scores of shape [batch_size, num_classes].
        """
        prototypes = self.prototypes.to(features.device)
        logits = features @ prototypes.t()
        return logits

    @torch.no_grad()
    def forward(self, encoder_features, class_indices=None):
        """
        T3A forward pass: extract features, predict, and update prototypes.

        Parameters
        ----------
        encoder_features : torch.Tensor
            Raw encoder output features of shape (B, seq_len, D) or (B, D).
        class_indices : list or tensor, optional
            Subset of class indices present in the dataset (e.g. 200 ImageNet-R
            classes out of 1000). When provided, pseudo-labels are computed in
            this restricted class space so prototypes for absent classes are not
            corrupted by misassigned features.

        Returns
        -------
        logits : torch.Tensor
            Prediction logits of shape [batch_size, num_classes].
        """
        features = self.feature_fn(encoder_features)
        if features.dim() == 3:
            features = features.mean(dim=1)
        features = torch.nn.functional.normalize(features, dim=1)
        logits = self.predict(features)

        # Compute pseudo-labels in the restricted class space when class_indices
        # is provided, then map back to global indices for prototype updates.
        if class_indices is not None:
            restricted_logits = logits[:, class_indices]
            probs = torch.softmax(restricted_logits, dim=1)
            max_probs, local_labels = probs.max(dim=1)
            pseudo_labels = torch.tensor(
                [class_indices[li] for li in local_labels.tolist()],
                device=logits.device,
            )
        else:
            probs = torch.softmax(logits, dim=1)
            max_probs, pseudo_labels = probs.max(dim=1)

        # Update support set with high-confidence predictions
        for i in range(len(features)):
            conf = max_probs[i].item()
            if conf < self.confidence_threshold:
                continue
            label = pseudo_labels[i].item()
            self.support_features[label].append(features[i].cpu())
            self.support_confidences[label].append(conf)

            # Filter to top-k if exceeded
            if len(self.support_features[label]) > self.filter_k:
                confs = torch.tensor(self.support_confidences[label])
                topk_indices = confs.topk(self.filter_k).indices.tolist()
                self.support_features[label] = [self.support_features[label][j] for j in topk_indices]
                self.support_confidences[label] = [self.support_confidences[label][j] for j in topk_indices]

        # Update prototypes from support set
        for c in range(self.num_classes):
            if self.support_features[c]:
                support = torch.stack(self.support_features[c])
                self.prototypes[c] = torch.nn.functional.normalize(support.mean(dim=0), dim=0)

        return logits

    def reset(self):
        """Reset the T3A classifier to the initial state from the trained classifier."""
        w = self._linear_ref.weight.data.clone()
        w = torch.nn.functional.normalize(w, dim=1)
        self.prototypes = w
        self.support_features = [[] for _ in range(self.num_classes)]
        self.support_confidences = [[] for _ in range(self.num_classes)]


def evaluate_with_t3a(
    encoder,
    classifiers,
    classifiers_kwargs,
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
    filter_k=100,
    class_indices=None,
    confidence_threshold=0.0,
):
    """
    Evaluate with T3A adjustment on a dataset, supporting multiple classifier heads.

    One encoder forward pass per batch, then each classifier + T3A wrapper runs
    on the same features.

    Returns
    -------
    results : dict
        Keyed by classifier_code with ``{"baseline": float, "t3a": float}`` or
        ``{"baseline": float}`` if T3A is not supported for that head.
    """
    if amp_dtype is None:
        amp_dtype_use = torch.float32
        use_amp = False
    else:
        amp_dtype_use = amp_dtype
        use_amp = True

    transform = transforms.Compose(
        [
            transforms.Resize(size=int(np.round(resolution * 256 / 224))),
            transforms.CenterCrop(size=resolution),
            transforms.ToTensor(),
            transforms.Normalize(
                normalization[0] if normalization else DEFAULT_NORMALIZATION[0],
                normalization[1] if normalization else DEFAULT_NORMALIZATION[1],
            ),
        ]
    )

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

    # Create T3A wrappers for each classifier
    t3a_wrappers = []  # parallel to classifiers: T3AClassifier or None
    for i, c in enumerate(classifiers):
        try:
            t3a_wrappers.append(T3AClassifier(c, filter_k=filter_k, confidence_threshold=confidence_threshold))
        except ValueError:
            ctype = classifiers_kwargs[i].get("classifier_type", "unknown")
            logger.info(f"T3A not supported for classifier {ctype}, will report baseline only")
            t3a_wrappers.append(None)

    dataset_length = len(data_loader.dataset)
    running_total_samples = 0

    n_classifiers = len(classifiers)
    baseline_correct = [0] * n_classifiers
    t3a_correct = [0] * n_classifiers
    total_seen = 0

    with torch.no_grad():
        for imgs, labels in data_loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                # Single encoder forward pass
                features = encoder(imgs, **encoder_kwargs)

                # Baseline predictions for all classifiers
                baseline_outputs = [c(features) for c in classifiers]

                # T3A predictions for supported classifiers
                t3a_outputs = [
                    t(features, class_indices=class_indices) if t is not None else None for t in t3a_wrappers
                ]

            for ci in range(n_classifiers):
                b_out = baseline_outputs[ci]
                if class_indices is not None:
                    b_out = b_out[:, class_indices]
                b_preds = b_out.max(dim=1).indices

                if world_size > 1:
                    all_b_preds = concat_all_gather(b_preds.unsqueeze(0), dim=1).squeeze(0)
                    all_labels = concat_all_gather(labels)
                else:
                    all_b_preds = b_preds
                    all_labels = labels

                real_samples = min(len(all_labels), dataset_length - running_total_samples)
                all_b_preds = trim_distributed_sampler_padding(all_b_preds, real_samples, world_size)
                lbl = trim_distributed_sampler_padding(all_labels, real_samples, world_size)
                baseline_correct[ci] += int(all_b_preds.eq(lbl).sum())

                if t3a_outputs[ci] is not None:
                    t_out = t3a_outputs[ci]
                    if class_indices is not None:
                        t_out = t_out[:, class_indices]
                    t_preds = t_out.max(dim=1).indices
                    if world_size > 1:
                        all_t_preds = concat_all_gather(t_preds.unsqueeze(0), dim=1).squeeze(0)
                    else:
                        all_t_preds = t_preds
                    all_t_preds = trim_distributed_sampler_padding(all_t_preds, real_samples, world_size)
                    t3a_correct[ci] += int(all_t_preds.eq(lbl).sum())

            running_total_samples += real_samples
            total_seen += real_samples

    # Build results dict keyed by classifier_code
    results = {}
    for ci in range(n_classifiers):
        code = classifiers_kwargs[ci].get("classifier_code", f"classifier_{ci}")
        baseline_acc = 100.0 * baseline_correct[ci] / max(total_seen, 1)
        entry = {"baseline": baseline_acc}
        if t3a_wrappers[ci] is not None:
            entry["t3a"] = 100.0 * t3a_correct[ci] / max(total_seen, 1)
        results[code] = entry
    return results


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
        # Detect if this is a fine-tuned checkpoint (has encoder weights) vs frozen probe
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

    # -- T3A CONFIG
    args_t3a = args_eval.setdefault("t3a", {})
    filter_k = args_t3a["filter_k"] = args_t3a.get("filter_k", 100)
    confidence_threshold = args_t3a["confidence_threshold"] = args_t3a.get("confidence_threshold", 0.0)
    eval_datasets = args_t3a["eval_datasets"] = args_t3a.get(
        "eval_datasets",
        ["imagenet-v2", "imagenet-r", "imagenet-sketch"],
    )
    imagenet_c_severities = args_t3a["imagenet_c_severities"] = args_t3a.get("imagenet_c_severities", [3, 5])
    imagenet_c_corruptions = args_t3a["imagenet_c_corruptions"] = args_t3a.get("imagenet_c_corruptions", None)
    best_head_only = args_t3a["best_head_only"] = args_t3a.get("best_head_only", False)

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

    resume_checkpoint = args_eval.get("resume_checkpoint", False) or resume_preempt

    # -- LOGGING
    args_logging = args_eval.setdefault("logging", {})
    eval_tag = args_logging["tag"] = args_logging.get("tag", args_eval.get("tag", None))
    write_tag = "t3a"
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

    # ----------------------------------------------------------------------- #
    # Initialize encoder (4-path loading)
    # ----------------------------------------------------------------------- #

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

    # ----------------------------------------------------------------------- #
    # Initialize classifiers
    # ----------------------------------------------------------------------- #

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

    # ----------------------------------------------------------------------- #
    # Output directory and resume checkpoint
    # ----------------------------------------------------------------------- #

    if is_direct_model:
        ckpt_folder = args_logging.get("folder", ".")
        folder = os.path.join(ckpt_folder, "t3a", pretrained_checkpoint)
    else:
        ckpt_folder = os.path.dirname(pretrained_checkpoint)
        folder = os.path.join(ckpt_folder, "t3a/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    os.makedirs(folder, exist_ok=True)

    # Config signature for invalidating cached results
    t3a_config_signature = {
        "filter_k": filter_k,
        "eval_datasets": sorted(eval_datasets),
        "imagenet_c_severities": sorted(imagenet_c_severities),
        "imagenet_c_corruptions": sorted(imagenet_c_corruptions) if imagenet_c_corruptions else None,
        "best_head_only": best_head_only,
        "classifier_codes": sorted(ck.get("classifier_code", "") for ck in classifiers_kwargs),
    }

    progress_checkpoint_path = os.path.join(folder, "t3a-checkpoint.pth.tar")
    saved_state = None
    if resume_checkpoint and os.path.exists(progress_checkpoint_path):
        logger.info(f"Loading progress checkpoint from {progress_checkpoint_path}")
        saved_state = torch.load(progress_checkpoint_path, map_location="cpu")
        logger.info(f"  Completed datasets: {saved_state.get('completed_datasets', [])}")
        logger.info(f"  Completed corruptions: {len(saved_state.get('completed_corruptions', []))}")

        # Invalidate checkpoint if config has changed
        saved_signature = saved_state.get("t3a_config_signature", None)
        if saved_signature is not None and saved_signature != t3a_config_signature:
            logger.warning(
                f"T3A config changed since checkpoint was saved. Invalidating cached results.\n"
                f"  Saved: {saved_signature}\n"
                f"  Current: {t3a_config_signature}"
            )
            saved_state = None

    def save_progress_checkpoint(state):
        if rank == 0:
            state = {**state, "run_id": wandb_run_id}
            safe_torch_save(state, progress_checkpoint_path)
            logger.info(f"Progress checkpoint saved to {progress_checkpoint_path}")

    # Initialize state
    clean_accs = saved_state.get("clean_accs", None) if saved_state else None
    in1k_best_per_type = saved_state.get("in1k_best_per_type", None) if saved_state else None
    t3a_results = saved_state.get("t3a_results", {}) if saved_state else {}
    completed_datasets = set(saved_state.get("completed_datasets", [])) if saved_state else set()
    completed_corruptions = set()
    if saved_state:
        completed_corruptions = {tuple(x) for x in saved_state.get("completed_corruptions", [])}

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
        tags = ["eval", "t3a", eval_tag]
        wandb.init(
            project="bootleg",
            name=wandb_run_name,
            id=wandb_run_id,
            config=dict(args_eval, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            dir=folder,
            job_type="t3a",
            tags=tags,
            resume="allow" if resume_checkpoint else "never",
            settings=wandb.Settings(init_timeout=120),
        )
        log_gpu_diagnostics()

    # ===================================================================== #
    # Step 1: Evaluate on clean IN-1k val to find best head per type
    # ===================================================================== #

    if clean_accs is not None:
        logger.info("Skipping clean IN-1k eval (loaded from checkpoint)")
    else:
        logger.info("Evaluating on clean ImageNet-1k validation set...")
        clean_results = evaluate_with_t3a(
            encoder=encoder,
            classifiers=classifiers,
            classifiers_kwargs=classifiers_kwargs,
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
            filter_k=filter_k,
            confidence_threshold=confidence_threshold,
        )

        # Extract baseline accs as ordered list (parallel to classifiers)
        clean_accs = [clean_results[ck["classifier_code"]]["baseline"] for ck in classifiers_kwargs]

        # Find IN-1k-best head per classifier type
        in1k_best_per_type = {}
        for idx, (ckwargs, acc) in enumerate(zip(classifiers_kwargs, clean_accs)):
            ctype = ckwargs["classifier_type"]
            if ctype not in in1k_best_per_type or acc > in1k_best_per_type[ctype][0]:
                in1k_best_per_type[ctype] = (acc, idx, ckwargs["classifier_code"])

        # Store clean results
        t3a_results["imagenet_clean"] = clean_results

        save_progress_checkpoint(
            {
                "clean_accs": clean_accs,
                "in1k_best_per_type": in1k_best_per_type,
                "t3a_results": t3a_results,
                "completed_datasets": sorted(completed_datasets),
                "completed_corruptions": sorted(completed_corruptions),
                "t3a_config_signature": t3a_config_signature,
            }
        )

    logger.info("IN-1k best heads per type:")
    for ctype, (acc, _idx, code) in in1k_best_per_type.items():
        logger.info(f"  {ctype}: {acc:.2f}% ({code})")

    # -- Optionally reduce to only the IN-1k-best head per type
    if best_head_only:
        best_indices = sorted({idx for _, idx, _ in in1k_best_per_type.values()})
        logger.info(f"best_head_only=True: using {len(best_indices)} heads (of {len(classifiers)}) for shifted evals")
        idx_old_to_new = {old: new for new, old in enumerate(best_indices)}
        rob_classifiers = [classifiers[i] for i in best_indices]
        rob_classifiers_kwargs = [classifiers_kwargs[i] for i in best_indices]
        rob_in1k_best_per_type = {}
        for ctype, (acc, old_idx, code) in in1k_best_per_type.items():
            rob_in1k_best_per_type[ctype] = (acc, idx_old_to_new[old_idx], code)
    else:
        rob_classifiers = classifiers
        rob_classifiers_kwargs = classifiers_kwargs
        rob_in1k_best_per_type = in1k_best_per_type

    # ===================================================================== #
    # Step 2: T3A evaluation on shifted test sets
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting T3A evaluation on shifted test sets")
    logger.info("=" * 60)

    def log_wandb_results(ds_name, ds_results):
        """Log results for a single dataset to wandb incrementally."""
        if not use_wandb:
            return
        log_dict = {}
        for code, metrics in ds_results.items():
            if not isinstance(metrics, dict) or "baseline" not in metrics:
                continue
            log_dict[f"T3A/{ds_name}/{code}/baseline"] = metrics["baseline"]
            if "t3a" in metrics:
                log_dict[f"T3A/{ds_name}/{code}/t3a"] = metrics["t3a"]
                log_dict[f"T3A/{ds_name}/{code}/improvement"] = metrics["t3a"] - metrics["baseline"]
        if log_dict:
            wandb.log(log_dict, commit=True)

    for eval_ds in eval_datasets:
        ds_key = eval_ds.lower().replace("-", "").replace("_", "")

        # Handle imagenet-c: expand into per-corruption/severity runs
        if ds_key == "imagenetc":
            corruptions = imagenet_c_corruptions or IMAGENET_C_CORRUPTION_TYPES
            for corruption_type in corruptions:
                for severity in imagenet_c_severities:
                    if (corruption_type, severity) in completed_corruptions:
                        logger.info(f"Skipping ImageNet-C {corruption_type} sev={severity} (loaded from checkpoint)")
                        continue

                    c_ds_key = f"imagenetc{corruption_type.replace('_', '')}{severity}"
                    logger.info(f"Evaluating T3A on ImageNet-C {corruption_type} sev={severity}...")
                    t_start_step = time.time()
                    try:
                        c_results = evaluate_with_t3a(
                            encoder=encoder,
                            classifiers=rob_classifiers,
                            classifiers_kwargs=rob_classifiers_kwargs,
                            device=device,
                            dataset_name=c_ds_key,
                            root_path=root_path,
                            image_folder=None,
                            resolution=resolution,
                            batch_size=batch_size,
                            world_size=world_size,
                            rank=rank,
                            num_workers=num_workers,
                            amp_dtype=amp_dtype,
                            normalization=normalization,
                            filter_k=filter_k,
                            confidence_threshold=confidence_threshold,
                        )
                        result_key = f"imagenet_c_{corruption_type}_{severity}"
                        t3a_results[result_key] = c_results

                        for code, metrics in c_results.items():
                            baseline = metrics["baseline"]
                            if "t3a" in metrics:
                                improvement = metrics["t3a"] - baseline
                                logger.info(
                                    f"  {corruption_type} sev={severity}/{code}: "
                                    f"baseline={baseline:.2f}% t3a={metrics['t3a']:.2f}% "
                                    f"(Δ={improvement:+.2f}%)"
                                )
                            else:
                                logger.info(
                                    f"  {corruption_type} sev={severity}/{code}: "
                                    f"baseline={baseline:.2f}% (T3A not supported)"
                                )

                        log_wandb_results(result_key, c_results)
                        completed_corruptions.add((corruption_type, severity))
                        save_progress_checkpoint(
                            {
                                "clean_accs": clean_accs,
                                "in1k_best_per_type": in1k_best_per_type,
                                "t3a_results": t3a_results,
                                "completed_datasets": sorted(completed_datasets),
                                "completed_corruptions": sorted(completed_corruptions),
                                "t3a_config_signature": t3a_config_signature,
                            }
                        )
                        t_step = time.time() - t_start_step
                        if check_time_and_requeue(timeout, t_step, use_wandb, rank, logger):
                            return
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except Exception as e:
                        logger.warning(f"Failed to evaluate ImageNet-C {corruption_type} sev={severity}: {e}")
            continue

        # Determine class indices for subset evaluation
        class_indices = None
        if ds_key in ["imagenetr", "imagenetrendition"]:
            class_indices = IMAGENET_R_CLASS_INDICES
        elif ds_key == "imageneta":
            class_indices = IMAGENET_A_CLASS_INDICES

        if eval_ds in completed_datasets:
            logger.info(f"Skipping {eval_ds} (loaded from checkpoint)")
            continue

        logger.info(f"Evaluating T3A on {eval_ds}...")
        t_start_step = time.time()
        try:
            ds_results = evaluate_with_t3a(
                encoder=encoder,
                classifiers=rob_classifiers,
                classifiers_kwargs=rob_classifiers_kwargs,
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
                filter_k=filter_k,
                class_indices=class_indices,
                confidence_threshold=confidence_threshold,
            )
            t3a_results[eval_ds] = ds_results

            for code, metrics in ds_results.items():
                baseline = metrics["baseline"]
                if "t3a" in metrics:
                    improvement = metrics["t3a"] - baseline
                    logger.info(
                        f"  {eval_ds}/{code}: baseline={baseline:.2f}% t3a={metrics['t3a']:.2f}% "
                        f"(Δ={improvement:+.2f}%)"
                    )
                else:
                    logger.info(f"  {eval_ds}/{code}: baseline={baseline:.2f}% (T3A not supported)")

            log_wandb_results(eval_ds, ds_results)
            completed_datasets.add(eval_ds)
            save_progress_checkpoint(
                {
                    "clean_accs": clean_accs,
                    "in1k_best_per_type": in1k_best_per_type,
                    "t3a_results": t3a_results,
                    "completed_datasets": sorted(completed_datasets),
                    "completed_corruptions": sorted(completed_corruptions),
                    "t3a_config_signature": t3a_config_signature,
                }
            )
            t_step = time.time() - t_start_step
            if check_time_and_requeue(timeout, t_step, use_wandb, rank, logger):
                return
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            logger.warning(f"Failed to evaluate {eval_ds}: {e}")

    # ===================================================================== #
    # Output results
    # ===================================================================== #

    if not t3a_results:
        raise RuntimeError("T3A evaluation produced no results. All datasets failed.")

    # Write CSV results
    if rank == 0:
        results_csv_file = os.path.join(folder, f"{write_tag}_results_r0.csv")
        with open(results_csv_file, "w") as f:
            f.write("dataset,classifier_code,baseline_acc,t3a_acc,improvement\n")
            for ds_name, ds_results in t3a_results.items():
                if not isinstance(ds_results, dict):
                    continue
                for code, metrics in ds_results.items():
                    if not isinstance(metrics, dict) or "baseline" not in metrics:
                        continue
                    baseline = metrics["baseline"]
                    t3a_acc = metrics.get("t3a", "")
                    improvement = ""
                    if t3a_acc != "":
                        improvement = t3a_acc - baseline
                        improvement = f"{improvement:.4f}"
                        t3a_acc = f"{t3a_acc:.4f}"
                    f.write(f"{ds_name},{code},{baseline:.4f},{t3a_acc},{improvement}\n")
        logger.info(f"Results written to {results_csv_file}")

        # Save full results checkpoint
        safe_torch_save(
            {"t3a_results": t3a_results, "config": args_eval, "filter_k": filter_k},
            os.path.join(folder, "t3a_results.pth.tar"),
        )

    # Finish wandb (results were logged incrementally after each dataset)
    if use_wandb:
        wandb.finish(exit_code=0)

    # Clean up progress checkpoint on successful completion
    if rank == 0 and os.path.exists(progress_checkpoint_path):
        os.remove(progress_checkpoint_path)
        logger.info(f"Removed progress checkpoint: {progress_checkpoint_path}")

    # Print summary
    logger.info("=" * 60)
    logger.info("T3A Results Summary")
    logger.info("=" * 60)

    # Compute per-classifier averages
    classifier_codes = [ck.get("classifier_code", "") for ck in rob_classifiers_kwargs]
    for code in classifier_codes:
        baseline_vals = []
        t3a_vals = []
        for ds_name, ds_results in t3a_results.items():
            if ds_name == "imagenet_clean":
                continue
            if not isinstance(ds_results, dict):
                continue
            if code in ds_results:
                baseline_vals.append(ds_results[code]["baseline"])
                if "t3a" in ds_results[code]:
                    t3a_vals.append(ds_results[code]["t3a"])
        if baseline_vals:
            avg_baseline = np.mean(baseline_vals)
            logger.info(f"  {code}:")
            logger.info(f"    Average baseline: {avg_baseline:.2f}%")
            if t3a_vals:
                avg_t3a = np.mean(t3a_vals)
                logger.info(f"    Average T3A:      {avg_t3a:.2f}%")
                logger.info(f"    Average improvement: {avg_t3a - avg_baseline:+.2f}%")

    logger.info("T3A evaluation complete!")
