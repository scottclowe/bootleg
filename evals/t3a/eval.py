"""
T3A: Test-Time Classifier Adjustment for frozen features.

Implements T3A (Iwasawa & Matsuo, NeurIPS 2021) which adjusts the linear
classifier at test time using pseudo-prototype representations computed from
unlabeled test data. This is backpropagation-free and only modifies the
classifier weights.

Protocol:
1. Train a linear probe on clean ImageNet-1k (or load from checkpoint)
2. For each shifted test set, apply T3A adjustment:
   a. Initialize class prototypes from the trained classifier weights
   b. For each test batch, compute features, predict with current prototypes,
      and update prototypes using high-confidence predictions
   c. Report accuracy with and without T3A adjustment

Reference: https://openreview.net/forum?id=e_yvNqkJKAW
"""

import os
import time

_GLOBAL_T0 = time.time()

try:
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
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
    make_dataloader,
    run_one_epoch,
)
from src.datasets.api import IMAGENET_C_CORRUPTION_TYPES
from src.datasets.image_dataset import make_image_dataloader
from src.models.classifiers import make_classifier_head
from src.utils.distributed import concat_all_gather, init_distributed

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

DEFAULT_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class T3AClassifier(torch.nn.Module):
    """
    T3A: Test-Time Classifier Adjustment.

    Maintains a support set of pseudo-prototypes per class and computes
    predictions using nearest-centroid classification in feature space.

    Parameters
    ----------
    classifier : torch.nn.Module
        The trained linear classifier. Must have a `weight` attribute
        (the linear layer's weight matrix of shape [num_classes, embed_dim]).
    filter_k : int
        Number of top-k confident support samples to keep per class.
        When the support set exceeds this size, only the top-k most
        confident samples are retained.
    """

    def __init__(self, classifier, filter_k=100):
        super().__init__()
        self.filter_k = filter_k

        # Extract the linear layer weight as initial prototypes
        linear = self._find_linear(classifier)
        if linear is None:
            raise ValueError("Could not find a linear layer in the classifier")

        # Initialize prototypes from the trained classifier weight
        # Shape: [num_classes, embed_dim]
        self.num_classes = linear.weight.shape[0]
        self.embed_dim = linear.weight.shape[1]

        # Normalize initial prototypes
        w = linear.weight.data.clone()
        w = torch.nn.functional.normalize(w, dim=1)
        self.prototypes = w  # [num_classes, embed_dim]

        # Support set: list of (feature, pseudo_label, confidence) per class
        self.support_features = [[] for _ in range(self.num_classes)]
        self.support_confidences = [[] for _ in range(self.num_classes)]

    def _find_linear(self, module):
        """Find the final Linear layer in a classifier module."""
        linear = None
        for m in module.modules():
            if isinstance(m, torch.nn.Linear):
                linear = m
        return linear

    def _compute_features_for_classifier(self, encoder_features):
        """
        Compute features suitable for prototype comparison.

        For a simple linear probe, this is just the global average pooled features.
        """
        if encoder_features.dim() == 3:
            # (batch, seq_len, embed_dim) -> global average pool
            features = encoder_features.mean(dim=1)
        else:
            features = encoder_features
        return torch.nn.functional.normalize(features, dim=1)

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
        # Cosine similarity between features and prototypes
        prototypes = self.prototypes.to(features.device)
        logits = features @ prototypes.t()
        return logits

    @torch.no_grad()
    def forward(self, encoder_features):
        """
        T3A forward pass: predict and update prototypes.

        Parameters
        ----------
        encoder_features : torch.Tensor
            Raw encoder output features.

        Returns
        -------
        logits : torch.Tensor
            Prediction logits of shape [batch_size, num_classes].
        """
        features = self._compute_features_for_classifier(encoder_features)
        logits = self.predict(features)

        # Update support set with high-confidence predictions
        probs = torch.softmax(logits, dim=1)
        max_probs, pseudo_labels = probs.max(dim=1)

        for i in range(len(features)):
            label = pseudo_labels[i].item()
            conf = max_probs[i].item()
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

    def reset(self, classifier):
        """Reset the T3A classifier to the initial state from a trained classifier."""
        linear = self._find_linear(classifier)
        w = linear.weight.data.clone()
        w = torch.nn.functional.normalize(w, dim=1)
        self.prototypes = w
        self.support_features = [[] for _ in range(self.num_classes)]
        self.support_confidences = [[] for _ in range(self.num_classes)]


def evaluate_with_t3a(
    encoder,
    classifier,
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
):
    """
    Evaluate with T3A adjustment on a dataset.

    Returns
    -------
    t3a_acc : float
        Top-1 accuracy with T3A adjustment.
    baseline_acc : float
        Top-1 accuracy without T3A (standard linear probe).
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
    classifier.eval()

    encoder_kwargs = {}
    if hasattr(encoder, "module") and hasattr(encoder.module, "reg_tokens") or hasattr(encoder, "reg_tokens"):
        encoder_kwargs["remove_reg_tokens"] = False

    # Create T3A classifier
    t3a = T3AClassifier(classifier, filter_k=filter_k)

    dataset_length = len(data_loader.dataset)
    running_total_samples = 0

    baseline_correct = 0
    t3a_correct = 0
    total_seen = 0

    with torch.no_grad():
        for imgs, labels in data_loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype_use, enabled=use_amp):
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                features = encoder(imgs, **encoder_kwargs)

                # Baseline: standard classifier prediction
                baseline_out = classifier(features)
                baseline_preds = baseline_out.max(dim=1).indices

                # T3A: adjusted prediction
                t3a_logits = t3a(features)
                t3a_preds = t3a_logits.max(dim=1).indices

            if world_size > 1:
                all_baseline_preds = concat_all_gather(baseline_preds.unsqueeze(0), dim=1).squeeze(0)
                all_t3a_preds = concat_all_gather(t3a_preds.unsqueeze(0), dim=1).squeeze(0)
                all_labels = concat_all_gather(labels)
            else:
                all_baseline_preds = baseline_preds
                all_t3a_preds = t3a_preds
                all_labels = labels

            real_samples = min(len(all_labels), dataset_length - running_total_samples)
            all_baseline_preds = all_baseline_preds[:real_samples]
            all_t3a_preds = all_t3a_preds[:real_samples]
            all_labels = all_labels[:real_samples]

            baseline_correct += int(all_baseline_preds.eq(all_labels).sum())
            t3a_correct += int(all_t3a_preds.eq(all_labels).sum())
            running_total_samples += real_samples
            total_seen += real_samples

    baseline_acc = 100.0 * baseline_correct / max(total_seen, 1)
    t3a_acc = 100.0 * t3a_correct / max(total_seen, 1)
    return t3a_acc, baseline_acc


def main(
    args_eval,
    resume_preempt=False,
    timeout=None,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
    probe_checkpoint=None,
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
    dataset_name = args_data["dataset_name"]
    num_classes = args_data["num_classes"]
    root_path = args_data["root_path"]
    image_folder = args_data.get("image_folder", None)
    resolution = args_data["resolution"] = args_data.get("resolution", 224)
    crop_scale = args_data["crop_scale"] = args_data.get("crop_scale", (0.08, 1.0))
    auto_augment = args_data["auto_augment"] = args_data.get("auto_augment", False)
    interpolation = args_data["interpolation"] = args_data.get("interpolation", "bilinear")
    re_prob = args_data["re_prob"] = args_data.get("re_prob", 0.0)
    normalization = args_data["normalization"] = args_data.get("normalization", None)
    persistent_workers = args_data["persistent_workers"] = args_data.get("persistent_workers", True)
    use_multi_epochs_loader = args_data["use_multi_epochs_loader"] = args_data.get("use_multi_epochs_loader", False)
    random_rotation_90 = args_data["random_rotation_90"] = args_data.get("random_rotation_90", False)

    # -- T3A CONFIG
    args_t3a = args_eval.get("t3a", {})
    filter_k = args_t3a.get("filter_k", 100)
    eval_datasets = args_t3a.get(
        "eval_datasets",
        ["imagenet-v2", "imagenet-r", "imagenet-sketch"],
    )
    eval_imagenet_c = args_t3a.get("eval_imagenet_c", True)
    imagenet_c_severities = args_t3a.get("imagenet_c_severities", [3, 5])
    imagenet_c_corruptions = args_t3a.get("imagenet_c_corruptions", None)

    # -- OPTIMIZATION
    args_opt = args_eval["optimization"]
    total_batch_size = args_opt["batch_size"]
    num_epochs = args_opt["num_epochs"]
    use_bfloat16 = args_opt["use_bfloat16"]
    if use_bfloat16 == "bfloat16":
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

    resume_checkpoint = args_eval.get("resume_checkpoint", False) or resume_preempt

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
        logger.setLevel(logging.ERROR)
        use_wandb = False

    # Initialize encoder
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

    # Create classifier (use only the first/best one for T3A, as T3A modifies the classifier)
    ckwargs = classifiers_kwargs[0]
    classifier, classifier_codes = make_classifier_head(
        classifier_type=ckwargs["classifier_type"],
        ckwargs=ckwargs,
        encoder=encoder,
        num_cls_tokens=cls_tokens,
        num_reg_tokens=reg_tokens,
        num_classes=num_classes,
    )
    classifier = classifier.to(device)

    # Setup output directory
    folder = os.path.join(pretrain_folder, "t3a/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    os.makedirs(folder, exist_ok=True)
    latest_path = os.path.join(folder, "t3a-latest.pth.tar")

    # ===================================================================== #
    # PHASE 1: Train probe on clean data (reuse frozen eval pipeline)
    # ===================================================================== #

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
        seed=global_seed,
        random_rotation_90=random_rotation_90,
    )

    ipe = len(train_loader)
    optimizers, scalers, schedulers, wd_schedulers = init_opt(
        classifiers=[classifier],
        opt_kwargs=[ckwargs],
        iterations_per_epoch=ipe,
        num_epochs=num_epochs,
        use_grad_scaler=use_grad_scaler,
    )

    criterion = torch.nn.CrossEntropyLoss()

    # Check for existing checkpoint
    start_epoch = 0
    if resume_checkpoint and os.path.exists(latest_path):
        checkpoint = torch.load(latest_path, map_location="cpu")
        start_epoch = checkpoint.get("epoch", 0)
        if "classifiers" in checkpoint:
            classifier.load_state_dict(checkpoint["classifiers"][0])
        if start_epoch >= num_epochs:
            logger.info(f"Probe already trained for {start_epoch} epochs, skipping to T3A evaluation")

    if start_epoch < num_epochs:
        classifier_ddp = DistributedDataParallel(classifier, static_graph=True)

        for epoch in range(start_epoch, num_epochs):
            logger.info(f"Training probe: epoch {epoch + 1}/{num_epochs}")
            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(epoch)
            random.seed(global_seed + rank + epoch * world_size)
            np.random.seed(global_seed + rank + epoch * world_size)
            torch.manual_seed(global_seed + rank + epoch * world_size)

            train_acc, total_batches = run_one_epoch(
                device=device,
                training=True,
                encoder=encoder,
                classifiers=[classifier_ddp],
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
                use_wandb=False,
                classifiers_kwargs=[ckwargs],
                wandb_prefix="T3A",
            )
            logger.info(f"  Train acc: {train_acc:.2f}%")

        # Save probe checkpoint
        if rank == 0:
            torch.save(
                {
                    "classifiers": [classifier.state_dict()],
                    "epoch": num_epochs,
                    "config": args_eval,
                },
                latest_path,
            )

    # ===================================================================== #
    # PHASE 2: T3A evaluation on shifted test sets
    # ===================================================================== #

    logger.info("=" * 60)
    logger.info("Starting T3A evaluation")
    logger.info("=" * 60)

    classifier.eval()
    results = {}

    # wandb
    if use_wandb:
        import wandb

        wandb_run_name = f"{eval_tag}__" + os.path.basename(pretrain_folder.strip("/"))
        wandb.init(
            project="bootleg",
            name=wandb_run_name,
            config=args_eval,
            dir=folder,
            job_type="t3a",
            tags=["eval", "t3a", eval_tag],
            resume="never",
            settings=wandb.Settings(init_timeout=120),
        )

    for eval_ds in eval_datasets:
        logger.info(f"Evaluating T3A on {eval_ds}...")
        try:
            t3a_acc, baseline_acc = evaluate_with_t3a(
                encoder=encoder,
                classifier=classifier,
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
            )
            results[eval_ds] = {"baseline": baseline_acc, "t3a": t3a_acc}
            improvement = t3a_acc - baseline_acc
            logger.info(f"  {eval_ds}: baseline={baseline_acc:.2f}% t3a={t3a_acc:.2f}% (Δ={improvement:+.2f}%)")
        except Exception as e:
            logger.warning(f"  Failed to evaluate {eval_ds}: {e}")

    # ImageNet-C with T3A
    if eval_imagenet_c:
        corruptions = imagenet_c_corruptions or IMAGENET_C_CORRUPTION_TYPES
        for corruption_type in corruptions:
            for severity in imagenet_c_severities:
                ds_key = f"imagenetc{corruption_type.replace('_', '')}{severity}"
                logger.info(f"Evaluating T3A on ImageNet-C {corruption_type} sev={severity}...")
                try:
                    t3a_acc, baseline_acc = evaluate_with_t3a(
                        encoder=encoder,
                        classifier=classifier,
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
                        filter_k=filter_k,
                    )
                    key = f"imagenet_c_{corruption_type}_{severity}"
                    results[key] = {"baseline": baseline_acc, "t3a": t3a_acc}
                    improvement = t3a_acc - baseline_acc
                    logger.info(
                        f"  {corruption_type} sev={severity}: "
                        f"baseline={baseline_acc:.2f}% t3a={t3a_acc:.2f}% (Δ={improvement:+.2f}%)"
                    )
                except Exception as e:
                    logger.warning(f"  Failed: {e}")

    # Save results
    if rank == 0:
        results_file = os.path.join(folder, f"t3a_results_r{rank}.csv")
        with open(results_file, "w") as f:
            f.write("dataset,baseline_acc,t3a_acc,improvement\n")
            for ds_name, accs in results.items():
                improvement = accs["t3a"] - accs["baseline"]
                f.write(f"{ds_name},{accs['baseline']:.4f},{accs['t3a']:.4f},{improvement:.4f}\n")
        logger.info(f"Results written to {results_file}")

        torch.save(
            {"results": results, "config": args_eval, "filter_k": filter_k},
            os.path.join(folder, "t3a_results.pth.tar"),
        )

    if use_wandb:
        log_dict = {}
        for ds_name, accs in results.items():
            log_dict[f"T3A/{ds_name}/baseline"] = accs["baseline"]
            log_dict[f"T3A/{ds_name}/t3a"] = accs["t3a"]
            log_dict[f"T3A/{ds_name}/improvement"] = accs["t3a"] - accs["baseline"]
        wandb.log(log_dict)
        wandb.finish(exit_code=0)

    # Print summary
    logger.info("=" * 60)
    logger.info("T3A Results Summary")
    logger.info("=" * 60)
    avg_baseline = np.mean([r["baseline"] for r in results.values()]) if results else 0
    avg_t3a = np.mean([r["t3a"] for r in results.values()]) if results else 0
    logger.info(f"Average baseline: {avg_baseline:.2f}%")
    logger.info(f"Average T3A:      {avg_t3a:.2f}%")
    logger.info(f"Average improvement: {avg_t3a - avg_baseline:+.2f}%")
