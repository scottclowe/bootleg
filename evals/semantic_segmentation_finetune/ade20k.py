import logging
import os
import time

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from timm.data.loader import MultiEpochsDataLoader
from torch.utils.data import Dataset

from datasets import load_dataset, load_from_disk
from evals.semantic_segmentation_finetune import mmseg_protocol
from src.datasets.image_dataset import worker_seed_fn
from src.utils.samplers import MultiEpochsDataLoaderDDP

from .ade20k_labels import ADE20K_CLASSES

logger = logging.getLogger(__name__)

IGNORE_CLASS_INDEX = 255
ADE20K_CLASSES[IGNORE_CLASS_INDEX] = "Ignore"  # Add ignore label

# Standard ImageNet mean and stdev (RGB)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_NORMALIZATION = (IMAGENET_MEAN, IMAGENET_STD)


def _find_local_scratch():
    """Find a node-local scratch directory for the current job.

    Checks, in order:

    1. ``SLURM_TMPDIR`` — the standard Slurm per-job local scratch
    2. ``TMPDIR`` — only if it differs from ``/tmp`` (to avoid small tmpfs)

    Returns the path if a writable directory is found, otherwise ``None``.
    """
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR")
    if slurm_tmpdir and os.path.isdir(slurm_tmpdir):
        return slurm_tmpdir

    tmpdir = os.environ.get("TMPDIR")
    if tmpdir and tmpdir != "/tmp" and os.path.isdir(tmpdir):
        return tmpdir

    return None


def _get_local_rank():
    """Return the local rank within this node, or ``None`` if unavailable.

    Checks ``SLURM_LOCALID`` (Slurm) then ``LOCAL_RANK`` (torchrun).
    """
    for var in ("SLURM_LOCALID", "LOCAL_RANK"):
        val = os.environ.get(var)
        if val is not None:
            return int(val)
    return None


def _load_ade20k_local(split, local_scratch):
    """Copy an ADE20K split to local scratch and load from there.

    Local rank 0 loads from HF cache, saves to local scratch, and writes
    a signal file.  Other local ranks poll for the signal file, then load
    from local scratch.  If the signal already exists (resumed job), all
    ranks load directly.

    Parameters
    ----------
    split : str
        Dataset split (``"train"`` or ``"validation"``).
    local_scratch : str
        Path to node-local scratch directory.

    Returns
    -------
    datasets.Dataset
        The loaded HF dataset split.
    """
    target_dir = os.path.join(local_scratch, "ade20k", split)
    signal_path = os.path.join(local_scratch, "ade20k", f"{split}.done")

    local_rank = _get_local_rank()

    if os.path.exists(signal_path):
        logger.info(f"ADE20K {split}: signal file exists, loading from local scratch {target_dir}")
        return load_from_disk(target_dir)

    if local_rank == 0 or local_rank is None:
        logger.info(f"ADE20K {split}: copying to local scratch {target_dir}")
        t0 = time.time()
        ds = load_dataset("dankyr/ade20k", split=split, trust_remote_code=True)
        os.makedirs(os.path.dirname(target_dir), exist_ok=True)
        ds.save_to_disk(target_dir)
        # Write signal file to indicate copy is complete
        with open(signal_path, "w") as f:
            f.write("done\n")
        elapsed = time.time() - t0
        logger.info(f"ADE20K {split}: copy complete in {elapsed:.1f}s, loading from local scratch")
        return load_from_disk(target_dir)
    else:
        logger.info(f"ADE20K {split}: waiting for local rank 0 to copy data...")
        while not os.path.exists(signal_path):
            time.sleep(1)
        logger.info(f"ADE20K {split}: signal file found, loading from local scratch {target_dir}")
        return load_from_disk(target_dir)


class ADE(Dataset):
    def __init__(
        self,
        split,
        img_size=512,
        scale_limit=(0.5, 2.0),
        brightness_shift=0.125,
        contrast_shift=0.5,
        saturation_shift=0.5,
        hue_shift=0.07,
        color_jitter_prob=0.0,
        hflip_prob=0.5,
        grid_distort_prob=0.0,
        cutout_holes=(1, 1),
        cutout_prob=0.0,
        copy_data=None,
        protocol_args=None,
    ):
        # Determine whether to copy data to local scratch
        if copy_data is None:
            copy_data = os.environ.get("SLURM_TMPDIR") is not None
        local_scratch = _find_local_scratch() if copy_data else None

        if local_scratch is not None:
            self.dataset = _load_ade20k_local(split, local_scratch)
        else:
            self.dataset = load_dataset("dankyr/ade20k", split=split, trust_remote_code=True)
        self.split = split
        self.ignore_index = IGNORE_CLASS_INDEX

        # Configurable augmentation pipeline
        # We use albumentations because it supports joint manipulation of image and segmentation mask
        transforms = []

        if split == "train":
            # Random scale
            if scale_limit[0] != 1.0 or scale_limit[1] != 1.0:
                # Albumentations's RandomScale expects scale_limit as (lower_bias, upper_bias)
                # to which 1.0 is added automatically.
                # We convert absolute scale (e.g. 0.5, 2.0) to relative bias (e.g. -0.5, 1.0) by subtracting 1.0.
                transforms.append(
                    A.RandomScale(
                        scale_limit=(scale_limit[0] - 1.0, scale_limit[1] - 1.0),
                        interpolation=cv2.INTER_CUBIC,
                        p=1.0,
                    )
                )

            # Pad if needed (handles cases where scaling made image < crop size)
            transforms.append(
                A.PadIfNeeded(
                    min_height=img_size,
                    min_width=img_size,
                    border_mode=0,
                    fill=[x * 255.0 for x in IMAGENET_MEAN],
                    fill_mask=self.ignore_index,
                )
            )

            # Random crop (Always applied to ensure fixed tensor size)
            transforms.append(A.RandomCrop(height=img_size, width=img_size))

            # Random horizontal flip
            if hflip_prob > 0:
                transforms.append(A.HorizontalFlip(p=hflip_prob))

            # Photometric distortion (color jitter)
            if color_jitter_prob > 0:
                transforms.append(
                    A.ColorJitter(
                        brightness=brightness_shift,
                        contrast=contrast_shift,
                        saturation=saturation_shift,
                        hue=hue_shift,
                        p=color_jitter_prob,
                    )
                )

            # GridDistortion
            if grid_distort_prob > 0:
                transforms.append(A.GridDistortion(num_steps=5, interpolation=cv2.INTER_CUBIC, p=grid_distort_prob))

            # Cutout (CoarseDropout)
            if cutout_prob > 0:
                transforms.append(
                    A.CoarseDropout(
                        num_holes_range=cutout_holes,
                        hole_height_range=(0.1, 0.2),
                        hole_width_range=(0.1, 0.2),
                        fill=[x * 255.0 for x in IMAGENET_MEAN],
                        fill_mask=self.ignore_index,
                        p=cutout_prob,
                    )
                )

        else:
            # Validation pipeline (deterministic)
            transforms.extend(
                [
                    A.SmallestMaxSize(max_size=img_size, interpolation=cv2.INTER_CUBIC),
                    A.CenterCrop(height=img_size, width=img_size),
                ]
            )

        # Finally, normalize and convert to Tensor
        transforms.extend(
            [
                A.Normalize(mean=DEFAULT_NORMALIZATION[0], std=DEFAULT_NORMALIZATION[1]),
                ToTensorV2(),
            ]
        )
        self.transform = A.Compose(transforms)
        # data.protocol == "mmseg": mmsegmentation-style resize / crop / sliding-window eval (see mmseg_protocol.py)
        self.protocol = (protocol_args or {}).get("protocol", "legacy")
        if self.protocol == "mmseg":
            self.transform = mmseg_protocol.build_transform(
                split,
                img_size,
                protocol_args,
                {
                    "hflip_prob": hflip_prob,
                    "brightness_shift": brightness_shift,
                    "contrast_shift": contrast_shift,
                    "saturation_shift": saturation_shift,
                    "hue_shift": hue_shift,
                    "color_jitter_prob": color_jitter_prob,
                    "grid_distort_prob": grid_distort_prob,
                    "cutout_holes": cutout_holes,
                    "cutout_prob": cutout_prob,
                },
                ignore_index=self.ignore_index,
            )
        elif self.protocol != "legacy":
            raise ValueError(f"Unknown data.protocol {self.protocol!r} (expected 'legacy' or 'mmseg')")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        image = item["image"].convert("RGB")
        mask = item["label"]

        image_np = np.array(image)
        mask_np = np.array(mask)

        # Handle label shift for dankyr/ade20k
        # Change from 0 is background, 1-150 are classes to 255 is background, 0-149 are classes
        # Identify background pixels before subtraction
        background_mask = mask_np == 0
        # Shift everything down (note that 0 -> 255)
        mask_np = mask_np - 1
        # Explicitly set the background pixels to the ignore index.
        # By default this is a no-op since the dtype is uint8 and the desired value is 255.
        mask_np[background_mask] = self.ignore_index
        # Do augmentations (using mask in uint8)
        augmented = self.transform(image=image_np, mask=mask_np)
        return augmented["image"], augmented["mask"].long()


def get_ADE(
    is_train=True,
    batch_size=32,
    num_workers=8,
    img_size=512,
    augmentation_args=None,
    world_size=1,
    rank=0,
    pin_mem=True,
    drop_last=None,
    persistent_workers=True,
    use_multi_epochs_loader=False,
    epoch=None,
    seed=0,
    copy_data=None,
    protocol_args=None,
):
    if drop_last is None:
        drop_last = is_train

    split = "train" if is_train else "validation"

    if augmentation_args is None:
        augmentation_args = {}
    dataset = ADE(split, img_size=img_size, copy_data=copy_data, protocol_args=protocol_args, **augmentation_args)

    dist_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset=dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=bool(is_train),
        seed=seed,
        drop_last=drop_last,
    )
    if epoch is not None:
        dist_sampler.set_epoch(epoch)

    loader_kwargs = {}
    if not use_multi_epochs_loader:
        loader_class = torch.utils.data.DataLoader
    elif use_multi_epochs_loader == "ddp":
        loader_class = MultiEpochsDataLoaderDDP
        loader_kwargs.update(
            seed=seed,
            epoch=epoch if epoch is not None else 0,
        )
    else:
        loader_class = MultiEpochsDataLoader
    return loader_class(
        dataset,
        sampler=dist_sampler,
        batch_size=batch_size,
        drop_last=drop_last,
        pin_memory=pin_mem,
        num_workers=num_workers,
        persistent_workers=persistent_workers and num_workers > 0,
        worker_init_fn=worker_seed_fn,
        **loader_kwargs,
    )
