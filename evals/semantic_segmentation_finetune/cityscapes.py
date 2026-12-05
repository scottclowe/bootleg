"""
Cityscapes dataset loading for semantic segmentation.

Uses HuggingFace datasets to load Cityscapes with 19 evaluation classes.
Follows the same pattern as ade20k.py.
"""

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

from evals.semantic_segmentation_finetune import mmseg_protocol
from src.datasets.image_dataset import worker_seed_fn
from src.utils.samplers import MultiEpochsDataLoaderDDP

logger = logging.getLogger(__name__)

IGNORE_CLASS_INDEX = 255

# Standard ImageNet mean and stdev (RGB)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_NORMALIZATION = (IMAGENET_MEAN, IMAGENET_STD)

# Cityscapes 19 evaluation classes
CITYSCAPES_CLASSES = {
    0: "road",
    1: "sidewalk",
    2: "building",
    3: "wall",
    4: "fence",
    5: "pole",
    6: "traffic light",
    7: "traffic sign",
    8: "vegetation",
    9: "terrain",
    10: "sky",
    11: "person",
    12: "rider",
    13: "car",
    14: "truck",
    15: "bus",
    16: "train",
    17: "motorcycle",
    18: "bicycle",
    IGNORE_CLASS_INDEX: "Ignore",
}

# Mapping from Cityscapes label IDs to train IDs (19 classes)
# Labels with train_id=255 are ignored during evaluation
CITYSCAPES_LABEL_TO_TRAIN = {
    0: 255,  # unlabeled
    1: 255,  # ego vehicle
    2: 255,  # rectification border
    3: 255,  # out of roi
    4: 255,  # static
    5: 255,  # dynamic
    6: 255,  # ground
    7: 0,  # road
    8: 1,  # sidewalk
    9: 255,  # parking
    10: 255,  # rail track
    11: 2,  # building
    12: 3,  # wall
    13: 4,  # fence
    14: 255,  # guard rail
    15: 255,  # bridge
    16: 255,  # tunnel
    17: 5,  # pole
    18: 255,  # polegroup
    19: 6,  # traffic light
    20: 7,  # traffic sign
    21: 8,  # vegetation
    22: 9,  # terrain
    23: 10,  # sky
    24: 11,  # person
    25: 12,  # rider
    26: 13,  # car
    27: 14,  # truck
    28: 15,  # bus
    29: 255,  # caravan
    30: 255,  # trailer
    31: 16,  # train
    32: 17,  # motorcycle
    33: 18,  # bicycle
    -1: 255,  # license plate
}

# Build vectorized lookup table for fast remapping
_REMAP_LUT = np.full(256, IGNORE_CLASS_INDEX, dtype=np.uint8)
for _src, _dst in CITYSCAPES_LABEL_TO_TRAIN.items():
    if 0 <= _src < 256:
        _REMAP_LUT[_src] = _dst


def _find_local_scratch():
    """Find a node-local scratch directory for the current job."""
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR")
    if slurm_tmpdir and os.path.isdir(slurm_tmpdir):
        return slurm_tmpdir
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir and tmpdir != "/tmp" and os.path.isdir(tmpdir):
        return tmpdir
    return None


def _get_local_rank():
    """Return the local rank within this node, or None if unavailable."""
    for var in ("SLURM_LOCALID", "LOCAL_RANK"):
        val = os.environ.get(var)
        if val is not None:
            return int(val)
    return None


class Cityscapes(Dataset):
    """Cityscapes semantic segmentation dataset loaded from HuggingFace."""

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
        from datasets import load_dataset

        hf_split = "train" if split == "train" else "validation"

        if copy_data is None:
            copy_data = os.environ.get("SLURM_TMPDIR") is not None
        local_scratch = _find_local_scratch() if copy_data else None

        if local_scratch is not None:
            from datasets import load_from_disk

            target_dir = os.path.join(local_scratch, "cityscapes", hf_split)
            signal_path = os.path.join(local_scratch, "cityscapes", f"{hf_split}.done")
            local_rank = _get_local_rank()

            if os.path.exists(signal_path):
                self.dataset = load_from_disk(target_dir)
            elif local_rank == 0 or local_rank is None:
                t0 = time.time()
                ds = load_dataset("Chris1/cityscapes", split=hf_split, trust_remote_code=True)
                os.makedirs(os.path.dirname(target_dir), exist_ok=True)
                ds.save_to_disk(target_dir)
                with open(signal_path, "w") as f:
                    f.write("done\n")
                logger.info(f"Cityscapes {hf_split}: copied to scratch in {time.time() - t0:.1f}s")
                self.dataset = load_from_disk(target_dir)
            else:
                import time as _time

                while not os.path.exists(signal_path):
                    _time.sleep(1)
                self.dataset = load_from_disk(target_dir)
        else:
            self.dataset = load_dataset("Chris1/cityscapes", split=hf_split, trust_remote_code=True)

        self.split = split
        self.ignore_index = IGNORE_CLASS_INDEX

        # Build augmentation pipeline (same structure as ADE20k)
        transforms = []

        if split == "train":
            if scale_limit[0] != 1.0 or scale_limit[1] != 1.0:
                transforms.append(
                    A.RandomScale(
                        scale_limit=(scale_limit[0] - 1.0, scale_limit[1] - 1.0),
                        interpolation=cv2.INTER_CUBIC,
                        p=1.0,
                    )
                )

            transforms.append(
                A.PadIfNeeded(
                    min_height=img_size,
                    min_width=img_size,
                    border_mode=0,
                    fill=[x * 255.0 for x in IMAGENET_MEAN],
                    fill_mask=self.ignore_index,
                )
            )
            transforms.append(A.RandomCrop(height=img_size, width=img_size))

            if hflip_prob > 0:
                transforms.append(A.HorizontalFlip(p=hflip_prob))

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

            if grid_distort_prob > 0:
                transforms.append(A.GridDistortion(num_steps=5, interpolation=cv2.INTER_CUBIC, p=grid_distort_prob))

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
            transforms.extend(
                [
                    A.SmallestMaxSize(max_size=img_size, interpolation=cv2.INTER_CUBIC),
                    A.CenterCrop(height=img_size, width=img_size),
                ]
            )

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
        # Cityscapes provides "semantic_segmentation" as the label
        mask = item["semantic_segmentation"]

        image_np = np.array(image)
        mask_np = np.array(mask)
        if mask_np.ndim == 3:
            mask_np = mask_np[:, :, 0]

        # Remap Cityscapes label IDs to 19 train IDs
        mask_np = _REMAP_LUT[mask_np]

        augmented = self.transform(image=image_np, mask=mask_np)
        return augmented["image"], augmented["mask"].long()


def get_cityscapes(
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
    dataset = Cityscapes(
        split, img_size=img_size, copy_data=copy_data, protocol_args=protocol_args, **augmentation_args
    )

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
        persistent_workers=persistent_workers,
        worker_init_fn=worker_seed_fn,
        **loader_kwargs,
    )
