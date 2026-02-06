import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from timm.data.loader import MultiEpochsDataLoader
from torch.utils.data import Dataset

from datasets import load_dataset
from src.datasets.image_dataset import worker_seed_fn
from src.utils.samplers import MultiEpochsDataLoaderDDP

from .ade20k_labels import ADE20K_CLASSES

IGNORE_CLASS_INDEX = 255
ADE20K_CLASSES[IGNORE_CLASS_INDEX] = "Ignore"  # Add ignore label

# Standard ImageNet mean and stdev (RGB)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_NORMALIZATION = (IMAGENET_MEAN, IMAGENET_STD)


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
    ):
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
):
    if drop_last is None:
        drop_last = is_train

    split = "train" if is_train else "validation"

    if augmentation_args is None:
        augmentation_args = {}
    dataset = ADE(split, img_size=img_size, **augmentation_args)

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
            rank=rank,
            world_size=world_size,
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
