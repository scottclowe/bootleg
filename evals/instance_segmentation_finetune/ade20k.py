import random

import torch
from timm.data.loader import MultiEpochsDataLoader
from torch.utils.data import Dataset
from torchvision.transforms.v2 import (
    CenterCrop,
    ColorJitter,
    Compose,
    Normalize,
    PILToTensor,
    RandomChoice,
    ToTensor,
)
from torchvision.transforms.v2.functional import horizontal_flip

from datasets import load_dataset
from src.datasets.image_dataset import worker_seed_fn

from .ade20k_labels import ADE20K_CLASSES
from .augment import GaussianBlur, GrayScale, ResizeSmall, Solarization

IGNORE_CLASS_INDEX = 255
ADE20K_CLASSES[IGNORE_CLASS_INDEX] = "Ignore"  # Add ignore label
DEFAULT_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


class ADE(Dataset):
    def __init__(self, split, img_size=518, patch_size=16):

        mean, std = DEFAULT_NORMALIZATION

        self.dataset = load_dataset("dankyr/ade20k", split=split)
        self.patch_size = patch_size
        self.split = split
        small_size = img_size
        self.ignore_index = IGNORE_CLASS_INDEX

        if split == "train":
            self.transform_img = Compose(
                [
                    RandomChoice([GrayScale(p=1.0), Solarization(p=1.0), GaussianBlur(p=1.0)]),
                    ColorJitter(0.3, 0.3, 0.3),
                    ToTensor(),
                    ResizeSmall(small_size, is_annotation=False),
                    CenterCrop((img_size, img_size)),
                    Normalize(mean=torch.tensor(mean), std=torch.tensor(std)),
                ]
            )
        else:
            self.transform_img = Compose(
                [
                    ToTensor(),
                    ResizeSmall(small_size, is_annotation=False),
                    CenterCrop((img_size, img_size)),
                    Normalize(mean=torch.tensor(mean), std=torch.tensor(std)),
                ]
            )
        self.transform_seg = Compose(
            [
                PILToTensor(),
                ResizeSmall(img_size, is_annotation=True),
                CenterCrop((img_size, img_size)),
            ]
        )
        self.crop_scale = (0.3, 1.0)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image = self.dataset[index]["image"].convert("RGB")
        segmentation = self.dataset[index]["label"]

        # Apply random cropping in training mode (before other transforms)
        if self.split == "train" and random.random() < 0.5:
            # Get original size
            w, h = image.size

            # Random crop scale
            scale = random.uniform(self.crop_scale[0], self.crop_scale[1])
            crop_h = int(h * scale)
            crop_w = int(w * scale)

            # Random position
            i = random.randint(0, max(0, h - crop_h))
            j = random.randint(0, max(0, w - crop_w))

            # Apply same crop to both
            image = image.crop((j, i, j + crop_w, i + crop_h))
            segmentation = segmentation.crop((j, i, j + crop_w, i + crop_h))

        image = self.transform_img(image)
        segmentation = self.transform_seg(segmentation).long()
        # Handle label shift for dankyr/ade20k
        # Change from 0 is background, 1-150 are classes to 255 is background, 0-149 are classes
        # 1. Identify background pixels before subtraction
        background_mask = segmentation == 0
        # 2. Shift everything down (note that 0 -> 255)
        segmentation = segmentation - 1  # -1 to 149
        # 3. Explicitly set the background pixels to the ignore index.
        # This overwrites the background value with the desired value.
        # By default this is a no-op since the dtype is uint8 and the desired value is 255.
        segmentation[background_mask] = self.ignore_index

        if self.split == "train":
            if random.random() < 0.5:
                image = horizontal_flip(image)
                segmentation = horizontal_flip(segmentation)

        return (image, segmentation.squeeze(dim=0))


def get_ADE(
    is_train=True,
    batch_size=32,
    num_workers=8,
    img_size=512,
    patch_size=16,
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
    dataset = ADE(split, img_size=img_size, patch_size=patch_size)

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

    loader_class = MultiEpochsDataLoader if use_multi_epochs_loader else torch.utils.data.DataLoader
    return loader_class(
        dataset,
        sampler=dist_sampler,
        batch_size=batch_size,
        drop_last=drop_last,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        pin_memory=pin_mem,
        worker_init_fn=worker_seed_fn,
    )
