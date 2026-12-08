# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright (c) Scott C. Lowe.
#
# This file is derived from https://github.com/facebookresearch/ijepa
# and has been modified from the original.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os
import random
from logging import getLogger

import numpy as np
import torch
import torchvision
from timm.data.loader import MultiEpochsDataLoader

from ..utils.samplers import MultiEpochsDataLoaderDDP
from .imagenet1k import ImageNet, ImageNetSubset, resolve_subset_file

logger = getLogger()


class LabelRemapper:
    """Picklable callable to remap labels via a dictionary.

    Used as target_transform for datasets like ImageNet-V2 where class folder
    names are lexicographically sorted strings that need remapping to numeric indices.
    """

    def __init__(self, mapping: dict):
        self.mapping = mapping

    def __call__(self, y):
        return self.mapping[y]


def worker_seed_fn(worker_id):
    r"""
    Seed builtin :mod:`random` and :mod:`numpy`.

    A worker initialization function for :class:`torch.utils.data.DataLoader`
    objects which seeds builtin :mod:`random` and :mod:`numpy` with the
    torch seed for the worker.

    Parameters
    ----------
    worker_id : int
        The ID of the worker.
    """
    worker_seed = torch.utils.data.get_worker_info().seed
    random.seed(worker_seed)
    np.random.seed(worker_seed % 0x1_0000_0000)  # Don't exceed maximum value of 2**32-1


def make_image_dataset(
    transform,
    dataset_name="ImageNet1k",
    root_path=None,
    image_folder=None,
    training=True,
    copy_data=None,
    subset_file=None,
    galileo_bands=None,
):
    if copy_data is None:
        # Auto-detect: copy if node-local scratch is available
        copy_data = bool(os.environ.get("SLURM_TMPDIR"))
    root_path = os.path.expanduser(root_path)
    subset_file = resolve_subset_file(subset_file)
    u_dataset_name = dataset_name.lower().replace("-", "")

    if u_dataset_name in {"in1k", "imagenet1k", "imagenet"}:
        suffix = "train" if training else "val"
        # Check for tar file (multiple naming conventions)
        tar_candidates = [
            os.path.join(root_path, f"ILSVRC2012_img_{suffix}.tar"),
        ]
        if image_folder is not None:
            tar_candidates = [
                os.path.join(root_path, image_folder, f"{suffix}.tar"),
                os.path.join(root_path, image_folder, f"ILSVRC2012_img_{suffix}.tar"),
            ] + tar_candidates
        tar_path = next((p for p in tar_candidates if os.path.exists(p)), None)

        if tar_path is not None:
            from .imagefolder_tar import ImageFolderTar

            dataset = ImageFolderTar(tar_path=tar_path, transform=transform, copy_data=copy_data)
            if subset_file is not None:
                dataset = ImageNetSubset(dataset, subset_file)
            logger.info(f"ImageNet-1k dataset created (tar: {tar_path})")
        else:
            dataset = ImageNet(
                root=root_path,
                image_folder=image_folder,
                transform=transform,
                train=training,
                copy_data=copy_data,
                index_targets=False,
            )
            if subset_file is not None:
                dataset = ImageNetSubset(dataset, subset_file)
            logger.info("ImageNet-1k dataset created")

    elif u_dataset_name in {"in21k", "imagenet21k", "imagenet21kwinter2021"}:
        # ImageNet-21k Winter 2021 — single training set with synset subdirs at top level
        tar_candidates = []
        if image_folder is not None:
            tar_candidates.append(os.path.join(root_path, image_folder, "train.tar"))
            tar_candidates.append(os.path.join(root_path, f"{image_folder}.tar"))
        tar_candidates.append(os.path.join(root_path, "winter21_whole.tar"))
        tar_path = next((p for p in tar_candidates if os.path.exists(p)), None)

        if tar_path is not None:
            from .imagefolder_tar import ImageFolderTar

            dataset = ImageFolderTar(tar_path=tar_path, transform=transform, copy_data=copy_data)
            logger.info(f"ImageNet-21k dataset created (tar: {tar_path})")
        else:
            folder = os.path.join(root_path, image_folder) if image_folder else root_path
            dataset = torchvision.datasets.ImageFolder(folder, transform=transform)
            logger.info("ImageNet-21k dataset created")

    elif u_dataset_name in {"inat21", "inat2021", "inaturalist2021", "inaturalist"}:
        suffix = "train" if training else "val"
        version = "2021_train" if training else "2021_valid"
        tar_candidates = []
        if image_folder is not None:
            tar_candidates.append(os.path.join(root_path, image_folder, f"{suffix}.tar"))
            tar_candidates.append(os.path.join(root_path, image_folder, f"{version}.tar"))
        tar_path = next((p for p in tar_candidates if os.path.exists(p)), None)

        if tar_path is not None:
            from .imagefolder_tar import ImageFolderTar

            dataset = ImageFolderTar(tar_path=tar_path, transform=transform, copy_data=copy_data)
            logger.info(f"iNaturalist-2021 dataset created (tar: {tar_path})")
        else:
            dataset = torchvision.datasets.INaturalist(
                os.path.join(root_path, image_folder),
                version=version,
                target_type="full",
                transform=transform,
            )
            logger.info("iNaturalist-2021 dataset created")

    elif u_dataset_name in {"eurosat"}:
        full_dataset = torchvision.datasets.EuroSAT(
            root=os.path.join(root_path, image_folder),
            transform=transform,
            download=False,
        )
        train_fraction = 0.8
        n_train = int(len(full_dataset) * train_fraction)
        n_val = len(full_dataset) - n_train
        train_set, val_set = torch.utils.data.random_split(
            full_dataset,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(42),
        )
        dataset = train_set if training else val_set
        logger.info(f"EuroSAT dataset created (split={'train' if training else 'val'}, n={len(dataset)})")

    elif u_dataset_name.startswith("imagenetc"):
        # ImageNet-C corruption robustness benchmark
        # Supports: imagenetc, imagenetc{corruption}, imagenetc{corruption}{severity}
        from .api import IMAGENET_C_CORRUPTION_TYPES

        base_root = os.path.join(root_path, image_folder if image_folder else "imagenet-c")
        suffix = u_dataset_name[len("imagenetc") :]
        corruption_type = None
        severity = None
        if suffix:
            if suffix[-1].isdigit():
                severity = int(suffix[-1])
                corruption_type = suffix[:-1] if len(suffix) > 1 else None
            else:
                corruption_type = suffix

        if corruption_type is not None:
            corruption_matches = [c for c in IMAGENET_C_CORRUPTION_TYPES if c.replace("_", "") == corruption_type]
            if not corruption_matches:
                raise ValueError(f"Unrecognised ImageNet-C corruption type: {corruption_type}")
            corruption_type = corruption_matches[0]

        if corruption_type is not None and severity is not None:
            corruption_root = os.path.join(base_root, corruption_type, str(severity))
            dataset = torchvision.datasets.ImageFolder(corruption_root, transform=transform)
        elif corruption_type is not None:
            datasets = []
            for sev in range(1, 6):
                corruption_root = os.path.join(base_root, corruption_type, str(sev))
                datasets.append(torchvision.datasets.ImageFolder(corruption_root, transform=transform))
            dataset = torch.utils.data.ConcatDataset(datasets)
        else:
            datasets = []
            for ct in IMAGENET_C_CORRUPTION_TYPES:
                for sev in range(1, 6):
                    corruption_root = os.path.join(base_root, ct, str(sev))
                    datasets.append(torchvision.datasets.ImageFolder(corruption_root, transform=transform))
            dataset = torch.utils.data.ConcatDataset(datasets)
        logger.info(f"ImageNet-C dataset created (corruption={corruption_type}, severity={severity})")

    elif u_dataset_name in {"imagenetv2", "imagenetv2matchedfrequency"}:
        v2_folder = image_folder if image_folder else "imagenetv2/imagenetv2-matched-frequency-format-val"
        v2_root = os.path.join(root_path, v2_folder)
        dataset = torchvision.datasets.ImageFolder(v2_root, transform=transform)
        # ImageNet-V2 has numerically-named class folders (0-999). ImageFolder
        # sorts them lexicographically ("0","1","10","100",...) which scrambles
        # labels. Detect this and remap to numeric class indices.
        if all(c.isdigit() for c in dataset.classes):
            lex_to_numeric = {i: int(name) for i, name in enumerate(dataset.classes)}
            dataset.target_transform = LabelRemapper(lex_to_numeric)
        logger.info("ImageNet-V2 dataset created")

    elif u_dataset_name in {"imagenetr", "imagenetrendition"}:
        r_folder = image_folder if image_folder else "imagenet-r"
        dataset = torchvision.datasets.ImageFolder(
            os.path.join(root_path, r_folder),
            transform=transform,
        )
        logger.info("ImageNet-R dataset created")

    elif u_dataset_name in {"imagenetrrendition", "imagenetrenditionrendition"}:
        from .imagenet_r import ImageNetRRendition

        r_folder = image_folder if image_folder else "imagenet-r"
        dataset = ImageNetRRendition(os.path.join(root_path, r_folder), transform=transform)
        logger.info("ImageNet-R (rendition labels) dataset created")

    elif u_dataset_name in {"imagenetrjoint", "imagenetrenditionjoint"}:
        from .imagenet_r import ImageNetRJoint

        r_folder = image_folder if image_folder else "imagenet-r"
        dataset = ImageNetRJoint(os.path.join(root_path, r_folder), transform=transform)
        logger.info("ImageNet-R (joint labels) dataset created")

    elif u_dataset_name == "imagenetsketch":
        sketch_folder = image_folder if image_folder else "imagenet-sketch"
        dataset = torchvision.datasets.ImageFolder(
            os.path.join(root_path, sketch_folder),
            transform=transform,
        )
        logger.info("ImageNet-Sketch dataset created")

    elif u_dataset_name == "imageneta":
        a_folder = image_folder if image_folder else "imagenet-a"
        dataset = torchvision.datasets.ImageFolder(
            os.path.join(root_path, a_folder),
            transform=transform,
        )
        logger.info("ImageNet-A dataset created")

    elif u_dataset_name == "imageneto":
        o_folder = image_folder if image_folder else "imagenet-o"
        dataset = torchvision.datasets.ImageFolder(
            os.path.join(root_path, o_folder),
            transform=transform,
        )
        logger.info("ImageNet-O dataset created")

    elif u_dataset_name.startswith("in9"):
        bg_root = os.path.join(root_path, image_folder if image_folder else "in9_bg_challenge")
        if u_dataset_name in {"in9", "in9original"}:
            variant_dir = "original"
        elif u_dataset_name in {"in9l", "in9large"}:
            variant_dir = "in9l"
        elif u_dataset_name == "in9mixednext":
            variant_dir = "mixed_next"
        elif u_dataset_name == "in9mixedrand":
            variant_dir = "mixed_rand"
        elif u_dataset_name == "in9mixedsame":
            variant_dir = "mixed_same"
        elif u_dataset_name == "in9nofg":
            variant_dir = "no_fg"
        elif u_dataset_name == "in9onlybgb":
            variant_dir = "only_bg_b"
        elif u_dataset_name == "in9onlybgt":
            variant_dir = "only_bg_t"
        elif u_dataset_name == "in9onlyfg":
            variant_dir = "only_fg"
        else:
            raise ValueError(f"Unrecognised IN-9 variant: {dataset_name}")
        split = "train" if training else "val"
        dataset = torchvision.datasets.ImageFolder(
            os.path.join(bg_root, variant_dir, split),
            transform=transform,
        )
        logger.info(f"IN-9 ({variant_dir}/{split}) dataset created")

    elif u_dataset_name in {"galileo"}:
        from .galileo import GalileoDataset

        dataset = GalileoDataset(
            root_path=root_path,
            image_folder=image_folder,
            bands=galileo_bands or "s_t_x",
            transform=transform,
        )
        logger.info("Galileo dataset created")

    else:
        raise ValueError(f"Unrecognized dataset name: {dataset_name}")

    return dataset


def make_image_dataloader(
    transform,
    batch_size,
    dataset_name="ImageNet1k",
    collator=None,
    pin_mem=True,
    num_workers=8,
    world_size=1,
    rank=0,
    seed_offset=None,
    root_path=None,
    image_folder=None,
    training=True,
    copy_data=None,
    drop_last=None,
    subset_file=None,
    persistent_workers=True,
    use_multi_epochs_loader=False,
    epoch=None,
    seed=0,
    galileo_bands=None,
    timeout=300,
):
    if drop_last is None:
        drop_last = training
    if seed_offset is None:
        seed_offset = rank
    dataset = make_image_dataset(
        transform=transform,
        dataset_name=dataset_name,
        root_path=root_path,
        image_folder=image_folder,
        training=training,
        copy_data=copy_data,
        subset_file=subset_file,
        galileo_bands=galileo_bands,
    )
    dist_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset=dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=training,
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
    data_loader = loader_class(
        dataset,
        collate_fn=collator,
        sampler=dist_sampler,
        batch_size=batch_size,
        drop_last=drop_last,
        pin_memory=pin_mem,
        num_workers=num_workers,
        persistent_workers=persistent_workers and num_workers > 0,
        worker_init_fn=worker_seed_fn,
        timeout=timeout if num_workers > 0 else 0,
        **loader_kwargs,
    )
    logger.info("ImageNet unsupervised data loader created")

    return dataset, data_loader, dist_sampler
