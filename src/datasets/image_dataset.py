# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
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
from .imagenet1k import ImageNet, ImageNetSubset

logger = getLogger()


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
    copy_data=False,
    subset_file=None,
    galileo_bands=None,
):
    root_path = os.path.expanduser(root_path)
    u_dataset_name = dataset_name.lower().replace("-", "")
    if u_dataset_name in {"in1k", "imagenet1k", "imagenet"}:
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
    elif u_dataset_name in {"inat21", "inat2021", "inaturalist2021", "inaturalist"}:
        dataset = torchvision.datasets.INaturalist(
            os.path.join(root_path, image_folder),
            version="2021_train" if training else "2021_valid",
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
    copy_data=False,
    drop_last=None,
    subset_file=None,
    persistent_workers=True,
    use_multi_epochs_loader=False,
    epoch=None,
    seed=0,
    galileo_bands=None,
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
            rank=seed_offset,
            world_size=world_size,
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
        persistent_workers=persistent_workers,
        worker_init_fn=worker_seed_fn,
        **loader_kwargs,
    )
    logger.info("ImageNet unsupervised data loader created")

    return dataset, data_loader, dist_sampler
