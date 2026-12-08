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

from logging import getLogger
from multiprocessing import Value

import torch
import torch.distributed as dist

logger = getLogger()


class MaskCollator(object):

    def __init__(
        self,
        ratio=(0.4, 0.6),
        input_size=(224, 224),
        patch_size=16,
        world_size=None,
        rank=None,
        seed=0,
    ):
        super(MaskCollator, self).__init__()
        if not isinstance(input_size, tuple):
            input_size = (input_size,) * 2
        self.global_seed = seed
        self.patch_size = patch_size
        self.height, self.width = input_size[0] // patch_size, input_size[1] // patch_size
        if ratio is None:
            raise ValueError("Mask-out ratio must be specified when using random masking.")
        self.ratio = ratio
        if world_size is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            world_size = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        if rank >= world_size or rank < 0:
            raise ValueError(f"Invalid rank {rank}, rank should be in the interval [0, {world_size - 1}]")
        self.world_size = world_size
        self.rank = rank
        self._epoch = Value("i", 0)  # Current epoch (shared with workers via multiprocessing)
        # Per-worker state (each worker gets its own copy after fork)
        self._worker_step = -1
        self._worker_epoch = -1

    def set_epoch(self, epoch):
        """Set the current epoch for reproducible masking across epochs."""
        self._epoch.value = epoch

    def step(self):
        """Compute a deterministic seed for this collator call.

        Uses per-worker counters and worker IDs to ensure deterministic
        batch-to-seed mapping regardless of worker execution order.
        Components are mixed with large coprime multipliers (Knuth-style)
        so that changing any single input (seed, epoch, batch, rank) by 1
        produces a vastly different output seed.
        """
        current_epoch = self._epoch.value
        if current_epoch != self._worker_epoch:
            self._worker_step = -1
            self._worker_epoch = current_epoch
        self._worker_step += 1

        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker_id = 0
            num_workers = 1

        batch_index = worker_id + self._worker_step * num_workers
        seed = (
            self.global_seed * 2654435761
            + current_epoch * 1640531527
            + batch_index * 3266489917
            + self.rank * 668265263
        )
        return seed % 0x1_0000_0000_0000_0000

    def __call__(self, batch):
        """
        Create encoder and predictor masks when collating imgs into a batch
        # 1. sample enc block (size + location) using seed
        # 2. sample pred block (size) using seed
        # 3. sample several enc block locations for each image (w/o seed)
        # 4. sample several pred block locations for each image (w/o seed)
        # 5. return enc mask and pred mask
        """
        B = len(batch)

        collated_batch = torch.utils.data.default_collate(batch)

        g = torch.Generator()
        g.manual_seed(self.step())
        ratio = self.ratio
        ratio = ratio[0] + torch.rand(1, generator=g).item() * (ratio[1] - ratio[0])
        num_patches = self.height * self.width
        num_keep = int(num_patches * (1.0 - ratio))

        collated_masks_pred, collated_masks_enc = [], []
        for _ in range(B):
            m = torch.randperm(num_patches, generator=g)
            collated_masks_enc.append([m[:num_keep]])
            collated_masks_pred.append([m[num_keep:]])

        collated_masks_pred = torch.utils.data.default_collate(collated_masks_pred)
        collated_masks_enc = torch.utils.data.default_collate(collated_masks_enc)

        return collated_batch, collated_masks_enc, collated_masks_pred
