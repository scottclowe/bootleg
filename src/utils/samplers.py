"""
Multi-epoch DataLoader with Distributed Data Parallel (DDP) support.
"""

import random

import numpy as np
import torch
import torch.utils.data


class _RepeatSamplerDDP(object):
    """Sampler that repeats forever, compatible with DDP.

    Parameters
    ----------
    sampler : torch.utils.data.Sampler
        The base sampler to repeat.
    epoch : int, default=0
        The initial epoch number.
    """

    def __init__(self, sampler, epoch=0):
        self.sampler = sampler
        self.epoch = epoch

    def _set_epoch_on_chain(self, epoch):
        """Walk the sampler chain to set epoch on all nested samplers.

        When wrapping a BatchSampler, the DistributedSampler is nested as
        BatchSampler.sampler. This method walks the chain so that set_epoch
        reaches the DistributedSampler even through intermediate wrappers.
        """
        sampler = self.sampler
        while sampler is not None:
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)
            sampler = getattr(sampler, "sampler", None)

    def set_epoch(self, epoch):
        """Set epoch for resumption after preemption.

        Args:
            epoch (int): The epoch number to set
        """
        self.epoch = epoch
        self._set_epoch_on_chain(epoch)

    def __iter__(self):
        while True:
            self._set_epoch_on_chain(self.epoch)
            yield from iter(self.sampler)
            self.epoch += 1


class _SeedableDatasetWrapper(torch.utils.data.Dataset):
    """
    Dataset wrapper that triggers worker reseeding at the start of each epoch.

    This wrapper intercepts the first :meth:`__getitem__` call each epoch to reseed
    the worker's RNG, ensuring reproducible augmentations across pre-emptions.
    """

    def __init__(self, dataset, global_seed, rank=None, world_size=None):
        self.dataset = dataset
        self.global_seed = global_seed * 1048576  # Scale to reduce collisions
        if rank is None or world_size is None:
            # Attempt to get rank/world_size from distributed if available
            if torch.distributed.is_initialized():
                rank = torch.distributed.get_rank()
                world_size = torch.distributed.get_world_size()
            else:
                rank = 0
                world_size = 1
        self.rank = rank
        self.world_size = world_size
        # Track which epoch each worker was last seeded for
        self.epoch = 0
        self._worker_seeded_epoch = {}

    def set_epoch(self, epoch):
        """Update epoch for reseeding in workers."""
        self.epoch = epoch

    def __getitem__(self, idx):
        # Get worker info
        worker_info = torch.utils.data.get_worker_info()

        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = max(1, worker_info.num_workers)
        else:
            worker_id = 0
            num_workers = 1

        # Check if we need to reseed this worker for the current epoch
        if self._worker_seeded_epoch.get(worker_id) != self.epoch:
            # Reseed this worker for the new epoch
            seed = self.epoch * self.world_size * num_workers + self.rank * num_workers + worker_id + self.global_seed
            random.seed(seed)
            np.random.seed(seed % 0x1_0000_0000)
            torch.manual_seed(seed % 0x1_0000_0000_0000_0000)
            # Mark this worker as seeded for this epoch
            self._worker_seeded_epoch[worker_id] = self.epoch

        # Call the underlying dataset
        return self.dataset[idx]

    def __len__(self):
        return len(self.dataset)

    def __getattr__(self, name):
        """Forward attribute access to the underlying dataset."""
        # Only forward to dataset if it exists in our __dict__
        if "dataset" in self.__dict__:
            return getattr(self.dataset, name)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")


class MultiEpochsDataLoaderDDP(torch.utils.data.DataLoader):
    """
    DataLoader optimized for multi-epoch training with DDP support.

    This DataLoader maintains a persistent iterator across epochs to avoid
    the overhead of recreating workers. It supports:
    - Distributed Data Parallel (DDP) training
    - Resumption after pre-emption at epoch boundaries
    - Reproducible data augmentation via worker seeding per epoch

    Parameters
    ----------
    seed : int, default=0
        Global seed for worker reseeding.
    epoch : int, default=0
        Initial epoch number for resumption.
    *args, **kwargs
        Additional arguments passed to :class:`torch.utils.data.DataLoader`.

    Usage
    -----
    dataloader = MultiEpochsDataLoaderDDP(
        dataset,
        batch_size=32,
        sampler=DistributedSampler(dataset),
        num_workers=4,
        persistent_workers=True,
        seed=0,
    )

    # On startup/resume
    if checkpoint:
        model.load_state_dict(checkpoint['model'])
        start_epoch = checkpoint['epoch'] + 1
        dataloader.set_epoch(start_epoch)

    # Training loop
    for epoch in range(start_epoch, num_epochs):
        for batch in dataloader:
            train_step(batch)
        save_checkpoint({'epoch': epoch, 'model': model.state_dict()})
    """

    def __init__(self, *args, seed=0, epoch=0, rank=None, world_size=None, **kwargs):
        # Store base seed before calling super().__init__
        self.global_seed = seed

        super().__init__(*args, **kwargs)
        self._DataLoader__initialized = False

        # Wrap the dataset to intercept __getitem__ for per-epoch seeding
        self.dataset = _SeedableDatasetWrapper(self.dataset, self.global_seed, rank=rank, world_size=world_size)

        # Wrap sampler with repeat functionality
        if self.batch_sampler is None:
            self._repeat_sampler = self.sampler = _RepeatSamplerDDP(self.sampler, epoch=epoch)
        else:
            self._repeat_sampler = self.batch_sampler = _RepeatSamplerDDP(self.batch_sampler, epoch=epoch)

        self._DataLoader__initialized = True

        self.epoch = epoch
        # Set initial epoch on the dataset wrapper
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

        # Create the persistent iterator (once)
        self.iterator = super().__iter__()

    def set_epoch(self, epoch):
        """Set starting epoch for resumption after pre-emption.

        Parameters
        ----------
        epoch : int
            The epoch number to resume from.
        """
        self.epoch = epoch
        self._repeat_sampler.set_epoch(epoch)
        # Update the dataset wrapper with new epoch for worker reseeding
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)
        # Recreate iterator to start from correct epoch
        # This reinitializes workers with correct epoch-based seeds
        self.iterator = super().__iter__()

    def __len__(self):
        """Return the number of batches in one epoch."""
        return len(self.sampler) if self.batch_sampler is None else len(self.batch_sampler.sampler)

    def __iter__(self):
        """Iterate through one epoch of data."""
        for _ in range(len(self)):
            yield next(self.iterator)
        self.epoch += 1
