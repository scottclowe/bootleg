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

    def __init__(self, sampler, epoch=0, on_epoch_start=None):
        self.sampler = sampler
        self.epoch = epoch
        self.on_epoch_start = on_epoch_start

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
        if self.on_epoch_start is not None:
            self.on_epoch_start(epoch)

    def __iter__(self):
        while True:
            self._set_epoch_on_chain(self.epoch)
            epoch = self.epoch
            for item in self.sampler:
                if isinstance(item, list):
                    # Batch sampler: tag each index in the batch
                    yield [(epoch, idx) for idx in item]
                else:
                    yield (epoch, item)
            self.epoch += 1


class _SeedableDatasetWrapper(torch.utils.data.Dataset):
    """
    Dataset wrapper that seeds worker RNGs per-sample for deterministic augmentations.

    Each :meth:`__getitem__` call seeds the RNG based on ``(global_seed, epoch, idx)``
    so that augmentations are fully deterministic regardless of worker assignment,
    batch order, rank/world_size, or preemption/resume boundaries.

    The epoch is obtained from the index itself when the sampler yields
    ``(epoch, idx)`` tuples (as :class:`_RepeatSamplerDDP` does), which avoids
    race conditions with persistent workers that prefetch across epoch boundaries.
    Falls back to a shared-memory tensor for plain integer indices.
    """

    def __init__(self, dataset, global_seed):
        self.dataset = dataset
        self.global_seed = global_seed
        self._shared_epoch = torch.zeros(1, dtype=torch.long).share_memory_()

    def set_epoch(self, epoch):
        """Update epoch for reseeding in workers (via shared memory)."""
        self._shared_epoch[0] = epoch

    @property
    def epoch(self):
        return self._shared_epoch[0].item()

    def __getitem__(self, idx):
        # Extract epoch from tagged index (epoch, idx) if available,
        # otherwise fall back to shared memory (for non-repeat samplers).
        if isinstance(idx, tuple):
            epoch, idx = idx
        else:
            epoch = self._shared_epoch[0].item()
        # Compute a per-sample deterministic seed from (global_seed, epoch, idx).
        # The multipliers are large coprime constants (Knuth-style) to reduce collisions.
        # Rank is intentionally excluded so that the same sample index gets the same
        # augmentation regardless of how many GPUs / ranks are used.
        seed = self.global_seed + epoch * 2246822519 + idx * 3266489917
        seed = seed & 0xFFFF_FFFF_FFFF_FFFF
        random.seed(seed)
        np.random.seed(seed & 0xFFFF_FFFF)
        torch.manual_seed(seed)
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
    seed : int or None, default=0
        Global seed for per-sample deterministic augmentation seeding.
        If None, the dataset is not wrapped and augmentations are not reseeded.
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

    def __init__(self, *args, seed=0, epoch=0, **kwargs):
        # Store base seed before calling super().__init__
        self.global_seed = seed

        super().__init__(*args, **kwargs)
        self._DataLoader__initialized = False

        # Optionally wrap the dataset for per-sample deterministic seeding
        if seed is not None:
            self.dataset = _SeedableDatasetWrapper(self.dataset, self.global_seed)

        # Wrap sampler with repeat functionality
        on_epoch_start = self.dataset.set_epoch if hasattr(self.dataset, "set_epoch") else None
        if self.batch_sampler is None:
            self._repeat_sampler = self.sampler = _RepeatSamplerDDP(
                self.sampler, epoch=epoch, on_epoch_start=on_epoch_start
            )
        else:
            self._repeat_sampler = self.batch_sampler = _RepeatSamplerDDP(
                self.batch_sampler, epoch=epoch, on_epoch_start=on_epoch_start
            )

        self._DataLoader__initialized = True

        self.epoch = epoch
        # Set initial epoch on the dataset wrapper
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)

        # Create the persistent iterator (once)
        self.iterator = super().__iter__()

    def set_epoch(self, epoch):
        """Set starting epoch for resumption after pre-emption.

        Note: this should only be called when resuming from a checkpoint after pre-emption,
        and not during normal epoch-to-epoch training.

        Parameters
        ----------
        epoch : int
            The epoch number to resume from.
        """
        self.epoch = epoch
        self._repeat_sampler.set_epoch(epoch)
        if hasattr(self.dataset, "set_epoch"):
            self.dataset.set_epoch(epoch)
        # Recreate iterator to flush stale prefetched items and reset the
        # _RepeatSamplerDDP epoch counter. Without this, items prefetched
        # from the old epoch would be consumed, and the counter's += 1
        # would overshoot the target epoch.
        self.iterator = super().__iter__()

    def __len__(self):
        """Return the number of batches in one epoch."""
        return len(self.sampler) if self.batch_sampler is None else len(self.batch_sampler.sampler)

    def __iter__(self):
        """Iterate through one epoch of data."""
        for _ in range(len(self)):
            yield next(self.iterator)
        self.epoch += 1
