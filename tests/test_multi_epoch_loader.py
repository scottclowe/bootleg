"""
Tests for multi-epoch DataLoader epoch handling with DistributedSampler.

Verifies that each epoch produces different sample ordering (correct shuffle)
and that preemption recovery produces the same ordering as a continuous run.

Must use num_workers > 0 to trigger the prefetch bug: with num_workers=0,
there is no prefetching, so the training loop's external set_epoch() call
takes effect before the sampler is iterated — masking the bug entirely.
"""

import pytest
import torch
import torch.utils.data
from timm.data.loader import MultiEpochsDataLoader

from src.utils.samplers import MultiEpochsDataLoaderDDP

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DATASET_SIZE = 100
BATCH_SIZE = 10
NUM_WORKERS = 2
SEED = 42
NUM_EPOCHS = 3
RESUME_EPOCH = 2  # epoch to simulate preemption before


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _make_dataset():
    """Create a simple dataset of integers 0..DATASET_SIZE-1."""
    return torch.utils.data.TensorDataset(torch.arange(DATASET_SIZE))


def _make_sampler(dataset, seed=SEED):
    """Create a DistributedSampler for single-rank (world_size=1)."""
    return torch.utils.data.distributed.DistributedSampler(
        dataset,
        num_replicas=1,
        rank=0,
        shuffle=True,
        seed=seed,
        drop_last=False,
    )


def _collect_epoch_indices(loader, sampler, num_epochs, start_epoch=0):
    """
    Run the training-loop pattern for *num_epochs* epochs and return
    the list of sample indices yielded in each epoch.

    Mirrors the real training loop in src/train.py:
        for epoch in range(start_epoch, start_epoch + num_epochs):
            sampler.set_epoch(epoch)
            for batch in loader:
                ...
    """
    all_epochs = []
    for epoch in range(start_epoch, start_epoch + num_epochs):
        sampler.set_epoch(epoch)
        indices = []
        for (batch,) in loader:
            indices.extend(batch.tolist())
        all_epochs.append(indices)
    return all_epochs


# ---------------------------------------------------------------------------
# Loader factories
# ---------------------------------------------------------------------------
def _make_standard_loader(dataset, sampler, **_kw):
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
    )


def _make_timm_loader(dataset, sampler, **_kw):
    return MultiEpochsDataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
    )


def _make_ddp_loader(dataset, sampler, epoch=0, **_kw):
    return MultiEpochsDataLoaderDDP(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        persistent_workers=True,
        seed=SEED,
        epoch=epoch,
    )


# ---------------------------------------------------------------------------
# Parameterisation
# ---------------------------------------------------------------------------
LOADER_FACTORIES = {
    "standard": _make_standard_loader,
    "timm_multi_epoch": _make_timm_loader,
    "multi_epoch_ddp": _make_ddp_loader,
}

LOADER_IDS = list(LOADER_FACTORIES.keys())

# timm's MultiEpochsDataLoader has an unfixable prefetch/epoch bug:
# _RepeatSampler never calls set_epoch, so DistributedSampler stays at
# epoch 0. This cannot be fixed without upstream changes to timm.
TIMM_XFAIL = pytest.mark.xfail(
    reason="timm MultiEpochsDataLoader never calls set_epoch on DistributedSampler",
    strict=True,
)


def _maybe_xfail(loader_key):
    """Return xfail mark for timm_multi_epoch, else no mark."""
    if loader_key == "timm_multi_epoch":
        return pytest.param(loader_key, marks=TIMM_XFAIL)
    return loader_key


# ===================================================================
# Test 1 – Epoch shuffle without preemption
# ===================================================================
@pytest.mark.parametrize("loader_key", [_maybe_xfail(k) for k in LOADER_IDS])
def test_epoch_shuffle_no_preemption(loader_key):
    """Each of the 3 epochs must yield a different sample ordering."""
    factory = LOADER_FACTORIES[loader_key]
    dataset = _make_dataset()
    sampler = _make_sampler(dataset)
    loader = factory(dataset, sampler)

    epoch_indices = _collect_epoch_indices(loader, sampler, NUM_EPOCHS)

    # Sanity: every epoch should contain the full dataset
    for i, indices in enumerate(epoch_indices):
        assert sorted(indices) == list(range(DATASET_SIZE)), f"Epoch {i} did not contain all dataset indices"

    # Core assertion: each epoch has a *different* ordering
    for i in range(NUM_EPOCHS):
        for j in range(i + 1, NUM_EPOCHS):
            assert epoch_indices[i] != epoch_indices[j], f"Epoch {i} and epoch {j} produced identical ordering"

    del loader  # clean up workers


# ===================================================================
# Test 2 – Preemption recovery
# ===================================================================
@pytest.mark.parametrize("loader_key", [_maybe_xfail(k) for k in LOADER_IDS])
def test_epoch_shuffle_with_preemption(loader_key):
    """
    Simulate preemption: run 3 epochs continuously, then create a fresh
    loader starting at epoch 2. Epoch 2 ordering must match between the
    continuous and resumed runs.
    """
    factory = LOADER_FACTORIES[loader_key]

    # -- Continuous run (3 full epochs) --
    dataset_a = _make_dataset()
    sampler_a = _make_sampler(dataset_a)
    loader_a = factory(dataset_a, sampler_a, epoch=0)
    continuous_epochs = _collect_epoch_indices(loader_a, sampler_a, NUM_EPOCHS)
    del loader_a

    # Also verify continuous run has different epochs (same as test 1)
    for i in range(NUM_EPOCHS):
        for j in range(i + 1, NUM_EPOCHS):
            assert continuous_epochs[i] != continuous_epochs[j], f"Continuous: epoch {i} and {j} identical"

    # -- Resumed run (starting at epoch RESUME_EPOCH) --
    dataset_b = _make_dataset()
    sampler_b = _make_sampler(dataset_b)
    loader_b = factory(dataset_b, sampler_b, epoch=RESUME_EPOCH)
    resumed_epochs = _collect_epoch_indices(loader_b, sampler_b, num_epochs=1, start_epoch=RESUME_EPOCH)
    del loader_b

    assert (
        continuous_epochs[RESUME_EPOCH] == resumed_epochs[0]
    ), f"Epoch {RESUME_EPOCH} ordering differs between continuous and resumed run"
