"""
Tests for multi-epoch DataLoader epoch handling with DistributedSampler.

Verifies that each epoch produces different sample ordering (correct shuffle)
and that preemption recovery produces the same ordering as a continuous run.

Must use num_workers > 0 to trigger the prefetch bug: with num_workers=0,
there is no prefetching, so the training loop's external set_epoch() call
takes effect before the sampler is iterated — masking the bug entirely.
"""

import random

import numpy as np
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


# ===================================================================
# Augmentation determinism helpers
# ===================================================================
class _AugRecordDataset(torch.utils.data.Dataset):
    """Dataset that records per-sample random values from all 3 RNG sources."""

    def __init__(self, size):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        r_py = random.random()
        r_np = float(np.random.random())
        r_pt = float(torch.rand(1).item())
        return idx, r_py, r_np, r_pt


def _collect_aug_values(loader, num_epochs, start_epoch=0):
    """
    Run epochs and collect {epoch: {idx: (r_py, r_np, r_pt)}} for each epoch.
    """
    result = {}
    for epoch in range(start_epoch, start_epoch + num_epochs):
        loader.set_epoch(epoch)
        epoch_vals = {}
        for batch in loader:
            indices, r_py, r_np, r_pt = batch
            for i in range(len(indices)):
                epoch_vals[int(indices[i])] = (float(r_py[i]), float(r_np[i]), float(r_pt[i]))
        result[epoch] = epoch_vals
    return result


def _make_aug_loader(dataset, epoch=0, num_workers=NUM_WORKERS, seed=SEED, sampler_seed=None):
    sampler = _make_sampler(dataset, seed=sampler_seed if sampler_seed is not None else seed)
    return MultiEpochsDataLoaderDDP(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        seed=seed,
        epoch=epoch,
    )


# ===================================================================
# Test 3 – Same seed → same augmentation values
# ===================================================================
def test_augmentation_determinism_same_seed():
    """Two identical loaders at the same epoch must produce the same random values per idx."""
    dataset_a = _AugRecordDataset(DATASET_SIZE)
    loader_a = _make_aug_loader(dataset_a)
    vals_a = _collect_aug_values(loader_a, num_epochs=1, start_epoch=0)
    del loader_a

    dataset_b = _AugRecordDataset(DATASET_SIZE)
    loader_b = _make_aug_loader(dataset_b)
    vals_b = _collect_aug_values(loader_b, num_epochs=1, start_epoch=0)
    del loader_b

    for idx in vals_a[0]:
        assert (
            vals_a[0][idx] == vals_b[0][idx]
        ), f"idx={idx}: augmentation differs between two identical loaders at epoch 0"


# ===================================================================
# Test 4 – Different epochs → different augmentation values
# ===================================================================
def test_augmentation_determinism_different_epochs():
    """Same loader at epoch 0 vs epoch 1 must produce different random values."""
    dataset = _AugRecordDataset(DATASET_SIZE)
    loader = _make_aug_loader(dataset)
    vals = _collect_aug_values(loader, num_epochs=2, start_epoch=0)
    del loader

    differ_count = 0
    common_indices = set(vals[0]) & set(vals[1])
    for idx in common_indices:
        if vals[0][idx] != vals[1][idx]:
            differ_count += 1

    assert differ_count > 0, "All samples got identical augmentation across epochs 0 and 1"
    # With per-sample seeding, *every* sample should differ across epochs
    assert differ_count == len(
        common_indices
    ), f"Expected all {len(common_indices)} samples to differ, but only {differ_count} did"


# ===================================================================
# Test 5 – Preemption recovery → same augmentation values
# ===================================================================
def test_augmentation_determinism_preemption():
    """
    Continuous 3 epochs vs resumed at epoch 2: epoch 2 random values must match.

    Uses num_workers=0 to avoid epoch-boundary prefetch race in the test.
    """
    # Continuous run
    dataset_a = _AugRecordDataset(DATASET_SIZE)
    loader_a = _make_aug_loader(dataset_a, num_workers=0)
    vals_continuous = _collect_aug_values(loader_a, num_epochs=NUM_EPOCHS, start_epoch=0)
    del loader_a

    # Resumed run starting at RESUME_EPOCH
    dataset_b = _AugRecordDataset(DATASET_SIZE)
    loader_b = _make_aug_loader(dataset_b, epoch=RESUME_EPOCH, num_workers=0)
    vals_resumed = _collect_aug_values(loader_b, num_epochs=1, start_epoch=RESUME_EPOCH)
    del loader_b

    for idx in vals_continuous[RESUME_EPOCH]:
        assert (
            vals_continuous[RESUME_EPOCH][idx] == vals_resumed[RESUME_EPOCH][idx]
        ), f"idx={idx}: augmentation at epoch {RESUME_EPOCH} differs between continuous and resumed run"


# ===================================================================
# Test 6 – Different world sizes → same augmentation values per idx
# ===================================================================
def test_augmentation_determinism_different_world_sizes():
    """
    Same idx at same epoch must get the same augmentation regardless of
    world_size/rank configuration (i.e. changing GPU count with the same
    total batch size should not change augmentations).
    """
    # Single GPU: world_size=1, rank=0 → processes all indices
    dataset_1 = _AugRecordDataset(DATASET_SIZE)
    sampler_1 = torch.utils.data.distributed.DistributedSampler(
        dataset_1,
        num_replicas=1,
        rank=0,
        shuffle=True,
        seed=SEED,
        drop_last=True,
    )
    loader_1 = MultiEpochsDataLoaderDDP(
        dataset_1,
        batch_size=BATCH_SIZE,
        sampler=sampler_1,
        num_workers=0,
        persistent_workers=False,
        seed=SEED,
        epoch=0,
    )
    vals_1gpu = _collect_aug_values(loader_1, num_epochs=1, start_epoch=0)
    del loader_1

    # Two GPUs: world_size=2, rank=0 and rank=1 → each processes half
    vals_2gpu = {}
    for rank in range(2):
        dataset_r = _AugRecordDataset(DATASET_SIZE)
        sampler_r = torch.utils.data.distributed.DistributedSampler(
            dataset_r,
            num_replicas=2,
            rank=rank,
            shuffle=True,
            seed=SEED,
            drop_last=True,
        )
        loader_r = MultiEpochsDataLoaderDDP(
            dataset_r,
            batch_size=BATCH_SIZE // 2,
            sampler=sampler_r,
            num_workers=0,
            persistent_workers=False,
            seed=SEED,
            epoch=0,
        )
        vals_r = _collect_aug_values(loader_r, num_epochs=1, start_epoch=0)
        vals_2gpu.update(vals_r[0])
        del loader_r

    # Every idx seen by 2-GPU run should match the 1-GPU run
    common_indices = set(vals_1gpu[0]) & set(vals_2gpu)
    assert len(common_indices) > 0, "No overlapping indices between 1-GPU and 2-GPU runs"
    for idx in common_indices:
        assert vals_1gpu[0][idx] == vals_2gpu[idx], f"idx={idx}: augmentation differs between 1-GPU and 2-GPU runs"


# ===================================================================
# Test 7 – Persistent workers across epochs
# ===================================================================
def test_augmentation_determinism_persistent_workers():
    """
    With persistent workers, iterating multiple epochs without recreating
    the iterator must produce the same per-idx augmentation values as
    creating a fresh loader per epoch.

    This mimics the real training loop pattern where workers stay alive
    and only loader.dataset.set_epoch(epoch) is called each epoch.
    """
    # Reference: fresh loader per epoch (num_workers=0 for ground truth)
    reference = {}
    for epoch in range(NUM_EPOCHS):
        dataset_ref = _AugRecordDataset(DATASET_SIZE)
        loader_ref = _make_aug_loader(dataset_ref, epoch=epoch, num_workers=0)
        vals = _collect_aug_values(loader_ref, num_epochs=1, start_epoch=epoch)
        reference[epoch] = vals[epoch]
        del loader_ref

    # Persistent workers: iterate multiple epochs naturally
    dataset_pw = _AugRecordDataset(DATASET_SIZE)
    loader_pw = _make_aug_loader(dataset_pw, epoch=0, num_workers=NUM_WORKERS)
    persistent = {}
    for epoch in range(NUM_EPOCHS):
        loader_pw.dataset.set_epoch(epoch)
        epoch_vals = {}
        for batch in loader_pw:
            indices, r_py, r_np, r_pt = batch
            for i in range(len(indices)):
                epoch_vals[int(indices[i])] = (float(r_py[i]), float(r_np[i]), float(r_pt[i]))
        persistent[epoch] = epoch_vals
    del loader_pw

    for epoch in range(NUM_EPOCHS):
        common = set(reference[epoch]) & set(persistent[epoch])
        assert len(common) > 0, f"Epoch {epoch}: no overlapping indices"
        for idx in common:
            assert (
                reference[epoch][idx] == persistent[epoch][idx]
            ), f"Epoch {epoch}, idx={idx}: persistent workers produced different augmentation"


# ===================================================================
# Test 8 – Persistent workers with preemption recovery
# ===================================================================
def test_augmentation_determinism_persistent_workers_preemption():
    """
    Three-way comparison at epoch 2:
    1. Non-persistent reference (num_workers=0, fresh loader)
    2. Continuous persistent-worker run (3 epochs from epoch 0)
    3. Resumed persistent-worker run (fresh loader starting at epoch 2)

    All three must produce identical augmentation values per idx.
    """
    # Reference: non-persistent (num_workers=0)
    dataset_ref = _AugRecordDataset(DATASET_SIZE)
    loader_ref = _make_aug_loader(dataset_ref, epoch=RESUME_EPOCH, num_workers=0)
    ref_vals = _collect_aug_values(loader_ref, num_epochs=1, start_epoch=RESUME_EPOCH)
    reference = ref_vals[RESUME_EPOCH]
    del loader_ref

    # Continuous run with persistent workers
    dataset_a = _AugRecordDataset(DATASET_SIZE)
    loader_a = _make_aug_loader(dataset_a, epoch=0, num_workers=NUM_WORKERS)
    continuous = {}
    for epoch in range(NUM_EPOCHS):
        loader_a.dataset.set_epoch(epoch)
        epoch_vals = {}
        for batch in loader_a:
            indices, r_py, r_np, r_pt = batch
            for i in range(len(indices)):
                epoch_vals[int(indices[i])] = (float(r_py[i]), float(r_np[i]), float(r_pt[i]))
        continuous[epoch] = epoch_vals
    del loader_a

    # Resumed run with persistent workers starting at RESUME_EPOCH
    dataset_b = _AugRecordDataset(DATASET_SIZE)
    loader_b = _make_aug_loader(dataset_b, epoch=RESUME_EPOCH, num_workers=NUM_WORKERS)
    loader_b.dataset.set_epoch(RESUME_EPOCH)
    resumed_vals = {}
    for batch in loader_b:
        indices, r_py, r_np, r_pt = batch
        for i in range(len(indices)):
            resumed_vals[int(indices[i])] = (float(r_py[i]), float(r_np[i]), float(r_pt[i]))
    del loader_b

    # Check continuous persistent vs reference
    common = set(reference) & set(continuous[RESUME_EPOCH])
    assert len(common) > 0, "No overlapping indices between reference and continuous runs"
    for idx in common:
        assert (
            reference[idx] == continuous[RESUME_EPOCH][idx]
        ), f"idx={idx}: continuous persistent-worker run differs from non-persistent reference at epoch {RESUME_EPOCH}"

    # Check resumed persistent vs reference
    common = set(reference) & set(resumed_vals)
    assert len(common) > 0, "No overlapping indices between reference and resumed runs"
    for idx in common:
        assert (
            reference[idx] == resumed_vals[idx]
        ), f"idx={idx}: resumed persistent-worker run differs from non-persistent reference at epoch {RESUME_EPOCH}"


# ===================================================================
# Test 9 – Different seeds → different augmentation values
# ===================================================================
def test_augmentation_determinism_different_seeds():
    """Different global seeds must produce different augmentation values for the same idx."""
    dataset_a = _AugRecordDataset(DATASET_SIZE)
    loader_a = _make_aug_loader(dataset_a, num_workers=0, seed=SEED)
    vals_a = _collect_aug_values(loader_a, num_epochs=1, start_epoch=0)
    del loader_a

    dataset_b = _AugRecordDataset(DATASET_SIZE)
    loader_b = _make_aug_loader(dataset_b, num_workers=0, seed=SEED + 1)
    vals_b = _collect_aug_values(loader_b, num_epochs=1, start_epoch=0)
    del loader_b

    # Both use the same sampler seed, so they iterate the same indices
    common_indices = set(vals_a[0]) & set(vals_b[0])
    assert len(common_indices) > 0, "No overlapping indices"
    differ_count = sum(1 for idx in common_indices if vals_a[0][idx] != vals_b[0][idx])
    assert differ_count == len(
        common_indices
    ), f"Expected all {len(common_indices)} samples to differ with different seeds, but only {differ_count} did"


# ===================================================================
# Test 10 – Different sampler seed, same augmentation seed
# ===================================================================
def test_augmentation_determinism_different_sampler_seed():
    """
    Different sampler seeds change iteration order but each idx must
    still get the same augmentation values (since the augmentation seed
    depends on idx, not on iteration order).
    """
    dataset_a = _AugRecordDataset(DATASET_SIZE)
    loader_a = _make_aug_loader(dataset_a, num_workers=0, seed=SEED, sampler_seed=0)
    vals_a = _collect_aug_values(loader_a, num_epochs=1, start_epoch=0)
    del loader_a

    dataset_b = _AugRecordDataset(DATASET_SIZE)
    loader_b = _make_aug_loader(dataset_b, num_workers=0, seed=SEED, sampler_seed=999)
    vals_b = _collect_aug_values(loader_b, num_epochs=1, start_epoch=0)
    del loader_b

    # Samplers should produce different orderings
    indices_a = sorted(vals_a[0].keys())
    indices_b = sorted(vals_b[0].keys())
    assert indices_a == indices_b, "Both runs should cover the same indices"

    # But every idx should get the same augmentation values
    for idx in indices_a:
        assert (
            vals_a[0][idx] == vals_b[0][idx]
        ), f"idx={idx}: augmentation differs despite same augmentation seed (different sampler seed)"
