"""
Tests for ImageFolderTar background-copy switching with DataLoader workers.

Verifies that after a background copy completes, DataLoader workers
(created via the "spawn" multiprocessing start method) detect the signal
file and transparently switch to reading from the local tar copy.

The dataset contains only plain strings and bools (no multiprocessing.Value
or other unpicklable objects), so it serialises cleanly for any
multiprocessing context.  Workers poll ``os.path.exists()`` on the signal
file inside ``_get_fh()`` on every ``__getitem__`` call and switch when
the signal appears.

Test strategy
-------------
To verify which tar file DataLoader workers actually read from, we
**delete one of the two tar files** and check whether iteration succeeds
or fails.  This avoids needing wrapper classes (which can't survive spawn
pickling) or cross-process communication.
"""

import io
import os
import shutil
import tarfile

import numpy as np
import pytest
import torch
import torch.utils.data
from PIL import Image
from torchvision import transforms

from src.datasets.imagefolder_tar import ImageFolderTar, build_tar_index

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
NUM_CLASSES = 3
IMAGES_PER_CLASS = 4
NUM_IMAGES = NUM_CLASSES * IMAGES_PER_CLASS
IMAGE_SIZE = 8  # tiny images — just need valid JPEGs
BATCH_SIZE = 4
NUM_WORKERS = 2


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture()
def dummy_tar(tmp_path):
    """Create a small uncompressed tar with synthetic JPEG images.

    Layout mirrors ImageNet: ``class_NNN/img_MMM.JPEG`` inside the tar.
    Returns the path to the tar file.
    """
    tar_path = str(tmp_path / "dummy_dataset.tar")
    with tarfile.open(tar_path, "w:") as tf:
        for cls_idx in range(NUM_CLASSES):
            cls_name = f"class_{cls_idx:03d}"
            for img_idx in range(IMAGES_PER_CLASS):
                # Create a tiny JPEG in memory
                arr = np.random.RandomState(cls_idx * 1000 + img_idx).randint(
                    0, 255, (IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8
                )
                img = Image.fromarray(arr)
                buf = io.BytesIO()
                img.save(buf, format="JPEG")
                buf.seek(0)
                data = buf.read()

                info = tarfile.TarInfo(name=f"{cls_name}/img_{img_idx:03d}.JPEG")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    # Pre-build the index so workers don't race to build it
    build_tar_index(tar_path)
    return tar_path


@pytest.fixture()
def local_copy_env(dummy_tar, tmp_path):
    """Set up a "local scratch" copy of the dummy tar.

    Returns a dict with paths needed by the tests:
    - ``tar_path``: original ("network") tar
    - ``local_tar_path``: copy in a separate directory (simulates SLURM_TMPDIR)
    - ``signal_file``: the copy-done signal file path
    """
    local_dir = str(tmp_path / "local_scratch")
    os.makedirs(local_dir, exist_ok=True)

    tar_basename = os.path.basename(dummy_tar)
    local_tar = os.path.join(local_dir, tar_basename)
    signal_file = os.path.join(local_dir, f"tar_copy_done_{tar_basename}")

    # Copy tar + index to local dir
    shutil.copy2(dummy_tar, local_tar)
    shutil.copy2(dummy_tar + ".idx", local_tar + ".idx")

    return {
        "tar_path": dummy_tar,
        "local_tar_path": local_tar,
        "signal_file": signal_file,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _setup_dataset_for_copy_switch(env, create_signal=False):
    """Create an ImageFolderTar and configure it as if a background copy
    has been initiated (without actually using _init_background_copy,
    since we don't have real SLURM_TMPDIR).

    Manually sets the internal attributes that _init_background_copy
    would set.

    If *create_signal* is True, also writes the signal file (simulating
    that the copy has already finished).
    """
    ds = ImageFolderTar(tar_path=env["tar_path"], transform=transforms.ToTensor(), copy_data=False)
    ds._local_tar_path = env["local_tar_path"]
    ds._copy_done_signal = env["signal_file"]
    ds._copy_switched = False

    if create_signal:
        with open(env["signal_file"], "w") as f:
            f.write("done\n")

    return ds


def _make_spawn_loader(dataset, persistent_workers=False):
    """Create a DataLoader with spawn workers for testing."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        persistent_workers=persistent_workers,
        shuffle=False,
        multiprocessing_context="spawn",
    )


def _consume_all(loader):
    """Iterate through a DataLoader, collecting all (img, label) batches."""
    batches = []
    for batch in loader:
        batches.append(batch)
    return batches


# ---------------------------------------------------------------------------
# Unit tests for _get_fh() worker-side signal detection
# ---------------------------------------------------------------------------
class TestGetFhSignalDetection:
    """Tests that _get_fh() detects the signal file and switches in-process.

    These test the mechanism that DataLoader workers use to detect the
    background copy completion.  The tests run in the main process but
    exercise the same code path that workers would.
    """

    def test_get_fh_switches_when_signal_exists(self, local_copy_env):
        """_get_fh() should detect the signal file and switch tar_path."""
        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=True)
        assert ds._copy_switched is False

        # Trigger _get_fh() via __getitem__
        _ = ds[0]

        assert ds._copy_switched is True
        assert ds.tar_path == local_copy_env["local_tar_path"]
        assert ds._fh.name == local_copy_env["local_tar_path"]

    def test_get_fh_no_switch_without_signal(self, local_copy_env):
        """_get_fh() should NOT switch when signal file doesn't exist."""
        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=False)

        _ = ds[0]

        assert ds._copy_switched is False
        assert ds.tar_path == local_copy_env["tar_path"]
        assert ds._fh.name == local_copy_env["tar_path"]

    def test_get_fh_late_signal_switches_on_next_call(self, local_copy_env):
        """If signal appears between __getitem__ calls, the next call switches."""
        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=False)

        # First read: no signal, uses network tar
        _ = ds[0]
        assert ds.tar_path == local_copy_env["tar_path"]

        # Signal arrives
        with open(local_copy_env["signal_file"], "w") as f:
            f.write("done\n")

        # Second read: detects signal, switches to local tar
        _ = ds[1]
        assert ds._copy_switched is True
        assert ds.tar_path == local_copy_env["local_tar_path"]
        assert ds._fh.name == local_copy_env["local_tar_path"]

    def test_get_fh_skips_check_after_switch(self, local_copy_env):
        """After switching, _get_fh() should not re-check the signal file."""
        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=True)

        _ = ds[0]
        assert ds._copy_switched is True

        # Delete signal file — shouldn't matter, _copy_switched is True
        os.remove(local_copy_env["signal_file"])
        _ = ds[1]  # should not crash
        assert ds.tar_path == local_copy_env["local_tar_path"]


# ---------------------------------------------------------------------------
# Pickle compatibility tests
# ---------------------------------------------------------------------------
class TestPickleCompat:
    """Verify the dataset can be pickled for spawn-based DataLoader workers."""

    def test_dataset_picklable_for_spawn(self, local_copy_env):
        """Dataset with pending background copy should be picklable.

        This was broken when the dataset contained a multiprocessing.Value
        whose SemLock context didn't match the DataLoader's spawn context.
        """
        import pickle

        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=False)
        # Regular pickle (as used by spawn ForkingPickler for the dataset
        # attributes).  This would fail with multiprocessing.Value due to
        # SemLock context mismatch.
        data = pickle.dumps(ds)
        ds2 = pickle.loads(data)

        assert ds2.tar_path == local_copy_env["tar_path"]
        assert ds2._local_tar_path == local_copy_env["local_tar_path"]
        assert ds2._copy_done_signal == local_copy_env["signal_file"]
        assert ds2._copy_switched is False

    def test_pickled_dataset_detects_signal(self, local_copy_env):
        """After unpickling, the dataset should still detect the signal file."""
        import pickle

        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=False)
        data = pickle.dumps(ds)
        ds2 = pickle.loads(data)

        # Signal appears after unpickling (simulates worker lifecycle)
        with open(local_copy_env["signal_file"], "w") as f:
            f.write("done\n")

        _ = ds2[0]
        assert ds2._copy_switched is True
        assert ds2.tar_path == local_copy_env["local_tar_path"]


# ---------------------------------------------------------------------------
# Integration tests: DataLoader with spawn workers
# ---------------------------------------------------------------------------
class TestSpawnDataLoaderIntegration:
    """Integration tests with real DataLoader and spawn workers.

    Workers detect the signal file themselves via _get_fh() — no
    DataLoader recreation needed.
    """

    def test_workers_switch_when_signal_exists_before_start(self, local_copy_env):
        """When the signal exists before workers start, they switch on
        their first __getitem__ and read from the local tar.

        Verified by deleting the network tar before creating the loader.
        """
        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=True)

        # Remove network tar — workers must use local copy
        os.remove(local_copy_env["tar_path"])

        loader = _make_spawn_loader(ds)
        batches = _consume_all(loader)
        assert len(batches) > 0
        total_samples = sum(b[0].shape[0] for b in batches)
        assert total_samples == NUM_IMAGES

    def test_workers_use_network_when_no_signal(self, local_copy_env):
        """Without a signal file, workers read from the network tar.

        Verified by deleting the local tar.
        """
        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=False)

        # Remove local tar — workers should use network
        os.remove(local_copy_env["local_tar_path"])

        loader = _make_spawn_loader(ds)
        batches = _consume_all(loader)
        assert len(batches) > 0
        total_samples = sum(b[0].shape[0] for b in batches)
        assert total_samples == NUM_IMAGES

    def test_full_switch_sequence(self, local_copy_env):
        """End-to-end: workers start with network, then switch to local.

        1. Workers start reading from network tar (no signal)
        2. Signal file appears (copy finishes)
        3. Workers detect on next _get_fh() and switch
        4. Network tar removed — workers still read from local
        """
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=False)

        # Phase 1: workers read from network (verify by deleting local)
        os.remove(env["local_tar_path"])
        loader = _make_spawn_loader(ds)
        batches1 = _consume_all(loader)
        assert len(batches1) > 0
        del loader

        # Restore local tar for the switch
        shutil.copy2(env["tar_path"], env["local_tar_path"])
        shutil.copy2(env["tar_path"] + ".idx", env["local_tar_path"] + ".idx")

        # Phase 2: signal appears
        with open(env["signal_file"], "w") as f:
            f.write("done\n")

        # Phase 3+4: new workers detect signal and use local tar
        # Delete network tar to prove workers switch
        os.remove(env["tar_path"])
        loader2 = _make_spawn_loader(ds)
        batches2 = _consume_all(loader2)
        assert len(batches2) > 0

    def test_persistent_workers_switch_on_late_signal(self, local_copy_env):
        """With persistent_workers=True, workers detect a late signal.

        Workers start without signal, then the signal appears mid-iteration.
        On the next __getitem__ call, _get_fh() detects the signal and
        switches.  We verify by checking that iteration continues to
        produce valid data.
        """
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=False)

        loader = _make_spawn_loader(ds, persistent_workers=True)

        # First epoch: no signal, workers read from network tar
        batches1 = _consume_all(loader)
        assert len(batches1) > 0

        # Signal appears between epochs (simulates background copy completing)
        with open(env["signal_file"], "w") as f:
            f.write("done\n")

        # Second epoch: persistent workers detect signal on next _get_fh()
        # and switch to local tar.  Verify data is still valid.
        batches2 = _consume_all(loader)
        assert len(batches2) > 0
        total_samples = sum(b[0].shape[0] for b in batches2)
        assert total_samples == NUM_IMAGES

    def test_persistent_workers_prove_switch_by_tar_deletion(self, local_copy_env):
        """Persistent workers detect late signal and provably switch.

        Like test_persistent_workers_switch_on_late_signal, but deletes the
        network tar after the signal appears to *prove* workers read from
        the local copy (not just that iteration succeeds).
        """
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=False)

        loader = _make_spawn_loader(ds, persistent_workers=True)

        # Epoch 1: no signal, workers read from network
        batches1 = _consume_all(loader)
        assert len(batches1) > 0

        # Signal appears + delete network tar
        with open(env["signal_file"], "w") as f:
            f.write("done\n")
        os.remove(env["tar_path"])

        # Epoch 2: workers must switch to local — network tar is gone
        batches2 = _consume_all(loader)
        total = sum(b[0].shape[0] for b in batches2)
        assert total == NUM_IMAGES

    def test_data_integrity_after_switch(self, local_copy_env):
        """Samples should be identical whether read from network or local tar."""
        env = local_copy_env
        ds_network = ImageFolderTar(tar_path=env["tar_path"], copy_data=False)
        ds_local = ImageFolderTar(tar_path=env["local_tar_path"], copy_data=False)

        for i in range(len(ds_network)):
            img_net, label_net = ds_network[i]
            img_loc, label_loc = ds_local[i]
            assert label_net == label_loc
            assert np.array_equal(np.array(img_net), np.array(img_loc))


# ---------------------------------------------------------------------------
# Pickle compatibility: _SeedableDatasetWrapper
# ---------------------------------------------------------------------------
class TestSeedableWrapperCompat:
    """Verify signal detection works through _SeedableDatasetWrapper.

    In production, MultiEpochsDataLoaderDDP wraps the dataset in
    _SeedableDatasetWrapper before workers are spawned.  The wrapper
    must not interfere with signal-file detection or pickling.
    """

    def test_wrapped_dataset_picklable(self, local_copy_env):
        """_SeedableDatasetWrapper(ImageFolderTar) pickles cleanly."""
        import pickle

        from src.utils.samplers import _SeedableDatasetWrapper

        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=False)
        wrapped = _SeedableDatasetWrapper(ds, global_seed=42)

        data = pickle.dumps(wrapped)
        wrapped2 = pickle.loads(data)

        inner = wrapped2.dataset
        assert inner.tar_path == local_copy_env["tar_path"]
        assert inner._local_tar_path == local_copy_env["local_tar_path"]
        assert inner._copy_done_signal == local_copy_env["signal_file"]
        assert inner._copy_switched is False

    def test_wrapped_dataset_detects_signal_after_unpickle(self, local_copy_env):
        """Signal detection works on an unpickled wrapped dataset."""
        import pickle

        from src.utils.samplers import _SeedableDatasetWrapper

        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=False)
        wrapped = _SeedableDatasetWrapper(ds, global_seed=42)

        data = pickle.dumps(wrapped)
        wrapped2 = pickle.loads(data)

        # Signal appears after unpickling
        with open(local_copy_env["signal_file"], "w") as f:
            f.write("done\n")

        _ = wrapped2[0]
        assert wrapped2.dataset._copy_switched is True
        assert wrapped2.dataset.tar_path == local_copy_env["local_tar_path"]

    def test_wrapped_spawn_loader_switches(self, local_copy_env):
        """Spawn DataLoader with wrapped dataset detects signal."""
        from src.utils.samplers import _SeedableDatasetWrapper

        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=True)
        wrapped = _SeedableDatasetWrapper(ds, global_seed=42)

        # Delete network tar — workers must use local
        os.remove(local_copy_env["tar_path"])

        loader = torch.utils.data.DataLoader(
            wrapped,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            shuffle=False,
            multiprocessing_context="spawn",
        )
        batches = _consume_all(loader)
        total = sum(b[0].shape[0] for b in batches)
        assert total == NUM_IMAGES


# ---------------------------------------------------------------------------
# Integration tests: MultiEpochsDataLoaderDDP (production stack)
# ---------------------------------------------------------------------------
class TestMultiEpochsDataLoaderDDP:
    """Integration tests using the actual production DataLoader.

    MultiEpochsDataLoaderDDP wraps the dataset in _SeedableDatasetWrapper,
    uses _RepeatSamplerDDP for infinite iteration, and creates a single
    persistent iterator in __init__.  This is the exact stack used in
    training.
    """

    @staticmethod
    def _make_production_loader(dataset, persistent_workers=True):
        """Create a MultiEpochsDataLoaderDDP matching the production config."""
        from src.utils.samplers import MultiEpochsDataLoaderDDP

        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset,
            num_replicas=1,
            rank=0,
            shuffle=False,
            drop_last=False,
        )
        return MultiEpochsDataLoaderDDP(
            dataset,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            persistent_workers=persistent_workers,
            multiprocessing_context="spawn",
            seed=42,
            epoch=0,
        )

    def test_production_loader_basic(self, local_copy_env):
        """MultiEpochsDataLoaderDDP works with no background copy."""
        ds = ImageFolderTar(
            tar_path=local_copy_env["tar_path"],
            transform=transforms.ToTensor(),
            copy_data=False,
        )
        loader = self._make_production_loader(ds)
        batches = _consume_all(loader)
        total = sum(b[0].shape[0] for b in batches)
        assert total == NUM_IMAGES

    def test_production_loader_switches_on_signal(self, local_copy_env):
        """Workers in MultiEpochsDataLoaderDDP detect signal and switch.

        Verified by deleting the network tar after signal.
        """
        ds = _setup_dataset_for_copy_switch(local_copy_env, create_signal=True)

        # Delete network tar — workers must read from local
        os.remove(local_copy_env["tar_path"])

        loader = self._make_production_loader(ds)
        batches = _consume_all(loader)
        total = sum(b[0].shape[0] for b in batches)
        assert total == NUM_IMAGES

    def test_production_loader_persistent_late_signal(self, local_copy_env):
        """Persistent workers in MultiEpochsDataLoaderDDP detect late signal.

        This is the closest reproduction of the production scenario:
        1. Epoch 1: workers read from network (no signal)
        2. Signal appears between epochs
        3. Epoch 2: workers detect signal and switch
        4. Network tar deleted — proves workers use local copy
        """
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=False)

        loader = self._make_production_loader(ds, persistent_workers=True)

        # Epoch 1: no signal, read from network
        batches1 = _consume_all(loader)
        assert sum(b[0].shape[0] for b in batches1) == NUM_IMAGES

        # Signal appears + delete network tar
        with open(env["signal_file"], "w") as f:
            f.write("done\n")
        os.remove(env["tar_path"])

        # Epoch 2: persistent workers must switch to local
        batches2 = _consume_all(loader)
        total = sum(b[0].shape[0] for b in batches2)
        assert total == NUM_IMAGES

    def test_production_loader_multi_epoch_stability(self, local_copy_env):
        """Workers remain stable across multiple epochs after switching.

        Runs 4 epochs: 2 before signal, 2 after.
        """
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=False)

        loader = self._make_production_loader(ds, persistent_workers=True)

        # Epochs 1-2: no signal
        for _ in range(2):
            batches = _consume_all(loader)
            assert sum(b[0].shape[0] for b in batches) == NUM_IMAGES

        # Signal appears
        with open(env["signal_file"], "w") as f:
            f.write("done\n")

        # Epochs 3-4: after signal
        for _ in range(2):
            batches = _consume_all(loader)
            assert sum(b[0].shape[0] for b in batches) == NUM_IMAGES


# ---------------------------------------------------------------------------
# Post-copy original deletion tests
# ---------------------------------------------------------------------------
class TestOriginalDeletedAfterCopy:
    """Tests that the dataloader continues working after the original tar
    is deleted, once the local copy is complete.

    In production, the original tar lives on a network filesystem and could
    become unavailable (e.g. quota cleanup, preemption). After the background
    copy completes and workers switch to the local copy, the original tar
    should no longer be needed.
    """

    def test_single_process_survives_original_deletion(self, local_copy_env):
        """Direct dataset access works after deleting the original tar."""
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=True)

        # Trigger the switch
        _ = ds[0]
        assert ds._copy_switched is True

        # Delete the original tar
        os.remove(env["tar_path"])

        # All items should still be readable
        for i in range(len(ds)):
            img, label = ds[i]
            assert img is not None
            assert 0 <= label < NUM_CLASSES

    def test_single_process_multiple_passes_after_deletion(self, local_copy_env):
        """Multiple full passes over the dataset work after original deletion."""
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=True)

        # Trigger switch and delete original
        _ = ds[0]
        os.remove(env["tar_path"])

        # Three full passes
        for pass_num in range(3):
            for i in range(len(ds)):
                img, label = ds[i]
                assert img is not None, f"Failed on pass {pass_num}, item {i}"

    def test_spawn_workers_survive_original_deletion(self, local_copy_env):
        """Spawn workers continue across multiple epochs after original deletion.

        Signal exists before workers start, original deleted immediately,
        then iterate for several epochs.
        """
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=True)
        os.remove(env["tar_path"])

        loader = _make_spawn_loader(ds)
        for epoch in range(3):
            batches = _consume_all(loader)
            total = sum(b[0].shape[0] for b in batches)
            assert total == NUM_IMAGES, f"Failed on epoch {epoch}"

    def test_persistent_workers_survive_original_deletion_multi_epoch(self, local_copy_env):
        """Persistent workers remain stable across many epochs after original deletion.

        1. Start with both tars present, signal exists
        2. Workers switch on first iteration
        3. Delete original tar
        4. Iterate for several more epochs
        """
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=True)

        loader = _make_spawn_loader(ds, persistent_workers=True)

        # Epoch 1: workers switch to local (signal pre-exists)
        batches = _consume_all(loader)
        assert sum(b[0].shape[0] for b in batches) == NUM_IMAGES

        # Delete original tar
        os.remove(env["tar_path"])

        # Epochs 2-5: persistent workers should still work from local copy
        for epoch in range(4):
            batches = _consume_all(loader)
            total = sum(b[0].shape[0] for b in batches)
            assert total == NUM_IMAGES, f"Failed on epoch {epoch + 2}"

    def test_mid_epoch_original_deletion(self, local_copy_env):
        """Deleting the original tar mid-epoch doesn't break iteration.

        Uses persistent workers so the same workers see both states
        (original present, then absent) within a single loader lifetime.
        """
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=True)

        loader = _make_spawn_loader(ds, persistent_workers=True)

        # Epoch 1: workers switch, both tars present
        batches = _consume_all(loader)
        assert sum(b[0].shape[0] for b in batches) == NUM_IMAGES

        # Delete original between epochs (workers already switched)
        os.remove(env["tar_path"])

        # Epoch 2: verify continued operation
        batches = _consume_all(loader)
        total = sum(b[0].shape[0] for b in batches)
        assert total == NUM_IMAGES

    def test_original_deletion_with_late_signal(self, local_copy_env):
        """Signal arrives late, workers switch, then original is deleted.

        Full lifecycle:
        1. Workers start reading from original (no signal)
        2. Signal appears
        3. Workers switch on next iteration
        4. Original tar deleted
        5. Subsequent iterations succeed from local copy
        """
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=False)

        loader = _make_spawn_loader(ds, persistent_workers=True)

        # Epoch 1: no signal, workers read from original
        batches = _consume_all(loader)
        assert sum(b[0].shape[0] for b in batches) == NUM_IMAGES

        # Signal appears
        with open(env["signal_file"], "w") as f:
            f.write("done\n")

        # Epoch 2: workers detect signal and switch
        batches = _consume_all(loader)
        assert sum(b[0].shape[0] for b in batches) == NUM_IMAGES

        # Delete original tar
        os.remove(env["tar_path"])

        # Epochs 3-5: workers continue from local copy
        for epoch in range(3):
            batches = _consume_all(loader)
            total = sum(b[0].shape[0] for b in batches)
            assert total == NUM_IMAGES, f"Failed on epoch {epoch + 3}"

    def test_data_integrity_after_original_deletion(self, local_copy_env):
        """Data read after original deletion matches data read before.

        Collects all (image, label) pairs before deletion, then again after,
        and verifies they're identical.
        """
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=True)

        # Collect all samples before deletion (switch happens on first access)
        samples_before = []
        for i in range(len(ds)):
            img, label = ds[i]
            samples_before.append((np.array(img), label))

        # Delete original
        os.remove(env["tar_path"])

        # Collect all samples after deletion
        for i in range(len(ds)):
            img, label = ds[i]
            arr = np.array(img)
            assert label == samples_before[i][1], f"Label mismatch at index {i}"
            assert np.array_equal(arr, samples_before[i][0]), f"Image mismatch at index {i}"

    def test_production_loader_survives_original_deletion(self, local_copy_env):
        """MultiEpochsDataLoaderDDP continues after original tar deletion.

        Uses the full production stack: _SeedableDatasetWrapper, persistent
        workers, DistributedSampler.
        """
        from src.utils.samplers import MultiEpochsDataLoaderDDP

        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=True)

        sampler = torch.utils.data.distributed.DistributedSampler(
            ds,
            num_replicas=1,
            rank=0,
            shuffle=False,
            drop_last=False,
        )
        loader = MultiEpochsDataLoaderDDP(
            ds,
            batch_size=BATCH_SIZE,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            persistent_workers=True,
            multiprocessing_context="spawn",
            seed=42,
            epoch=0,
        )

        # Epoch 1: workers switch (signal pre-exists)
        batches = _consume_all(loader)
        assert sum(b[0].shape[0] for b in batches) == NUM_IMAGES

        # Delete original
        os.remove(env["tar_path"])

        # Epochs 2-4: production stack continues from local copy
        for epoch in range(3):
            batches = _consume_all(loader)
            total = sum(b[0].shape[0] for b in batches)
            assert total == NUM_IMAGES, f"Failed on epoch {epoch + 2}"

    def test_original_and_index_deleted(self, local_copy_env):
        """Dataloader works when both original tar and its index are deleted.

        The index is only needed at dataset construction time; after that,
        samples are accessed by offset. Deleting the original index shouldn't
        affect iteration from the local copy.
        """
        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=True)

        # Trigger switch
        _ = ds[0]
        assert ds._copy_switched is True

        # Delete both original tar and its index
        os.remove(env["tar_path"])
        os.remove(env["tar_path"] + ".idx")

        # All items should still be readable from local copy
        for i in range(len(ds)):
            img, label = ds[i]
            assert img is not None


# ---------------------------------------------------------------------------
# Background copy thread simulation
# ---------------------------------------------------------------------------
class TestBackgroundCopyThread:
    """Test signal detection when a real background thread writes the signal.

    Simulates the production scenario where a daemon thread copies the tar
    and writes the signal file while workers are actively iterating.
    """

    def test_concurrent_copy_and_iteration(self, local_copy_env):
        """Workers detect a signal written by a concurrent thread.

        A background thread writes the signal file after a short delay
        while persistent workers are iterating.  After enough epochs,
        the workers should have switched.
        """
        import threading
        import time

        env = local_copy_env
        ds = _setup_dataset_for_copy_switch(env, create_signal=False)

        loader = _make_spawn_loader(ds, persistent_workers=True)

        # Start thread that writes signal after a brief delay
        def write_signal_delayed():
            time.sleep(0.5)
            with open(env["signal_file"], "w") as f:
                f.write("done\n")

        t = threading.Thread(target=write_signal_delayed, daemon=True)
        t.start()

        # Iterate for several epochs — signal should appear during iteration
        for _ in range(5):
            _consume_all(loader)

        t.join(timeout=5)

        # Delete network tar and iterate once more to prove switch happened
        os.remove(env["tar_path"])
        batches = _consume_all(loader)
        total = sum(b[0].shape[0] for b in batches)
        assert total == NUM_IMAGES
