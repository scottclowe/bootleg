"""Map-style dataset backed by an uncompressed tar file with a pickle index.

Drop-in replacement for ``torchvision.datasets.ImageFolder`` that reads
images from a tar archive using pre-computed byte offsets for O(1) random
access.  Produces identical sample ordering (sorted class dirs, sorted
filenames within each class) so the same seed + batch size yields the same
training trajectory regardless of whether the folder or tar backend is used.

The index file (``tar_path + ".idx"``) is built automatically on first use
if it does not already exist.  It can also be pre-built with
``scripts/create_tar_index.py``.
"""

import errno
import io
import os
import pickle
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from logging import getLogger

import torch.utils.data
from PIL import Image

logger = getLogger()

# ------------------------------------------------------------------
# Index building
# ------------------------------------------------------------------

IMAGE_EXTENSIONS = {".jpeg", ".jpg", ".png", ".bmp", ".tiff", ".webp"}


def _is_image_file(name):
    return os.path.splitext(name)[1].lower() in IMAGE_EXTENSIONS


def detect_tar_format(tar_path):
    """Detect whether the tar is nested (tar-of-tars), flat, or flat without classes.

    Returns
    -------
    str
        ``"nested"`` if the first regular file member is a ``.tar``,
        ``"flat"`` if it is an image inside a subdirectory,
        ``"flat_noclasses"`` if it is an image at the archive root (no class
        subdirectories, e.g. the original ILSVRC2012 val tar).
    """
    with tarfile.open(tar_path, "r:") as tf:
        for member in tf:
            if member.isfile():
                if member.name.endswith(".tar"):
                    return "nested"
                if _is_image_file(member.name):
                    if "/" in member.name:
                        return "flat"
                    return "flat_noclasses"
    raise ValueError(f"Cannot determine tar format for {tar_path}: no .tar or image files found")


def _build_index_nested(tar_path):
    """Build index from a nested tar-of-tars (e.g. ILSVRC2012_img_train.tar)."""
    samples = []
    filenames = []
    classes = []
    class_to_idx = {}

    logger.info(f"Opening outer tar: {tar_path}")
    with tarfile.open(tar_path, "r:") as outer_tar:
        inner_tars = sorted(
            [m for m in outer_tar.getmembers() if m.name.endswith(".tar")],
            key=lambda m: m.name,
        )
        logger.info(f"Found {len(inner_tars)} inner tar files")

        for class_idx, outer_member in enumerate(inner_tars):
            class_name = os.path.splitext(os.path.basename(outer_member.name))[0]
            classes.append(class_name)
            class_to_idx[class_name] = class_idx

            outer_data_offset = outer_member.offset_data

            inner_fileobj = outer_tar.extractfile(outer_member)
            with tarfile.open(fileobj=inner_fileobj, mode="r:") as inner_tar:
                image_members = sorted(
                    [m for m in inner_tar.getmembers() if m.isfile() and _is_image_file(m.name)],
                    key=lambda m: m.name,
                )
                for inner_member in image_members:
                    abs_offset = outer_data_offset + inner_member.offset_data
                    size = inner_member.size
                    filename = f"{class_name}/{os.path.basename(inner_member.name)}"
                    samples.append((abs_offset, size, class_idx))
                    filenames.append(filename)

            if (class_idx + 1) % 100 == 0:
                logger.info(f"  Processed {class_idx + 1}/{len(inner_tars)} classes ({len(samples)} images)")

    targets = [s[2] for s in samples]
    return {
        "version": 1,
        "samples": samples,
        "classes": classes,
        "class_to_idx": class_to_idx,
        "targets": targets,
        "filenames": filenames,
    }


def _build_index_flat(tar_path):
    """Build index from a flat tar with ``class_name/image.JPEG`` entries."""
    class_files = {}  # class_name -> [(basename, offset_data, size)]

    logger.info(f"Opening flat tar: {tar_path}")
    with tarfile.open(tar_path, "r:") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not _is_image_file(member.name):
                continue
            parts = member.name.split("/")
            if len(parts) < 2:
                continue
            class_name = parts[-2]
            basename = parts[-1]
            if class_name not in class_files:
                class_files[class_name] = []
            class_files[class_name].append((basename, member.offset_data, member.size))

    classes = sorted(class_files.keys())
    class_to_idx = {c: i for i, c in enumerate(classes)}

    samples = []
    filenames = []
    for class_name in classes:
        class_idx = class_to_idx[class_name]
        for basename, offset, size in sorted(class_files[class_name], key=lambda x: x[0]):
            samples.append((offset, size, class_idx))
            filenames.append(f"{class_name}/{basename}")

    targets = [s[2] for s in samples]
    return {
        "version": 1,
        "samples": samples,
        "classes": classes,
        "class_to_idx": class_to_idx,
        "targets": targets,
        "filenames": filenames,
    }


def _find_ilsvrc2012_devkit(tar_path):
    """Look for the ILSVRC2012 devkit tar near *tar_path*.

    Checks the same directory and one level up, returning the first match
    or ``None``.
    """
    tar_dir = os.path.dirname(os.path.abspath(tar_path))
    for d in [tar_dir, os.path.dirname(tar_dir)]:
        candidate = os.path.join(d, "ILSVRC2012_devkit_t12.tar.gz")
        if os.path.exists(candidate):
            return candidate
    return None


def _parse_ilsvrc2012_devkit(devkit_path):
    """Parse the ILSVRC2012 devkit for validation class labels.

    Follows the same ``meta.mat`` parsing logic as
    ``torchvision.datasets.ImageNet``.

    Parameters
    ----------
    devkit_path : str
        Path to ``ILSVRC2012_devkit_t12.tar.gz``.

    Returns
    -------
    val_wnids : list of str
        WNID for each of the 50 000 validation images (in filename order).
    """
    try:
        from scipy.io import loadmat
    except ImportError:
        raise ImportError(
            "scipy is required to parse the ILSVRC2012 devkit (meta.mat).\nInstall it with: pip install scipy"
        )

    with tarfile.open(devkit_path, "r:gz") as tf:
        # -- synset ID -> WNID mapping from meta.mat -----------------
        meta_fileobj = tf.extractfile("ILSVRC2012_devkit_t12/data/meta.mat")
        meta = loadmat(meta_fileobj, squeeze_me=True)["synsets"]
        nums_children = list(zip(*meta))[4]
        meta = [meta[idx] for idx, num_children in enumerate(nums_children) if num_children == 0]
        idcs, wnids = list(zip(*meta))[:2]
        synset_id_to_wnid = {int(sid): str(wnid) for sid, wnid in zip(idcs, wnids)}

        # -- per-image ground truth labels ----------------------------
        gt_fileobj = tf.extractfile("ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt")
        val_synset_ids = [int(line.strip()) for line in gt_fileobj.readlines()]

    val_wnids = [synset_id_to_wnid[sid] for sid in val_synset_ids]
    return val_wnids


def _build_index_ilsvrc2012_val(tar_path, devkit_path):
    """Build index for ILSVRC2012 val tar (flat images, no class folders).

    Images in the tar are assigned to classes using ground-truth labels
    from the devkit and sorted into ImageFolder order (sorted WNIDs, sorted
    filenames within each WNID).
    """
    val_wnids = _parse_ilsvrc2012_devkit(devkit_path)

    # Read image members from the tar
    logger.info(f"Opening val tar: {tar_path}")
    image_entries = []  # (filename, offset_data, size)
    with tarfile.open(tar_path, "r:") as tf:
        for member in tf.getmembers():
            if member.isfile() and _is_image_file(member.name):
                image_entries.append((os.path.basename(member.name), member.offset_data, member.size))

    # Sort by filename so ordering matches the ground truth (images are
    # numbered ILSVRC2012_val_00000001.JPEG .. _00050000.JPEG)
    image_entries.sort(key=lambda x: x[0])

    if len(image_entries) != len(val_wnids):
        raise ValueError(
            f"Number of images in tar ({len(image_entries)}) does not match " f"ground truth labels ({len(val_wnids)})"
        )

    # Group by class, then sort within class for ImageFolder ordering
    classes = sorted(set(val_wnids))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    class_samples = {c: [] for c in classes}
    for (filename, offset, size), wnid in zip(image_entries, val_wnids):
        class_samples[wnid].append((filename, offset, size))

    samples = []
    filenames = []
    targets_list = []
    for class_name in classes:
        class_idx = class_to_idx[class_name]
        for filename, offset, size in sorted(class_samples[class_name], key=lambda x: x[0]):
            samples.append((offset, size, class_idx))
            filenames.append(f"{class_name}/{filename}")
            targets_list.append(class_idx)

    logger.info(f"Val index: {len(samples)} images, {len(classes)} classes")
    return {
        "version": 1,
        "samples": samples,
        "classes": classes,
        "class_to_idx": class_to_idx,
        "targets": targets_list,
        "filenames": filenames,
    }


def verify_tar_index(tar_path, index):
    """Spot-check the index by loading a few samples and decoding them."""
    samples = index["samples"]
    filenames = index["filenames"]
    check_indices = [0, len(samples) - 1]
    if len(samples) > 2:
        check_indices.insert(1, len(samples) // 2)

    logger.info(f"Verifying {len(check_indices)} samples...")
    with open(tar_path, "rb") as fh:
        for i in check_indices:
            offset, size, class_idx = samples[i]
            fh.seek(offset)
            buf = fh.read(size)
            try:
                img = Image.open(io.BytesIO(buf))
                img.load()  # force full decode
                logger.info(f"  [{i}] OK: {filenames[i]} (class={class_idx}, {img.size[0]}x{img.size[1]})")
            except Exception as e:
                logger.error(f"  [{i}] FAILED: {filenames[i]} (class={class_idx}): {e}")
                raise


def build_tar_index(tar_path, idx_path=None, devkit_path=None):
    """Build, verify, and save a pickle index for an uncompressed tar file.

    Parameters
    ----------
    tar_path : str
        Path to the uncompressed tar file.
    idx_path : str, optional
        Output path for the index (default: ``tar_path + ".idx"``).
    devkit_path : str, optional
        Path to ``ILSVRC2012_devkit_t12.tar.gz``.  Only needed for
        ILSVRC2012 validation tars (flat images without class folders).
        If *None*, the devkit is auto-detected in the same or parent
        directory.

    Returns
    -------
    dict
        The index dictionary.
    """
    if idx_path is None:
        idx_path = tar_path + ".idx"

    start = time.time()
    fmt = detect_tar_format(tar_path)
    logger.info(f"Detected tar format: {fmt}")

    if fmt == "nested":
        index = _build_index_nested(tar_path)
    elif fmt == "flat":
        index = _build_index_flat(tar_path)
    else:
        # flat_noclasses — e.g. ILSVRC2012 val tar
        if devkit_path is None:
            devkit_path = _find_ilsvrc2012_devkit(tar_path)
        if devkit_path is None:
            raise FileNotFoundError(
                f"Tar file {tar_path} contains flat image files without class folders.\n"
                "For ILSVRC2012 val, the devkit is needed to determine class labels.\n"
                "Download ILSVRC2012_devkit_t12.tar.gz from\n"
                "  https://www.image-net.org/data/ILSVRC/2012/\n"
                "and place it in the same directory as the tar file, or specify\n"
                "its path with --devkit."
            )
        logger.info(f"Using devkit: {devkit_path}")
        index = _build_index_ilsvrc2012_val(tar_path, devkit_path)

    elapsed = time.time() - start
    logger.info(f"Index built in {elapsed:.1f}s: {len(index['samples'])} samples, {len(index['classes'])} classes")

    verify_tar_index(tar_path, index)

    with open(idx_path, "wb") as f:
        pickle.dump(index, f, protocol=pickle.HIGHEST_PROTOCOL)

    idx_size_mb = os.path.getsize(idx_path) / (1024 * 1024)
    logger.info(f"Index saved to {idx_path} ({idx_size_mb:.1f} MB)")

    return index


# ------------------------------------------------------------------
# Dataset class
# ------------------------------------------------------------------


def _find_local_scratch():
    """Find a node-local scratch directory for the current job.

    Checks, in order:

    1. ``SLURM_TMPDIR`` — the standard Slurm per-job local scratch
    2. ``TMPDIR`` — only if it differs from ``/tmp`` (to avoid small tmpfs)

    Returns the path if a writable directory is found, otherwise ``None``.
    """
    # 1. Standard Slurm env var (set on most clusters)
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR")
    if slurm_tmpdir and os.path.isdir(slurm_tmpdir):
        return slurm_tmpdir

    # 2. TMPDIR, but only if it's a real local disk (not /tmp which is
    #    often a small tmpfs unsuitable for 140 GB tars)
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir and tmpdir != "/tmp" and os.path.isdir(tmpdir):
        return tmpdir

    return None


def _get_local_rank():
    """Return the local rank within this node, or ``None`` if unavailable.

    Checks ``SLURM_LOCALID`` (Slurm) then ``LOCAL_RANK`` (torchrun).
    """
    for var in ("SLURM_LOCALID", "LOCAL_RANK"):
        val = os.environ.get(var)
        if val is not None:
            return int(val)
    return None


# -- Concurrent copy space tracking ------------------------------------------
# Tracks bytes reserved by in-progress background copies so that when
# multiple datasets (train + val) are created in the same process, the
# second space check accounts for the first copy that is already underway.
_copy_space_lock = threading.Lock()
_copy_reserved = {}  # target_dir -> total bytes reserved
_COPY_SPACE_MARGIN = 2 * (1 << 30)  # 2 GiB headroom for other temp files


def _reserve_copy_space(target_dir, nbytes):
    with _copy_space_lock:
        _copy_reserved[target_dir] = _copy_reserved.get(target_dir, 0) + nbytes


def _release_copy_space(target_dir, nbytes):
    with _copy_space_lock:
        remaining = _copy_reserved.get(target_dir, 0) - nbytes
        if remaining <= 0:
            _copy_reserved.pop(target_dir, None)
        else:
            _copy_reserved[target_dir] = remaining


def _background_copy_fn(src_tar, src_idx, dst_tar, dst_idx, signal_file, lock_path, reserved_bytes):
    """Copy tar + index to local scratch in a background thread.

    Uses a file lock to prevent multiple ``ImageFolderTar`` instances (e.g.
    training dataset and kNN dataset) from running concurrent ``cp`` commands
    to the same destination, which would corrupt the file.
    """
    from filelock import FileLock, Timeout

    target_dir = os.path.dirname(dst_tar)
    try:
        start = time.time()
        lock = FileLock(lock_path, timeout=0)
        try:
            lock.acquire()
        except Timeout:
            logger.warning(f"Another copy to {dst_tar} is already in progress, waiting...")
            lock = FileLock(lock_path, timeout=-1)
            lock.acquire()
            # After acquiring, check if the first copy already finished.
            if os.path.exists(signal_file):
                logger.warning(f"Copy was completed by another instance: {dst_tar}")
                lock.release()
                return
        try:
            logger.warning(f"Background copy started: {src_tar} -> {dst_tar}")
            subprocess.run(["cp", src_tar, dst_tar], check=True)
            if os.path.exists(src_idx):
                subprocess.run(["cp", src_idx, dst_idx], check=True)
            with open(signal_file, "w") as f:
                f.write("done\n")
            logger.warning(f"Background copy complete ({(time.time() - start) / 60.:.1f} min)")
        finally:
            lock.release()
    except Exception:
        logger.exception("Background copy failed, will continue reading from network path")
        # Clean up partial files so they don't consume space
        for f in (dst_tar, dst_idx):
            try:
                if os.path.exists(f):
                    os.remove(f)
                    logger.info(f"Cleaned up partial copy: {f}")
            except OSError:
                pass
    finally:
        _release_copy_space(target_dir, reserved_bytes)


class ImageFolderTar(torch.utils.data.Dataset):
    """Dataset that reads images from an uncompressed tar file.

    Parameters
    ----------
    tar_path : str
        Path to the uncompressed tar file.
    transform : callable, optional
        Transform applied to PIL images.
    target_transform : callable, optional
        Transform applied to integer labels.
    copy_data : bool
        If True and node-local scratch storage is detected, copy the tar +
        index there in the background.  Training starts immediately from
        the network path and transparently switches to the local copy once
        it is ready.  If no local scratch is found, silently skipped.
    """

    def __init__(self, tar_path, transform=None, target_transform=None, copy_data=False):
        self.tar_path = os.path.expanduser(tar_path)
        self._original_tar_path = self.tar_path
        self.transform = transform
        self.target_transform = target_transform

        # Background copy state (set before fork/spawn, read by workers).
        # Workers detect copy completion by polling os.path.exists() on the
        # signal file in _get_fh().  All attributes are plain strings/bools
        # so they survive pickle serialization for any multiprocessing context.
        self._local_tar_path = None
        self._copy_done_signal = None
        self._copy_switched = False

        if copy_data:
            self._init_background_copy()

        idx_path = self.tar_path + ".idx"
        if not os.path.exists(idx_path):
            # If the tar's directory isn't writable (e.g. read-only home dir
            # on compute nodes), redirect the index to a temp directory.
            tar_dir = os.path.dirname(idx_path) or "."
            if not os.access(tar_dir, os.W_OK):
                import hashlib

                digest = hashlib.md5(self.tar_path.encode()).hexdigest()
                idx_path = os.path.join(tempfile.gettempdir(), f"tar_idx_{digest}.idx")
                logger.info(f"Tar directory is read-only, using fallback index at {idx_path}")
            if not os.path.exists(idx_path):
                self._ensure_index(idx_path)

        with open(idx_path, "rb") as f:
            index = pickle.load(f)

        self._samples = index["samples"]  # list of (abs_offset, size, class_idx)
        self.classes = index["classes"]
        self.class_to_idx = index["class_to_idx"]
        self.targets = index["targets"]
        self._filenames = index["filenames"]

        # Lazy file handle — opened on first access and re-opened per worker
        self._fh = None
        self._pid = None

        # Lazy path-to-index mapping for loader() / ImageNetSubset
        self._path_to_index = None

    def _ensure_index(self, idx_path):
        """Build the index if it doesn't exist, with file locking for safety.

        Uses ``filelock.FileLock`` so that when multiple processes (e.g.
        DDP workers on the same node) hit this path concurrently, only one
        builds the index and the others wait.
        """
        from filelock import FileLock

        lock_path = idx_path + ".lock"
        logger.info(f"Index not found at {idx_path}, acquiring lock to build...")
        try:
            lock = FileLock(lock_path, timeout=-1)
            lock.acquire()
        except OSError as e:
            # On NFS, lock file creation can fail with ENOENT if another
            # process just deleted it.  Re-check whether the index now exists.
            if os.path.exists(idx_path):
                logger.info(f"Index was built by another process: {idx_path}")
                return
            # Read-only filesystem (errno 30) — fall back to a lock in /tmp.
            if e.errno == errno.EROFS:
                import hashlib

                digest = hashlib.md5(idx_path.encode()).hexdigest()
                lock_path = os.path.join(tempfile.gettempdir(), f"tar_idx_{digest}.lock")
                logger.info(f"Read-only filesystem, using fallback lock at {lock_path}")
                lock = FileLock(lock_path, timeout=-1)
                lock.acquire()
            else:
                raise
        try:
            # Double-check after acquiring lock — another process may have
            # built the index while we were waiting.
            if not os.path.exists(idx_path):
                logger.info(f"Building tar index for {self.tar_path}")
                build_tar_index(self.tar_path, idx_path)
            else:
                logger.info(f"Index was built by another process: {idx_path}")
        finally:
            lock.release()
        # Clean up the lock file now that the index exists.
        try:
            os.remove(lock_path)
        except OSError:
            pass

    @property
    def root(self):
        """Virtual root matching ImageFolder convention.

        Always derived from the original tar path (not the local copy) so
        that :class:`ImageNetSubset` paths resolve consistently even after
        a background copy switches the I/O path.
        """
        p = self._original_tar_path
        if p.endswith(".tar"):
            return p[: -len(".tar")]
        return p

    def _get_fh(self):
        """Return file handle, re-opening after fork or background copy completion."""
        pid = os.getpid()

        # Check if background copy completed and switch to local path.
        # The signal file lives on local scratch so the stat() is cheap.
        # Once _copy_switched is True this block is skipped entirely.
        if self._local_tar_path is not None and not self._copy_switched:
            if self._copy_done_signal is not None and os.path.exists(self._copy_done_signal):
                logger.warning(f"Switching to local tar: {self._local_tar_path}")
                print(f"PID {pid}: Switching to local tar: {self._local_tar_path}", flush=True)
                self.tar_path = self._local_tar_path
                self._copy_switched = True
                if self._fh is not None:
                    self._fh.close()
                    self._fh = None
                self._pid = None

        if self._fh is None or self._pid != pid:
            if self._fh is not None:
                self._fh.close()
            self._fh = open(self.tar_path, "rb")
            self._pid = pid
        return self._fh

    def __len__(self):
        return len(self._samples)

    def __getitem__(self, index):
        offset, size, class_idx = self._samples[index]
        fh = self._get_fh()
        fh.seek(offset)
        buf = fh.read(size)
        img = Image.open(io.BytesIO(buf)).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            class_idx = self.target_transform(class_idx)
        return img, class_idx

    def loader(self, path):
        """Load an image by its virtual file path.

        Compatible with :class:`ImageNetSubset`, which constructs paths as
        ``os.path.join(dataset.root, class_name, filename)`` and then calls
        ``dataset.loader(path)``.
        """
        if self._path_to_index is None:
            self._path_to_index = {fn: i for i, fn in enumerate(self._filenames)}

        # Strip root prefix to get relative path (class_name/filename)
        root = self.root
        if path.startswith(root):
            rel = path[len(root) :]
            if rel.startswith(os.sep):
                rel = rel[1:]
        else:
            rel = path

        idx = self._path_to_index[rel]
        offset, size, _ = self._samples[idx]
        fh = self._get_fh()
        fh.seek(offset)
        buf = fh.read(size)
        return Image.open(io.BytesIO(buf)).convert("RGB")

    # ------------------------------------------------------------------
    # copy_data: background copy to SLURM local scratch
    # ------------------------------------------------------------------

    def _init_background_copy(self):
        """Start background copy of tar + index to node-local scratch.

        Training begins immediately reading from the network path.  When the
        copy finishes (signalled by a marker file on local scratch), each
        DataLoader worker transparently switches to the local copy on its
        next :meth:`_get_fh` call.

        The local scratch directory is auto-detected via
        :func:`_find_local_scratch`.  If no suitable directory is found, the
        copy is silently skipped.
        """
        target_dir = _find_local_scratch()
        if target_dir is None:
            logger.info("No local scratch directory found, reading from network path")
            return

        local_rank = _get_local_rank()

        tar_basename = os.path.basename(self.tar_path)
        target_tar = os.path.join(target_dir, tar_basename)
        signal_file = os.path.join(target_dir, f"tar_copy_done_{tar_basename}")
        lock_path = os.path.join(target_dir, f"tar_copy_lock_{tar_basename}")

        self._local_tar_path = target_tar
        self._copy_done_signal = signal_file

        # Already copied (e.g. resumed job or another dataset instance)
        if os.path.exists(signal_file):
            logger.info(f"Local copy already exists: {target_tar}")
            self.tar_path = target_tar
            self._copy_switched = True
            return

        # Non-rank-0 processes don't copy; they just wait for the signal file.
        if local_rank is not None and local_rank != 0:
            logger.info(f"Rank {local_rank}: will switch to local tar when copy completes")
            return

        # Check that there is enough free space for the tar (+ index),
        # accounting for other in-progress copies and a safety margin.
        tar_size = os.path.getsize(self.tar_path)
        idx_path = self.tar_path + ".idx"
        idx_size = os.path.getsize(idx_path) if os.path.exists(idx_path) else 0
        needed = tar_size + idx_size
        free = shutil.disk_usage(target_dir).free
        with _copy_space_lock:
            reserved = _copy_reserved.get(target_dir, 0)
        available = free - reserved
        if available < needed + _COPY_SPACE_MARGIN:
            logger.info(
                f"Not enough space on {target_dir} for local copy "
                f"({free / 1e9:.1f} GB free, {reserved / 1e9:.1f} GB reserved by other copies, "
                f"{_COPY_SPACE_MARGIN / 1e9:.1f} GB margin, {needed / 1e9:.1f} GB needed), "
                f"reading from network path"
            )
            self._local_tar_path = None
            self._copy_done_signal = None
            return

        # Reserve space before starting the copy so subsequent dataset inits
        # (e.g. val dataset) see an accurate picture of available space.
        _reserve_copy_space(target_dir, needed)

        src_idx = self.tar_path + ".idx"
        thread = threading.Thread(
            target=_background_copy_fn,
            args=(self.tar_path, src_idx, target_tar, target_tar + ".idx", signal_file, lock_path, needed),
            daemon=True,
        )
        thread.start()

    def __del__(self):
        if getattr(self, "_fh", None) is not None:
            self._fh.close()

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(\n"
            f"  tar_path={self.tar_path},\n"
            f"  num_samples={len(self)},\n"
            f"  num_classes={len(self.classes)},\n"
            f")"
        )
