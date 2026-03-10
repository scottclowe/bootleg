"""
VTAB dataset definitions and loading utilities.

Uses canonical preprocessed VTAB-1k data (NOAH/RepAdapter format).
Expected at {root_path}/vtab-1k/{task_folder}/ with train800.txt etc.
Download: pip install gdown && gdown 1yZKwiKdsBzTfBgnStRveYMokc7GMMd5p

Supports copying data to node-local scratch (SLURM_TMPDIR) via per-task tar.gz
archives for reliable I/O on cluster filesystems. The archives are created
automatically during download.
"""

import logging
import os
import subprocess
import time

from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# Google Drive file ID for the canonical VTAB-1k preprocessed dataset
VTAB_1K_GDRIVE_ID = "1yZKwiKdsBzTfBgnStRveYMokc7GMMd5p"

# Mapping from our task names to folder names in the NOAH/RepAdapter VTAB-1k zip
VTAB_FOLDER_NAMES = {
    "cifar100": "cifar",
    "caltech101": "caltech101",
    "dtd": "dtd",
    "flowers102": "oxford_flowers102",
    "pets": "oxford_iiit_pet",
    "sun397": "sun397",
    "svhn": "svhn",
    "camelyon": "patch_camelyon",
    "eurosat": "eurosat",
    "resisc45": "resisc45",
    "retinopathy": "diabetic_retinopathy",
    "clevr_count": "clevr_count",
    "clevr_distance": "clevr_dist",
    "dsprites_location": "dsprites_loc",
    "dsprites_orientation": "dsprites_ori",
    "smallnorb_azimuth": "smallnorb_azi",
    "smallnorb_elevation": "smallnorb_ele",
    "dmlab": "dmlab",
    "kitti_distance": "kitti",
}

# VTAB task definitions: num_classes and group for each of the 19 tasks.
VTAB_TASKS = {
    # Natural
    "cifar100": {"num_classes": 100, "group": "natural"},
    "caltech101": {"num_classes": 102, "group": "natural"},
    "dtd": {"num_classes": 47, "group": "natural"},
    "flowers102": {"num_classes": 102, "group": "natural"},
    "pets": {"num_classes": 37, "group": "natural"},
    "sun397": {"num_classes": 397, "group": "natural"},
    "svhn": {"num_classes": 10, "group": "natural"},
    # Specialized
    "camelyon": {"num_classes": 2, "group": "specialized"},
    "eurosat": {"num_classes": 10, "group": "specialized"},
    "resisc45": {"num_classes": 45, "group": "specialized"},
    "retinopathy": {"num_classes": 5, "group": "specialized"},
    # Structured
    "clevr_count": {"num_classes": 8, "group": "structured"},
    "clevr_distance": {"num_classes": 6, "group": "structured"},
    "dsprites_location": {"num_classes": 16, "group": "structured"},
    "dsprites_orientation": {"num_classes": 16, "group": "structured"},
    "smallnorb_azimuth": {"num_classes": 18, "group": "structured"},
    "smallnorb_elevation": {"num_classes": 9, "group": "structured"},
    "dmlab": {"num_classes": 6, "group": "structured"},
    "kitti_distance": {"num_classes": 4, "group": "structured"},
}


class VTABLocalDataset(Dataset):
    """Loads VTAB images from preprocessed split files (NOAH/RepAdapter format).

    Each split file has lines: ``images/{split}/000000.jpg 42``
    """

    def __init__(self, task_dir, split_file, transform=None):
        self.task_dir = task_dir
        self.transform = transform
        self.samples = []
        split_path = os.path.join(task_dir, split_file)
        with open(split_path) as f:
            for line in f:
                parts = line.strip().split()
                self.samples.append((parts[0], int(parts[1])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        rel_path, label = self.samples[index]
        image = Image.open(os.path.join(self.task_dir, rel_path)).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def download_vtab1k(dest_dir):
    """Download and extract the canonical VTAB-1k preprocessed dataset.

    Uses gdown to fetch the NOAH/RepAdapter zip from Google Drive and extracts
    it so that ``dest_dir/{task_folder}/train800.txt`` exists for all 19 tasks.
    Also creates per-task tar.gz archives for efficient copy to node-local scratch.

    Uses a file lock to prevent concurrent downloads when multiple workers
    call this function simultaneously.

    Args:
        dest_dir: Destination directory (e.g. ``~/datasets/vtab-1k``).
            Created if it does not exist.
    """
    try:
        import gdown
    except ImportError:
        raise RuntimeError("gdown is required to auto-download VTAB-1k data. Install it with: pip install gdown")

    import shutil
    import tarfile
    import tempfile
    import zipfile

    from filelock import FileLock

    dest_dir = os.path.expanduser(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)

    lock_path = os.path.join(dest_dir, ".vtab-1k.lock")
    with FileLock(lock_path):
        # Check if already downloaded (spot-check a few tasks)
        for check_folder in ("cifar", "dtd", "dmlab"):
            if not os.path.isfile(os.path.join(dest_dir, check_folder, "train800.txt")):
                break
        else:
            logger.info(f"VTAB-1k data already present at {dest_dir}")
            return

        logger.info(f"Downloading VTAB-1k preprocessed data to {dest_dir}...")
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = os.path.join(tmp, "vtab-1k.zip")
            gdown.download(id=VTAB_1K_GDRIVE_ID, output=zip_path, quiet=False)

            logger.info("Extracting...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmp)

            # The zip contains a top-level vtab-1k/ folder — move contents up
            extracted = os.path.join(tmp, "vtab-1k")
            if os.path.isdir(extracted):
                for item in os.listdir(extracted):
                    src = os.path.join(extracted, item)
                    dst = os.path.join(dest_dir, item)
                    if os.path.exists(dst):
                        shutil.rmtree(dst)
                    shutil.move(src, dst)
            else:
                raise FileNotFoundError(f"Expected vtab-1k/ directory in zip, found: {os.listdir(tmp)}")

        # Create per-task tar.gz archives for scratch-copy pipeline
        logger.info("Creating per-task tar.gz archives...")
        for item in sorted(os.listdir(dest_dir)):
            item_path = os.path.join(dest_dir, item)
            if not os.path.isdir(item_path):
                continue
            tgz_path = item_path + ".tar.gz"
            if os.path.exists(tgz_path):
                continue
            with tarfile.open(tgz_path, "w:gz") as tar:
                tar.add(item_path, arcname=item)

        logger.info(f"VTAB-1k data extracted to {dest_dir}")


def _find_local_scratch():
    """Find a node-local scratch directory for the current job."""
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR")
    if slurm_tmpdir and os.path.isdir(slurm_tmpdir):
        return slurm_tmpdir
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir and tmpdir != "/tmp" and os.path.isdir(tmpdir):
        return tmpdir
    return None


def _get_local_rank():
    """Return the local rank within this node, or None if unavailable."""
    for var in ("SLURM_LOCALID", "LOCAL_RANK"):
        val = os.environ.get(var)
        if val is not None:
            return int(val)
    return None


def _copy_vtab_task_to_scratch(vtab_data_path, folder_name):
    """Copy a single VTAB task to node-local scratch from a per-task tar.gz.

    Looks for ``{vtab_data_path}/{folder_name}.tar.gz``.
    Rank 0 extracts the archive; other ranks wait for a signal file.

    Args:
        vtab_data_path: Network path to the vtab-1k/ directory.
        folder_name: Task folder name (e.g. ``"resisc45"``).

    Returns:
        Local scratch path to the extracted task directory,
        or ``None`` if copy is not possible (no scratch, no tar.gz, etc.).
    """
    local_scratch = _find_local_scratch()
    if local_scratch is None:
        return None

    tar_path = os.path.join(vtab_data_path, folder_name + ".tar.gz")
    if not os.path.isfile(tar_path):
        logger.info(f"No tar.gz archive at {tar_path}, reading from network path")
        return None

    target_dir = os.path.join(local_scratch, "vtab-1k", folder_name)
    signal_path = os.path.join(local_scratch, "vtab-1k", folder_name + ".done")
    local_rank = _get_local_rank()

    if os.path.exists(signal_path):
        logger.info(f"VTAB {folder_name} already on local scratch: {target_dir}")
        return target_dir

    if local_rank == 0 or local_rank is None:
        # Check disk space before extracting.
        # Estimate extracted size as 2x compressed size (JPEGs barely compress)
        # to avoid reading the entire tar.gz over the network to sum member sizes.
        import shutil

        compressed_size = os.path.getsize(tar_path)
        needed = compressed_size * 2
        free = shutil.disk_usage(local_scratch).free
        if free < needed:
            logger.warning(
                f"Not enough space on {local_scratch} to extract VTAB {folder_name} "
                f"({free / 1e6:.0f} MB free, {needed / 1e6:.0f} MB estimated needed)"
            )
            return None

        t0 = time.time()
        extract_dir = os.path.join(local_scratch, "vtab-1k")
        os.makedirs(extract_dir, exist_ok=True)
        logger.info(f"Extracting {tar_path} to {extract_dir} ...")
        subprocess.run(["tar", "xzf", tar_path, "-C", extract_dir], check=True)
        with open(signal_path, "w") as f:
            f.write("done\n")
        logger.info(f"VTAB {folder_name} extracted to scratch in {time.time() - t0:.1f}s")
    else:
        logger.info(f"Rank {local_rank}: waiting for rank 0 to extract VTAB {folder_name} ...")
        while not os.path.exists(signal_path):
            time.sleep(1)
        logger.info(f"Rank {local_rank}: VTAB {folder_name} ready on scratch")

    return target_dir


def _load_vtab_local(task_name, task_dir, transform):
    """Load a VTAB task from canonical preprocessed split files."""
    task = VTAB_TASKS[task_name]
    num_classes = task["num_classes"]

    train_dataset = VTABLocalDataset(task_dir, "train800.txt", transform)
    val_dataset = VTABLocalDataset(task_dir, "val200.txt", transform)
    test_dataset = VTABLocalDataset(task_dir, "test.txt", transform)

    logger.info(f"  Loaded from local: Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
    return train_dataset, val_dataset, test_dataset, num_classes


def load_vtab_task(task_name, transform, vtab_data_path, copy_data=None):
    """
    Load a VTAB task from the canonical preprocessed splits.

    Uses the NOAH/RepAdapter preprocessed VTAB-1k data with fixed
    train800/val200/test splits. If the data is not found locally,
    attempts to auto-download it via gdown.

    When ``copy_data`` is enabled (auto-detected from SLURM_TMPDIR by default),
    extracts a per-task tar.gz to node-local scratch for reliable I/O.
    The tar.gz archives are created automatically during download.

    Args:
        task_name: Name of the VTAB task (key in VTAB_TASKS)
        transform: Image transform to apply
        vtab_data_path: Path to the vtab-1k/ directory with preprocessed data
        copy_data: Whether to copy data to local scratch. None = auto-detect.

    Returns:
        (train_dataset, val_dataset, test_dataset, num_classes)
    """
    if task_name not in VTAB_TASKS:
        raise ValueError(f"Unknown VTAB task: {task_name}. Available: {list(VTAB_TASKS.keys())}")

    logger.info(f"Loading VTAB task: {task_name}")

    vtab_data_path = os.path.expanduser(vtab_data_path)

    # Ensure canonical data exists on network path
    folder_name = VTAB_FOLDER_NAMES[task_name]
    task_dir = os.path.join(vtab_data_path, folder_name)

    if not os.path.isfile(os.path.join(task_dir, "train800.txt")):
        download_vtab1k(vtab_data_path)

    if not os.path.isfile(os.path.join(task_dir, "train800.txt")):
        raise FileNotFoundError(
            f"VTAB-1k canonical data not found at {task_dir}/train800.txt after download attempt. "
            f"Download manually: pip install gdown && gdown {VTAB_1K_GDRIVE_ID} && "
            f"unzip vtab-1k.zip -d {os.path.dirname(vtab_data_path)}"
        )

    # Try to copy to local scratch for reliable I/O
    if copy_data is None:
        copy_data = os.environ.get("SLURM_TMPDIR") is not None
    if copy_data:
        scratch_task_dir = _copy_vtab_task_to_scratch(vtab_data_path, folder_name)
        if scratch_task_dir is not None:
            logger.info(f"  Using local scratch data from {scratch_task_dir}")
            return _load_vtab_local(task_name, scratch_task_dir, transform)

    logger.info(f"  Using canonical preprocessed data from {task_dir}")
    return _load_vtab_local(task_name, task_dir, transform)
