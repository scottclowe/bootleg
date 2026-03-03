#!/usr/bin/env python
"""Download, extract, and package iNaturalist-2021 as uncompressed tar files.

Creates ``train.tar`` and ``val.tar`` with ``class_dir/image.ext`` entries in
sorted order for use with :class:`ImageFolderTar`.

Usage::

    # Download, extract, and create tars in one step
    python scripts/create_inat21_tar.py ~/datasets/iNaturalist --download

    # Download only one split
    python scripts/create_inat21_tar.py ~/datasets/iNaturalist --download --split val

    # Create tars from already-extracted data (no download)
    python scripts/create_inat21_tar.py ~/datasets/iNaturalist

    # Skip index building (e.g. if building on a different machine)
    python scripts/create_inat21_tar.py ~/datasets/iNaturalist --no-index

    # Download and keep the compressed .tar.gz after extraction
    python scripts/create_inat21_tar.py ~/datasets/iNaturalist --download --keep-compressed

The resulting tars are uncompressed (``w:`` mode) so that
:class:`ImageFolderTar` can ``seek()`` + ``read()`` each image in O(1).
"""

import argparse
import logging
import os
import sys
import tarfile
import time

# Allow importing from project root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

logger = logging.getLogger(__name__)

# Mapping from our tar names to the original directory names
SPLITS = {
    "train": "2021_train",
    "val": "2021_valid",
}

# Download URLs and MD5 checksums from the iNaturalist competition
# (same as used by torchvision.datasets.INaturalist)
DOWNLOAD_URLS = {
    "train": (
        "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train.tar.gz",
        "e0526d53c7f7b2e3167b2b43bb2690ed",
    ),
    "val": (
        "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/val.tar.gz",
        "f6f6e0e242e3d4c9569ba56400938afc",
    ),
}

# The archives extract to these directory names (before renaming)
EXTRACTED_NAMES = {
    "train": "train",
    "val": "val",
}


def download_and_extract(root, split_name, keep_compressed=False):
    """Download and extract an iNaturalist-2021 split.

    Parameters
    ----------
    root : str
        Root directory (e.g. ``~/datasets/iNaturalist``).
    split_name : str
        ``"train"`` or ``"val"``.
    keep_compressed : bool
        If True, keep the ``.tar.gz`` after extraction.

    Returns
    -------
    str
        Path to the extracted directory (e.g. ``~/datasets/iNaturalist/2021_train``).
    """
    from torchvision.datasets.utils import download_url

    target_dir = os.path.join(root, SPLITS[split_name])
    if os.path.isdir(target_dir):
        logger.info(f"Already extracted: {target_dir}")
        return target_dir

    url, md5 = DOWNLOAD_URLS[split_name]
    filename = os.path.basename(url)
    archive_path = os.path.join(root, filename)

    # Download
    logger.info(f"Downloading {split_name} split from {url}")
    download_url(url, root, filename=filename, md5=md5)

    # Extract
    logger.info(f"Extracting {archive_path}")
    start = time.time()
    with tarfile.open(archive_path, "r:gz") as tf:
        tf.extractall(path=root)
    logger.info(f"Extraction complete ({(time.time() - start) / 60:.1f} min)")

    # Rename extracted directory to match torchvision convention
    # e.g. train/ -> 2021_train/, val/ -> 2021_valid/
    extracted_dir = os.path.join(root, EXTRACTED_NAMES[split_name])
    if os.path.isdir(extracted_dir) and not os.path.isdir(target_dir):
        os.rename(extracted_dir, target_dir)
        logger.info(f"Renamed {extracted_dir} -> {target_dir}")

    # Clean up compressed archive
    if not keep_compressed and os.path.exists(archive_path):
        os.remove(archive_path)
        logger.info(f"Removed {archive_path}")

    return target_dir


def create_tar(source_dir, tar_path):
    """Create an uncompressed tar from a directory of class subdirectories.

    Entries are added in sorted order (sorted class dirs, sorted filenames
    within each class) to match ``torchvision.datasets.ImageFolder`` ordering.

    Parameters
    ----------
    source_dir : str
        Path to the extracted split directory (e.g. ``~/datasets/iNaturalist/2021_train``).
    tar_path : str
        Output tar file path.
    """
    class_dirs = sorted(os.listdir(source_dir))
    class_dirs = [d for d in class_dirs if os.path.isdir(os.path.join(source_dir, d))]
    logger.info(f"Found {len(class_dirs)} classes in {source_dir}")

    n_images = 0
    start = time.time()
    with tarfile.open(tar_path, "w:") as tf:
        for i, class_name in enumerate(class_dirs):
            class_path = os.path.join(source_dir, class_name)
            filenames = sorted(os.listdir(class_path))
            for fname in filenames:
                fpath = os.path.join(class_path, fname)
                if not os.path.isfile(fpath):
                    continue
                arcname = f"{class_name}/{fname}"
                tf.add(fpath, arcname=arcname)
                n_images += 1

            if (i + 1) % 100 == 0:
                logger.info(f"  Processed {i + 1}/{len(class_dirs)} classes ({n_images} images)")

    elapsed = time.time() - start
    tar_size_gb = os.path.getsize(tar_path) / (1 << 30)
    logger.info(
        f"Created {tar_path}: {n_images} images, {len(class_dirs)} classes, "
        f"{tar_size_gb:.1f} GB, {elapsed / 60:.1f} min"
    )


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(
        description="Download, extract, and package iNaturalist-2021 as uncompressed tar files.",
    )
    parser.add_argument("root", help="Root directory for iNaturalist data (e.g. ~/datasets/iNaturalist)")
    parser.add_argument(
        "--split",
        choices=["train", "val"],
        default=None,
        help="Which split to process (default: both)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download and extract from AWS S3 before creating tars",
    )
    parser.add_argument(
        "--keep-compressed",
        action="store_true",
        help="Keep the downloaded .tar.gz after extraction (only with --download)",
    )
    parser.add_argument(
        "--no-index",
        action="store_true",
        help="Skip building the .idx index file after creating the tar",
    )
    args = parser.parse_args()

    root = os.path.expanduser(args.root)
    os.makedirs(root, exist_ok=True)

    splits = {args.split: SPLITS[args.split]} if args.split else SPLITS

    for split_name, src_dirname in splits.items():
        # Download and extract if requested
        if args.download:
            download_and_extract(root, split_name, keep_compressed=args.keep_compressed)

        source_dir = os.path.join(root, src_dirname)
        if not os.path.isdir(source_dir):
            logger.warning(f"Skipping {split_name}: {source_dir} does not exist")
            continue

        tar_path = os.path.join(root, f"{split_name}.tar")
        if os.path.exists(tar_path):
            logger.warning(f"Skipping {split_name}: {tar_path} already exists")
            continue

        logger.info(f"Creating {tar_path} from {source_dir}")
        create_tar(source_dir, tar_path)

        if not args.no_index:
            from src.datasets.imagefolder_tar import build_tar_index

            logger.info(f"Building index for {tar_path}")
            build_tar_index(tar_path)


if __name__ == "__main__":
    main()
