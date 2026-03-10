#!/usr/bin/env python
"""Create per-split tar.gz archives for the COCO-Stuff 164k dataset.

Creates {root}/train2017.tar.gz and {root}/val2017.tar.gz from the extracted
images/ and annotations/ directories. These archives enable efficient copy to
node-local scratch on SLURM clusters.

Usage:
    python scripts/create_cocostuff_tar.py [COCOSTUFF_ROOT]

Default COCOSTUFF_ROOT is ~/datasets/cocostuff.
"""

import argparse
import logging
import os
import sys
import tarfile
import time

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def create_tar(root_path, split_name):
    """Create a tar.gz archive for one split (train2017 or val2017)."""
    tgz_path = os.path.join(root_path, f"{split_name}.tar.gz")
    if os.path.exists(tgz_path):
        logger.info(f"{tgz_path} already exists, skipping.")
        return

    img_dir = os.path.join(root_path, "images", split_name)
    ann_dir = os.path.join(root_path, "annotations", split_name)

    if not os.path.isdir(img_dir):
        logger.error(f"Images directory not found: {img_dir}")
        return
    if not os.path.isdir(ann_dir):
        logger.error(f"Annotations directory not found: {ann_dir}")
        return

    logger.info(f"Creating {tgz_path} ...")
    t0 = time.time()
    with tarfile.open(tgz_path, "w:gz") as tar:
        tar.add(img_dir, arcname=os.path.join("images", split_name))
        tar.add(ann_dir, arcname=os.path.join("annotations", split_name))

    size_gb = os.path.getsize(tgz_path) / 1e9
    logger.info(f"Created {tgz_path} ({size_gb:.1f} GB) in {time.time() - t0:.1f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "root",
        nargs="?",
        default=os.path.join(os.path.expanduser("~"), "datasets", "cocostuff"),
        help="Path to COCO-Stuff root directory (default: ~/datasets/cocostuff)",
    )
    args = parser.parse_args()
    root_path = os.path.expanduser(args.root)

    if not os.path.isdir(root_path):
        logger.error(f"Root directory not found: {root_path}")
        sys.exit(1)

    for split_name in ("train2017", "val2017"):
        create_tar(root_path, split_name)


if __name__ == "__main__":
    main()
