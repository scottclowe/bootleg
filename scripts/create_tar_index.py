#!/usr/bin/env python
"""Build a pickle index for an uncompressed tar file.

Supports two formats:

A. **Nested tar-of-tars** (original ImageNet distribution, e.g.
   ``ILSVRC2012_img_train.tar`` containing 1000 per-class ``.tar`` files)::

       python scripts/create_tar_index.py ILSVRC2012_img_train.tar

B. **Flat tar** with ``class_name/image.JPEG`` entries::

       python scripts/create_tar_index.py imagenet_train.tar

C. **Flat tar without class folders** (original ILSVRC2012 val tar)::

       python scripts/create_tar_index.py ILSVRC2012_img_val.tar

   Requires ``ILSVRC2012_devkit_t12.tar.gz`` in the same directory (or
   specify ``--devkit``).  Uses the devkit ground-truth labels to assign
   each image to its class.  Requires ``scipy``.

In both cases the output is a pickle index at ``<tar_path>.idx`` (or the path
given by ``-o``).  The index stores absolute byte offsets so that the
:class:`ImageFolderTar` dataset can ``seek()`` + ``read()`` each image in O(1).

Entries are sorted in the same order as ``torchvision.datasets.ImageFolder``
(sorted class directories, sorted filenames within each class) to guarantee
identical training trajectories.
"""

import argparse
import logging
import os
import sys

# Allow importing from project root
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.datasets.imagefolder_tar import build_tar_index  # noqa: E402


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(
        description="Build a pickle index for an uncompressed tar file.",
        epilog="The index is saved as <tar_path>.idx (pickle format).",
    )
    parser.add_argument("tar_path", help="Path to the uncompressed tar file")
    parser.add_argument("-o", "--output", help="Output index path (default: TAR_PATH.idx)")
    parser.add_argument(
        "--devkit",
        help="Path to ILSVRC2012_devkit_t12.tar.gz (for val tars without class folders; auto-detected if omitted)",
    )
    args = parser.parse_args()

    tar_path = os.path.expanduser(args.tar_path)
    if not os.path.exists(tar_path):
        print(f"Error: {tar_path} does not exist", file=sys.stderr)
        sys.exit(1)

    idx_path = args.output or (tar_path + ".idx")
    devkit_path = os.path.expanduser(args.devkit) if args.devkit else None
    build_tar_index(tar_path, idx_path, devkit_path=devkit_path)


if __name__ == "__main__":
    main()
