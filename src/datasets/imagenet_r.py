"""
ImageNet-R dataset variants with different label types.

ImageNet-R (Rendition) contains ~30k images across 200 ImageNet classes rendered
in various artistic styles. Filenames encode the rendition type, e.g.:
    ``n01443537/art_001.jpg`` -> class="n01443537", rendition="art"

This module provides:
- ``ImageNetRRendition``: Labels are rendition type indices (art, cartoon, etc.)
- ``ImageNetRJoint``: Labels are joint (class, rendition) pair indices
"""

import os
from logging import getLogger

import torchvision

logger = getLogger()


def parse_rendition_type(filename):
    """
    Extract rendition type from an ImageNet-R filename.

    Parameters
    ----------
    filename : str
        Filename (not full path), e.g. "cartoon_002.jpg".

    Returns
    -------
    str
        Rendition type string, e.g. "cartoon".
    """
    name_no_ext = os.path.splitext(filename)[0]
    # Split on last underscore: "cartoon_002" -> ("cartoon", "002")
    parts = name_no_ext.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[0]
    # Fallback: extract leading alphabetic prefix
    prefix = ""
    for ch in name_no_ext:
        if ch.isalpha() or ch == "_":
            prefix += ch
        else:
            break
    return prefix.rstrip("_") if prefix else "other"


class ImageNetRRendition(torchvision.datasets.ImageFolder):
    """
    ImageNet-R with rendition type labels.

    Instead of returning the object class index, ``__getitem__`` returns
    the rendition type index (e.g. art=0, cartoon=1, ...).

    Attributes
    ----------
    rendition_types : list of str
        Sorted list of unique rendition type strings.
    num_rendition_types : int
        Number of unique rendition types.
    rendition_labels : list of int
        Rendition type index for each sample (aligned with ``self.samples``).
    """

    def __init__(self, root, **kwargs):
        super().__init__(root, **kwargs)
        self._build_rendition_labels()

    def _build_rendition_labels(self):
        rendition_strings = [parse_rendition_type(os.path.basename(s[0])) for s in self.samples]
        self.rendition_types = sorted(set(rendition_strings))
        self.num_rendition_types = len(self.rendition_types)
        rendition_to_idx = {r: i for i, r in enumerate(self.rendition_types)}
        self.rendition_labels = [rendition_to_idx[r] for r in rendition_strings]
        logger.info(f"ImageNetRRendition: {self.num_rendition_types} rendition types, " f"{len(self.samples)} samples")

    def __getitem__(self, index):
        path, _ = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, self.rendition_labels[index]


class ImageNetRJoint(torchvision.datasets.ImageFolder):
    """
    ImageNet-R with joint (class, rendition) labels.

    Each unique (class_idx, rendition_idx) pair is encoded as a single integer
    label. ``__getitem__`` returns this joint label.

    Attributes
    ----------
    rendition_types : list of str
        Sorted list of unique rendition type strings.
    num_joint_classes : int
        Number of unique (class, rendition) combinations.
    joint_labels : list of int
        Joint label index for each sample.
    """

    def __init__(self, root, **kwargs):
        super().__init__(root, **kwargs)
        self._build_joint_labels()

    def _build_joint_labels(self):
        rendition_strings = [parse_rendition_type(os.path.basename(s[0])) for s in self.samples]
        self.rendition_types = sorted(set(rendition_strings))
        rendition_to_idx = {r: i for i, r in enumerate(self.rendition_types)}

        joint_pairs = [(s[1], rendition_to_idx[r]) for s, r in zip(self.samples, rendition_strings)]
        unique_joints = sorted(set(joint_pairs))
        joint_to_idx = {j: i for i, j in enumerate(unique_joints)}

        self.num_joint_classes = len(unique_joints)
        self.joint_labels = [joint_to_idx[j] for j in joint_pairs]
        logger.info(
            f"ImageNetRJoint: {self.num_joint_classes} joint classes "
            f"({len(self.classes)} object classes x {len(self.rendition_types)} renditions), "
            f"{len(self.samples)} samples"
        )

    def __getitem__(self, index):
        path, _ = self.samples[index]
        sample = self.loader(path)
        if self.transform is not None:
            sample = self.transform(sample)
        return sample, self.joint_labels[index]
