# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright (c) Scott C. Lowe.
#
# This file is derived from https://github.com/facebookresearch/ijepa
# and has been modified from the original.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

from logging import getLogger

import torch
import torchvision.transforms as transforms
from PIL import ImageFilter
from torchvision.transforms.functional import InterpolationMode

logger = getLogger()

_torch_interpolation_to_str = {
    InterpolationMode.NEAREST: "nearest",
    InterpolationMode.BILINEAR: "bilinear",
    InterpolationMode.BICUBIC: "bicubic",
    InterpolationMode.BOX: "box",
    InterpolationMode.HAMMING: "hamming",
    InterpolationMode.LANCZOS: "lanczos",
}
_str_to_torch_interpolation = {b: a for a, b in _torch_interpolation_to_str.items()}


def make_transforms(
    crop_size=224,
    crop_scale=(0.3, 1.0),
    color_jitter=1.0,
    horizontal_flip=False,
    color_distortion=False,
    gaussian_blur=False,
    normalization=((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    interpolation="bilinear",
):
    logger.info("making imagenet data transforms")

    def get_color_distortion(s=1.0):
        # s is the strength of color distortion.
        color_jitter = transforms.ColorJitter(0.8 * s, 0.8 * s, 0.8 * s, 0.2 * s)
        rnd_color_jitter = transforms.RandomApply([color_jitter], p=0.8)
        rnd_gray = transforms.RandomGrayscale(p=0.2)
        color_distort = transforms.Compose([rnd_color_jitter, rnd_gray])
        return color_distort

    transform_list = []
    torch_interpolation = _str_to_torch_interpolation[interpolation]
    transform_list += [transforms.RandomResizedCrop(crop_size, scale=crop_scale, interpolation=torch_interpolation)]
    if horizontal_flip:
        transform_list += [transforms.RandomHorizontalFlip()]
    if color_distortion:
        transform_list += [get_color_distortion(s=color_jitter)]
    if gaussian_blur:
        transform_list += [GaussianBlur(p=0.5)]
    transform_list += [transforms.ToTensor()]
    transform_list += [transforms.Normalize(normalization[0], normalization[1])]

    transform = transforms.Compose(transform_list)
    return transform


def make_galileo_transforms(
    crop_size=96,
    crop_scale=(0.3, 1.0),
    horizontal_flip=False,
    interpolation="bilinear",
):
    """Transforms for multi-channel tensor data (no PIL conversion)."""
    from torchvision.transforms import v2

    torch_interpolation = _str_to_torch_interpolation[interpolation]
    transform_list = []
    transform_list.append(v2.RandomResizedCrop(crop_size, scale=crop_scale, interpolation=torch_interpolation))
    if horizontal_flip:
        transform_list.append(v2.RandomHorizontalFlip())
    return v2.Compose(transform_list)


class GaussianBlur(object):
    def __init__(self, p=0.5, radius_min=0.1, radius_max=2.0):
        self.prob = p
        self.radius_min = radius_min
        self.radius_max = radius_max

    def __call__(self, img):
        if torch.bernoulli(torch.tensor(self.prob)) == 0:
            return img

        radius = self.radius_min + torch.rand(1) * (self.radius_max - self.radius_min)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))
