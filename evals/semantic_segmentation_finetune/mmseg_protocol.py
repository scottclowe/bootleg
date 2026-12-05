"""mmsegmentation-style data protocol for the semantic-segmentation evals (``data.protocol: mmseg``).

Follows mmsegmentation's standard dataset configs (``configs/_base_/datasets/{ade20k,cityscapes,coco-stuff164k}.py``)
and ``EncoderDecoder.slide_inference``, pinned at mmsegmentation commit ``50546da85c96c6bb2cf386f179215ab54f82a3e3``:

* **Train**: ONE keep-ratio resize from the native image to ``eval_scale x r`` (``RandomResize``), then a random
  ``crop x crop`` crop that re-draws up to 10 times while one class covers >= ``cat_max_ratio`` of the labelled pixels
  (``RandomCrop``), a horizontal flip, the repo's own photometric augmentations, and padding to the crop size at the
  bottom/right (mmseg's data preprocessor; image padded with the mean, labels with the ignore index).
  **Deliberate deviation:** ``r`` is drawn log-uniformly from ``scale_range`` (as likely to halve as to double),
  where mmseg draws it uniformly (median 1.25). ``scale_sampling: uniform`` restores mmseg's behaviour.
* **Eval**: keep-ratio resize of the image to ``eval_scale`` (``Resize``); the label stays at its ORIGINAL resolution.
  Sliding ``crop x crop`` windows with ``stride`` (mmseg's ``slide`` mode) are averaged, the logits are bilinearly
  resized to the original label size, and IoU is computed there.

``eval_scale`` is mmseg's ``(long_max, short)`` pair: an image is scaled by
``min(long_max / long_side, short / short_side)``,
so the short side becomes ``short`` unless that would make the long side exceed ``long_max``.
"""

import math

import albumentations as A
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def rescale_size(h, w, scale):
    """New (h, w) for a keep-ratio rescale into ``scale = (long_max, short_max)``, as ``mmcv.imrescale``."""
    long_max, short_max = max(scale), min(scale)
    factor = min(long_max / max(h, w), short_max / min(h, w))
    return int(h * factor + 0.5), int(w * factor + 0.5)


def _resize(image, mask, new_h, new_w):
    image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)  # mmseg: bilinear image
    if mask is not None:
        mask = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)  # nearest labels
    return image, mask


def sample_scale_ratio(rng, scale_range=(0.5, 2.0), sampling="log"):
    lo, hi = scale_range
    if sampling == "log":
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    if sampling == "uniform":  # mmseg RandomResize._random_sample_ratio
        return float(rng.uniform(lo, hi))
    raise ValueError(f"scale_sampling must be 'log' or 'uniform', got {sampling!r}")


def random_crop_bbox(mask, crop, rng, cat_max_ratio=0.75, ignore_index=255):
    """mmseg RandomCrop.crop_bbox: up to 10 re-draws while a single class dominates the crop's labelled pixels."""
    h, w = mask.shape[:2]

    def draw():
        y = int(rng.integers(0, max(h - crop, 0) + 1))
        x = int(rng.integers(0, max(w - crop, 0) + 1))
        return y, y + crop, x, x + crop

    bbox = draw()
    if cat_max_ratio < 1.0:
        for _ in range(10):
            y1, y2, x1, x2 = bbox
            labels, cnt = np.unique(mask[y1:y2, x1:x2], return_counts=True)
            cnt = cnt[labels != ignore_index]
            if len(cnt) > 1 and np.max(cnt) / np.sum(cnt) < cat_max_ratio:
                break
            bbox = draw()
    return bbox


class MMSegTrainTransform:
    """Callable with the albumentations interface: ``t(image=HxWx3 uint8, mask=HxW uint8) -> {"image", "mask"}``."""

    def __init__(
        self,
        crop,
        eval_scale,
        scale_range=(0.5, 2.0),
        scale_sampling="log",
        cat_max_ratio=0.75,
        hflip_prob=0.5,
        photometric=(),
        ignore_index=255,
    ):
        self.crop = int(crop)
        self.eval_scale = tuple(eval_scale)
        self.scale_range = tuple(scale_range)
        self.scale_sampling = scale_sampling
        self.cat_max_ratio = cat_max_ratio
        self.hflip_prob = hflip_prob
        self.ignore_index = ignore_index
        self.post = A.Compose(
            list(photometric)
            + [
                A.PadIfNeeded(
                    min_height=self.crop,
                    min_width=self.crop,
                    position="top_left",  # pad bottom/right, like mmseg's SegDataPreProcessor
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=[x * 255.0 for x in IMAGENET_MEAN],
                    fill_mask=ignore_index,
                ),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                ToTensorV2(),
            ]
        )

    def __call__(self, image, mask):
        # np.random is seeded per worker / epoch by the loaders' worker_init_fn
        rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
        r = sample_scale_ratio(rng, self.scale_range, self.scale_sampling)
        target = (self.eval_scale[0] * r, self.eval_scale[1] * r)
        new_h, new_w = rescale_size(*image.shape[:2], target)
        image, mask = _resize(image, mask, new_h, new_w)
        y1, y2, x1, x2 = random_crop_bbox(mask, self.crop, rng, self.cat_max_ratio, self.ignore_index)
        image, mask = image[y1:y2, x1:x2], mask[y1:y2, x1:x2]
        if rng.random() < self.hflip_prob:
            image, mask = image[:, ::-1], mask[:, ::-1]
        return self.post(image=np.ascontiguousarray(image), mask=np.ascontiguousarray(mask))


class MMSegValTransform:
    """Resize the image to ``eval_scale`` (keep ratio); keep the label at its original resolution."""

    def __init__(self, eval_scale):
        self.eval_scale = tuple(eval_scale)
        self.post = A.Compose([A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])

    def __call__(self, image, mask):
        new_h, new_w = rescale_size(*image.shape[:2], self.eval_scale)
        image, _ = _resize(image, None, new_h, new_w)
        return {"image": self.post(image=image)["image"], "mask": torch.from_numpy(np.ascontiguousarray(mask))}


def slide_windows(h_img, w_img, crop, stride):
    """Window boxes (y1, y2, x1, x2) exactly as mmseg's ``slide_inference``."""
    h_crop = w_crop = crop
    h_stride = w_stride = stride
    h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
    w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
    boxes = []
    for h_idx in range(h_grids):
        for w_idx in range(w_grids):
            y1, x1 = h_idx * h_stride, w_idx * w_stride
            y2, x2 = min(y1 + h_crop, h_img), min(x1 + w_crop, w_img)
            y1, x1 = max(y2 - h_crop, 0), max(x2 - w_crop, 0)
            boxes.append((y1, y2, x1, x2))
    return boxes


def slide_inference(img, logits_fn, num_classes, crop, stride, max_windows_per_batch=64):
    """Sliding-window seg logits for one image ``img`` (1, 3, H, W).

    ``logits_fn(crops)`` maps a (N, 3, h, w) batch of crops (all the same size) to a list (one per head) of
    (N, num_classes, h, w) logits at crop resolution. Windows are batched (results are identical to mmseg's
    one-at-a-time loop) and overlapping logits are averaged. Returns a list of (1, num_classes, H, W) tensors.

    A crop smaller than ``crop`` (an image side shorter than the window) is used as is, like mmseg ("the small patch
    will be used to decode without padding"); the caller's ``logits_fn`` must cope with that size.
    """
    _, _, h_img, w_img = img.shape
    boxes = slide_windows(h_img, w_img, crop, stride)
    preds, count = None, img.new_zeros((1, 1, h_img, w_img))
    for start in range(0, len(boxes), max_windows_per_batch):
        chunk = boxes[start : start + max_windows_per_batch]
        crops = torch.cat([img[:, :, y1:y2, x1:x2] for (y1, y2, x1, x2) in chunk], dim=0)
        outs = logits_fn(crops)
        if preds is None:
            preds = [img.new_zeros((1, num_classes, h_img, w_img), dtype=torch.float32) for _ in outs]
        for k, (y1, y2, x1, x2) in enumerate(chunk):
            for p, o in zip(preds, outs):
                p[:, :, y1:y2, x1:x2] += o[k : k + 1].float()
    for y1, y2, x1, x2 in boxes:
        count[:, :, y1:y2, x1:x2] += 1
    assert (count == 0).sum() == 0
    return [p / count for p in preds]


def resize_logits_to_label(logits, label_hw):
    """mmseg postprocess_result: bilinear resize (align_corners=False) of the seg logits to the original label size."""
    return F.interpolate(logits, size=tuple(label_hw), mode="bilinear", align_corners=False)


def photometric_transforms(
    brightness_shift,
    contrast_shift,
    saturation_shift,
    hue_shift,
    color_jitter_prob=0.0,
    grid_distort_prob=0.0,
    cutout_holes=(1, 1),
    cutout_prob=0.0,
    ignore_index=255,
):
    """The repo's existing post-crop augmentations (identical to the legacy ADE20K / Cityscapes / COCO-Stuff stacks)."""
    out = []
    if color_jitter_prob > 0:
        out.append(
            A.ColorJitter(
                brightness=brightness_shift,
                contrast=contrast_shift,
                saturation=saturation_shift,
                hue=hue_shift,
                p=color_jitter_prob,
            )
        )
    if grid_distort_prob > 0:
        out.append(A.GridDistortion(num_steps=5, interpolation=cv2.INTER_CUBIC, p=grid_distort_prob))
    if cutout_prob > 0:
        out.append(
            A.CoarseDropout(
                num_holes_range=cutout_holes,
                hole_height_range=(0.1, 0.2),
                hole_width_range=(0.1, 0.2),
                fill=[x * 255.0 for x in IMAGENET_MEAN],
                fill_mask=ignore_index,
                p=cutout_prob,
            )
        )
    return out


def build_transform(split, img_size, protocol_args, aug_args, ignore_index=255):
    """The mmseg-protocol transform for ``split`` ("train" or anything else = eval)."""
    eval_scale = protocol_args.get("eval_scale")
    if eval_scale is None or len(eval_scale) != 2:
        raise ValueError("data.protocol 'mmseg' needs data.eval_scale = [long_max, short], e.g. [2048, 512]")
    if split == "train":
        return MMSegTrainTransform(
            crop=img_size,
            eval_scale=eval_scale,
            scale_range=protocol_args.get("scale_range", (0.5, 2.0)),
            scale_sampling=protocol_args.get("scale_sampling", "log"),
            cat_max_ratio=protocol_args.get("cat_max_ratio", 0.75),
            hflip_prob=aug_args.get("hflip_prob", 0.5),
            photometric=photometric_transforms(
                aug_args.get("brightness_shift", 0.125),
                aug_args.get("contrast_shift", 0.5),
                aug_args.get("saturation_shift", 0.5),
                aug_args.get("hue_shift", 0.07),
                color_jitter_prob=aug_args.get("color_jitter_prob", 0.0),
                grid_distort_prob=aug_args.get("grid_distort_prob", 0.0),
                cutout_holes=aug_args.get("cutout_holes", (1, 1)),
                cutout_prob=aug_args.get("cutout_prob", 0.0),
                ignore_index=ignore_index,
            ),
            ignore_index=ignore_index,
        )
    return MMSegValTransform(eval_scale)
