#!/usr/bin/env python
"""Oracle ceiling for semantic-segmentation probes that predict on a coarse grid.

For each output grid (14x14 = one prediction per 16px patch at 224px, 28x28, 56x56, ...) this computes the best
IoU a head could reach if its coarse-grid output were *perfect*, under the same evaluation protocol as
``evals/semantic_segmentation_finetune`` (val images resized to short side ``--resolution``, centre-cropped, IoU over
labelled pixels, ``iou_excl0`` = sum of per-class IoU over classes 1.. divided by num_classes, as logged).

Two oracles per grid:
  * ``nearest``  -- the majority label of each block, replicated over the block (a hard per-block prediction).
  * ``bilinear`` -- the block's class histogram (area-averaged one-hot over labelled pixels), bilinearly upsampled to
                    full resolution, then argmax.  This mirrors the probes, which upsample coarse logits bilinearly.

The gap between grids bounds how much a finer output (sf > 1) can help at this evaluation resolution.

Usage: python scripts/semseg_oracle_ceiling.py --dataset ADE20K Cityscapes [--resolution 224]
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

IGNORE = 255


class _LabelsOnly:
    """Val labels with the probes' deterministic val transform, without albumentations/cv2.

    Reproduces ``A.SmallestMaxSize(resolution)`` + ``A.CenterCrop(resolution)`` on the mask (albumentations resizes
    masks with nearest-neighbour) and the per-dataset label remapping, so the oracle needs only ``datasets`` + PIL.
    This avoids importing cv2, whose pip wheel fails to load against the CVMFS MKL on some nodes.
    """

    def __init__(self, hf_name, label_key, remap, resolution):
        from datasets import load_dataset

        self.ds = load_dataset(hf_name, split="validation", trust_remote_code=True)
        self.label_key, self.remap, self.R = label_key, remap, resolution

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        import numpy as np
        from PIL import Image

        m = np.array(self.ds[i][self.label_key])
        if m.ndim == 3:
            m = m[:, :, 0]
        m = self.remap(m)
        h, w = m.shape
        scale = self.R / min(h, w)
        nh, nw = max(self.R, int(round(h * scale))), max(self.R, int(round(w * scale)))
        m = np.array(Image.fromarray(m).resize((nw, nh), Image.NEAREST))
        y0, x0 = (nh - self.R) // 2, (nw - self.R) // 2
        return None, torch.from_numpy(m[y0 : y0 + self.R, x0 : x0 + self.R].astype("int64"))


def _ade_remap(m):
    # dankyr/ade20k: 0 = background (ignored), 1..150 = classes -> 255 / 0..149 (as in ade20k.py)
    out = m.astype("int64") - 1
    out[m == 0] = IGNORE
    return out.astype("uint8")


def make_dataset(name, resolution):
    if name.lower() == "ade20k":
        return _LabelsOnly("dankyr/ade20k", "label", _ade_remap, resolution), 150
    if name.lower() == "cityscapes":
        return _LabelsOnly("Chris1/cityscapes", "semantic_segmentation", _cityscapes_lut(), resolution), 19
    raise ValueError(name)


def _cityscapes_lut():
    """The id -> trainId LUT from cityscapes.py, read from its source so cv2/albumentations are never imported."""
    import ast

    import numpy as np

    src = open(
        os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "evals", "semantic_segmentation_finetune", "cityscapes.py"
        )
    ).read()
    tree = ast.parse(src)
    mapping = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CITYSCAPES_LABEL_TO_TRAIN"
    )
    lut = np.full(256, IGNORE, dtype=np.uint8)
    for src_id, dst in mapping.items():
        if 0 <= src_id < 256:
            lut[src_id] = dst
    return lambda m: lut[m]


def accumulate(pred, label, n_cls, inter, union):
    valid = label != IGNORE
    p, t = pred[valid], label[valid]
    inter += torch.bincount(t[p == t], minlength=n_cls).double()
    area_p = torch.bincount(p, minlength=n_cls).double()
    area_t = torch.bincount(t, minlength=n_cls).double()
    union += area_p + area_t - torch.bincount(t[p == t], minlength=n_cls).double()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", nargs="+", default=["ADE20K", "Cityscapes"])
    ap.add_argument("--resolution", type=int, default=224)
    ap.add_argument("--strides", type=int, nargs="+", default=[16, 8, 4, 2, 1])
    ap.add_argument("--limit", type=int, default=0, help="only the first N val images (0 = all)")
    args = ap.parse_args()
    R = args.resolution
    for name in args.dataset:
        ds, n_cls = make_dataset(name, R)
        n = len(ds) if not args.limit else min(args.limit, len(ds))
        stats = {
            (s, m): (torch.zeros(n_cls, dtype=torch.float64), torch.zeros(n_cls, dtype=torch.float64))
            for s in args.strides
            for m in ("nearest", "bilinear")
        }
        for i in range(n):
            _, label = ds[i]
            label = label.long()
            assert label.shape == (R, R), label.shape
            valid = label != IGNORE
            onehot = F.one_hot(torch.where(valid, label, 0), n_cls).permute(2, 0, 1).float()  # C,H,W
            onehot *= valid.float()[None]
            for s in args.strides:
                hist = F.avg_pool2d(onehot[None], s)[0]  # C, R/s, R/s  (fraction of block per class)
                nearest = hist.argmax(0).repeat_interleave(s, 0).repeat_interleave(s, 1)
                up = F.interpolate(hist[None], size=(R, R), mode="bilinear", align_corners=False)[0]
                bil = up.argmax(0)
                accumulate(nearest, label, n_cls, *stats[(s, "nearest")])
                accumulate(bil, label, n_cls, *stats[(s, "bilinear")])
            if (i + 1) % 250 == 0:
                print(f"  {name}: {i + 1}/{n}", flush=True)
        print(f"\n{name}  (val n={n}, eval {R}x{R}; iou_excl0 as logged by the probes / plain mIoU)")
        print(f"  {'grid':>9} {'stride':>6} {'nearest':>17} {'bilinear':>17}")
        for s in args.strides:
            row = []
            for m in ("nearest", "bilinear"):
                inter, union = stats[(s, m)]
                iou = inter / union.clamp(min=1)
                row.append(f"{iou[1:].sum().item() / n_cls * 100:7.2f} / {iou.mean().item() * 100:6.2f}")
            print(f"  {R // s:>4}x{R // s:<4} {s:>6} {row[0]:>17} {row[1]:>17}")


if __name__ == "__main__":
    main()
