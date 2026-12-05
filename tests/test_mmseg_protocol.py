"""The mmseg-style semseg protocol (``evals/semantic_segmentation_finetune/mmseg_protocol.py``).

Reference implementations here are verbatim ports of mmsegmentation @ 50546da85c96c6bb2cf386f179215ab54f82a3e3
(``EncoderDecoder.slide_inference``, ``RandomCrop.crop_bbox``) and mmcv's ``rescale_size``.
"""

import math

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

pytest.importorskip("albumentations")

from evals.semantic_segmentation_finetune import mmseg_protocol as mp  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# Reference ports
# ---------------------------------------------------------------------------------------------------------------------


def _mmcv_rescale_size(old_size, scale):  # mmcv.image.geometric.rescale_size, scale given as a (long, short) tuple
    w, h = old_size
    max_long_edge, max_short_edge = max(scale), min(scale)
    scale_factor = min(max_long_edge / max(h, w), max_short_edge / min(h, w))
    return int(w * float(scale_factor) + 0.5), int(h * float(scale_factor) + 0.5)


def _mmseg_slide_inference(inputs, encode_decode, out_channels, crop, stride):  # EncoderDecoder.slide_inference
    h_stride, w_stride = stride, stride
    h_crop, w_crop = crop, crop
    batch_size, _, h_img, w_img = inputs.size()
    h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
    w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1
    preds = inputs.new_zeros((batch_size, out_channels, h_img, w_img))
    count_mat = inputs.new_zeros((batch_size, 1, h_img, w_img))
    for h_idx in range(h_grids):
        for w_idx in range(w_grids):
            y1 = h_idx * h_stride
            x1 = w_idx * w_stride
            y2 = min(y1 + h_crop, h_img)
            x2 = min(x1 + w_crop, w_img)
            y1 = max(y2 - h_crop, 0)
            x1 = max(x2 - w_crop, 0)
            crop_img = inputs[:, :, y1:y2, x1:x2]
            crop_seg_logit = encode_decode(crop_img)
            preds += F.pad(crop_seg_logit, (int(x1), int(preds.shape[3] - x2), int(y1), int(preds.shape[2] - y2)))
            count_mat[:, :, y1:y2, x1:x2] += 1
    assert (count_mat == 0).sum() == 0
    return preds / count_mat


# ---------------------------------------------------------------------------------------------------------------------
# Resizing
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hw,scale",
    [
        ((512, 683), (2048, 512)),
        ((1024, 2048), (2048, 1024)),
        ((480, 640), (2048, 512)),
        ((300, 2000), (2048, 512)),
        ((132, 512), (896, 224)),
        ((1024, 2048), (1792, 448)),
        ((777, 333), (2048, 512)),
    ],
)
def test_rescale_size_matches_mmcv(hw, scale):
    h, w = hw
    new_w, new_h = _mmcv_rescale_size((w, h), scale)
    assert mp.rescale_size(h, w, scale) == (new_h, new_w)


def test_log_uniform_scale_is_symmetric_and_bounded():
    rng = np.random.default_rng(0)
    r = np.array([mp.sample_scale_ratio(rng, (0.5, 2.0), "log") for _ in range(20000)])
    assert r.min() >= 0.5 and r.max() <= 2.0
    assert abs(np.median(r) - 1.0) < 0.03  # mmseg's uniform draw has median 1.25
    assert abs(np.mean(r < 1.0) - 0.5) < 0.02
    u = np.array([mp.sample_scale_ratio(rng, (0.5, 2.0), "uniform") for _ in range(20000)])
    assert abs(np.median(u) - 1.25) < 0.03


def test_train_transform_single_resize_crop_and_pad():
    np.random.seed(0)
    t = mp.MMSegTrainTransform(crop=224, eval_scale=(896, 224), cat_max_ratio=0.75, photometric=())
    img = np.random.randint(0, 255, (512, 683, 3), np.uint8)
    mask = np.random.randint(0, 150, (512, 683), np.uint8)
    for _ in range(20):
        out = t(image=img, mask=mask)
        assert tuple(out["image"].shape) == (3, 224, 224)
        assert tuple(out["mask"].shape) == (224, 224)
        assert set(np.unique(out["mask"].numpy())) <= set(range(150)) | {255}  # nearest-neighbour labels
    # A small image (smaller than the crop even at r=2) is padded at the bottom/right with the ignore index.
    tiny = mp.MMSegTrainTransform(crop=224, eval_scale=(64, 32), photometric=(), hflip_prob=0.0)
    out = tiny(image=np.full((40, 40, 3), 128, np.uint8), mask=np.zeros((40, 40), np.uint8))
    m = out["mask"].numpy()
    assert (m[:20, :20] == 0).all() and (m[-1, :] == 255).all() and (m[:, -1] == 255).all()
    assert torch.allclose(out["image"][:, -1, -1], torch.zeros(3), atol=0.02)  # mean colour -> ~0 after normalising


def test_cat_max_ratio_redraws_like_mmseg():
    mask = np.zeros((400, 400), np.uint8)
    mask[:, 350:] = 1  # one dominant class; only crops touching the right edge mix classes
    ours, single = [], []
    for seed in range(300):
        y1, y2, x1, x2 = mp.random_crop_bbox(mask, 100, np.random.default_rng(seed), cat_max_ratio=0.75)
        ours.append(len(np.unique(mask[y1:y2, x1:x2])) > 1)
        y1, y2, x1, x2 = mp.random_crop_bbox(mask, 100, np.random.default_rng(seed), cat_max_ratio=1.0)
        single.append(len(np.unique(mask[y1:y2, x1:x2])) > 1)
    assert np.mean(ours) > np.mean(single) + 0.3


def test_val_transform_keeps_label_resolution():
    t = mp.MMSegValTransform((2048, 512))
    img = np.random.randint(0, 255, (480, 640, 3), np.uint8)
    mask = np.random.randint(0, 171, (480, 640), np.uint8)
    out = t(image=img, mask=mask)
    assert tuple(out["image"].shape) == (3, 512, 683)
    assert torch.equal(out["mask"], torch.from_numpy(mask))


# ---------------------------------------------------------------------------------------------------------------------
# Sliding windows
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("hw", [(512, 683), (224, 224), (224, 300), (1024, 2048), (300, 224), (512, 2048)])
def test_slide_inference_matches_mmseg(hw):
    torch.manual_seed(0)
    num_classes, crop, stride = 5, 224, 149
    conv = nn.Conv2d(3, num_classes, 16, stride=16)

    def encode_decode(x):  # a non-trivial, position-dependent per-window function
        y = conv(x)
        y = y + y.mean(dim=(2, 3), keepdim=True)
        return F.interpolate(y, size=x.shape[-2:], mode="bilinear")

    img = torch.randn(1, 3, *hw)
    ref = _mmseg_slide_inference(img, encode_decode, num_classes, crop, stride)
    with torch.no_grad():
        ours = mp.slide_inference(img, lambda c: [encode_decode(c)], num_classes, crop, stride, max_windows_per_batch=3)
    torch.testing.assert_close(ours[0], ref, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------------------------------------------------
# End to end: run_slide_val vs an independent per-image reference
# ---------------------------------------------------------------------------------------------------------------------


class _TinyEncoder(nn.Module):
    patch_size = 16
    embed_dim = 8

    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, self.embed_dim, 16, stride=16)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)  # (B, N, D), no prefix tokens


class _ListDataset(torch.utils.data.Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def test_run_slide_val_end_to_end():
    from evals.semantic_segmentation_finetune.eval import run_slide_val
    from evals.semantic_segmentation_finetune.segmentation import LinearSegmentationHead

    torch.manual_seed(0)
    num_class, crop, stride = 6, 64, 43
    enc = _TinyEncoder().eval()
    heads = [LinearSegmentationHead(num_class, 16, 8, num_prefix=0), LinearSegmentationHead(num_class, 16, 8, 0, 2)]
    items = []
    for h, w, H0, W0 in [(64, 96, 100, 150), (80, 64, 90, 72), (64, 64, 64, 64)]:
        label = torch.randint(0, num_class, (H0, W0))
        label[:5] = 255
        items.append((torch.randn(3, h, w), label))
    loader = torch.utils.data.DataLoader(_ListDataset(items), batch_size=1)

    pixacc, best_iou, _ = run_slide_val(
        "cpu", enc, heads, loader, None, num_class=num_class, slide_cfg={"crop": crop, "stride": stride}
    )

    # independent reference: mmseg's loop per head, then IoU over the dataset
    inter = torch.zeros(len(heads), num_class)
    union = torch.zeros(len(heads), num_class)
    with torch.no_grad():
        for img, label in items:
            for i, head in enumerate(heads):

                def encode_decode(x, head=head):
                    out = head(enc(x), x.shape[-2:])
                    return F.interpolate(out, size=x.shape[-2:], mode="bilinear")

                logits = _mmseg_slide_inference(img[None], encode_decode, num_class, crop, stride)
                pred = F.interpolate(logits, size=label.shape, mode="bilinear", align_corners=False).argmax(1)[0]
                v = label != 255
                for c in range(num_class):
                    p, t = pred[v] == c, label[v] == c
                    inter[i, c] += (p & t).sum()
                    union[i, c] += (p | t).sum()
    ref_iou = (inter / union.clamp(min=1)).mean(dim=1) * 100
    assert best_iou == pytest.approx(float(ref_iou.max()), abs=1e-4)
    assert 0 <= pixacc <= 100 and not math.isnan(pixacc)
