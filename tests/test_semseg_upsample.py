"""``segmentation.upsample_bilinear`` must match ``F.interpolate(mode="bilinear")`` in value and gradient."""

import pytest
import torch
import torch.nn.functional as F

from evals.semantic_segmentation_finetune.segmentation import upsample_bilinear


@pytest.mark.parametrize(
    "hw,size",
    [((14, 14), (224, 224)), ((7, 7), (224, 224)), ((16, 16), (224, 224)), ((37, 73), (512, 1024)), ((20, 9), (5, 30))],
)
def test_matches_interpolate(hw, size):
    torch.manual_seed(0)
    x = torch.randn(2, 5, *hw, dtype=torch.float64)
    ref = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    out = upsample_bilinear(x.float(), size)
    assert out.dtype == torch.float32 and out.shape == ref.shape
    torch.testing.assert_close(out.double(), ref, rtol=1e-5, atol=1e-5)

    g = torch.randn_like(ref)
    x1 = x.clone().float().requires_grad_()
    (F.interpolate(x1, size=size, mode="bilinear", align_corners=False) * g.float()).sum().backward()
    x2 = x.clone().float().requires_grad_()
    (upsample_bilinear(x2, size) * g.float()).sum().backward()
    torch.testing.assert_close(x2.grad, x1.grad, rtol=1e-4, atol=1e-4)


def test_bf16_input_under_autocast_gives_float32():
    x = torch.randn(1, 3, 14, 14).bfloat16()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = upsample_bilinear(x, (224, 224))
    assert out.dtype == torch.float32
