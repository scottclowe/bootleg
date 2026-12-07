"""Tests for the native-resolution soft-target loss of sub-patch (scale_factor > 1) segmentation heads."""

import pytest
import torch
import torch.nn.functional as F

from evals.semantic_segmentation_finetune.segmentation import (
    native_target_loss,
    soft_block_targets,
    soft_cross_entropy,
)

IGN = 255


def test_block_targets_are_area_fractions():
    # one 4x4 image, 2x2 grid: top-left cell is 3 x class 1 + 1 x class 0
    lab = torch.zeros(1, 4, 4, dtype=torch.long)
    lab[0, :2, :2] = torch.tensor([[1, 1], [1, 0]])
    probs, weight = soft_block_targets(lab, (2, 2), num_class=3, ignore_index=IGN)
    assert probs.shape == (1, 3, 2, 2) and weight.shape == (1, 2, 2)
    torch.testing.assert_close(probs[0, :, 0, 0], torch.tensor([0.25, 0.75, 0.0]))
    torch.testing.assert_close(probs[0, :, 1, 1], torch.tensor([1.0, 0.0, 0.0]))
    torch.testing.assert_close(weight, torch.ones(1, 2, 2))


def test_ignored_pixels_are_excluded_and_downweight_the_cell():
    lab = torch.full((1, 2, 2), IGN, dtype=torch.long)
    lab[0, 0, 0] = 2  # one labelled pixel of four
    probs, weight = soft_block_targets(lab, (1, 1), num_class=3, ignore_index=IGN)
    torch.testing.assert_close(probs[0, :, 0, 0], torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(weight, torch.tensor([[[0.25]]]))
    all_ignored = torch.full((1, 2, 2), IGN, dtype=torch.long)
    p, w = soft_block_targets(all_ignored, (1, 1), num_class=3, ignore_index=IGN)
    assert w.item() == 0 and torch.isfinite(p).all()


def test_soft_ce_equals_hard_ce_for_one_hot_targets():
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 3, 3)
    lab = torch.randint(0, 5, (2, 3, 3))
    probs, weight = soft_block_targets(lab, (3, 3), num_class=5)  # 1-pixel cells -> one-hot
    torch.testing.assert_close(soft_cross_entropy(logits, probs, weight), F.cross_entropy(logits, lab))


def test_soft_ce_matches_hard_ce_with_ignore_index():
    torch.manual_seed(1)
    logits = torch.randn(2, 4, 6, 6)
    lab = torch.randint(0, 4, (2, 6, 6))
    lab[0, :2] = IGN
    probs, weight = soft_block_targets(lab, (6, 6), num_class=4, ignore_index=IGN)
    expected = F.cross_entropy(logits, lab, ignore_index=IGN)
    torch.testing.assert_close(soft_cross_entropy(logits, probs, weight), expected)


@pytest.mark.parametrize("sf", [1, 2, 4])
def test_coarse_targets_repeat_the_patch_distribution(sf):
    torch.manual_seed(2)
    patch, n_cls = 16, 6
    lab = torch.randint(0, n_cls, (2, 32, 48))
    lab[:, :5, :7] = IGN
    gh, gw = 32 // patch * sf, 48 // patch * sf
    logits = torch.randn(2, n_cls, gh, gw)
    # reference: patch-level distribution repeated over each patch's sf x sf cells
    pp, pw_ = soft_block_targets(lab, (2, 3), n_cls)
    ref = soft_cross_entropy(
        logits,
        pp.repeat_interleave(sf, 2).repeat_interleave(sf, 3),
        pw_.repeat_interleave(sf, 1).repeat_interleave(sf, 2),
    )
    torch.testing.assert_close(native_target_loss(logits, lab, "coarse", patch, n_cls), ref)


def test_native_and_coarse_coincide_at_sf1_and_differ_at_sf4():
    torch.manual_seed(3)
    lab = torch.randint(0, 5, (1, 32, 32))
    l1 = torch.randn(1, 5, 2, 2)
    torch.testing.assert_close(
        native_target_loss(l1, lab, "native", 16, 5), native_target_loss(l1, lab, "coarse", 16, 5)
    )
    l4 = torch.randn(1, 5, 8, 8)
    assert not torch.allclose(
        native_target_loss(l4, lab, "native", 16, 5), native_target_loss(l4, lab, "coarse", 16, 5)
    )


def test_native_target_at_pixel_resolution_is_hard_ce():
    torch.manual_seed(4)
    lab = torch.randint(0, 3, (1, 16, 16))
    logits = torch.randn(1, 3, 16, 16)  # sf = patch size: one output per pixel
    torch.testing.assert_close(native_target_loss(logits, lab, "native", 16, 3), F.cross_entropy(logits, lab))


def test_unknown_mode_raises():
    with pytest.raises(ValueError):
        native_target_loss(torch.randn(1, 2, 2, 2), torch.zeros(1, 32, 32, dtype=torch.long), "full", 16, 2)
