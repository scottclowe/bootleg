"""``optimization.lr_base_bs`` scales the frozen semseg probe's LRs (it used to be silently ignored)."""

import pytest
import torch.nn as nn

pytest.importorskip("albumentations")

from evals.semantic_segmentation_frozen.eval import init_opt  # noqa: E402

KW = {"lr_start": 0.0, "lr_ref": 1e-3, "lr_final": 0.0, "wd_ref": 1e-4, "wd_final": 1e-4, "warmup": 1}


@pytest.mark.parametrize("lr_scale", [1.0, 64 / 1024])
def test_init_opt_scales_every_lr(lr_scale):
    opts, _, _, _ = init_opt(
        [nn.Linear(4, 2)], iterations_per_epoch=10, opt_kwargs=[KW], num_epochs=2, lr_scale=lr_scale
    )
    for pg in opts[0].param_groups:
        assert pg["mc_lr_ref"] == pytest.approx(1e-3 * lr_scale)
        assert pg["mc_lr_start"] == 0.0 and pg["mc_lr_final"] == 0.0


def test_default_is_unscaled():
    opts, _, _, _ = init_opt([nn.Linear(4, 2)], iterations_per_epoch=10, opt_kwargs=[KW], num_epochs=2)
    assert all(pg["mc_lr_ref"] == pytest.approx(1e-3) for pg in opts[0].param_groups)
