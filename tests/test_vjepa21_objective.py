"""
Tests for the V-JEPA 2.1 objective components (arXiv:2603.14482).

The dense predictive loss adds a context-token output head to the predictor and weights each context
token by 1/sqrt(d_min), its distance to the nearest predicted token. The deep self-supervision fuses
several encoder layers into the predictor through per-level LayerNorms and an MLP. The references
here are transcribed from upstream ``facebookresearch/vjepa2`` at commit
``204698b45b3712590f06245fbfba32d3be539812`` (``app/vjepa_2_1/models/utils/masks_dist.py`` and
``app/vjepa_2_1/models/predictor.py``).
"""

import pytest
import torch

from src.helper import init_model
from src.masks.multiblock import MaskCollator
from src.masks.utils import mask_distance_weights
from src.models import vision_transformer as vit_models

EMBED_DIM = 192  # vit_tiny
PATCH_SIZE = 16
IMG_SIZE = 64
GRID = IMG_SIZE // PATCH_SIZE


def upstream_distance_weights(masks_ctx, masks_pred, grid_size):
    """Upstream ``compute_mask_distance`` for a single frame, followed by the 1/d it is used with."""
    height = lambda ids: ids // grid_size  # noqa: E731
    width = lambda ids: ids - grid_size * height(ids)  # noqa: E731
    pred = torch.stack([0.0 * masks_pred, 1.0 * height(masks_pred), 1.0 * width(masks_pred)], dim=-1)
    out = []
    for j in range(masks_ctx.shape[1]):
        m = masks_ctx[:, j]
        pos = torch.stack([0.0 * m, 1.0 * height(m), 1.0 * width(m)], dim=-1).unsqueeze(1)
        d_min = torch.cdist(pos, pred, p=2).min(dim=-1).values
        out.append(d_min**0.5)
    return 1 / torch.stack(out, dim=-1).squeeze(1)


def multiblock_masks(batch_size=4, input_size=224, npred=4, seed=0):
    collator = MaskCollator(
        input_size=input_size,
        patch_size=PATCH_SIZE,
        enc_mask_scale=(0.85, 1.0),
        pred_mask_scale=(0.15, 0.2),
        aspect_ratio=(0.75, 1.5),
        nenc=1,
        npred=npred,
        min_keep=10,
        allow_overlap=False,
        world_size=1,
        rank=0,
        seed=seed,
    )
    _, masks_enc, masks_pred = collator([(torch.zeros(3, input_size, input_size), 0) for _ in range(batch_size)])
    return masks_enc, masks_pred


def test_distance_weights_match_upstream():
    masks_enc, masks_pred = multiblock_masks()
    grid = 224 // PATCH_SIZE
    for m_pred in masks_pred:
        ours = mask_distance_weights(masks_enc[0], m_pred, grid)
        ref = upstream_distance_weights(masks_enc[0], m_pred, grid)
        torch.testing.assert_close(ours, ref.float())
        assert ours.shape == masks_enc[0].shape
        assert ours.max() <= 1.0 and ours.min() > 0.0


def test_distance_weights_known_values():
    # 4x4 grid; predicted token at (0, 0). Context at (0, 1) -> d=1, (1, 1) -> sqrt(2), (3, 3) -> sqrt(18)
    masks_pred = torch.tensor([[0]])
    masks_ctx = torch.tensor([[1, 5, 15]])
    expected = torch.tensor([[1.0, 2.0**-0.25, 18.0**-0.25]])
    torch.testing.assert_close(mask_distance_weights(masks_ctx, masks_pred, 4), expected)


def test_distance_weights_clamp_overlap():
    # A context token that is also predicted (allow_overlap=True) gets weight 1, not inf
    w = mask_distance_weights(torch.tensor([[3, 7]]), torch.tensor([[3]]), 4)
    assert torch.isfinite(w).all()
    assert w[0, 0] == 1.0


def make_predictor(**kwargs):
    torch.manual_seed(0)
    return vit_models.vit_predictor(
        grid_size=GRID,
        embed_dim=EMBED_DIM,
        predictor_embed_dim=96,
        depth=2,
        num_heads=4,
        prefix_tokens=1,
        reg_tokens=2,
        target_dim=2 * EMBED_DIM,
        use_sdpa=False,
        **kwargs,
    )


def small_masks(batch_size=3, npred=2):
    """Disjoint context/prediction masks on the 4x4 grid; all rows the same length, as the collators make."""
    g = torch.Generator().manual_seed(0)
    masks_enc, masks_pred = [], [[] for _ in range(npred)]
    for _ in range(batch_size):
        perm = torch.randperm(GRID * GRID, generator=g)
        masks_enc.append(perm[:6].sort().values)
        for j in range(npred):
            masks_pred[j].append(perm[6 + 3 * j : 9 + 3 * j].sort().values)
    return [torch.stack(masks_enc)], [torch.stack(m) for m in masks_pred]


def test_context_head_leaves_masked_predictions_unchanged():
    masks_enc, masks_pred = small_masks()
    B, npred, Nx = masks_enc[0].shape[0], len(masks_pred), masks_enc[0].shape[1]
    x = torch.randn(B, 1 + Nx, EMBED_DIM)  # CLS + context tokens

    plain = make_predictor().eval()
    dense = make_predictor(context_head=True).eval()
    missing, unexpected = dense.load_state_dict(plain.state_dict(), strict=False)
    assert unexpected == []
    assert sorted(missing) == ["predictor_proj_context.bias", "predictor_proj_context.weight"]

    y_plain = plain(x, masks_enc, masks_pred)
    y, y_ctx = dense(x, masks_enc, masks_pred)
    torch.testing.assert_close(y, y_plain)
    assert y_ctx.shape == (npred * B, Nx, 2 * EMBED_DIM)


def test_context_head_reads_context_tokens():
    # The context outputs are sliced out of the trunk's token sequence, so check the slice is aligned
    # with the context inputs: perturbing one context token must change its own output the most, via
    # the residual stream (a misaligned slice would pick up a neighbour, a mask token, or a prefix token).
    masks_enc, masks_pred = small_masks(batch_size=1, npred=1)
    pred = make_predictor(context_head=True).eval()
    Nx = masks_enc[0].shape[1]
    x = torch.randn(1, 1 + Nx, EMBED_DIM)
    _, y_ctx = pred(x, masks_enc, masks_pred)
    for i in range(Nx):
        x2 = x.clone()
        x2[:, 1 + i] += 10.0
        _, y_ctx2 = pred(x2, masks_enc, masks_pred)
        change = (y_ctx2 - y_ctx).norm(dim=-1)[0]
        assert change.argmax() == i


def test_multi_level_input():
    layers = ["block0.out", "block1.out", "final"]
    pred = make_predictor(input_layers=layers).eval()
    assert isinstance(pred.predictor_embed, torch.nn.Sequential)
    assert len(pred.input_norms) == len(layers)
    assert pred.predictor_embed[0].in_features == len(layers) * EMBED_DIM

    masks_enc, masks_pred = small_masks()
    B, Nx = masks_enc[0].shape
    feats = {k: torch.randn(B, 1 + Nx, EMBED_DIM) for k in layers}
    y = pred(feats, masks_enc, masks_pred)
    assert y.shape == (len(masks_pred) * B, masks_pred[0].shape[1], 2 * EMBED_DIM)
    # The fusion reads layers by name, not by dict order
    y_rev = pred(dict(reversed(list(feats.items()))), masks_enc, masks_pred)
    torch.testing.assert_close(y, y_rev)


@pytest.mark.parametrize("pred_per_target", [False, True])
def test_init_model_end_to_end(pred_per_target):
    """Encoder -> multi-level predictor with context head, wired as src/train.py does."""
    targets = ["block1.out", "block3.out", "block5.out", "block7.out"]
    pred_input_layers = ["block1.out", "block3.out", "block5.out", "final"]
    torch.manual_seed(0)
    encoder, predictor = init_model(
        device=torch.device("cpu"),
        patch_size=PATCH_SIZE,
        crop_size=IMG_SIZE,
        model_name="vit_tiny",
        pred_depth=2,
        pred_emb_dim=96,
        pred_per_target=pred_per_target,
        cls_tokens=1,
        reg_tokens=2,
        target_names=targets,
        use_sdpa=False,
        pred_input_layers=pred_input_layers,
        pred_context_head=True,
    )
    masks_enc, masks_pred = small_masks()
    imgs = torch.randn(masks_enc[0].shape[0], 3, IMG_SIZE, IMG_SIZE)
    context = encoder(imgs, masks_enc, target_names=pred_input_layers, remove_cls_tokens=False)
    assert set(context) == set(pred_input_layers)
    y, y_ctx = predictor(context, masks_enc, masks_pred)
    assert y.shape[-1] == y_ctx.shape[-1] == len(targets) * EMBED_DIM
    assert y_ctx.shape[:2] == (len(masks_pred) * masks_enc[0].shape[0], masks_enc[0].shape[1])
    (y.square().mean() + y_ctx.square().mean()).backward()
    # Every encoder level that feeds the predictor receives gradient
    assert encoder.blocks[1].mlp.fc2.weight.grad.abs().sum() > 0
    assert encoder.norm.weight.grad.abs().sum() > 0


def test_context_head_rejects_other_predictors():
    with pytest.raises(NotImplementedError):
        init_model(
            device=torch.device("cpu"),
            patch_size=PATCH_SIZE,
            crop_size=IMG_SIZE,
            model_name="vit_tiny",
            pred_depth=1,
            pred_emb_dim=96,
            pred_type="cross_attention",
            pred_context_head=True,
        )
