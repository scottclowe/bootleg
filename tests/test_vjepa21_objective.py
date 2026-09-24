"""
Tests for the V-JEPA 2.1 objective components (arXiv:2603.14482).

The dense predictive loss adds a context-token output head to the predictor and weights each context
token by 1/sqrt(d_min), its distance to the nearest predicted token. The deep self-supervision fuses
several encoder layers into the predictor through per-level LayerNorms and an MLP. The image masking
predicts the union of 10 blocks from its complement, and the RoPE splits each head into thirds per axis.
The references here are transcribed from upstream ``facebookresearch/vjepa2`` at commit
``204698b45b3712590f06245fbfba32d3be539812`` (``app/vjepa_2_1/models/utils/masks_dist.py``,
``app/vjepa_2_1/models/predictor.py``, ``app/vjepa_2_1/models/utils/modules.py``); the mask statistics
are compared against upstream's own ``src/masks/multiseq_multiblock3d.py`` when ``VJEPA2_REPO`` points
at a clone.
"""

import pytest
import torch

from src.helper import init_model
from src.masks.multiblock import MaskCollator
from src.masks.utils import mask_distance_weights
from src.masks.vjepa import MaskCollator as VJEPAMaskCollator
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


def vjepa_collator(seed=0, **kwargs):
    return VJEPAMaskCollator(input_size=224, patch_size=PATCH_SIZE, world_size=1, rank=0, seed=seed, **kwargs)


def test_vjepa_masks_are_complementary_blocks():
    batch = [(torch.zeros(3, 224, 224), 0) for _ in range(8)]
    _, masks_enc, masks_pred = vjepa_collator()(batch)
    assert len(masks_enc) == len(masks_pred) == 1
    enc, pred = masks_enc[0], masks_pred[0]
    assert enc.shape[0] == pred.shape[0] == len(batch)
    for e, p in zip(enc, pred):
        assert len(set(e.tolist()) & set(p.tolist())) == 0
    # Truncation only trims each mask to the shortest in the batch, so together they cover nearly all tokens
    assert enc.shape[1] + pred.shape[1] <= (224 // PATCH_SIZE) ** 2
    assert enc.shape[1] > 0


def test_vjepa_masks_reproducible():
    batch = [(torch.zeros(3, 224, 224), 0) for _ in range(4)]
    a = vjepa_collator(seed=3)(batch)
    b = vjepa_collator(seed=3)(batch)
    torch.testing.assert_close(a[1][0], b[1][0])
    torch.testing.assert_close(a[2][0], b[2][0])


def load_upstream_mask_generator():
    """Upstream's _MaskGenerator, from a vjepa2 clone at VJEPA2_REPO, if one is available."""
    import importlib.util
    import os

    path = os.path.join(os.environ.get("VJEPA2_REPO", ""), "src/masks/multiseq_multiblock3d.py")
    if not os.environ.get("VJEPA2_REPO") or not os.path.isfile(path):
        pytest.skip("set VJEPA2_REPO to a facebookresearch/vjepa2 clone to compare against upstream")
    spec = importlib.util.spec_from_file_location("upstream_vjepa_masks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._MaskGenerator


def test_vjepa_masks_match_upstream_statistics():
    _MaskGenerator = load_upstream_mask_generator()
    torch.manual_seed(0)
    # The img_mask config of configs/train_2_1/vitb16/pretrain-256px-16f.yaml, on one frame (tubelet 1)
    upstream = _MaskGenerator(
        crop_size=(224, 224),
        num_frames=1,
        spatial_patch_size=(16, 16),
        temporal_patch_size=1,
        spatial_pred_mask_scale=(0.15, 0.15),
        temporal_pred_mask_scale=(1.0, 1.0),
        aspect_ratio=(0.75, 1.5),
        npred=10,
    )
    ours = vjepa_collator()
    batch = [(torch.zeros(3, 1, 1), 0) for _ in range(16)]
    n_ours, n_upstream = [], []
    for _ in range(200):
        n_ours.append(ours(batch)[2][0].shape[1])
        n_upstream.append(upstream(len(batch))[1].shape[1])
    n_ours, n_upstream = torch.tensor(n_ours).float(), torch.tensor(n_upstream).float()
    # Prediction-mask length after truncation to the batch minimum: ~109 of 196 tokens at batch size 16
    assert abs(n_ours.mean() - n_upstream.mean()) < 2.0
    assert abs(n_ours.std() - n_upstream.std()) < 2.0


@pytest.mark.parametrize("head_dim", [16, 32, 64])
def test_vjepa_rope_frequencies(head_dim):
    """Rows and columns each get 2 * ((head_dim // 3) // 2) channels at upstream's frequencies."""
    from src.models.utils.pos_embs import make_rope_embed

    grid = (5, 7)
    emb_sin, emb_cos = make_rope_embed(dim=head_dim * 2, num_heads=2, method="vjepa", grid_size=grid)
    emb_sin, emb_cos = emb_sin[0], emb_cos[0]
    assert emb_sin.shape == (grid[0] * grid[1], head_dim // 2)

    n_axis = 2 * ((head_dim // 3) // 2)  # upstream RoPEAttention h_dim == w_dim
    F = n_axis // 2
    omega = 1.0 / 10000 ** (torch.arange(F) / F)  # upstream rotate_queries_or_keys, D = n_axis
    rows = torch.arange(grid[0]).repeat_interleave(grid[1])
    cols = torch.arange(grid[1]).repeat(grid[0])
    angles = torch.cat([rows[:, None] * omega, cols[:, None] * omega], dim=-1)
    torch.testing.assert_close(emb_sin[:, : 2 * F], angles.sin())
    torch.testing.assert_close(emb_cos[:, : 2 * F], angles.cos())
    # Everything else, including the frame third of an image, is left unrotated
    assert (emb_sin[:, 2 * F :] == 0).all() and (emb_cos[:, 2 * F :] == 1).all()
