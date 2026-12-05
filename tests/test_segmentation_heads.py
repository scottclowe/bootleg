"""Tests for segmentation heads: shape correctness, backward compatibility, and fast path equivalence."""

import torch

from evals.semantic_segmentation_finetune.segmentation import (
    CosineSegmentationHead,
    LinearSegmentationHead,
    MaskTransformer,
    MLPSegmentationHead,
)

# Test dimensions: ViT-S/16 with 512x512 input, ADE20K (150 classes), 5 prefix tokens
B = 2
D = 384
N_CLS = 150
PATCH_SIZE = 16
NUM_PREFIX = 5
H, W = 512, 512
GS_H = H // PATCH_SIZE  # 32
GS_W = W // PATCH_SIZE  # 32
N_PATCHES = GS_H * GS_W  # 1024
SEQ_LEN = N_PATCHES + NUM_PREFIX  # 1029


def make_input():
    return torch.randn(B, SEQ_LEN, D)


# ============================================================
# 1. Backward compatibility: scale_factor=1 gives expected shapes
# ============================================================


def test_linear_s1_shape():
    head = LinearSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX)
    out = head(make_input(), (H, W))
    assert out.shape == (B, N_CLS, GS_H, GS_W), f"Expected {(B, N_CLS, GS_H, GS_W)}, got {out.shape}"


def test_cosine_s1_shape():
    head = CosineSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX)
    out = head(make_input(), (H, W))
    assert out.shape == (B, N_CLS, GS_H, GS_W), f"Expected {(B, N_CLS, GS_H, GS_W)}, got {out.shape}"


def test_mt_depth0_s1_shape():
    head = MaskTransformer(N_CLS, PATCH_SIZE, D, n_layers=0, num_heads=6, d_model=D, num_prefix=NUM_PREFIX)
    out = head(make_input(), (H, W))
    assert out.shape == (B, N_CLS, GS_H, GS_W), f"Expected {(B, N_CLS, GS_H, GS_W)}, got {out.shape}"


def test_mt_depth1_s1_shape():
    head = MaskTransformer(N_CLS, PATCH_SIZE, D, n_layers=1, num_heads=6, d_model=D, num_prefix=NUM_PREFIX)
    out = head(make_input(), (H, W))
    assert out.shape == (B, N_CLS, GS_H, GS_W), f"Expected {(B, N_CLS, GS_H, GS_W)}, got {out.shape}"


# ============================================================
# 2. scale_factor=2: output resolution doubles
# ============================================================


def test_linear_s2_shape():
    head = LinearSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX, scale_factor=2)
    out = head(make_input(), (H, W))
    assert out.shape == (B, N_CLS, GS_H * 2, GS_W * 2), f"Expected {(B, N_CLS, GS_H * 2, GS_W * 2)}, got {out.shape}"


def test_cosine_s2_shape():
    head = CosineSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX, scale_factor=2)
    out = head(make_input(), (H, W))
    assert out.shape == (B, N_CLS, GS_H * 2, GS_W * 2), f"Expected {(B, N_CLS, GS_H * 2, GS_W * 2)}, got {out.shape}"


def test_mt_depth0_s2_shape():
    head = MaskTransformer(
        N_CLS, PATCH_SIZE, D, n_layers=0, num_heads=6, d_model=D, num_prefix=NUM_PREFIX, scale_factor=2
    )
    out = head(make_input(), (H, W))
    assert out.shape == (B, N_CLS, GS_H * 2, GS_W * 2), f"Expected {(B, N_CLS, GS_H * 2, GS_W * 2)}, got {out.shape}"


def test_mt_depth1_s2_shape():
    head = MaskTransformer(
        N_CLS, PATCH_SIZE, D, n_layers=1, num_heads=6, d_model=D, num_prefix=NUM_PREFIX, scale_factor=2
    )
    out = head(make_input(), (H, W))
    assert out.shape == (B, N_CLS, GS_H * 2, GS_W * 2), f"Expected {(B, N_CLS, GS_H * 2, GS_W * 2)}, got {out.shape}"


# ============================================================
# 3. scale_factor=4: output resolution quadruples
# ============================================================


def test_linear_s4_shape():
    head = LinearSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX, scale_factor=4)
    out = head(make_input(), (H, W))
    assert out.shape == (B, N_CLS, GS_H * 4, GS_W * 4), f"Expected {(B, N_CLS, GS_H * 4, GS_W * 4)}, got {out.shape}"


# ============================================================
# 4. MaskTransformer depth==0 fast path: numerically identical to concat/split path
# ============================================================


def test_mt_depth0_fast_path_equivalence():
    """Verify the depth==0 fast path produces the same output as the generic concat/split path."""
    head = MaskTransformer(N_CLS, PATCH_SIZE, D, n_layers=0, num_heads=6, d_model=D, num_prefix=NUM_PREFIX)
    head.eval()

    x = make_input()

    # Fast path (n_layers == 0 branch)
    out_fast = head(x, (H, W))

    # Manual concat/split path (what the old code did)
    with torch.no_grad():
        x_stripped = x[:, NUM_PREFIX:]
        x_proj = head.proj_dec(x_stripped)
        cls_tokens = head.cls_tokens.expand(B, -1, -1)
        x_cat = torch.cat((x_proj, cls_tokens), 1)
        # No blocks
        x_normed = head.decoder_norm(x_cat)
        patches = x_normed[:, :-N_CLS]
        cls_seg_feat = x_normed[:, -N_CLS:]
        patches = patches @ head.proj_patch
        cls_seg_feat = cls_seg_feat @ head.proj_classes
        patches = patches / patches.norm(dim=-1, keepdim=True)
        cls_seg_feat = cls_seg_feat / cls_seg_feat.norm(dim=-1, keepdim=True)
        masks = patches @ cls_seg_feat.transpose(1, 2)
        masks = head.mask_norm(masks)
        from einops import rearrange

        out_manual = rearrange(masks, "b (h w) n -> b n h w", h=GS_H)

    assert torch.allclose(
        out_fast, out_manual, atol=1e-6
    ), f"Fast path and manual path differ! Max diff: {(out_fast - out_manual).abs().max().item()}"


# ============================================================
# 5. Non-square images
# ============================================================


def test_linear_nonsquare():
    """Verify non-square images work (different H, W)."""
    h_ns, w_ns = 256, 512
    gs_h, gs_w = h_ns // PATCH_SIZE, w_ns // PATCH_SIZE
    n_patches = gs_h * gs_w
    x = torch.randn(B, n_patches + NUM_PREFIX, D)
    head = LinearSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX, scale_factor=2)
    out = head(x, (h_ns, w_ns))
    assert out.shape == (B, N_CLS, gs_h * 2, gs_w * 2), f"Expected {(B, N_CLS, gs_h * 2, gs_w * 2)}, got {out.shape}"


def test_cosine_nonsquare():
    h_ns, w_ns = 256, 512
    gs_h, gs_w = h_ns // PATCH_SIZE, w_ns // PATCH_SIZE
    n_patches = gs_h * gs_w
    x = torch.randn(B, n_patches + NUM_PREFIX, D)
    head = CosineSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX, scale_factor=2)
    out = head(x, (h_ns, w_ns))
    assert out.shape == (B, N_CLS, gs_h * 2, gs_w * 2), f"Expected {(B, N_CLS, gs_h * 2, gs_w * 2)}, got {out.shape}"


# ============================================================
# 6. Parameter counts
# ============================================================


def test_param_counts_scale_factor():
    """Verify scale_factor increases parameter count as expected."""
    head_s1 = LinearSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX, scale_factor=1)
    head_s2 = LinearSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX, scale_factor=2)
    p1 = sum(p.numel() for p in head_s1.parameters())
    p2 = sum(p.numel() for p in head_s2.parameters())
    # head linear: D * n_cls * s^2 + n_cls * s^2. norm params are the same.
    # So the difference should be D * n_cls * 3 + n_cls * 3 (s^2=4 vs s^2=1, diff is 3)
    expected_diff = D * N_CLS * 3 + N_CLS * 3
    assert p2 - p1 == expected_diff, f"Param diff {p2 - p1} != expected {expected_diff}"


# ============================================================
# 7. Pixel shuffle spatial ordering
# ============================================================


def test_pixel_shuffle_ordering_rearrange():
    """Verify the rearrange places sub-patch predictions in adjacent sxs blocks.

    We tag each element with a value encoding its (patch_h, patch_w, sub_h, sub_w, class)
    position, apply the rearrange, and verify each value lands at the correct spatial
    coordinate: output[class, patch_h*s + sub_h, patch_w*s + sub_w].
    """
    from einops import rearrange

    GS_h, GS_w = 3, 4  # non-square patch grid
    s = 2
    n_cls = 2

    # Build tagged tensor: [1, GS_h*GS_w, s*s*n_cls]
    x = torch.zeros(1, GS_h * GS_w, s * s * n_cls)
    for ph in range(GS_h):
        for pw in range(GS_w):
            patch_idx = ph * GS_w + pw
            for sh in range(s):
                for sw in range(s):
                    for c in range(n_cls):
                        # (sh sw n) ordering: sh varies slowest, n varies fastest
                        feat_idx = sh * (s * n_cls) + sw * n_cls + c
                        # Encode position uniquely
                        x[0, patch_idx, feat_idx] = ph * 1000 + pw * 100 + sh * 10 + sw + c * 0.1

    out = rearrange(x, "b (h w) (sh sw n) -> b n (h sh) (w sw)", h=GS_h, sh=s, sw=s)
    assert out.shape == (1, n_cls, GS_h * s, GS_w * s)

    # Verify every element lands at the correct spatial position
    for ph in range(GS_h):
        for pw in range(GS_w):
            for sh in range(s):
                for sw in range(s):
                    for c in range(n_cls):
                        expected = ph * 1000 + pw * 100 + sh * 10 + sw + c * 0.1
                        row = ph * s + sh
                        col = pw * s + sw
                        actual = out[0, c, row, col].item()
                        assert abs(actual - expected) < 1e-4, (
                            f"At patch ({ph},{pw}) sub ({sh},{sw}) cls {c}: "
                            f"expected value {expected} at output[{c},{row},{col}], got {actual}"
                        )


def test_pixel_shuffle_ordering_cosine():
    """Verify CosineSegmentationHead pixel shuffle: sub-embeddings from each patch
    form adjacent sxs blocks, not interleaved across the image.

    Uses the same tagging approach on the intermediate embedding rearrange.
    """
    from einops import rearrange

    GS_h, GS_w = 3, 4
    s = 2
    d = 8

    # Simulate the CosineSegmentationHead rearrange: (h w) (sh sw d) -> (h sh w sw) d
    x = torch.zeros(1, GS_h * GS_w, s * s * d)
    for ph in range(GS_h):
        for pw in range(GS_w):
            patch_idx = ph * GS_w + pw
            for sh in range(s):
                for sw in range(s):
                    # Tag: set the first feature of each sub-embedding to encode position
                    feat_start = sh * (s * d) + sw * d
                    x[0, patch_idx, feat_start] = ph * 1000 + pw * 100 + sh * 10 + sw

    out = rearrange(x, "b (h w) (sh sw d) -> b (h sh w sw) d", h=GS_h, sh=s, sw=s)
    assert out.shape == (1, GS_h * s * GS_w * s, d)

    # Reshape to 2D grid and check positions
    grid = out[0, :, 0].reshape(GS_h * s, GS_w * s)
    for ph in range(GS_h):
        for pw in range(GS_w):
            for sh in range(s):
                for sw in range(s):
                    expected = ph * 1000 + pw * 100 + sh * 10 + sw
                    row = ph * s + sh
                    col = pw * s + sw
                    actual = grid[row, col].item()
                    assert actual == expected, (
                        f"At patch ({ph},{pw}) sub ({sh},{sw}): "
                        f"expected {expected} at grid[{row},{col}], got {actual}"
                    )


# ============================================================
# 8. MLP head: shapes, per-token independence, parameter count
# ============================================================


def test_mlp_shapes():
    for s in (1, 2, 4):
        head = MLPSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX, scale_factor=s)
        out = head(make_input(), (H, W))
        assert out.shape == (B, N_CLS, GS_H * s, GS_W * s), f"s={s}: got {out.shape}"


def test_mlp_nonsquare():
    h_ns, w_ns = 256, 512
    gs_h, gs_w = h_ns // PATCH_SIZE, w_ns // PATCH_SIZE
    x = torch.randn(B, gs_h * gs_w + NUM_PREFIX, D)
    head = MLPSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX, scale_factor=2)
    assert head(x, (h_ns, w_ns)).shape == (B, N_CLS, gs_h * 2, gs_w * 2)


def test_mlp_tokens_independent():
    """Perturbing one patch token (or a prefix token) changes only that patch's s x s output block."""
    s = 4
    head = MLPSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX, scale_factor=s).eval()
    x = make_input()
    ph, pw = 5, 7
    x2 = x.clone()
    x2[:, NUM_PREFIX + ph * GS_W + pw] += 1.0
    x2[:, 0] += 1.0  # prefix tokens are dropped, so this must have no effect
    with torch.no_grad():
        diff = (head(x2, (H, W)) - head(x, (H, W))).abs().amax(dim=(0, 1))
    changed = diff > 0
    expected = torch.zeros_like(changed)
    expected[ph * s : (ph + 1) * s, pw * s : (pw + 1) * s] = True
    assert torch.equal(changed, expected), "MLP head mixed information across patch tokens"


def test_mlp_param_count():
    for s, ratio in ((1, 4.0), (4, 1.0)):
        head = MLPSegmentationHead(N_CLS, PATCH_SIZE, D, num_prefix=NUM_PREFIX, scale_factor=s, mlp_ratio=ratio)
        hid = int(round(D * ratio))
        expected = 2 * D + (D * hid + hid) + (hid * N_CLS * s * s + N_CLS * s * s)
        assert sum(p.numel() for p in head.parameters()) == expected


# ============================================================
# Run all tests
# ============================================================

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test_fn in tests:
        print(f"  {test_fn.__name__}...", end=" ", flush=True)
        test_fn()
        print("PASSED")
    print(f"\nAll {len(tests)} tests passed.")
