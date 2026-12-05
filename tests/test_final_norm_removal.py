"""``remove_final_norm`` must take effect for every encoder wrapper.

Every eval removes the final norm with ``encoder.norm = nn.Identity()``. Native ViTs (and the MAE / data2vec2 /
I-JEPA modules) apply ``self.norm`` in their own forward, but the third-party wrappers used to call the wrapped
model's forward, which applied *its* norm regardless, so the assignment was silently ignored for timm, torchvision,
DINOv2 / SimDINOv2, Franca and CAPI encoders.

For each wrapper these tests check that (1) with the norm in place the output is bit-identical to the wrapped
model's own normalised output, (2) after ``encoder.norm = nn.Identity()`` it is exactly the pre-norm tokens, and (3)
the state dict is unchanged by wrapping, so saved checkpoints still load. Random weights and small models only.
"""

import os
import sys

import pytest
import torch
import torch.nn as nn

torch.manual_seed(0)


def _check_removal(wrapper, x, expected_normed, expected_prenorm):
    wrapper.eval()
    with torch.no_grad():
        torch.testing.assert_close(wrapper(x), expected_normed, rtol=0, atol=0)
        wrapper.norm = nn.Identity()
        out = wrapper(x)
    torch.testing.assert_close(out, expected_prenorm, rtol=0, atol=0)
    assert not torch.allclose(out, expected_normed)


# ---------------------------------------------------------------------------------------------------------------------
# timm (also the wrapper for DINO, iBOT, MoCo v3 and MSN weights)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("reg_tokens", [0, 4])
def test_timm_wrapper(reg_tokens):
    timm = pytest.importorskip("timm")
    from evals._common.timm_vit import TimmViTWrapper

    model = timm.models.vision_transformer.VisionTransformer(
        img_size=32, patch_size=8, embed_dim=48, depth=2, num_heads=4, num_classes=0, reg_tokens=reg_tokens
    ).eval()
    # A non-trivial affine, so that "normed" and "pre-norm" cannot coincide by accident.
    nn.init.normal_(model.norm.weight, 1.0, 0.5)
    nn.init.normal_(model.norm.bias, 0.0, 0.5)
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        normed = model.forward_features(x)
        model_pre = model.norm
        model.norm = nn.Identity()
        prenorm = model.forward_features(x)
        model.norm = model_pre
    wrapper = TimmViTWrapper(model)
    if reg_tokens:  # forward() drops register tokens by default
        keep = torch.cat([torch.arange(1), torch.arange(1 + reg_tokens, normed.shape[1])])
        normed, prenorm = normed[:, keep], prenorm[:, keep]
    _check_removal(wrapper, x, normed, prenorm)
    # forward_layers' "final" must honour it too
    with torch.no_grad():
        final = wrapper.forward_layers(x)["final"]
    full_prenorm = TimmViTWrapper(model).eval()
    full_prenorm.norm = nn.Identity()
    with torch.no_grad():
        torch.testing.assert_close(final, full_prenorm.forward_features(x), rtol=0, atol=0)


def test_timm_wrapper_state_dict_keys_unchanged_by_removal():
    timm = pytest.importorskip("timm")
    from evals._common.timm_vit import TimmViTWrapper

    model = timm.models.vision_transformer.VisionTransformer(
        img_size=32, patch_size=8, embed_dim=48, depth=1, num_heads=4, num_classes=0
    )
    wrapper = TimmViTWrapper(model)
    before = set(wrapper.state_dict())
    wrapper.norm = nn.Identity()
    after = set(wrapper.state_dict())
    # Same as before this fix: only the wrapper-level alias of the norm disappears; model.norm.* stays.
    assert before - after == {"norm.weight", "norm.bias"}
    assert {"model.norm.weight", "model.norm.bias"} <= after


# ---------------------------------------------------------------------------------------------------------------------
# torchvision
# ---------------------------------------------------------------------------------------------------------------------


def test_torchvision_wrapper():
    tv = pytest.importorskip("torchvision")
    from evals._common.torchvision_vit import TorchvisionViTWrapper

    model = tv.models.vision_transformer.VisionTransformer(
        image_size=32, patch_size=8, num_layers=2, num_heads=4, hidden_dim=48, mlp_dim=96
    ).eval()
    nn.init.normal_(model.encoder.ln.weight, 1.0, 0.5)
    nn.init.normal_(model.encoder.ln.bias, 0.0, 0.5)
    x = torch.randn(2, 3, 32, 32)
    wrapper = TorchvisionViTWrapper(model)
    with torch.no_grad():
        normed = wrapper(x)
        ln = model.encoder.ln
        model.encoder.ln = nn.Identity()
        prenorm = TorchvisionViTWrapper(model)(x)
        model.encoder.ln = ln
    # sanity: the normed path really is encoder.ln of the pre-norm path
    torch.testing.assert_close(normed, ln(prenorm))
    _check_removal(TorchvisionViTWrapper(model), x, normed, prenorm)


# ---------------------------------------------------------------------------------------------------------------------
# DINOv2-family (DINOv2, SimDINOv2) and Franca
# ---------------------------------------------------------------------------------------------------------------------


def _dinov2_model(num_register_tokens):
    from evals._common.dinov2.api import ensure_dinov2_source

    try:
        ensure_dinov2_source(download=False)
    except FileNotFoundError as e:
        pytest.skip(str(e))
    from dinov2.models.vision_transformer import DinoVisionTransformer

    return DinoVisionTransformer(
        img_size=28,
        patch_size=14,
        embed_dim=48,
        depth=2,
        num_heads=4,
        num_register_tokens=num_register_tokens,
        block_chunks=0,
    )


def _check_dino_like(wrapper_cls, model):
    model.eval()
    nn.init.normal_(model.norm.weight, 1.0, 0.5)
    nn.init.normal_(model.norm.bias, 0.0, 0.5)
    x = torch.randn(2, 3, 28, 28)
    with torch.no_grad():
        f = model.forward_features(x)
    parts = [f["x_norm_clstoken"][:, None]]
    if model.num_register_tokens:
        parts.append(f["x_norm_regtokens"])
    parts.append(f["x_norm_patchtokens"])
    normed = torch.cat(parts, dim=1)  # exactly what the wrapper returned before this fix
    wrapper = wrapper_cls(model)
    assert set(wrapper.state_dict()) == {f"model.{k}" for k in model.state_dict()}
    _check_removal(wrapper, x, normed, f["x_prenorm"])
    assert set(wrapper.state_dict()) == {f"model.{k}" for k in model.state_dict()}


@pytest.mark.parametrize("num_register_tokens", [0, 4])
def test_dinov2_wrapper(num_register_tokens):
    from evals._common.dinov2.api import DINOv2Wrapper

    _check_dino_like(DINOv2Wrapper, _dinov2_model(num_register_tokens))


def test_franca_wrapper():
    from evals._common.franca.api import FrancaWrapper

    src = os.path.join(torch.hub.get_dir(), "valeoai_Franca_main")
    if not os.path.isdir(src):
        pytest.skip(f"Franca source not cached at {src}")
    sys.path.insert(0, src)
    try:
        from franca.models.vision_transformer import DinoVisionTransformer
    finally:
        sys.path.remove(src)
    model = DinoVisionTransformer(img_size=28, patch_size=14, embed_dim=48, depth=2, num_heads=4, num_register_tokens=4)
    _check_dino_like(FrancaWrapper, model)


# ---------------------------------------------------------------------------------------------------------------------
# CAPI
# ---------------------------------------------------------------------------------------------------------------------


def test_capi_wrapper():
    from evals._common.capi.api import CAPIEncoderWrapper
    from evals._common.capi.models import EncoderDecoder

    model = EncoderDecoder(
        patch_size=14,
        n_registers=4,
        transformers_kwargs={"embed_dim": 48, "drop_path_rate": 0.0, "block_kwargs": {"attn_kwargs": {"num_heads": 4}}},
        encoder_kwargs={"depth": 2},
        decoder_kwargs={"depth": 1},
    ).eval()
    with torch.no_grad():
        for p in model.parameters():  # CaPI leaves some params uninitialised until weights load
            p.copy_(torch.randn_like(p) * 0.1)
        if getattr(model.enc_norm, "weight", None) is not None:  # CaPI's final RMSNorm may have no affine
            model.enc_norm.weight.copy_(torch.rand_like(model.enc_norm.weight) + 0.5)
    x = torch.randn(2, 3, 28, 28)
    with torch.no_grad():
        _, registers, fmap = model(x, use_decoder=False)  # what the wrapper returned before this fix
        normed = torch.cat([registers, fmap.flatten(1, 2)], dim=1)
        enc_norm = model.enc_norm
        model.enc_norm = nn.Identity()
        _, registers, fmap = model(x, use_decoder=False)
        prenorm = torch.cat([registers, fmap.flatten(1, 2)], dim=1)
        model.enc_norm = enc_norm
    wrapper = CAPIEncoderWrapper(model)
    assert set(wrapper.state_dict()) == {f"model.{k}" for k in model.state_dict()}
    _check_removal(wrapper, x, normed, prenorm)


# ---------------------------------------------------------------------------------------------------------------------
# evals._common.helper: removal, restoration and the legacy-checkpoint guard
# ---------------------------------------------------------------------------------------------------------------------


def _tiny_timm_wrapper():
    timm = pytest.importorskip("timm")
    from evals._common.timm_vit import TimmViTWrapper

    model = timm.models.vision_transformer.VisionTransformer(
        img_size=32, patch_size=8, embed_dim=48, depth=1, num_heads=4, num_classes=0
    ).eval()
    nn.init.normal_(model.norm.weight, 1.0, 0.5)
    return TimmViTWrapper(model).eval()


@pytest.mark.parametrize("kind", ["timm", "dinov2"])
def test_remove_then_restore_round_trips(kind):
    from evals._common import helper

    if kind == "timm":
        enc = _tiny_timm_wrapper()
    else:
        from evals._common.dinov2.api import DINOv2Wrapper

        enc = DINOv2Wrapper(_dinov2_model(0)).eval()
    x = torch.randn(1, 3, 32, 32) if kind == "timm" else torch.randn(1, 3, 28, 28)
    keys, out = set(enc.state_dict()), enc(x)
    assert helper.remove_final_norm(enc)
    assert helper.remove_final_norm(enc)  # idempotent, and keeps the original backup
    assert not torch.allclose(enc(x), out)
    assert helper.restore_final_norm(enc)
    assert set(enc.state_dict()) == keys
    torch.testing.assert_close(enc(x), out, rtol=0, atol=0)
    assert not helper.restore_final_norm(enc)  # nothing left to restore


def test_legacy_checkpoint_guard():
    from evals._common import helper

    enc = _tiny_timm_wrapper()
    x = torch.randn(1, 3, 32, 32)
    normed = enc(x)
    helper.remove_final_norm(enc)
    prenorm = enc(x)
    # A checkpoint written since the fix: leave the norm removed.
    assert not helper.keep_final_norm_for_legacy_checkpoint(enc, {helper.FINAL_NORM_MARKER: True, "epoch": 3})
    torch.testing.assert_close(enc(x), prenorm, rtol=0, atol=0)
    # No checkpoint (e.g. a fresh run): nothing to match.
    assert not helper.keep_final_norm_for_legacy_checkpoint(enc, None)
    # A pre-fix checkpoint: its heads were trained on normalised features, so the norm comes back.
    assert helper.keep_final_norm_for_legacy_checkpoint(enc, {"epoch": 3})
    torch.testing.assert_close(enc(x), normed, rtol=0, atol=0)
    # ... and a resumed legacy run must not then claim the marker.
    assert not helper.checkpoint_honours_final_norm({helper.FINAL_NORM_MARKER: False})


def test_legacy_guard_ignores_native_encoders():
    """Native ViTs always honoured the removal, so their old checkpoints need no restoring."""
    from evals._common import helper
    from src.models.vision_transformer import vit_tiny

    enc = vit_tiny(img_size=32, patch_size=8)
    helper.remove_final_norm(enc)
    assert not helper.keep_final_norm_for_legacy_checkpoint(enc, {"epoch": 1})
    assert isinstance(enc.norm, nn.Identity)


def test_post_norm_encoders_keep_their_norm():
    from evals._common import helper

    class PostNorm(nn.Module):
        layer_norm_first = False

        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(4)

    enc = PostNorm()
    assert not helper.remove_final_norm(enc)
    assert isinstance(enc.norm, nn.LayerNorm)
