"""
Tests for the official-I-JEPA third-party loader (``evals/_common/ijepa/api.py``).

The released I-JEPA checkpoints are 10-16 GB full training states, far too large
to fetch in a test, so every test here registers a ``vit_tiny`` stand-in
(``ijepa_test``) in the loader's model tables and builds a synthetic checkpoint
with the same *shape* as the real ones: ``module.``-prefixed ``encoder`` and
``target_encoder`` state dicts alongside predictor, optimizer and scaler state.

The real files' structure was confirmed separately by reading the first 3 MB of
``IN1K-vit.h.14-300e.pth.tar`` (the pickle header) and by loading it end to end;
what is exercised here is the loader's own logic: extraction, caching, cache-hit
short-circuiting, deletion policy, position-embedding resampling, and the strict
architecture check.
"""

import os

import pytest
import torch

from evals._common.ijepa import api
from src.models import vision_transformer as vit_models

# vit_tiny/16 at 224px: cheap, but shaped exactly like the real thing
# (no CLS token, no registers, fixed sincos pos_embed).
EMBED_DIM = 192
PATCH_SIZE = 16
IMG_SIZE = 224
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2

TEST_MODEL = "ijepa_test"
TEST_WEIGHTS = "TEST.pth.tar"


@pytest.fixture
def encoders():
    """A pair of distinct ViTs standing in for the context and target encoders."""
    torch.manual_seed(0)
    context = vit_models.vit_tiny(patch_size=PATCH_SIZE, img_size=IMG_SIZE)
    torch.manual_seed(1)
    target = vit_models.vit_tiny(patch_size=PATCH_SIZE, img_size=IMG_SIZE)
    return context, target


@pytest.fixture
def registered(monkeypatch):
    """Register the ``ijepa_test`` stand-in, reverting the tables afterwards."""
    monkeypatch.setitem(api.model_name_to_url, TEST_MODEL, "https://example.invalid/TEST.pth.tar")
    monkeypatch.setitem(api.model_name_to_weights, TEST_MODEL, TEST_WEIGHTS)
    monkeypatch.setitem(
        api.MODEL_CONFIGS,
        TEST_MODEL,
        {
            "arch": "vit_tiny",
            "patch_size": PATCH_SIZE,
            "train_img_size": IMG_SIZE,
            "epochs": 300,
            "dataset_name": "ImageNet-1k",
        },
    )
    return TEST_MODEL


def _ddp(state_dict):
    """Prefix keys the way the released (DDP-saved) checkpoints have them."""
    return {f"module.{k}": v for k, v in state_dict.items()}


def write_full_checkpoint(path, context, target):
    """Write a synthetic full training state shaped like a released checkpoint."""
    torch.save(
        {
            "encoder": _ddp(context.state_dict()),
            "predictor": {"module.mask_token": torch.zeros(1, 1, EMBED_DIM)},
            "target_encoder": _ddp(target.state_dict()),
            "opt": {
                "state": {0: {"step": 1, "exp_avg": torch.zeros(4), "exp_avg_sq": torch.zeros(4)}},
                "param_groups": [{"lr": 0.001, "weight_decay": 0.04, "params": [0]}],
            },
            "scaler": {"scale": 65536.0, "growth_tracker": 0},
            "epoch": 300,
            "loss": 0.123,
            "batch_size": 128,
            "world_size": 16,
            "lr": 0.001,
        },
        path,
    )


# ---------------------------------------------------------------------------
# Name resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "given,expected",
    [
        ("ijepa_vith14_in1k", "ijepa_vith14_in1k"),
        ("vith14", "ijepa_vith14_in1k"),
        ("huge", "ijepa_vith14_in1k"),
        ("IN1K-vit.h.14-300e", "ijepa_vith14_in1k"),
        ("IN1K-vit.h.16-448px-300e.pth.tar", "ijepa_vith16_448_in1k"),
        ("vitg16", "ijepa_vitg16_in22k"),
    ],
)
def test_canonicalize(given, expected):
    assert api._canonicalize(given) == expected


def test_canonicalize_rejects_unreleased_size():
    # There is no official I-JEPA ViT-B; asking for one must fail loudly rather
    # than silently resolving to some other checkpoint.
    with pytest.raises(ValueError, match="Unrecognized I-JEPA model"):
        api._canonicalize("vitb16")


def test_infer_model_type():
    from evals._common.third_party import infer_model_type

    assert infer_model_type("ijepa_vith14_in1k") == "ijepa"
    assert infer_model_type("IN1K-vit.h.14-300e") == "ijepa"
    assert infer_model_type("IN22K-vit.g.16-600e") == "ijepa"
    # Must not shadow the other families' prefixes.
    assert infer_model_type("msn_vitb16") == "msn"
    assert infer_model_type("mae_pretrain_vit_base") == "mae"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def test_loads_target_encoder_and_keeps_user_placed_checkpoint(tmp_path, registered, encoders):
    context, target = encoders
    full_path = tmp_path / TEST_WEIGHTS
    write_full_checkpoint(full_path, context, target)

    model, config = api.load_pretrained_model(registered, pretrained_dir=str(tmp_path), download=False)

    # Weights are the EMA teacher, not the context encoder.
    loaded = model.state_dict()
    for key, value in target.state_dict().items():
        assert torch.equal(loaded[key], value), f"target_encoder mismatch at {key}"
    assert not torch.equal(loaded["blocks.0.attn.qkv.weight"], context.state_dict()["blocks.0.attn.qkv.weight"])

    assert config == {
        "model_name": TEST_MODEL,
        "patch_size": PATCH_SIZE,
        "cls_tokens": 0,
        "reg_tokens": 0,
        "use_rope": False,
        "use_layer_scale": False,
        "dataset_name": "ImageNet-1k",
    }

    # A full checkpoint that was already cached belongs to the user; the slim
    # copy is written alongside it rather than replacing it.
    assert full_path.is_file()
    assert (tmp_path / f"{TEST_MODEL}.target_encoder.pth").is_file()


def test_native_encoder_interface(tmp_path, registered, encoders):
    """The loader returns this repo's own ViT, so the native API must work."""
    context, target = encoders
    write_full_checkpoint(tmp_path / TEST_WEIGHTS, context, target)
    model, _ = api.load_pretrained_model(registered, pretrained_dir=str(tmp_path), download=False)

    assert model.num_cls_tokens == 0
    assert model.num_reg_tokens == 0
    assert len(model.blocks) == 12

    imgs = torch.randn(2, 3, IMG_SIZE, IMG_SIZE)
    with torch.no_grad():
        out = model(imgs)
        # The concat-last-4 readout of image_classification_ijepa needs these.
        reps = model.forward_layers(imgs, layers={"block8.out", "block9.out", "block10.out", "block11.out"})
    assert out.shape == (2, NUM_PATCHES, EMBED_DIM)
    for i in range(8, 12):
        assert reps[f"block{i}.out"].shape == (2, NUM_PATCHES, EMBED_DIM)


def test_slim_cache_hit_needs_no_full_checkpoint(tmp_path, registered, encoders):
    context, target = encoders
    full_path = tmp_path / TEST_WEIGHTS
    write_full_checkpoint(full_path, context, target)
    first, _ = api.load_pretrained_model(registered, pretrained_dir=str(tmp_path), download=False)

    os.remove(full_path)
    second, _ = api.load_pretrained_model(registered, pretrained_dir=str(tmp_path), download=False)

    for key, value in first.state_dict().items():
        assert torch.equal(second.state_dict()[key], value)


def test_self_fetched_full_checkpoint_is_deleted(tmp_path, monkeypatch, registered, encoders):
    """A download we made ourselves is 3/4 optimizer state, so it is removed."""
    context, target = encoders
    source = tmp_path / "source.pth.tar"
    write_full_checkpoint(source, context, target)
    monkeypatch.setitem(api.model_name_to_url, TEST_MODEL, f"file://{source}")

    cache = tmp_path / "cache"
    model, _ = api.load_pretrained_model(registered, pretrained_dir=str(cache), download=True, checkpoint_key="encoder")

    for key, value in context.state_dict().items():
        assert torch.equal(model.state_dict()[key], value), f"encoder mismatch at {key}"
    assert not (cache / TEST_WEIGHTS).is_file()
    assert (cache / f"{TEST_MODEL}.encoder.pth").is_file()


def test_rejects_unknown_checkpoint_key(tmp_path, registered, encoders):
    context, target = encoders
    write_full_checkpoint(tmp_path / TEST_WEIGHTS, context, target)
    with pytest.raises(ValueError, match="checkpoint_key must be one of"):
        api.load_pretrained_model(registered, pretrained_dir=str(tmp_path), download=False, checkpoint_key="predictor")


def test_resamples_pos_embed_for_other_resolution(tmp_path, registered, encoders):
    context, target = encoders
    write_full_checkpoint(tmp_path / TEST_WEIGHTS, context, target)

    model, _ = api.load_pretrained_model(registered, pretrained_dir=str(tmp_path), download=False, img_size=112)

    assert model.pos_embed.shape == (1, (112 // PATCH_SIZE) ** 2, EMBED_DIM)
    with torch.no_grad():
        out = model(torch.randn(1, 3, 112, 112))
    assert out.shape == (1, (112 // PATCH_SIZE) ** 2, EMBED_DIM)


def test_raises_on_architecture_mismatch(tmp_path, registered, encoders):
    """A half-loaded encoder must never evaluate silently."""
    context, target = encoders
    truncated = {k: v for k, v in _ddp(target.state_dict()).items() if "blocks.11" not in k}
    torch.save({"target_encoder": truncated, "epoch": 300}, tmp_path / TEST_WEIGHTS)

    with pytest.raises(RuntimeError, match="Architecture mismatch"):
        api.load_pretrained_model(registered, pretrained_dir=str(tmp_path), download=False)
