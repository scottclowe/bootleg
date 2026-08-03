"""
Tests for the SimDINOv2 third-party loader (``evals/_common/simdinov2/api.py``).

The released checkpoints are 350 MB-1.2 GB full training states on Google Drive,
so every test here registers a tiny stand-in (``simdinov2_test``) in the loader's
model tables and writes a synthetic checkpoint with the same *structure* as the
real ones: a ``teacher`` state dict whose backbone keys are ``backbone.``-
prefixed and whose blocks are in DINOv2's chunked ``blocks.{chunk}.{index}.``
layout, alongside a ``student`` and optimizer state.

That structure was confirmed separately by downloading
``simdinov2_vitb16.pth`` and dumping its keys. What is exercised here is the
loader's own logic: name resolution, the chunked-to-flat key remap, dropping the
projection heads while keeping the register tokens, and the strict architecture
check.

The same code path loads the SimDINO repository's DINOv2 ImageNet-1k baselines
(``dinov2_vitb16_in1k`` / ``dinov2_vitl16_in1k``), which is covered here too:
those also carry four register tokens, which an earlier non-strict loader
silently discarded.
"""

import os

import pytest
import torch

from evals._common.dinov2 import api as dinov2_api
from evals._common.simdinov2 import api

# Cheap stand-in, shaped like the real checkpoints: patch 16, 4 registers,
# LayerScale, chunked blocks.
EMBED_DIM = 96
DEPTH = 4
NUM_HEADS = 4
PATCH_SIZE = 16
IMG_SIZE = 64
BLOCK_CHUNKS = 4
NUM_PATCHES = (IMG_SIZE // PATCH_SIZE) ** 2
NUM_REGISTERS = api.SIMDINO_REPO_ARCH["num_register_tokens"]

TEST_MODEL = "simdinov2_test"
TEST_WEIGHTS = "TEST.pth"
TEST_CONFIG = {
    "embed_dim": EMBED_DIM,
    "depth": DEPTH,
    "num_heads": NUM_HEADS,
    "patch_size": PATCH_SIZE,
}

# Building the stand-in needs the upstream DINOv2 source, which torch.hub caches
# on first use. Skip rather than reach for the network from a test.
_HAVE_DINOV2_SOURCE = os.path.isdir(os.path.join(torch.hub.get_dir(), dinov2_api.DINOV2_HUB_DIR_NAME))
needs_dinov2_source = pytest.mark.skipif(
    not _HAVE_DINOV2_SOURCE,
    reason="the upstream DINOv2 source is not cached by torch.hub",
)


@pytest.fixture
def backbone(monkeypatch):
    """An untrained stand-in backbone, built at the stand-in's pretrain size."""
    monkeypatch.setattr(api, "PRETRAIN_IMG_SIZE", IMG_SIZE)
    torch.manual_seed(0)
    return api.build_dinov2_vit(
        embed_dim=EMBED_DIM,
        depth=DEPTH,
        num_heads=NUM_HEADS,
        patch_size=PATCH_SIZE,
        img_size=IMG_SIZE,
        download=False,
        **api.SIMDINO_REPO_ARCH,
    )


@pytest.fixture
def registered(monkeypatch):
    """Register the ``simdinov2_test`` stand-in, reverting the tables afterwards."""
    monkeypatch.setitem(api.model_name_to_gdrive_id, TEST_MODEL, "TESTFILEID")
    monkeypatch.setitem(api.model_name_to_url, TEST_MODEL, "https://drive.google.com/file/d/TESTFILEID/view")
    monkeypatch.setitem(api.model_name_to_weights, TEST_MODEL, TEST_WEIGHTS)
    monkeypatch.setitem(api.MODEL_CONFIGS, TEST_MODEL, TEST_CONFIG)
    return TEST_MODEL


def to_simdino_keys(state_dict, depth=DEPTH, block_chunks=BLOCK_CHUNKS):
    """Rewrite a flat backbone state dict the way a SimDINO checkpoint stores it."""
    chunk_size = depth // block_chunks
    out = {}
    for key, value in state_dict.items():
        if key.startswith("blocks."):
            # blocks.{index}.rest -> blocks.{chunk}.{index}.rest; the absolute
            # index is kept, because upstream pads each chunk with Identities.
            index = int(key.split(".")[1])
            key = f"blocks.{index // chunk_size}.{key.removeprefix('blocks.')}"
        out[f"backbone.{key}"] = value
    return out


def write_checkpoint(path, backbone, head_prefixes=("dino_head.",)):
    """Write a synthetic full training state shaped like a released checkpoint."""
    teacher = to_simdino_keys(backbone.state_dict())
    for prefix in head_prefixes:
        teacher[f"{prefix}mlp.0.weight"] = torch.zeros(8, EMBED_DIM)
        teacher[f"{prefix}mlp.0.bias"] = torch.zeros(8)
    torch.save(
        {
            "teacher": teacher,
            "student": dict(teacher),
            "optimizer": {"step": torch.tensor(1)},
            "iteration": torch.tensor(1000),
        },
        path,
    )


# ---------------------------------------------------------------------------
# Name resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "given,expected",
    [
        ("simdinov2_vitb16", "simdinov2_vitb16"),
        ("SimDINOv2_ViTL16", "simdinov2_vitl16"),
        ("vitb16", "simdinov2_vitb16"),
        ("vitl16", "simdinov2_vitl16"),
        ("base", "simdinov2_vitb16"),
        ("large", "simdinov2_vitl16"),
        ("simdinov2_vitb16.pth", "simdinov2_vitb16"),
    ],
)
def test_canonicalize(given, expected):
    assert api._canonicalize(given) == expected


def test_canonicalize_rejects_unreleased_size():
    # SimDINOv2 released ViT-B and ViT-L only; asking for anything else must
    # fail loudly rather than silently resolving to a different checkpoint.
    with pytest.raises(ValueError, match="Unrecognized SimDINOv2 model"):
        api._canonicalize("vits16")


def test_infer_model_type():
    from evals._common.third_party import infer_model_type

    assert infer_model_type("simdinov2_vitb16") == "simdinov2"
    assert infer_model_type("SimDINOv2_vitl16") == "simdinov2"
    # Must not shadow, or be shadowed by, the other DINO families.
    assert infer_model_type("dinov2_vitl14_reg") == "dinov2"
    assert infer_model_type("dinov2_vitb16_in1k") == "dinov2"
    assert infer_model_type("dino_vitb16") == "dino"


# ---------------------------------------------------------------------------
# State dict conversion
# ---------------------------------------------------------------------------


def test_convert_state_dict_flattens_chunked_blocks():
    state_dict = {
        "backbone.blocks.0.0.attn.qkv.weight": torch.zeros(1),
        "backbone.blocks.1.1.attn.qkv.weight": torch.zeros(1),
        "backbone.blocks.3.11.ls1.gamma": torch.zeros(1),
    }
    converted = api.convert_state_dict(state_dict)
    assert set(converted) == {
        "blocks.0.attn.qkv.weight",
        "blocks.1.attn.qkv.weight",
        "blocks.11.ls1.gamma",
    }


def test_convert_state_dict_keeps_registers_and_drops_heads():
    state_dict = {
        "backbone.cls_token": torch.zeros(1, 1, EMBED_DIM),
        "backbone.register_tokens": torch.zeros(1, NUM_REGISTERS, EMBED_DIM),
        "backbone.pos_embed": torch.zeros(1, 1 + NUM_PATCHES, EMBED_DIM),
        "dino_head.mlp.0.weight": torch.zeros(8, EMBED_DIM),
        "ibot_head.mlp.0.weight": torch.zeros(8, EMBED_DIM),
    }
    converted = api.convert_state_dict(state_dict)
    assert set(converted) == {"cls_token", "register_tokens", "pos_embed"}
    assert converted["register_tokens"].shape == (1, NUM_REGISTERS, EMBED_DIM)


def test_convert_state_dict_rejects_a_checkpoint_with_no_backbone():
    with pytest.raises(ValueError, match="No 'backbone.' weights"):
        api.convert_state_dict({"dino_head.mlp.0.weight": torch.zeros(1)})


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


@needs_dinov2_source
def test_loads_teacher_backbone(tmp_path, registered, backbone):
    write_checkpoint(tmp_path / TEST_WEIGHTS, backbone)

    model, config = api.load_pretrained_model(
        registered,
        pretrained_dir=str(tmp_path),
        download=False,
        img_size=IMG_SIZE,
    )

    loaded = model.model.state_dict()
    assert set(loaded) == set(backbone.state_dict())
    for key, value in backbone.state_dict().items():
        assert torch.equal(loaded[key], value), f"backbone mismatch at {key}"

    assert config == {
        "model_name": TEST_MODEL,
        "patch_size": PATCH_SIZE,
        "cls_tokens": 1,
        "reg_tokens": NUM_REGISTERS,
        "use_rope": False,
        "use_layer_scale": True,
        "dataset_name": "ImageNet-1k",
    }
    assert model.grid_size == (IMG_SIZE // PATCH_SIZE, IMG_SIZE // PATCH_SIZE)


@needs_dinov2_source
def test_forward_returns_cls_registers_and_patches(tmp_path, registered, backbone):
    write_checkpoint(tmp_path / TEST_WEIGHTS, backbone)
    model, _ = api.load_pretrained_model(
        registered,
        pretrained_dir=str(tmp_path),
        download=False,
        img_size=IMG_SIZE,
    )
    with torch.no_grad():
        out = model(torch.randn(2, 3, IMG_SIZE, IMG_SIZE))
    assert out.shape == (2, 1 + NUM_REGISTERS + NUM_PATCHES, EMBED_DIM)


@needs_dinov2_source
def test_missing_weights_raise_rather_than_loading_partially(tmp_path, registered, backbone):
    # A truncated checkpoint must fail, not quietly leave blocks at their
    # random initialization.
    path = tmp_path / TEST_WEIGHTS
    write_checkpoint(path, backbone)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    checkpoint["teacher"] = {k: v for k, v in checkpoint["teacher"].items() if not k.startswith("backbone.blocks.3.")}
    torch.save(checkpoint, path)

    with pytest.raises(RuntimeError, match="[Mm]issing key"):
        api.load_pretrained_model(registered, pretrained_dir=str(tmp_path), download=False, img_size=IMG_SIZE)


@needs_dinov2_source
def test_unchunked_checkpoint_also_loads(tmp_path, registered, backbone):
    # The remap must be a no-op on an already-flat checkpoint, so a model saved
    # with block_chunks=0 loads through the same path.
    flat = {f"backbone.{k}": v for k, v in backbone.state_dict().items()}
    torch.save({"teacher": flat}, tmp_path / TEST_WEIGHTS)

    model, _ = api.load_pretrained_model(
        registered,
        pretrained_dir=str(tmp_path),
        download=False,
        img_size=IMG_SIZE,
    )
    assert torch.equal(model.model.state_dict()["cls_token"], backbone.state_dict()["cls_token"])


@needs_dinov2_source
def test_dinov2_in1k_baselines_keep_their_register_tokens(tmp_path, monkeypatch, backbone):
    # The SimDINO repo's DINOv2 baselines are trained with the same four
    # register tokens. Loading them through the dinov2 family must report and
    # retain them, not drop them as unexpected keys.
    name = "dinov2_test_in1k"
    monkeypatch.setitem(dinov2_api.model_name_to_gdrive_id, name, "TESTFILEID")
    monkeypatch.setitem(dinov2_api.model_name_to_url, name, "https://drive.google.com/file/d/TESTFILEID/view")
    monkeypatch.setitem(dinov2_api.model_name_to_weights, name, TEST_WEIGHTS)
    monkeypatch.setitem(dinov2_api.MODEL_CONFIGS, "test_in1k", TEST_CONFIG)
    monkeypatch.setattr(dinov2_api, "GDRIVE_MODELS", dinov2_api.GDRIVE_MODELS | {name})

    # Real baselines carry both projection heads; SimDINOv2's carry only one.
    write_checkpoint(tmp_path / TEST_WEIGHTS, backbone, head_prefixes=("dino_head.", "ibot_head."))

    model, config = dinov2_api.load_pretrained_model(
        name,
        pretrained_dir=str(tmp_path),
        download=False,
        img_size=IMG_SIZE,
    )

    assert config["reg_tokens"] == NUM_REGISTERS
    assert model.num_register_tokens == NUM_REGISTERS
    assert torch.equal(model.model.state_dict()["register_tokens"], backbone.state_dict()["register_tokens"])
    with torch.no_grad():
        out = model(torch.randn(1, 3, IMG_SIZE, IMG_SIZE))
    assert out.shape == (1, 1 + NUM_REGISTERS + NUM_PATCHES, EMBED_DIM)
