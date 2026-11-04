"""
CAPI through the I-JEPA linear probe's concat-last-4 readout.

CAPI's ``EncoderDecoder`` keeps its ViT trunk in ``.encoder`` (beside a separate
``.decoder``), and ``CAPIEncoderWrapper`` deliberately exposes no ``blocks`` of its
own (other evals branch on that attribute). The probe must still find the 24
encoder blocks, hook them, and read the token layout the wrapper declares:
16 registers first, then patches, no CLS token.

A tiny CAPI (64-d, 6 encoder blocks, 1 decoder block) stands in for ViT-L/14.
"""

import pytest
import torch

from evals._common.capi.api import CAPIEncoderWrapper
from evals._common.capi.models import EncoderDecoder
from evals.image_classification_ijepa.eval import MultiRepEncoder, _encoder_geometry
from src.knn import _find_blocks

DEPTH = 6
N_REG = 16
PATCH = 14
IMG = 56
EMBED = 64


@pytest.fixture
def wrapper():
    torch.manual_seed(0)
    model = EncoderDecoder(
        patch_size=PATCH,
        n_registers=N_REG,
        transformers_kwargs={
            "embed_dim": EMBED,
            "drop_path_rate": 0.0,
            "block_kwargs": {"attn_kwargs": {"num_heads": 4}},
        },
        encoder_kwargs={"depth": DEPTH},
        decoder_kwargs={"depth": 1},
    ).init_weights()
    return CAPIEncoderWrapper(model.eval())


def test_wrapper_exposes_no_blocks_of_its_own(wrapper):
    # Other evals (lr_decay, frozen probe, OOD, SAR...) branch on this attribute.
    assert not hasattr(wrapper, "blocks")
    assert _find_blocks(wrapper) is wrapper.model.encoder.blocks


def test_geometry(wrapper):
    assert _encoder_geometry(wrapper) == (DEPTH, 0, N_REG)


@torch.no_grad()
def test_cat4_readout_matches_capi_token_layout(wrapper):
    imgs = torch.randn(2, 3, IMG, IMG)
    keys = [f"block{i}.out" for i in range(DEPTH - 4, DEPTH)]
    out = MultiRepEncoder(wrapper, keys)(imgs)

    n_tokens = N_REG + (IMG // PATCH) ** 2
    assert out.shape == (2, n_tokens, 4 * EMBED)

    # The last block's output, through CAPI's own final norm, is exactly what the
    # wrapper returns as [registers | patches] -- so the prefix the probe drops
    # really is the 16 registers.
    last = out[..., -EMBED:]
    torch.testing.assert_close(wrapper.model.enc_norm(last), wrapper(imgs))

    # And the four slices are the trunk's own per-block outputs, oldest first.
    x, coords, _ = wrapper.model.prepare_tokens_and_drop(imgs, None)
    ref = wrapper.model.encoder(x, coords=coords, return_layers=set(range(DEPTH - 3, DEPTH + 1)))
    expected = torch.cat([ref[i] for i in range(DEPTH - 3, DEPTH + 1)], dim=-1)
    torch.testing.assert_close(out, expected)
