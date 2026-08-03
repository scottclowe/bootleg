"""Tests for gradient accumulation in the I-JEPA linear-probe eval.

Two things need to hold for ``optimization.accum_steps`` to be a pure
memory/compute trade rather than a change of recipe:

1. ``resolve_accum_steps`` maps the two equivalent config knobs onto the same
   (accum_steps, micro_batch_size) pair, and rejects settings that would silently
   change the effective batch.
2. Accumulating ``k`` micro-batches and stepping once is numerically identical to
   one step on the concatenated batch -- including through LARS, whose trust ratio
   is computed from the gradient norm at step time.
"""

import copy

import pytest
import torch

from evals.image_classification_ijepa.eval import IJEPALinearProbe, resolve_accum_steps
from evals.image_classification_ijepa.lars import LARS

# ============================================================
# 1. Config resolution
# ============================================================


def test_defaults_to_no_accumulation():
    assert resolve_accum_steps(None, None, 2048) == (1, 2048)


def test_accum_steps_gives_micro_batch():
    assert resolve_accum_steps(8, None, 2048) == (8, 256)


def test_micro_batch_size_gives_accum_steps():
    assert resolve_accum_steps(None, 256, 2048) == (8, 256)


def test_consistent_pair_is_accepted():
    assert resolve_accum_steps(8, 256, 2048) == (8, 256)


def test_inconsistent_pair_is_rejected():
    with pytest.raises(ValueError, match="disagree"):
        resolve_accum_steps(4, 256, 2048)


@pytest.mark.parametrize("accum_steps", [3, 7, 5])
def test_indivisible_accum_steps_rejected(accum_steps):
    with pytest.raises(ValueError, match="must divide"):
        resolve_accum_steps(accum_steps, None, 2048)


def test_indivisible_micro_batch_rejected():
    with pytest.raises(ValueError, match="must divide"):
        resolve_accum_steps(None, 300, 2048)


@pytest.mark.parametrize("bad", [0, -1])
def test_nonpositive_values_rejected(bad):
    with pytest.raises(ValueError, match=">= 1"):
        resolve_accum_steps(bad, None, 2048)
    with pytest.raises(ValueError, match=">= 1"):
        resolve_accum_steps(None, bad, 2048)


# ============================================================
# 2. Numerical equivalence of accumulation to the full batch
# ============================================================

B, N, D, N_CLS = 32, 10, 16, 7
PREFIX, CLS = 5, 1
ACCUM = 4


def make_probe(use_bn, readout="avg"):
    torch.manual_seed(0)
    return IJEPALinearProbe(
        in_dim=D,
        num_classes=N_CLS,
        prefix_tokens=PREFIX,
        cls_tokens=CLS,
        readout=readout,
        use_bn=use_bn,
        feat_slice=(0, D),
    )


def make_batch():
    torch.manual_seed(1)
    return torch.randn(B, N, D), torch.randint(0, N_CLS, (B,))


def run_full_batch(probe, feats, labels, lr, wd):
    opt = LARS(probe.parameters(), lr=lr, weight_decay=wd)
    loss = torch.nn.functional.cross_entropy(probe(feats), labels)
    loss.backward()
    opt.step()
    opt.zero_grad()
    return probe


def run_accumulated(probe, feats, labels, lr, wd, accum_steps=ACCUM):
    """Mirror run_one_epoch: divide each micro-batch loss, step once at the end."""
    opt = LARS(probe.parameters(), lr=lr, weight_decay=wd)
    micro = B // accum_steps
    for i in range(accum_steps):
        sl = slice(i * micro, (i + 1) * micro)
        loss = torch.nn.functional.cross_entropy(probe(feats[sl]), labels[sl])
        (loss / accum_steps).backward()
    opt.step()
    opt.zero_grad()
    return probe


@pytest.mark.parametrize("readout", ["avg", "cls"])
@pytest.mark.parametrize("wd", [0.0, 5e-4])
def test_linear_head_accumulation_is_exact(readout, wd):
    feats, labels = make_batch()
    full = run_full_batch(make_probe(use_bn=False, readout=readout), feats, labels, lr=3.2, wd=wd)
    accum = run_accumulated(make_probe(use_bn=False, readout=readout), feats, labels, lr=3.2, wd=wd)
    for (name, p_full), p_accum in zip(full.named_parameters(), accum.parameters()):
        torch.testing.assert_close(p_full, p_accum, rtol=1e-5, atol=1e-6, msg=f"mismatch in {name}")


def test_linear_head_accumulation_exact_over_several_steps():
    """The equivalence must survive LARS momentum, not just a single step."""
    feats, labels = make_batch()
    full, accum = make_probe(use_bn=False), make_probe(use_bn=False)
    opt_full = LARS(full.parameters(), lr=3.2, weight_decay=5e-4)
    opt_accum = LARS(accum.parameters(), lr=3.2, weight_decay=5e-4)
    micro = B // ACCUM
    for _ in range(5):
        torch.nn.functional.cross_entropy(full(feats), labels).backward()
        opt_full.step()
        opt_full.zero_grad()
        for i in range(ACCUM):
            sl = slice(i * micro, (i + 1) * micro)
            (torch.nn.functional.cross_entropy(accum(feats[sl]), labels[sl]) / ACCUM).backward()
        opt_accum.step()
        opt_accum.zero_grad()
    for (name, p_full), p_accum in zip(full.named_parameters(), accum.parameters()):
        torch.testing.assert_close(p_full, p_accum, rtol=1e-5, atol=1e-6, msg=f"mismatch in {name}")


def _accumulate_without_dividing(probe, feats, labels, lr, wd):
    opt = LARS(probe.parameters(), lr=lr, weight_decay=wd)
    micro = B // ACCUM
    for i in range(ACCUM):
        sl = slice(i * micro, (i + 1) * micro)
        torch.nn.functional.cross_entropy(probe(feats[sl]), labels[sl]).backward()
    opt.step()
    return probe


@pytest.mark.parametrize("wd", [0.0, 5e-4])
def test_forgetting_the_division_is_detectable(wd):
    """Guard the guard: dropping the 1/accum_steps must change the outcome.

    *Where* it shows up is LARS-specific, and worth knowing before trusting a
    spot-check of the weights. LARS divides the update by its own norm
    (``q = tc * ||p|| / ||dp||``), so a 2-D parameter's step is invariant to a
    constant rescaling of the gradient: summing instead of averaging the
    micro-batch losses moves ``fc.weight`` by ~1e-8 on a ~2.5e-2 weight, i.e. not
    at all. (Weight decay breaks the invariance in principle, since
    ``dp = grad + wd * p`` reweights the two terms, but at these parameter norms
    the effect stays around 1e-8 too.) The 1-D ``fc.bias`` is excluded from the
    trust-ratio adaptation, so it takes the full ``accum_steps`` overshoot and is
    where the bug is actually visible.
    """
    feats, labels = make_batch()
    full = run_full_batch(make_probe(use_bn=False), feats, labels, lr=3.2, wd=wd)
    bad = _accumulate_without_dividing(make_probe(use_bn=False), feats, labels, lr=3.2, wd=wd)
    assert (full.fc.bias - bad.fc.bias).abs().max() > 0.1 * full.fc.bias.abs().max().clamp(min=1.0)


def test_bn_head_accumulation_is_close_but_not_exact():
    """BN normalizes per micro-batch, so the bn heads only approximately match."""
    feats, labels = make_batch()
    full = run_full_batch(make_probe(use_bn=True), feats, labels, lr=3.2, wd=0.0)
    accum = run_accumulated(make_probe(use_bn=True), feats, labels, lr=3.2, wd=0.0)
    assert not torch.allclose(full.fc.weight, accum.fc.weight, rtol=1e-6, atol=1e-8)
    torch.testing.assert_close(full.fc.weight, accum.fc.weight, rtol=0.5, atol=0.05)


# ============================================================
# 3. DDP sync context selection
# ============================================================


class _FakeDDP:
    """Stands in for DistributedDataParallel: records whether no_sync() was entered."""

    def __init__(self, static_graph=False):
        self.static_graph = static_graph
        self.no_sync_entered = 0

    def no_sync(self):
        self.no_sync_entered += 1
        return copy.copy(_NullCtx())


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def test_grad_sync_context_skips_allreduce_between_micro_batches():
    from evals.image_classification_frozen.eval import grad_sync_context

    mod = _FakeDDP(static_graph=False)
    with grad_sync_context(mod, sync=False):
        pass
    assert mod.no_sync_entered == 1
    with grad_sync_context(mod, sync=True):
        pass
    assert mod.no_sync_entered == 1, "no_sync must not be used on the optimizer-step micro-batch"


def test_grad_sync_context_refuses_no_sync_under_static_graph():
    from evals.image_classification_frozen.eval import grad_sync_context

    mod = _FakeDDP(static_graph=True)
    with grad_sync_context(mod, sync=False):
        pass
    assert mod.no_sync_entered == 0


def test_grad_sync_context_handles_plain_modules():
    from evals.image_classification_frozen.eval import grad_sync_context

    with grad_sync_context(torch.nn.Linear(2, 2), sync=False):
        pass
