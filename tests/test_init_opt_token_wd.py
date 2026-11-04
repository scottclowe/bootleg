"""
``optimization.wd_exclude_tokens`` / ``init_opt(wd_exclude_tokens=...)``.

42f3cf4 (2025-12-10) moved token parameters (CLS, registers, mask tokens) out of the
weight-decay groups. ``wd_exclude_tokens=False`` restores the earlier grouping, which
is also upstream I-JEPA's (``('bias' not in n) and (len(p.shape) != 1)``), so runs can
match siblings trained before that change. The default must stay the current grouping.
"""

import torch
import torch.nn as nn

from src.helper import init_opt


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 8))
        self.reg_tokens = nn.Parameter(torch.zeros(1, 4, 8))
        self.proj = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 8))
        self.embed = nn.Linear(8, 8)
        self.norm = nn.LayerNorm(8)


def _groups(**kwargs):
    enc, pred = Encoder(), Predictor()
    names = {id(p): f"enc.{n}" for n, p in enc.named_parameters()}
    names.update({id(p): f"pred.{n}" for n, p in pred.named_parameters()})
    optimizer = init_opt(
        enc, pred, iterations_per_epoch=10, lr_start=1e-4, lr_ref=1e-3, warmup=1, num_epochs=2, **kwargs
    )[0]
    return [sorted(names[id(p)] for p in g["params"]) for g in optimizer.param_groups]


def _legacy_groups():
    """The pre-42f3cf4 predicate, verbatim, in the same enc_wd, pred_wd, enc_no_wd, pred_no_wd order."""
    enc, pred = Encoder(), Predictor()
    wd = lambda n, p: ("bias" not in n) and (len(p.shape) != 1)  # noqa: E731
    return [
        sorted(f"enc.{n}" for n, p in enc.named_parameters() if wd(n, p)),
        sorted(f"pred.{n}" for n, p in pred.named_parameters() if wd(n, p)),
        sorted(f"enc.{n}" for n, p in enc.named_parameters() if not wd(n, p)),
        sorted(f"pred.{n}" for n, p in pred.named_parameters() if not wd(n, p)),
    ]


def test_default_excludes_tokens_from_weight_decay():
    enc_wd, pred_wd, enc_no_wd, pred_no_wd = _groups()
    assert enc_wd == ["enc.proj.weight"]
    assert pred_wd == ["pred.embed.weight"]
    assert enc_no_wd == sorted(["enc.cls_token", "enc.reg_tokens", "enc.proj.bias", "enc.norm.weight", "enc.norm.bias"])
    assert pred_no_wd == sorted(["pred.mask_token", "pred.embed.bias", "pred.norm.weight", "pred.norm.bias"])


def test_legacy_option_matches_pre_42f3cf4_grouping():
    groups = _groups(wd_exclude_tokens=False)
    assert groups == _legacy_groups()
    assert "pred.mask_token" in groups[1]
    assert "enc.cls_token" in groups[0]
