"""
Batched per-sample LoRA adapters for TTT.

The standard TTT-MAE protocol adapts the encoder's full weights for each test
image independently, which requires a separate forward/backward pass per image.
With the canonical ttt_batch_size=16 this leaves the GPU badly under-utilized.

Here we instead adapt a rank-r LoRA residual on top of the frozen pretrained
weights, with *one adapter per test image*. Up to ``num_samples`` images share
the main forward for each SGD step, and the per-sample LoRA residual is applied
as a batched matmul. Compared to sequential single-sample TTT this amortizes
the cost of loading the frozen weights and of every kernel launch, at the cost
of restricting the adaptation family to low-rank residuals.

Shapes and conventions
----------------------
The wrapped module expects inputs whose leading dimension is divisible by S
(the current number of active samples). The leading dim is interpreted as
``(S, B)`` where B is the per-sample inner batch (masked copies). The LoRA
path reshapes the input so per-sample ``bmm`` can be used; the frozen main
matmul sees a single flat ``(S*B, ..., D)`` tensor.
"""

import math
from typing import Iterable, List

import torch
import torch.nn as nn


class BatchedLoRALinear(nn.Module):
    """Linear layer with one rank-r LoRA adapter per sample.

    Wraps an existing ``nn.Linear``; its weights are frozen. Adds two
    parameters of shape ``(num_samples, in_features, rank)`` and
    ``(num_samples, rank, out_features)``; the i-th slice is the adapter for
    the i-th sample in the current batch. Output = base(x) + alpha/r * x Aᵢ Bᵢ.

    Parameters
    ----------
    base_linear : nn.Linear
        The frozen base linear layer (weights/bias kept unchanged).
    num_samples : int
        Maximum number of simultaneously-adapted samples S.
    rank : int
        LoRA rank r.
    alpha : float, optional
        LoRA scaling; effective scale is ``alpha / rank``. Defaults to ``rank``
        (so the initial scaling is 1.0).
    """

    def __init__(self, base_linear: nn.Linear, num_samples: int, rank: int, alpha: float = None):
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")

        self.base = base_linear
        self.num_samples = num_samples
        self.rank = rank
        self.alpha = float(rank) if alpha is None else float(alpha)
        self.scaling = self.alpha / rank

        in_f = base_linear.in_features
        out_f = base_linear.out_features
        self.in_features = in_f
        self.out_features = out_f

        factory = {
            "dtype": base_linear.weight.dtype,
            "device": base_linear.weight.device,
        }
        self.lora_A = nn.Parameter(torch.empty(num_samples, in_f, rank, **factory))
        self.lora_B = nn.Parameter(torch.zeros(num_samples, rank, out_f, **factory))

        for p in self.base.parameters():
            p.requires_grad_(False)

        # Starts at max; call ``set_active_samples`` at each new batch if smaller.
        self._active_samples = num_samples
        self.reset_lora()

    @property
    def active_samples(self) -> int:
        return self._active_samples

    def set_active_samples(self, s: int):
        if not (1 <= s <= self.num_samples):
            raise ValueError(f"active_samples must be in [1, {self.num_samples}], got {s}")
        self._active_samples = s

    @torch.no_grad()
    def reset_lora(self):
        """Standard LoRA init: Kaiming for A, zero for B so initial residual is 0."""
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)

        S = self._active_samples
        n_inputs = x.shape[0]
        if n_inputs % S != 0:
            raise RuntimeError(
                f"BatchedLoRALinear expects leading dim divisible by active_samples={S}, "
                f"got input with leading dim {n_inputs}. Call set_active_samples(S) before forward."
            )

        rest_shape = x.shape[1:-1]
        in_f = x.shape[-1]
        # (S*B, *rest, in) -> (S, B*prod(rest), in)
        x_sb = x.reshape(S, n_inputs // S, *rest_shape, in_f)
        x_sb = x_sb.reshape(S, -1, in_f)

        A = self.lora_A[:S]
        B = self.lora_B[:S]
        if A.dtype != x_sb.dtype:
            A = A.to(x_sb.dtype)
            B = B.to(x_sb.dtype)

        xa = torch.bmm(x_sb, A)  # (S, M, r)
        xab = torch.bmm(xa, B)  # (S, M, out)

        lora_out = xab.reshape(S, n_inputs // S, *rest_shape, self.out_features)
        lora_out = lora_out.reshape(n_inputs, *rest_shape, self.out_features)

        return out + lora_out * self.scaling

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features}, out={self.out_features}, "
            f"num_samples={self.num_samples}, rank={self.rank}, alpha={self.alpha}"
        )


def _should_wrap(name: str, parent_name: str, targets: Iterable[str]) -> bool:
    """Decide whether a Linear named ``name`` inside ``parent_name`` should be wrapped."""
    if not targets:
        return True
    full = f"{parent_name}.{name}" if parent_name else name
    for t in targets:
        # Match by exact suffix segment (e.g. "qkv", "proj", "fc1", "fc2") or any dotted substring.
        if full.endswith("." + t) or name == t or t in full.split("."):
            return True
    return False


def inject_lora(
    module: nn.Module,
    num_samples: int,
    rank: int,
    alpha: float = None,
    targets: Iterable[str] = ("qkv", "proj", "fc1", "fc2"),
    skip_substrings: Iterable[str] = (),
) -> int:
    """Replace selected ``nn.Linear`` descendants with :class:`BatchedLoRALinear`.

    Parameters
    ----------
    module : nn.Module
        Module to mutate in-place.
    num_samples, rank, alpha :
        Passed to :class:`BatchedLoRALinear`.
    targets :
        Linear submodule names to wrap (matched against leaf attribute name).
        Defaults cover the standard ViT Attention + MLP dense layers.
    skip_substrings :
        Substrings in the *full* dotted path that, if present, skip wrapping
        (e.g. pass ``("predictor_embed",)`` to keep the predictor's input
        projection in full precision).

    Returns
    -------
    int
        Number of layers wrapped.
    """
    wrapped = 0
    for parent_name, parent in list(module.named_modules()):
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, nn.Linear):
                continue
            full = f"{parent_name}.{child_name}" if parent_name else child_name
            if any(s in full for s in skip_substrings):
                continue
            if not _should_wrap(child_name, parent_name, targets):
                continue
            wrapper = BatchedLoRALinear(child, num_samples=num_samples, rank=rank, alpha=alpha)
            setattr(parent, child_name, wrapper)
            wrapped += 1
    return wrapped


def reset_all_lora(module: nn.Module):
    """Reinitialize A (Kaiming) and B (zero) on every :class:`BatchedLoRALinear`."""
    for m in module.modules():
        if isinstance(m, BatchedLoRALinear):
            m.reset_lora()


def set_active_samples(module: nn.Module, s: int):
    """Set the active-sample count on every :class:`BatchedLoRALinear` under ``module``."""
    for m in module.modules():
        if isinstance(m, BatchedLoRALinear):
            m.set_active_samples(s)


def collect_lora_params(*modules: nn.Module) -> List[nn.Parameter]:
    """Return all trainable LoRA parameters across the given modules."""
    params = []
    seen = set()
    for module in modules:
        if module is None:
            continue
        for m in module.modules():
            if isinstance(m, BatchedLoRALinear):
                for p in (m.lora_A, m.lora_B):
                    if id(p) in seen:
                        continue
                    seen.add(id(p))
                    params.append(p)
    return params


def freeze_non_lora(module: nn.Module):
    """Freeze everything under ``module`` except LoRA adapter params."""
    for p in module.parameters():
        p.requires_grad_(False)
    for m in module.modules():
        if isinstance(m, BatchedLoRALinear):
            m.lora_A.requires_grad_(True)
            m.lora_B.requires_grad_(True)


def count_lora_modules(module: nn.Module) -> int:
    return sum(1 for m in module.modules() if isinstance(m, BatchedLoRALinear))
