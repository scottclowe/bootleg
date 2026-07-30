"""Convert DeepMind's JAX/Haiku BYOL checkpoints into PyTorch state dicts.

BYOL was only ever released as JAX pickles, so the weights have to be
translated before they can be evaluated here. Three things differ between the
Haiku ResNet-50 and torchvision's:

1. **Key names.** Haiku uses ``res_net50/~/block_group_{g}/~/block_{b}/~/conv_{i}``
   with ``w`` / ``scale`` / ``offset`` leaves, torchvision uses
   ``layer{g+1}.{b}.conv{i+1}.weight`` with ``weight`` / ``bias``.
2. **Tensor layout.** Haiku convolution kernels are HWIO and its BatchNorm
   scales are ``(1, 1, 1, C)``; PyTorch wants OIHW and ``(C,)``.
3. **Batch-norm statistics.** Haiku stores a bias-corrected exponential moving
   average as ``{mean,var}_ema/average``, which is what its BatchNorm uses at
   test time, so those become ``running_mean`` / ``running_var``.

The block structure itself lines up exactly: Haiku's ``BlockV1`` with
``bottleneck=True`` puts the stride on the 3x3 convolution and on the shortcut
projection, i.e. the same "ResNet-B" layout torchvision uses, and its
batch-norm epsilon (1e-5) matches PyTorch's default.

The remaining difference is padding, which :func:`to_same_padding` handles
separately.

References
----------
- Paper: "Bootstrap Your Own Latent", Grill et al., NeurIPS 2020.
  https://arxiv.org/abs/2006.07733
- Code: https://github.com/google-deepmind/deepmind-research/tree/master/byol
"""

import io
import logging
import pickle
import re
from collections import namedtuple

import numpy as np
import torch
import torch.nn as nn
from timm.layers import Conv2dSame
from timm.layers.pool2d_same import MaxPool2dSame

logger = logging.getLogger(__name__)

# Haiku parameter paths look like
#   res_net50/~/block_group_2/~/block_4/~/conv_1
# and, for the widened variants, the module is still named `res_net50`.
_BLOCK_RE = re.compile(r"^res_net\d+/~/block_group_(\d+)/~/block_(\d+)/~/(\w+)$")
_STEM_RE = re.compile(r"^res_net\d+/~/(initial_conv|initial_batchnorm)$")

# Haiku's leaf name -> torchvision's submodule name, within a bottleneck block.
_BLOCK_SUBMODULES = {
    "conv_0": "conv1",
    "conv_1": "conv2",
    "conv_2": "conv3",
    "batchnorm_0": "bn1",
    "batchnorm_1": "bn2",
    "batchnorm_2": "bn3",
    "shortcut_conv": "downsample.0",
    "shortcut_batchnorm": "downsample.1",
}


class _HaikuShim(dict):
    """Stand-in for Haiku's immutable mappings, which we cannot import."""

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.update(state)
        elif isinstance(state, (list, tuple)):
            for item in state:
                if isinstance(item, dict):
                    self.update(item)


class _ModuleRef:
    """A module named by the pickle but deliberately not imported."""

    def __init__(self, name):
        self.name = name


class _RestrictedUnpickler(pickle.Unpickler):
    """
    Unpickle a BYOL checkpoint without JAX, Haiku or dill installed.

    The checkpoint references ``haiku._src.data_structures.frozendict`` and the
    experiment's ``BYOLState`` NamedTuple; the former is substituted with a plain
    dict shim, the latter rebuilt with :func:`collections.namedtuple`. It was
    also written by ``dill``, which saves plain globals as
    ``_get_attr(_import_module('<module>'), '<name>')``; those two helpers are
    reimplemented here so the lookup still passes through the allowlist below.

    Every remaining global is resolved normally by ``pickle``, but only if it is
    on the allowlist, so a tampered checkpoint cannot use this loader to import
    or call something arbitrary.
    """

    # Modules whose classes are replaced by dict shims.
    _SHIMMED_MODULES = ("haiku", "jax", "jaxlib", "chex", "optax", "byol")
    # The only real globals a weights pickle legitimately needs. numpy's array
    # reconstructor moved namespaces in numpy 2, hence both spellings.
    _ALLOWED = {
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"),
        ("numpy.core._multiarray_umath", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "scalar"),
        ("numpy._core._multiarray_umath", "_reconstruct"),
        ("_codecs", "encode"),
        ("collections", "OrderedDict"),
        ("builtins", "dict"),
        ("builtins", "list"),
        ("builtins", "tuple"),
    }

    def find_class(self, module, name):
        if module.split(".")[0] == "dill":
            helper = self._DILL_HELPERS.get(name)
            if helper is None:
                raise pickle.UnpicklingError(f"Refusing to load dill helper '{name}' from a BYOL checkpoint.")
            return getattr(self, helper)
        if module.split(".")[0] in self._SHIMMED_MODULES:
            return type(f"_Shim_{name}", (_HaikuShim,), {})
        if (module, name) in self._ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Refusing to load '{module}.{name}' from a BYOL checkpoint.")

    def _dill_import_module(self, name, safe=False):
        """Name a module without importing it; resolution is deferred to _get_attr."""
        return _ModuleRef(name)

    def _dill_get_attr(self, obj, name, default=None):
        """Resolve ``<module>.<name>``, subject to the same allowlist as find_class."""
        if not isinstance(obj, _ModuleRef):
            raise pickle.UnpicklingError("Refusing to resolve an attribute of a non-module in a BYOL checkpoint.")
        return self.find_class(obj.name, name)

    def _dill_create_namedtuple(self, name, fieldnames, modulename, defaults=None):
        """Rebuild a NamedTuple class (BYOL's experiment state) without importing it."""
        return namedtuple(name, fieldnames, defaults=defaults)

    _DILL_HELPERS = {
        "_import_module": "_dill_import_module",
        "_get_attr": "_dill_get_attr",
        "_create_namedtuple": "_dill_create_namedtuple",
    }


def load_jax_checkpoint(path):
    """
    Read a BYOL JAX checkpoint into plain Python containers.

    Parameters
    ----------
    path : str
        Path to the ``.pkl`` file.

    Returns
    -------
    online_params : dict
        Mapping from Haiku module path to ``{'w'|'scale'|'offset': ndarray}``.
    online_state : dict
        Mapping from Haiku module path to the batch-norm EMA state.

    Notes
    -----
    BYOL's ``BYOLState`` is
    ``(online_params, target_params, online_state, target_state, opt_state)``.
    We take the *online* network: that is what BYOL's own linear-evaluation
    experiment loads as its frozen backbone.
    """
    with open(path, "rb") as f:
        checkpoint = _RestrictedUnpickler(io.BytesIO(f.read())).load()

    experiment_state = checkpoint["experiment_state"]
    fields = list(experiment_state)
    if len(fields) != 5:
        raise ValueError(f"Expected a 5-field BYOL experiment state, got {len(fields)} fields from {path}.")
    online_params, _target_params, online_state, _target_state, _opt_state = fields
    return dict(online_params), dict(online_state)


def _conv_weight(array):
    """Convert a Haiku HWIO convolution kernel to PyTorch's OIHW layout."""
    return torch.from_numpy(np.asarray(array)).permute(3, 2, 0, 1).contiguous()


def _bn_vector(array):
    """Flatten a Haiku ``(1, 1, 1, C)`` batch-norm vector to ``(C,)``."""
    return torch.from_numpy(np.asarray(array)).reshape(-1).contiguous()


def _torch_module_path(haiku_path):
    """
    Map a Haiku ResNet module path onto its torchvision counterpart.

    Returns None for modules that are not part of the backbone (the projector,
    predictor and online classifier).
    """
    stem = _STEM_RE.match(haiku_path)
    if stem:
        return "conv1" if stem.group(1) == "initial_conv" else "bn1"

    block = _BLOCK_RE.match(haiku_path)
    if block:
        group, index, leaf = int(block.group(1)), int(block.group(2)), block.group(3)
        if leaf not in _BLOCK_SUBMODULES:
            raise ValueError(f"Unrecognized BYOL block submodule '{leaf}' in '{haiku_path}'.")
        return f"layer{group + 1}.{index}.{_BLOCK_SUBMODULES[leaf]}"

    return None


def convert_backbone(online_params, online_state):
    """
    Build a torchvision-style ResNet state dict from BYOL's online network.

    Parameters
    ----------
    online_params : dict
        Haiku parameters, as returned by :func:`load_jax_checkpoint`.
    online_state : dict
        Haiku state (batch-norm EMAs), as returned by :func:`load_jax_checkpoint`.

    Returns
    -------
    dict
        ``{key: torch.Tensor}`` ready to load into a ``WidenedResNet``.
    """
    state_dict = {}

    for haiku_path, leaves in online_params.items():
        torch_path = _torch_module_path(haiku_path)
        if torch_path is None:
            continue
        if "w" in leaves:
            state_dict[f"{torch_path}.weight"] = _conv_weight(leaves["w"])
        else:
            state_dict[f"{torch_path}.weight"] = _bn_vector(leaves["scale"])
            state_dict[f"{torch_path}.bias"] = _bn_vector(leaves["offset"])

    # Batch-norm running statistics live in the state tree, one level deeper:
    #   <module path>/~/mean_ema  and  <module path>/~/var_ema
    # `average` is Haiku's bias-corrected EMA, i.e. the value its BatchNorm uses
    # when `is_training=False`; `hidden` is the uncorrected accumulator.
    for haiku_path, leaves in online_state.items():
        module_path, _, ema_name = haiku_path.rpartition("/~/")
        if ema_name not in ("mean_ema", "var_ema"):
            continue
        torch_path = _torch_module_path(module_path)
        if torch_path is None:
            continue
        buffer_name = "running_mean" if ema_name == "mean_ema" else "running_var"
        state_dict[f"{torch_path}.{buffer_name}"] = _bn_vector(leaves["average"])

    if not state_dict:
        raise ValueError("No ResNet weights found in the BYOL checkpoint.")

    return state_dict


def convert_classifier(online_params):
    """
    Extract BYOL's auxiliary online linear classifier, if present.

    BYOL trains a 1000-way linear classifier on the (stop-gradient) pooled
    representation during pretraining, purely to monitor progress. It is not the
    paper's linear-evaluation head, but it is a useful end-to-end check that the
    conversion is correct.

    Parameters
    ----------
    online_params : dict
        Haiku parameters, as returned by :func:`load_jax_checkpoint`.

    Returns
    -------
    dict or None
        ``{'weight': Tensor, 'bias': Tensor}`` in PyTorch layout, or None if the
        checkpoint has no classifier.
    """
    leaves = online_params.get("classifier")
    if leaves is None:
        return None
    # Haiku Linear stores (in_features, out_features); PyTorch wants the transpose.
    weight = torch.from_numpy(np.asarray(leaves["w"])).t().contiguous()
    bias = torch.from_numpy(np.asarray(leaves["b"])).contiguous()
    return {"weight": weight, "bias": bias}


def to_same_padding(module):
    """
    Recursively replace convolutions and pooling with JAX 'SAME' equivalents.

    Haiku pads asymmetrically: for a 7x7 stride-2 convolution on a 224px input
    it pads 2 pixels before and 3 after, whereas ``nn.Conv2d(padding=3)`` pads 3
    on both sides. The output resolution is the same either way, so the mismatch
    is silent, but every feature map ends up shifted by one pixel relative to
    what the weights were trained for. The same applies to the 3x3 stride-2
    max-pool and to the stride-2 3x3 convolutions that start stages 2-4.

    Convolutions where the two conventions agree (all stride-1 kernels, and 1x1
    strided kernels) are converted too — ``Conv2dSame`` computes the identical
    padding for them, so this is uniform rather than special-cased.

    Parameters
    ----------
    module : nn.Module
        Module to convert, modified in place.

    Returns
    -------
    nn.Module
        The same module, with SAME-padded convolutions and pooling.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.Conv2d) and not isinstance(child, Conv2dSame):
            replacement = Conv2dSame(
                child.in_channels,
                child.out_channels,
                child.kernel_size,
                stride=child.stride,
                dilation=child.dilation,
                groups=child.groups,
                bias=child.bias is not None,
            )
            replacement.weight = child.weight
            if child.bias is not None:
                replacement.bias = child.bias
            setattr(module, name, replacement)
        elif isinstance(child, nn.MaxPool2d) and not isinstance(child, MaxPool2dSame):
            setattr(
                module,
                name,
                MaxPool2dSame(child.kernel_size, stride=child.stride, dilation=child.dilation),
            )
        else:
            to_same_padding(child)
    return module
