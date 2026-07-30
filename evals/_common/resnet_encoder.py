"""Expose torchvision-style ResNets as token-sequence encoders.

BYOL and VICReg only ever released convolutional backbones, and DINO (v1) and
MoCo-v3 released ResNet-50 variants alongside their ViTs. The eval pipeline
feeds ``encoder(imgs)`` straight into the probe heads, which expect a
``(B, num_tokens, embed_dim)`` sequence, so this wrapper reshapes the final
``(B, C, H, W)` feature map into ``H*W`` tokens (7x7 = 49 tokens at 224px).

With that view, the probe heads behave exactly as their ResNet counterparts in
the literature:

- ``linear`` averages over all tokens, i.e. the standard global-average-pooled
  2048-d ResNet feature that BYOL/VICReg/MoCo-v3/DINO linear-probe.
- ``attentive`` cross-attends over the 7x7 spatial grid.
- ``cls`` / ``cls+reg`` are skipped automatically, since a ResNet has no
  prefix tokens (``num_cls_tokens = num_reg_tokens = 0``).
"""

import logging
from collections import OrderedDict

import torch.nn as nn
from torchvision.models.resnet import Bottleneck, ResNet

logger = logging.getLogger(__name__)

# Block counts per stage for the ResNet depths the SSL baselines released.
RESNET_LAYERS = {
    "resnet50": [3, 4, 6, 3],
    "resnet101": [3, 4, 23, 3],
    "resnet152": [3, 8, 36, 3],
    "resnet200": [3, 24, 36, 3],
}

# Attention heads for the attentive probe over ResNet feature maps. ResNets
# have no native head count; 8 divides every ResNet-50 width we support
# (2048 -> 256 per head). Override per-probe with the classifier's num_heads.
DEFAULT_NUM_HEADS = 8


class ResNetEncoderWrapper(nn.Module):
    """
    Wrap a torchvision ResNet so it returns a sequence of spatial tokens.

    Parameters
    ----------
    model : nn.Module
        A torchvision-style ResNet (``conv1``, ``bn1``, ``relu``, ``maxpool``,
        ``layer1`` .. ``layer4``). Any classification head is ignored.
    global_pool : bool, default=False
        If True, ``forward`` returns pooled ``(B, embed_dim)`` features instead
        of the ``(B, num_tokens, embed_dim)`` token sequence.
    num_heads : int, default=8
        Head count advertised to attentive probes.
    output_stride : int, default=32
        Total downsampling factor of the backbone, reported as ``patch_size``
        so that grid-size bookkeeping in the eval configs stays correct.
    head : nn.Module, optional
        Built-in classification head operating on globally average-pooled
        features, when the checkpoint ships one.
    """

    def __init__(self, model, global_pool=False, num_heads=DEFAULT_NUM_HEADS, output_stride=32, head=None):
        super().__init__()
        self.model = model
        self.global_pool = global_pool
        self.num_heads = num_heads
        self.patch_size = output_stride
        self.head = head

        # A ResNet has no CLS or register tokens; every token is spatial.
        self.num_cls_tokens = 0
        self.num_reg_tokens = 0
        self.num_prefix_tokens = 0

        self.embed_dim = _infer_embed_dim(model)

    @property
    def stages(self):
        return [self.model.layer1, self.model.layer2, self.model.layer3, self.model.layer4]

    def forward_stem(self, x):
        """Run the 7x7 stem convolution, norm, activation and max-pool."""
        m = self.model
        x = m.conv1(x)
        x = m.bn1(x)
        x = m.relu(x)
        x = m.maxpool(x)
        return x

    def _feature_map(self, x):
        x = self.forward_stem(x)
        for stage in self.stages:
            x = stage(x)
        return x

    @staticmethod
    def _to_tokens(feature_map):
        """Reshape ``(B, C, H, W)`` into ``(B, H*W, C)``."""
        return feature_map.flatten(2).transpose(1, 2)

    def forward(self, x, remove_reg_tokens=True):
        """
        Extract features.

        Parameters
        ----------
        x : torch.Tensor
            Input images of shape (B, C, H, W).
        remove_reg_tokens : bool, default=True
            Accepted for API compatibility; a ResNet has no register tokens.

        Returns
        -------
        torch.Tensor
            ``(B, embed_dim)`` if ``global_pool`` else ``(B, num_tokens, embed_dim)``.
        """
        feature_map = self._feature_map(x)
        if self.global_pool:
            return feature_map.mean(dim=(2, 3))
        return self._to_tokens(feature_map)

    def forward_features(self, x):
        """Alias for :meth:`forward` for compatibility with timm-style models."""
        return self.forward(x)

    def forward_head(self, features):
        """
        Apply the built-in classification head to features from :meth:`forward`.

        Parameters
        ----------
        features : torch.Tensor
            ``(B, num_tokens, embed_dim)`` tokens, or ``(B, embed_dim)`` if the
            encoder was built with ``global_pool=True``.

        Returns
        -------
        torch.Tensor
            Class logits of shape (B, num_classes).
        """
        if self.head is None:
            raise RuntimeError("This encoder has no built-in classification head.")
        if features.dim() == 3:
            # Global average pool over the spatial tokens, matching the pooling
            # the head was trained with.
            features = features.mean(dim=1)
        return self.head(features)

    def get_classifier(self):
        """Return the built-in classification head, or None if there is none."""
        return self.head

    def forward_layers(self, x, masks=None, layers=None):
        """
        Extract features from each residual stage.

        Parameters
        ----------
        x : torch.Tensor
            Input images of shape (B, C, H, W).
        masks : optional
            Not supported for ResNets; must be None.
        layers : set of str, optional
            Names to extract, from ``stem.out``, ``stage0.out`` .. ``stage3.out``
            and ``final``. If None, only ``final`` is returned.

        Returns
        -------
        OrderedDict
            Mapping from layer name to a ``(B, num_tokens, channels)`` tensor.

        Notes
        -----
        Unlike a ViT, the stages have different widths (256/512/1024/2048 for
        ResNet-50) and different token counts, so readouts that concatenate
        several layers into one feature vector do not apply.
        """
        if masks is not None:
            raise ValueError("ResNet encoders do not support masked forward passes.")

        reps = OrderedDict()
        requested = {"final"} if layers is None else set(layers)

        x = self.forward_stem(x)
        if "stem.out" in requested:
            reps["stem.out"] = self._to_tokens(x)

        for i, stage in enumerate(self.stages):
            x = stage(x)
            name = f"stage{i}.out"
            if name in requested:
                reps[name] = self._to_tokens(x)

        reps["final"] = self._to_tokens(x)
        return reps


class WidenedResNet(ResNet):
    """
    A torchvision Bottleneck ResNet whose stem and every stage are widened.

    ``widen=1`` reproduces the stock torchvision ResNet exactly, so a single
    class covers both the plain ResNet-50 checkpoints and the widened variants
    (VICReg's ``resnet50x2`` / ``resnet200x2``, BYOL's ``res50x2`` / ``res50x4``).

    Note this is *not* torchvision's ``wide_resnet50_2``: that widens only the
    bottleneck's inner 3x3 convolution and leaves the stem and output widths
    alone, whereas the SSL "xN" backbones multiply every width, including the
    stem, so the final feature dimension becomes ``N * 2048``.

    Parameters
    ----------
    layers : sequence of int
        Number of Bottleneck blocks in each of the four stages.
    widen : int, default=1
        Width multiplier applied to the stem and all four stages.
    """

    def __init__(self, layers, widen=1):
        # Deliberately skip ResNet.__init__: it hard-codes a 64-channel stem.
        # Everything _make_layer depends on is set up explicitly instead.
        nn.Module.__init__(self)
        self._norm_layer = nn.BatchNorm2d
        self.groups = 1
        self.base_width = 64
        self.dilation = 1

        width = 64 * widen
        self.inplanes = width
        self.conv1 = nn.Conv2d(3, width, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(Bottleneck, width, layers[0])
        self.layer2 = self._make_layer(Bottleneck, width * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(Bottleneck, width * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(Bottleneck, width * 8, layers[3], stride=2)

        # No avgpool/fc: these backbones are only ever used as feature extractors,
        # and the released checkpoints have no classification head.


def build_resnet(arch="resnet50", widen=1):
    """
    Build an untrained Bottleneck ResNet backbone.

    Parameters
    ----------
    arch : str, default="resnet50"
        Key of :data:`RESNET_LAYERS`.
    widen : int, default=1
        Width multiplier applied to the stem and all four stages.

    Returns
    -------
    WidenedResNet
        Randomly initialised backbone with no classification head.
    """
    if arch not in RESNET_LAYERS:
        raise ValueError(f"Unknown ResNet architecture '{arch}'. Available: {list(RESNET_LAYERS)}.")
    return WidenedResNet(RESNET_LAYERS[arch], widen=widen)


def _infer_embed_dim(model):
    """Return the channel count of the ResNet's final stage."""
    for module in reversed(list(model.layer4.modules())):
        if isinstance(module, nn.BatchNorm2d):
            return module.num_features
        if isinstance(module, nn.Conv2d):
            return module.out_channels
    raise ValueError("Could not infer the output width of the ResNet's final stage.")


def resnet_config(model_name, patch_size, dataset_name, num_classes=0):
    """
    Build the ``config`` dict third-party loaders return alongside the model.

    Parameters
    ----------
    model_name : str
        Canonical checkpoint name.
    patch_size : int
        Backbone output stride, reported as the patch size.
    dataset_name : str
        Pretraining dataset.
    num_classes : int, default=0
        Number of classes in the model's head, if any.

    Returns
    -------
    dict
        Config in the format expected by ``evals/_common/third_party.py``.
    """
    return {
        "model_name": model_name,
        "patch_size": patch_size,
        "cls_tokens": 0,
        "reg_tokens": 0,
        "use_rope": False,
        "use_layer_scale": False,
        "dataset_name": dataset_name,
        "num_classes": num_classes,
    }


def wrap_resnet(model, model_name, global_pool=False, img_size=224, device=None, output_stride=32, head=None):
    """
    Wrap a loaded ResNet and attach the metadata the eval pipeline expects.

    Parameters
    ----------
    model : nn.Module
        Loaded torchvision-style ResNet.
    model_name : str
        Canonical checkpoint name, used for logging.
    global_pool : bool, default=False
        Whether ``forward`` should return pooled features.
    img_size : int, default=224
        Input resolution, used to record the token grid size.
    device : torch.device or str, optional
        Device to move the model to.
    output_stride : int, default=32
        Total downsampling factor of the backbone.
    head : nn.Module, optional
        Built-in classification head shipped with the checkpoint, if any.

    Returns
    -------
    ResNetEncoderWrapper
        Wrapped, eval-ready encoder in eval mode.
    """
    model.eval()
    wrapper = ResNetEncoderWrapper(model, global_pool=global_pool, output_stride=output_stride, head=head)
    wrapper.eval()
    wrapper.grid_size = (img_size // output_stride, img_size // output_stride)
    if device is not None:
        wrapper = wrapper.to(device)
    logger.info(
        f"Loaded ResNet encoder '{model_name}': embed_dim={wrapper.embed_dim},"
        f" tokens={wrapper.grid_size[0] * wrapper.grid_size[1]} ({wrapper.grid_size})"
    )
    return wrapper


def strip_fc(state_dict):
    """Drop any classification-head weights (``fc.*``) from a ResNet state dict."""
    return {k: v for k, v in state_dict.items() if not k.startswith("fc.")}


def load_resnet_state_dict(model, state_dict, model_name="model"):
    """
    Load ResNet backbone weights, tolerating an absent classification head.

    Parameters
    ----------
    model : nn.Module
        torchvision-style ResNet to load into.
    state_dict : dict
        Backbone state dict in torchvision key naming.
    model_name : str, default="model"
        Name used in error messages.

    Raises
    ------
    RuntimeError
        If backbone weights are missing or the checkpoint has weights that do
        not belong to the model.
    """
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in missing if not k.startswith("fc.")]
    if missing:
        raise RuntimeError(f"Missing weights when loading '{model_name}': {missing}")
    if unexpected:
        raise RuntimeError(
            f"Unexpected weights when loading '{model_name}': {unexpected}."
            " The checkpoint does not match the architecture it was loaded into."
        )


__all__ = [
    "RESNET_LAYERS",
    "ResNetEncoderWrapper",
    "WidenedResNet",
    "build_resnet",
    "load_resnet_state_dict",
    "resnet_config",
    "strip_fc",
    "wrap_resnet",
]
