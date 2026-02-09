from functools import partial

import torch
from torch import nn

from src.models.attentive_pooler import AttentiveClassifier


class AvgPoolDim1(torch.nn.Module):
    def __init__(self, prefix_tokens=0):
        super().__init__()
        self.prefix_tokens = prefix_tokens

    def forward(self, x):
        x = x[:, self.prefix_tokens :]  # Skip CLS and reg tokens, if any
        return x.mean(dim=1)


class TransformerBatchNorm(torch.nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.bn = torch.nn.BatchNorm1d(emb_dim)

    def forward(self, x):
        # x shape: (batch, seq_len, emb)
        x = x.transpose(1, 2)  # -> (batch, emb, seq_len)
        x = self.bn(x)  # -> (batch, emb, seq_len)
        x = x.transpose(1, 2)  # -> (batch, seq_len, emb)
        return x


class CLSClassifier(torch.nn.Module):
    def __init__(self, embed_dim, num_classes, cls_tokens=1, norm_layer=None):
        super().__init__()
        self.cls_tokens = cls_tokens
        if norm_layer is None:
            self.norm = nn.Identity()
        else:
            self.norm = norm_layer(embed_dim * cls_tokens)
        self.fc = torch.nn.Linear(embed_dim * cls_tokens, num_classes)

    def forward(self, x):
        x = x[:, : self.cls_tokens]
        x = x.flatten(1)
        x = self.norm(x)
        return self.fc(x)


def make_classifier_head(classifier_type, ckwargs, encoder, num_cls_tokens=None, num_reg_tokens=None, num_classes=1000):
    # Get the number of CLS and register tokens from the encoder attributes, if available
    if num_cls_tokens is None:
        if not hasattr(encoder, "num_cls_tokens"):
            raise ValueError("num_cls_tokens must be provided if it is not an attribute of the encoder module.")
        num_cls_tokens = encoder.num_cls_tokens

    if num_reg_tokens is None:
        if not hasattr(encoder, "num_reg_tokens"):
            raise ValueError("num_reg_tokens must be provided if it is not an attribute of the encoder module.")
        num_reg_tokens = encoder.num_reg_tokens

    # Create the classifier head
    if classifier_type in {"attentive", "attpool", "attprobe", "attblock"}:
        num_heads = ckwargs["num_heads"] or encoder.num_heads
        complete_block = ckwargs.get("complete_block", classifier_type != "attpool")
        if not complete_block:
            classifier_type = "attpool"
        elif classifier_type == "attpool":
            raise ValueError("attpool classifier must not use a complete cross-attention block")
        use_proj = ckwargs.get("use_proj", False)
        use_residual = ckwargs.get("use_residual", complete_block)
        classifier = AttentiveClassifier(
            embed_dim=encoder.embed_dim,
            num_heads=num_heads,
            depth=ckwargs["num_probe_blocks"],
            num_classes=num_classes,
            complete_block=complete_block,
            use_proj=use_proj,
            use_residual=use_residual,
        )
        classifier_type_sh = "Att"
        classifier_type_sh += "B" if complete_block else "P"
        extra = ""
        if use_proj is not None:
            extra += ","
            extra += "proj" if use_proj else "noproj"
        if complete_block:
            extra += ","
            extra += "res" if use_residual else "nores"
        classifier_code = f"{classifier_type_sh}(h{num_heads},b{ckwargs['num_probe_blocks']}{extra})"

    elif classifier_type == "linear":
        layers = [AvgPoolDim1(num_cls_tokens + num_reg_tokens), torch.nn.Linear(encoder.embed_dim, num_classes)]
        classifier_type_sh = "ALinP"
        if ckwargs["batchnorm_after_average"]:
            layers.insert(1, torch.nn.BatchNorm1d(encoder.embed_dim, affine=False))
            classifier_type_sh = "ABLinP"
        if ckwargs.get("layernorm_after_average", False):
            layers.insert(1, torch.nn.LayerNorm(encoder.embed_dim, elementwise_affine=False))
            classifier_type_sh = classifier_type_sh[0] + "N" + classifier_type_sh[1:]
        if ckwargs["batchnorm_before_average"]:
            layers.insert(0, TransformerBatchNorm(encoder.embed_dim, affine=False))
            classifier_type_sh = "B" + classifier_type_sh
        classifier = torch.nn.Sequential(*layers)
        classifier = torch.nn.SyncBatchNorm.convert_sync_batchnorm(classifier)
        classifier_code = classifier_type_sh

    elif classifier_type in {"cls", "cls+reg"}:
        if (classifier_type == "cls+reg") or ckwargs.get("include_reg_tokens", False):
            if (classifier_type == "cls+reg") and (num_reg_tokens < 1):
                print(f"Invalid number of reg tokens: {num_reg_tokens}. Skipping CLS+Reg classifier.")
                return None, None
            prefix_tokens_use = num_cls_tokens + num_reg_tokens
            classifier_type_sh = "CLS+Reg"
            classifier_type = "cls+reg"
        else:
            prefix_tokens_use = num_cls_tokens
            classifier_type_sh = "CLS"

        norm_layer_name = ckwargs.get("norm", None)
        if not norm_layer_name:
            norm_layer = None
        elif norm_layer_name == "batchnorm":
            norm_layer = partial(nn.BatchNorm1d, affine=False)
            classifier_type_sh += "-B"
        elif norm_layer_name == "layernorm":
            norm_layer = partial(nn.LayerNorm, elementwise_affine=False)
            classifier_type_sh += "-N"
        else:
            raise ValueError(f"Unsupported norm layer type: {norm_layer_name}")

        if prefix_tokens_use < 1:
            print(f"Invalid number of CLS tokens: {prefix_tokens_use}. Skipping CLS classifier.")
            return None, None

        classifier_code = classifier_type_sh

        classifier = CLSClassifier(encoder.embed_dim, num_classes, cls_tokens=prefix_tokens_use, norm_layer=norm_layer)
        classifier = torch.nn.SyncBatchNorm.convert_sync_batchnorm(classifier)

    return classifier, (classifier_type, classifier_type_sh, classifier_code)
