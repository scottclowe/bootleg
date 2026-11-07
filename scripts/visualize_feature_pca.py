#!/usr/bin/env python
"""
PCA visualisation of frozen ViT patch features (DINOv2-style).

For each model, the patch tokens of all input images at a chosen block are
pooled, the top-3 principal components are fitted jointly over every patch of
every image, and each patch is coloured by its projection (R, G, B = PC1-3).
Fitting jointly across images keeps the colours comparable between images of
the same model; colours are *not* comparable across models.

Models are given as ``LABEL=SPEC`` where SPEC is either a native checkpoint path
(``.pth.tar``) or a third-party model name understood by
``evals._common.third_party.infer_model_type`` (e.g. ``mae_pretrain_vit_base``,
``dinov2_vitb14``, ``data2vec2_vit_base``).

Example::

    python scripts/visualize_feature_pca.py \\
        --models "Bootleg=checkpoints_bootleg/in1k_vitb16_bootleg_ep600/model-ep600.pth.tar" \\
                 "I-JEPA=checkpoints_ijepa/in1k_vitb16_ijepa_ep600/jepa-ep600.pth.tar" \\
                 "MAE=mae_pretrain_vit_base" \\
        --image-root ~/datasets/imagenet/val --out figures/feature_pca_vitb.pdf
"""

import argparse
import json
import os

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

from evals._common.helper import init_model  # noqa: E402
from evals._common.third_party import infer_model_type  # noqa: E402
from evals._common.third_party import (  # noqa: E402
    load_pretrained_model as load_third_party_model,
)
from evals.image_classification_ijepa.eval import (  # noqa: E402
    MultiRepEncoder,
    _encoder_geometry,
)

# Default images: the first val image (sorted) of a few visually distinct classes.
DEFAULT_SYNSETS = [
    "n02085620",  # Chihuahua
    "n01530575",  # brambling
    "n02123045",  # tabby cat
    "n02504458",  # African elephant
    "n04037443",  # racer
    "n03417042",  # garbage truck
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", help="LABEL=SPEC entries")
    p.add_argument("--render", default=None, help="Only draw figures from a saved <prefix>_maps.npz (no models needed)")
    p.add_argument("--images", nargs="*", default=None, help="Image paths (default: one per --synsets)")
    p.add_argument("--image-root", default=os.path.expanduser("~/datasets/imagenet/val"))
    p.add_argument("--synsets", nargs="*", default=DEFAULT_SYNSETS)
    p.add_argument("--resolution", type=int, default=448, help="Input resolution (pos-embeds are resampled)")
    p.add_argument(
        "--layers",
        nargs="+",
        default=["all", "norm"],
        help="What to visualise. 'all' = the output of every transformer block (before the final norm);"
        " an integer = one block (0-indexed, negative from the end); a fraction in (0, 1) = that relative depth;"
        " 'norm' = the encoder's final output (last block + its final norm; the 'final' key of forward_layers),"
        " i.e. what is passed to the decoder / predictor and what I-JEPA distils (before target standardisation)."
        " Everything comes from one forward pass per model.",
    )
    p.add_argument(
        "--out",
        help="Output path prefix. Writes <prefix>_model-<label> (one model, every layer),"
        " <prefix>_img<i> (one image, models x layers) and <prefix>_layer-<k> (one layer, all models);"
        " each as .pdf and .png, plus <prefix>.npz with the RGB maps.",
    )
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def resolve_images(args):
    if args.images:
        return args.images
    paths = []
    for syn in args.synsets:
        d = os.path.join(args.image_root, syn)
        files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpeg", ".jpg", ".png")))
        paths.append(os.path.join(d, files[0]))
    return paths


def load_encoder(spec, resolution, device):
    """Return (encoder, target_names). target_names: Bootleg distillation targets, if the checkpoint records them."""
    targets = []
    if spec.endswith((".pth.tar", ".pth", ".pt")) and os.path.exists(spec):
        encoder, info = init_model(device=device, pretrained=spec, crop_size=resolution)
        meta = ((info or {}).get("config") or {}).get("meta", {}) if isinstance(info, dict) else {}
        raw_t = meta.get("targets", [])
        targets = [t for grp in raw_t for t in (grp if isinstance(grp, list) else [grp])]
    else:
        model_type = infer_model_type(spec)
        if model_type is None:
            raise ValueError(f"Cannot infer third-party model type for '{spec}'")
        encoder, _ = load_third_party_model(model_type=model_type, model_name=spec, img_size=resolution, device=device)
    encoder.eval().to(device)
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder, targets


def _candidates(encoder):
    inner = getattr(encoder, "model", encoder)
    return [o for o in (encoder, inner, getattr(inner, "encoder", None)) if o is not None]


def patch_size_of(encoder):
    for obj in _candidates(encoder):
        pe = getattr(obj, "patch_embed", None)
        ps = getattr(pe, "patch_size", None) if pe is not None else None
        ps = ps if ps is not None else getattr(obj, "patch_size", None)
        if ps is not None:
            return ps[0] if isinstance(ps, (tuple, list)) else int(ps)
    raise ValueError(f"Cannot determine patch size of {type(encoder).__name__}")


def final_norm_of(encoder):
    """The encoder's final norm (applied to the last block's output to give the decoder/predictor input)."""
    for obj in _candidates(encoder):
        for name in ("norm", "enc_norm"):
            m = getattr(obj, name, None)
            if isinstance(m, torch.nn.Module) and not isinstance(m, torch.nn.Identity):
                return m, f"{type(obj).__name__}.{name}"
    return None, None


def expand_layers(specs, depth):
    """-> ordered list of keys: block indices (int) and/or 'norm'."""
    out = []
    for s in specs:
        if s == "all":
            out += list(range(depth))
        elif s == "norm":
            out.append("norm")
        else:
            v = float(s)
            out.append(max(0, round(v * depth) - 1) if 0 < v < 1 else int(v) % depth)
    seen, ordered = set(), []
    for k in out:
        if k not in seen:
            seen.add(k)
            ordered.append(k)
    return ordered


@torch.no_grad()
def patch_features(encoder, imgs, layer_specs):
    """Return ({key: (B, h, w, D)}, keys, depth) with keys = block indices and/or 'norm'."""
    depth, n_cls, n_reg = _encoder_geometry(encoder)
    keys = expand_layers(layer_specs, depth)
    blocks = sorted({k for k in keys if k != "norm"} | ({depth - 1} if "norm" in keys else set()))
    names = [f"block{i}.out" for i in blocks]
    packed = MultiRepEncoder(encoder, names)(imgs)  # (B, N, len(names) * D), prefix tokens included
    D = packed.shape[-1] // len(names)
    per_block = {i: packed[..., j * D : (j + 1) * D] for j, i in enumerate(blocks)}
    full = {k: per_block[k] for k in keys if k != "norm"}
    if "norm" in keys:
        norm, where = final_norm_of(encoder)
        if norm is None:
            print("  warning: no final norm found; dropping 'norm'")
            keys = [k for k in keys if k != "norm"]
        else:
            print(f"  final norm: {where}")
            full["norm"] = norm(per_block[depth - 1])
    ps = patch_size_of(encoder)
    h, w = imgs.shape[-2] // ps, imgs.shape[-1] // ps
    n_prefix = packed.shape[1] - h * w
    if n_prefix != n_cls + n_reg:
        print(f"  note: {n_prefix} prefix tokens by count vs {n_cls}+{n_reg} declared; using the count")
    feats = {k: v[:, n_prefix:].float().reshape(v.shape[0], h, w, -1) for k, v in full.items()}
    return feats, keys, depth


def pca_rgb(feats):
    """feats: (B, h, w, D) -> (B, h, w, 3) in [0, 1], PCA fitted jointly over all patches of all images."""
    B, h, w, D = feats.shape
    x = feats.reshape(-1, D)
    x = x - x.mean(0, keepdim=True)
    _, _, V = torch.pca_lowrank(x, q=3, center=False)
    proj = x @ V[:, :3]
    lo = torch.quantile(proj, 0.01, dim=0)
    hi = torch.quantile(proj, 0.99, dim=0)
    proj = ((proj - lo) / (hi - lo + 1e-8)).clamp(0, 1)
    return proj.reshape(B, h, w, 3)


def key_title(k, depth, targets):
    if k == "norm":
        return "final*" if "final" in targets else "final"
    return f"b{k + 1}" + ("*" if f"block{k}.out" in targets else "")


def grid(cells, row_titles, col_titles, path):
    """cells[r][c] = HxWx3 array or None (any size; drawn nearest-neighbour)."""
    import matplotlib  # lazy: some cluster venvs have a broken matplotlib; maps are saved first

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows, n_cols = len(cells), max(len(r) for r in cells)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.2 * n_cols, 1.2 * n_rows), squeeze=False)
    for r in range(n_rows):
        for c in range(n_cols):
            ax = axes[r, c]
            if c < len(cells[r]) and cells[r][c] is not None:
                ax.imshow(cells[r][c], interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    for c, t in enumerate(col_titles):
        axes[0, c].set_title(t, fontsize=7)
    for r, t in enumerate(row_titles):
        axes[r, 0].set_ylabel(t, fontsize=7)
    plt.tight_layout(pad=0.2, w_pad=0.1, h_pad=0.1)
    fig.savefig(path + ".pdf", dpi=150, bbox_inches="tight")
    fig.savefig(path + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}.pdf/.png")


def make_figures(meta, maps, images_np, prefix):
    """meta: {labels, models: {label: {keys, depth, targets}}}; maps[(scope, label, key)] = (B, h, w, 3)."""
    labels = meta["labels"]
    M = meta["models"]
    n_img = images_np.shape[0]
    for scope, sfx in (("joint", ""), ("perimg", "_perimg")):
        # (1) one model, every layer: rows = images, cols = image + layers   (* = Bootleg target)
        for lab in labels:
            R = M[lab]
            cells = [[images_np[i]] + [maps[(scope, lab, k)][i] for k in R["keys"]] for i in range(n_img)]
            cols = ["Image"] + [key_title(k, R["depth"], R["targets"]) for k in R["keys"]]
            safe = "".join(ch if ch.isalnum() else "-" for ch in lab)
            grid(cells, [""] * n_img, cols, f"{prefix}_model-{safe}{sfx}")
        # (2) one image, models x layers: rows = models (ragged if depths differ)
        for i in range(n_img):
            cells, rows = [], []
            for r, lab in enumerate(labels):
                R = M[lab]
                cells.append([images_np[i] if r == 0 else None] + [maps[(scope, lab, k)][i] for k in R["keys"]])
                tgt = [
                    key_title(k, R["depth"], R["targets"]).rstrip("*")
                    for k in R["keys"]
                    if key_title(k, R["depth"], R["targets"]).endswith("*")
                ]
                rows.append(lab + (f"\ntargets: {' '.join(tgt)}" if tgt else ""))
            R0 = M[labels[0]]
            cols = [""] + [key_title(k, R0["depth"], []) for k in R0["keys"]]
            grid(cells, rows, cols, f"{prefix}_img{i}{sfx}")
        # (3) one layer, all models (only for keys every model has: 'norm' (= final) and the last block)
        common = ["norm"] if all("norm" in M[lab]["keys"] for lab in labels) else []
        common.append("last")
        for k in common:
            cells = []
            for i in range(n_img):
                row = [images_np[i]]
                for lab in labels:
                    kk = M[lab]["depth"] - 1 if k == "last" else k
                    row.append(maps[(scope, lab, kk)][i])
                cells.append(row)
            grid(cells, [""] * n_img, ["Image"] + labels, f"{prefix}_layer-{'final' if k == 'norm' else k}{sfx}")


def _key_str(k):
    return str(k)


def _key_parse(s):
    return s if s == "norm" else int(s)


def save_maps(path, meta, maps, raw_images):
    arrays = {"images": raw_images}
    for (scope, lab, k), v in maps.items():
        arrays[f"{scope}|{lab}|{_key_str(k)}"] = v.astype(np.float16)
    np.savez_compressed(path, **arrays)
    with open(os.path.splitext(path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"Saved maps {path} (+ .json)")


def load_maps(path):
    with open(os.path.splitext(path)[0] + ".json") as f:
        meta = json.load(f)
    for lab in meta["models"]:
        meta["models"][lab]["keys"] = [_key_parse(str(k)) for k in meta["models"][lab]["keys"]]
    z = np.load(path)
    maps = {}
    for name in z.files:
        if name == "images":
            continue
        scope, lab, k = name.split("|")
        maps[(scope, lab, _key_parse(k))] = z[name].astype(np.float32)
    return meta, maps, z["images"]


def main():
    args = parse_args()
    if args.render:
        meta, maps, raw_images = load_maps(args.render)
        prefix = os.path.splitext(args.out)[0] if args.out else os.path.splitext(args.render)[0].removesuffix("_maps")
        os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
        make_figures(meta, maps, raw_images.transpose(0, 2, 3, 1), prefix)
        return
    if not args.models or not args.out:
        raise SystemExit("--models and --out are required unless --render is given")
    device = torch.device(args.device)
    image_paths = resolve_images(args)
    print("Images:", *image_paths, sep="\n  ")
    tf = transforms.Compose(
        [
            transforms.Resize(args.resolution, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(args.resolution),
            transforms.ToTensor(),
        ]
    )
    raw = torch.stack([tf(Image.open(p).convert("RGB")) for p in image_paths])
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    imgs = ((raw - mean) / std).to(device)

    # maps at patch-grid resolution: joint = PCA over all images together (colours comparable across images of
    # one model); perimg = PCA per image (maximum within-image contrast, DINOv2-figure style)
    meta = {"labels": [], "models": {}, "paths": image_paths, "resolution": args.resolution}
    maps = {}
    for entry in args.models:
        label, spec = entry.split("=", 1)
        print(f"[{label}] loading {spec}")
        try:
            encoder, targets = load_encoder(spec, args.resolution, device)
            feats, keys, depth = patch_features(encoder, imgs, args.layers)
        except Exception as e:  # keep going so one bad model doesn't lose the rest
            print(f"[{label}] FAILED: {type(e).__name__}: {e}")
            continue
        for k in keys:
            maps[("joint", label, k)] = pca_rgb(feats[k]).cpu().numpy()
            maps[("perimg", label, k)] = (
                torch.cat([pca_rgb(feats[k][i : i + 1]) for i in range(feats[k].shape[0])]).cpu().numpy()
            )
        meta["labels"].append(label)
        meta["models"][label] = {"keys": keys, "depth": depth, "targets": targets, "spec": spec}
        print(f"[{label}] depth {depth}, {len(keys)} maps, targets {targets or '-'}")
        del encoder, feats
        if device.type == "cuda":
            torch.cuda.empty_cache()

    prefix = os.path.splitext(args.out)[0]
    os.makedirs(os.path.dirname(os.path.abspath(prefix)), exist_ok=True)
    save_maps(prefix + "_maps.npz", meta, maps, raw.numpy())
    try:
        make_figures(meta, maps, raw.permute(0, 2, 3, 1).numpy(), prefix)
    except ImportError as e:
        print(f"Figures skipped ({e}); render later with: --render {prefix}_maps.npz")


if __name__ == "__main__":
    main()
