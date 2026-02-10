#!/usr/bin/env python3
"""
Check which fine-tune and probe checkpoint files exist on the server.

Usage:
    python scripts/check_checkpoints.py [ROOT_DIR]

ROOT_DIR defaults to the current working directory. For each known model,
searches its checkpoint directory for all probe and finetune eval tags.

Also searches for any checkpoint files under unknown directories.
"""

import glob
import os
import sys

# Root directory for checkpoint paths (override via CLI arg)
ROOT = sys.argv[1] if len(sys.argv) > 1 else os.getcwd()

# ============================================================
# Known models and their checkpoint directories
# ============================================================
# Each model defines:
#   - checkpoint_dirs: directories containing the pretrain checkpoint and eval subdirs
#   - third_party: None or the --third-party-checkpoint type
#
# The script automatically discovers all checkpoints by searching:
#   {checkpoint_dir}/*.pth.tar                                          (pretrain)
#   {checkpoint_dir}/image_classification_frozen/*/probe-latest.pth.tar (probe)
#   {checkpoint_dir}/image_classification_finetune/*/finetune-latest.pth.tar (finetune)

MODELS = [
    # ── ViT-S/16 ──────────────────────────────────────────────
    {
        "name": "AugReg (21k→1k)",
        "arch": "ViT-S/16",
        "third_party": "timm",
        "basenames": ["vit_small_patch16_224.augreg_in21k_ft_in1k"],
        "checkpoint_dirs": [],  # Direct model, no checkpoint dir
    },
    {
        "name": "MAE",
        "arch": "ViT-S/16",
        "third_party": None,
        "basenames": ["in1k_vits16_mae_ep800_image"],
        "checkpoint_dirs": ["checkpoints_vits-mae/in1k_vits16_mae_ep800_image"],
    },
    {
        "name": "CrossMAE",
        "arch": "ViT-S/16",
        "third_party": "mae",
        "basenames": ["imagenet-mae-cross-vits-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui"],
        "checkpoint_dirs": ["mae/imagenet-mae-cross-vits-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui"],
    },
    {
        "name": "I-JEPA",
        "arch": "ViT-S/16",
        "third_party": None,
        "basenames": [
            "in1k_vits16_ijepa_ep300_fin_sB",
            "in1k_vits16_ijepa_ep300_fin_sC",
            "in1k_vits16_ijepa_ep300_fin_sD",
        ],
        "checkpoint_dirs": [
            "checkpoints_vits-ijepa/in1k_vits16_ijepa_ep300_fin_sB",
            "checkpoints_vits-ijepa/in1k_vits16_ijepa_ep300_fin_sC",
            "checkpoints_vits-ijepa/in1k_vits16_ijepa_ep300_fin_sD",
        ],
    },
    {
        "name": "Bootleg",
        "arch": "ViT-S/16",
        "third_party": None,
        "basenames": ["in1k_vits16_mae-ijmp_ep600_b0,3,7,11out-i_4r_nmo-side-rand-flip"],
        "checkpoint_dirs": ["checkpoints_vits-mae-ijm/in1k_vits16_mae-ijmp_ep600_b0,3,7,11out-i_4r_nmo-side-rand-flip"],
    },
    # ── ViT-B/16 ──────────────────────────────────────────────
    {
        "name": "Supervised",
        "arch": "ViT-B/16",
        "third_party": "torchvision",
        "basenames": ["tv_vit_b_16"],
        "checkpoint_dirs": [],
    },
    {
        "name": "AugReg (21k→1k)",
        "arch": "ViT-B/16",
        "third_party": "timm",
        "basenames": ["vit_base_patch16_224.augreg_in21k_ft_in1k"],
        "checkpoint_dirs": [],
    },
    {
        "name": "AugReg (1k)",
        "arch": "ViT-B/16",
        "third_party": "timm",
        "basenames": ["vit_base_patch16_224.augreg_in1k"],
        "checkpoint_dirs": [],
    },
    {
        "name": "data2vec 2.0",
        "arch": "ViT-B/16",
        "third_party": "data2vec",
        "basenames": ["data2vec2_vit_base"],
        "checkpoint_dirs": ["data2vec/data2vec2_vit_base"],
    },
    {
        "name": "MAE",
        "arch": "ViT-B/16",
        "third_party": "mae",
        "basenames": ["mae_pretrain_vit_base"],
        "checkpoint_dirs": ["mae/mae_pretrain_vit_base"],
    },
    {
        "name": "CrossMAE",
        "arch": "ViT-B/16",
        "third_party": "mae",
        "basenames": ["imagenet-mae-cross-vitb-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui"],
        "checkpoint_dirs": ["mae/imagenet-mae-cross-vitb-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui"],
    },
    {
        "name": "I-JEPA",
        "arch": "ViT-B/16",
        "third_party": None,
        "basenames": ["in1k_vitb16_ep300_g8b256_unfixed"],
        "checkpoint_dirs": ["checkpoints_unfixed/in1k_vitb16_ep300_g8b256_unfixed"],
    },
    {
        "name": "Bootleg",
        "arch": "ViT-B/16",
        "third_party": None,
        "basenames": ["in1k_vitb16_mae-ijmpp-maedec_ep600_b0,3,7,11out-i_4r"],
        "checkpoint_dirs": ["checkpoints_vitb/in1k_vitb16_mae-ijmpp-maedec_ep600_b0,3,7,11out-i_4r"],
    },
    # ── ViT-L/16 ──────────────────────────────────────────────
    {
        "name": "Supervised",
        "arch": "ViT-L/16",
        "third_party": "torchvision",
        "basenames": ["tv_vit_l_16"],
        "checkpoint_dirs": [],
    },
    {
        "name": "AugReg (21k→1k)",
        "arch": "ViT-L/16",
        "third_party": "timm",
        "basenames": ["vit_large_patch16_224.augreg_in21k_ft_in1k"],
        "checkpoint_dirs": [],
    },
    {
        "name": "data2vec 2.0",
        "arch": "ViT-L/16",
        "third_party": "data2vec",
        "basenames": ["data2vec2_vit_large"],
        "checkpoint_dirs": ["data2vec/data2vec2_vit_large"],
    },
    {
        "name": "MAE",
        "arch": "ViT-L/16",
        "third_party": "mae",
        "basenames": ["mae_pretrain_vit_large"],
        "checkpoint_dirs": ["mae/mae_pretrain_vit_large"],
    },
    {
        "name": "CrossMAE",
        "arch": "ViT-L/16",
        "third_party": "mae",
        "basenames": ["imagenet-mae-cross-vitl-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui"],
        "checkpoint_dirs": ["mae/imagenet-mae-cross-vitl-pretrain-wfm-mr0.75-kmr0.75-dd12-ep800-ui"],
    },
    {
        "name": "I-JEPA",
        "arch": "ViT-L/16",
        "third_party": None,
        "basenames": ["in1k_vitl16_ijepa_ep300"],
        "checkpoint_dirs": ["checkpoints_vitl-ijepa/in1k_vitl16_ijepa_ep300"],
    },
    {
        "name": "Bootleg",
        "arch": "ViT-L/16",
        "third_party": None,
        "basenames": ["in1k_vitl16_mae-ijmpp-maedec_ep300_b0,3,7,11,15,19,23out-i_4r"],
        "checkpoint_dirs": ["checkpoints_vitl/in1k_vitl16_mae-ijmpp-maedec_ep300_b0,3,7,11,15,19,23out-i_4r"],
    },
    # ── Additional models not in main table but in robustness.sh ──
    {
        "name": "MAE (300ep)",
        "arch": "ViT-S/16",
        "third_party": None,
        "basenames": ["in1k_vits16_mae_ep300_image_sB"],
        "checkpoint_dirs": ["checkpoints_vits-mae/in1k_vits16_mae_ep300_image_sB"],
    },
    {
        "name": "Bootleg-beta",
        "arch": "ViT-S/16",
        "third_party": None,
        "basenames": ["in1k_vits16_bootleg-beta_ep300_sB"],
        "checkpoint_dirs": ["checkpoints_vits-bootleg-beta/in1k_vits16_bootleg-beta_ep300_sB"],
    },
    {
        "name": "Bootleg (300ep)",
        "arch": "ViT-B/16",
        "third_party": None,
        "basenames": ["in1k_vitb16_mae-ijmpp-maedec_ep300_b0,3,7,11out-i_4r"],
        "checkpoint_dirs": ["checkpoints_vitb/in1k_vitb16_mae-ijmpp-maedec_ep300_b0,3,7,11out-i_4r"],
    },
]


def sizeof_fmt(num):
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num) < 1024:
            return f"{num:6.1f} {unit}"
        num /= 1024
    return f"{num:6.1f} TB"


def find_checkpoints_in_dir(checkpoint_dir):
    """Search a checkpoint directory for pretrain, probe, and finetune checkpoints.

    Returns dict with keys "pretrain", "probe", and "finetune".
    "pretrain" maps filename -> relative path from ROOT.
    "probe" and "finetune" map eval_tag -> relative path from ROOT.
    """
    result = {"pretrain": {}, "probe": {}, "finetune": {}}
    abs_dir = os.path.join(ROOT, checkpoint_dir)

    # Pretrain: {dir}/*.pth.tar (top-level checkpoint files only)
    pretrain_pattern = os.path.join(abs_dir, "*.pth.tar")
    for match in glob.glob(pretrain_pattern):
        fname = os.path.basename(match)
        result["pretrain"][fname] = os.path.relpath(match, ROOT)

    # Probe: {dir}/image_classification_frozen/{eval_tag}/probe-latest.pth.tar
    probe_pattern = os.path.join(abs_dir, "image_classification_frozen", "*", "probe-latest.pth.tar")
    for match in glob.glob(probe_pattern):
        eval_tag = os.path.basename(os.path.dirname(match))
        result["probe"][eval_tag] = os.path.relpath(match, ROOT)

    # Finetune: {dir}/image_classification_finetune/{eval_tag}/finetune-latest.pth.tar
    ft_pattern = os.path.join(abs_dir, "image_classification_finetune", "*", "finetune-latest.pth.tar")
    for match in glob.glob(ft_pattern):
        eval_tag = os.path.basename(os.path.dirname(match))
        result["finetune"][eval_tag] = os.path.relpath(match, ROOT)

    return result


def main():
    print(f"Checking checkpoints under: {os.path.abspath(ROOT)}")
    print()

    all_known_dirs = set()
    summary = {"pretrain": [0, 0], "probe": [0, 0], "finetune": [0, 0]}
    # Collect available checkpoints for the copy-paste section
    available_finetune = []
    available_probe = []

    for model in MODELS:
        label = f"{model['name']:20s} ({model['arch']})"
        checkpoint_dirs = model["checkpoint_dirs"]
        tp = model.get("third_party")

        if not checkpoint_dirs:
            print(f"  {label}")
            print("    (direct model, no checkpoint directory)")
            print()
            continue

        for checkpoint_dir in checkpoint_dirs:
            all_known_dirs.add(checkpoint_dir)
            basename = os.path.basename(checkpoint_dir)
            abs_dir = os.path.join(ROOT, checkpoint_dir)
            dir_exists = os.path.isdir(abs_dir)

            print(f"  {label}  [{basename}]")

            if not dir_exists:
                print(f"    DIR MISSING: {checkpoint_dir}")
                print()
                continue

            # Discover all checkpoints in this directory
            found = find_checkpoints_in_dir(checkpoint_dir)

            if found["pretrain"]:
                for fname in sorted(found["pretrain"]):
                    path = found["pretrain"][fname]
                    size = sizeof_fmt(os.path.getsize(os.path.join(ROOT, path)))
                    print(f"    pretrain:  OK ({size})  {fname}")
                    summary["pretrain"][0] += 1
                    summary["pretrain"][1] += 1
            else:
                print("    pretrain:  (none found)")

            if found["probe"]:
                for eval_tag in sorted(found["probe"]):
                    path = found["probe"][eval_tag]
                    size = sizeof_fmt(os.path.getsize(os.path.join(ROOT, path)))
                    print(f"    probe:     OK ({size})  {eval_tag}")
                    summary["probe"][0] += 1
                    summary["probe"][1] += 1
                    available_probe.append((path, tp))
            else:
                print("    probe:     (none found)")

            if found["finetune"]:
                for eval_tag in sorted(found["finetune"]):
                    path = found["finetune"][eval_tag]
                    size = sizeof_fmt(os.path.getsize(os.path.join(ROOT, path)))
                    print(f"    finetune:  OK ({size})  {eval_tag}")
                    summary["finetune"][0] += 1
                    summary["finetune"][1] += 1
                    available_finetune.append((path, tp))
            else:
                print("    finetune:  (none found)")

            print()

    # ── Summary ─────────────────────────────────────────────────
    print("=" * 80)
    print("Summary:")
    print(f"  pretrain:  {summary['pretrain'][0]}/{summary['pretrain'][1]} found")
    print(f"  probe:     {summary['probe'][0]} found")
    print(f"  finetune:  {summary['finetune'][0]} found")
    print()

    # ── Discover unknown checkpoint directories ─────────────────
    # Only search in directories that could contain eval checkpoints
    # (checkpoints_*, mae/, data2vec/), skipping slogs_* and other dirs.
    print("=" * 80)
    print("Searching for checkpoints in unknown directories...")
    print()

    search_prefixes = set()
    for d in all_known_dirs:
        # Extract top-level directory (e.g. "checkpoints_vitb", "mae", "data2vec")
        search_prefixes.add(d.split("/")[0])

    eval_patterns = [
        ("probe", "image_classification_frozen/*/probe-latest.pth.tar"),
        ("finetune", "image_classification_finetune/*/finetune-latest.pth.tar"),
    ]
    discovered = []
    for prefix in sorted(search_prefixes):
        prefix_dir = os.path.join(ROOT, prefix)
        if not os.path.isdir(prefix_dir):
            continue
        for ckpt_type, pattern in eval_patterns:
            for match in glob.glob(os.path.join(prefix_dir, "**", pattern), recursive=True):
                relpath = os.path.relpath(match, ROOT)
                under_known = any(relpath.startswith(d + "/") or relpath.startswith(d + os.sep) for d in all_known_dirs)
                if not under_known:
                    discovered.append((ckpt_type, relpath))

    if discovered:
        print(f"Found {len(discovered)} checkpoint(s) in unknown directories:")
        for ckpt_type, path in sorted(discovered):
            size = sizeof_fmt(os.path.getsize(os.path.join(ROOT, path)))
            print(f"  [{ckpt_type:8s}] ({size})  {path}")
    else:
        print("No checkpoints found in unknown directories.")
    print()

    # ── Copy-paste output ───────────────────────────────────────
    print("=" * 80)
    print("Available finetune checkpoints (for run scripts):")
    print()
    for path, tp in available_finetune:
        tp_flag = f" \\\n    --third-party-checkpoint {tp}" if tp else ""
        print(f"    {path}{tp_flag}")

    print()
    print("Available probe checkpoints (for run scripts):")
    print()
    for path, tp in available_probe:
        tp_flag = f" \\\n    --third-party-checkpoint {tp}" if tp else ""
        print(f"    {path}{tp_flag}")


if __name__ == "__main__":
    main()
