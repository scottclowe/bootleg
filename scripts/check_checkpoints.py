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
#   - checkpoint_dir: directory containing the pretrain checkpoint and eval subdirs
#   - third_party: None or the --third-party-checkpoint type
#   - pretrain_files: list of pretrain checkpoint filenames to check (relative to checkpoint_dir)
#
# The script will automatically discover all probe and finetune eval tags
# by searching:
#   {checkpoint_dir}/image_classification_frozen/*/probe-latest.pth.tar
#   {checkpoint_dir}/image_classification_finetune/*/finetune-latest.pth.tar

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
        "pretrain_files": ["mae-latest.pth.tar"],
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
        "pretrain_files": ["jepa-ep300.pth.tar"],
    },
    {
        "name": "Bootleg",
        "arch": "ViT-S/16",
        "third_party": None,
        "basenames": ["in1k_vits16_mae-ijmp_ep600_b0,3,7,11out-i_4r_nmo-side-rand-flip"],
        "checkpoint_dirs": ["checkpoints_vits-mae-ijm/in1k_vits16_mae-ijmp_ep600_b0,3,7,11out-i_4r_nmo-side-rand-flip"],
        "pretrain_files": ["model-latest.pth.tar"],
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
        "pretrain_files": ["jepa-latest-addconfig.pth.tar"],
    },
    {
        "name": "Bootleg",
        "arch": "ViT-B/16",
        "third_party": None,
        "basenames": ["in1k_vitb16_mae-ijmpp-maedec_ep600_b0,3,7,11out-i_4r"],
        "checkpoint_dirs": ["checkpoints_vitb/in1k_vitb16_mae-ijmpp-maedec_ep600_b0,3,7,11out-i_4r"],
        "pretrain_files": ["model-ep600.pth.tar"],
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
        "pretrain_files": ["jepa-ep300.pth.tar"],
    },
    {
        "name": "Bootleg",
        "arch": "ViT-L/16",
        "third_party": None,
        "basenames": ["in1k_vitl16_mae-ijmpp-maedec_ep300_b0,3,7,11,15,19,23out-i_4r"],
        "checkpoint_dirs": ["checkpoints_vitl/in1k_vitl16_mae-ijmpp-maedec_ep300_b0,3,7,11,15,19,23out-i_4r"],
        "pretrain_files": ["model-ep300.pth.tar"],
    },
    # ── Additional models not in main table but in robustness.sh ──
    {
        "name": "MAE (300ep)",
        "arch": "ViT-S/16",
        "third_party": None,
        "basenames": ["in1k_vits16_mae_ep300_image_sB"],
        "checkpoint_dirs": ["checkpoints_vits-mae/in1k_vits16_mae_ep300_image_sB"],
        "pretrain_files": ["mae-ep300.pth.tar"],
    },
    {
        "name": "Bootleg-beta",
        "arch": "ViT-S/16",
        "third_party": None,
        "basenames": ["in1k_vits16_bootleg-beta_ep300_sB"],
        "checkpoint_dirs": ["checkpoints_vits-bootleg-beta/in1k_vits16_bootleg-beta_ep300_sB"],
        "pretrain_files": ["model-ep300.pth.tar"],
    },
    {
        "name": "Bootleg (300ep)",
        "arch": "ViT-B/16",
        "third_party": None,
        "basenames": ["in1k_vitb16_mae-ijmpp-maedec_ep300_b0,3,7,11out-i_4r"],
        "checkpoint_dirs": ["checkpoints_vitb/in1k_vitb16_mae-ijmpp-maedec_ep300_b0,3,7,11out-i_4r"],
        "pretrain_files": ["model-ep300.pth.tar"],
    },
]


def sizeof_fmt(num):
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num) < 1024:
            return f"{num:6.1f} {unit}"
        num /= 1024
    return f"{num:6.1f} TB"


def find_checkpoints_in_dir(checkpoint_dir):
    """Search a checkpoint directory for all probe and finetune checkpoints.

    Returns dict with keys "probe" and "finetune", each mapping
    eval_tag -> relative path from ROOT.
    """
    result = {"probe": {}, "finetune": {}}
    abs_dir = os.path.join(ROOT, checkpoint_dir)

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
                # Still count expected pretrain files
                for _pf in model.get("pretrain_files", []):
                    summary["pretrain"][1] += 1
                print()
                continue

            # Check pretrain files
            for pf in model.get("pretrain_files", []):
                pretrain_path = os.path.join(checkpoint_dir, pf)
                full_path = os.path.join(ROOT, pretrain_path)
                exists = os.path.isfile(full_path)
                summary["pretrain"][1] += 1
                if exists:
                    summary["pretrain"][0] += 1
                    size = sizeof_fmt(os.path.getsize(full_path))
                    print(f"    pretrain:  OK ({size})  {pf}")
                else:
                    print(f"    pretrain:  MISSING           {pf}")

            # Discover all probe and finetune eval tags
            found = find_checkpoints_in_dir(checkpoint_dir)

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
    print("=" * 80)
    print("Searching for checkpoints in unknown directories...")
    print()

    patterns = [
        ("probe", "**/image_classification_frozen/*/probe-latest.pth.tar"),
        ("finetune", "**/image_classification_finetune/*/finetune-latest.pth.tar"),
    ]
    discovered = []
    for ckpt_type, pattern in patterns:
        for match in glob.glob(os.path.join(ROOT, pattern), recursive=True):
            relpath = os.path.relpath(match, ROOT)
            # Check if this is under any known checkpoint dir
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
