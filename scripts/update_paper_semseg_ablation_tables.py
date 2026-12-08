#!/usr/bin/env python
"""Rewrite the ADE20K Lin cells of the paper's ViT-S ablation tables from mmseg-protocol wandb runs.

    ~/venvs/generic/bin/python scripts/update_paper_semseg_ablation_tables.py [--paper paper] [--dry-run]

Companion to update_paper_semseg_tables.py (which handles the main results tables). Values are the final-epoch val
mIoU of the best-LR head of the newest finished run named `{tag}__{basename}`. A row whose run has not finished is
left untouched and reported, so the script can be rerun as results arrive.

Tables handled so far:
- tab:add-targets-to-others (main-inner.tex): Lin value and its delta to the row above (from unrounded values).
  "Unmodified" MAE / CrossMAE probe the student encoder (`_enc`); "+EMA" is the target encoder of the same checkpoint.
"""

import argparse
import os
import re

import wandb

ENTITY, PROJECT = "scottclowe", "bootleg"
KEY = "SemSegProbe/epochwise/val/best_Lin/iou"
LIN = "sem-seg-probe_truelin_mms_im224_lr3e-4_3e-1_ep128"
LIN_ENC = LIN + "_enc"

# (base, modification) -> (basename, probe tag); the first row of each base has no delta
COMBINING = {
    ("MAE", "Unmodified"): ("in1k_vits16_mae_ep300_image", LIN_ENC),
    ("MAE", "+EMA"): ("in1k_vits16_mae_ep300_image", LIN),
    ("MAE", "+our masking"): ("in1k_vits16_mae_ep300_img_nmoetc", LIN),
    ("MAE", "+change targets"): ("in1k_vits16_mae_ep300_b0,3,7,11-i_nmoetc", LIN),
    ("CrossMAE", "Unmodified"): ("in1k_vits16_xmae-wfm_dd12_bs4096_ep300", LIN_ENC),
    ("CrossMAE", "+EMA"): ("in1k_vits16_xmae-wfm_dd12_bs4096_ep300", LIN),
    ("CrossMAE", "+our masking"): ("in1k_vits16_xmae-wfm_dd12_bs4096_ep300_ourmask", LIN),
    ("CrossMAE", "+change targets"): ("in1k_vits16_xmae-wfm_dd12_bs4096_ep300_ourmask_4targ", LIN),
    ("I-JEPA", "Unmodified"): ("in1k_vits16_ijepa_ep300", LIN),
    ("I-JEPA", "+change targets"): ("in1k_vits16_ijepa_ep300_4targets", LIN),
}
COMBINING_VAL, COMBINING_DELTA = 10, 11  # cell indices of the Lin value and its delta


def fetch(basename, tag, api, key=KEY):
    runs = api.runs(f"{ENTITY}/{PROJECT}", filters={"display_name": f"{tag}__{basename}", "state": "finished"})
    vals = sorted((r.created_at, r.summary._json_dict.get(key)) for r in runs)
    vals = [v for _, v in vals if v is not None]
    return vals[-1] if vals else None


def live_table(lines, label):
    """Line range of the last (uncommented) table carrying `label`."""
    start = [i for i, ln in enumerate(lines) if ln.strip() == rf"\label{{{label}}}"][-1]
    end = next(i for i in range(start, len(lines)) if re.match(r"\\end\{?tabular", lines[i].strip()))
    return start, end


def update_combining(path, api, dry_run):
    lines = open(path).read().split("\n")
    start, end = live_table(lines, "tab:add-targets-to-others")
    base, prev, n = None, None, 0
    for i in range(start, end):
        if not lines[i].rstrip().endswith(r"\\") or lines[i].lstrip().startswith("%"):
            continue
        body = lines[i].rstrip()[:-2]
        cells = body.split("&")
        if len(cells) <= COMBINING_DELTA:
            continue
        base = cells[0].strip() or base
        spec = COMBINING.get((base, cells[1].strip()))
        if spec is None:
            prev = None
            continue
        v = fetch(*spec, api)
        if v is None:
            print(f"  MISSING {base} / {cells[1].strip()}: {spec[1]}__{spec[0]}")
            prev = None
            continue
        first = cells[1].strip() == "Unmodified"
        cells[COMBINING_VAL] = f" {v:.1f} "
        if first:
            cells[COMBINING_DELTA] = " " * 14
        elif prev is not None:
            d = v - prev
            cells[COMBINING_DELTA] = f" \\{'aincr' if d >= 0 else 'adecr'}{{{'+' if d >= 0 else '-'}{abs(d):.1f}}} "
        new = "&".join(cells) + r"\\"
        if new != lines[i]:
            n += 1
            print(f"  {base:9s} {cells[1].strip():16s} ->{cells[COMBINING_VAL]}{cells[COMBINING_DELTA].strip()}")
        lines[i], prev = new, v
    print(f"tab:add-targets-to-others: {n} rows changed in {os.path.basename(path)}")
    if not dry_run:
        open(path, "w").write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    api = wandb.Api(timeout=300)
    update_combining(os.path.join(args.paper, "main-inner.tex"), api, args.dry_run)


if __name__ == "__main__":
    main()
