#!/usr/bin/env python
r"""Rewrite the semantic-segmentation probe cells of the paper's tables from wandb (mmseg-protocol runs).

    ~/venvs/generic/bin/python scripts/update_paper_semseg_tables.py [--paper paper] [--dry-run]

Tables updated in place (only the listed columns; every other cell, the row order and the layout are left alone):

  - main-inner.tex        tab:main-results         Sem. seg. lin. (ADE / City / COCO)
  - supplement-inner.tex  tab:main-results-semseg  Lin and Blk for ADE20K / Cityscapes / COCO-Stuff (kNN untouched)

Values: final-epoch val mIoU (%) of the best LR head, from *finished* runs only (newest if several), read from
`SemSegProbe/epochwise/val/best_Lin/iou` (per-patch linear head, "truelin") or `.../best_MT/iou` (one-block head).
Rows are matched to models through MODELS + SSL_EXTRA_MODELS of notebooks/tabulate_revised.ipynb. Models with an EMA
teacher are probed on the target encoder; our MAE ViT-S (the row with the notebook's _SEMSEG_LIN_ENC tags) reads the
student-encoder `_enc` runs. \best / \sbest are recomputed per column within each block of rows (rows between rules),
on the values as printed; a tie for first marks both best and no second.
"""

import argparse
import os
import re
import sys

import wandb

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "notebooks"))
from export_semseg_results_csv import ENTITY, PROJECT, table_models  # noqa: E402

TAGS = {
    ("ade", "lin"): "sem-seg-probe_truelin_mms_im224_lr3e-4_3e-1_ep128",
    ("city", "lin"): "sem-seg-probe_cityscapes_truelin_mms_im224_lr3e-4_3e-1_ep215",
    ("coco", "lin"): "sem-seg-probe_cocostuff_truelin_mms_im224_lr3e-4_3e-1_ep22",
    ("ade", "blk"): "sem-seg-probe_1blk_mms_im224_lr1e-5_1e-2_ep128",
    ("city", "blk"): "sem-seg-probe_cityscapes_1blk_mms_im224_lr1e-5_1e-2_ep215",
    ("coco", "blk"): "sem-seg-probe_cocostuff_1blk_mms_im224_lr1e-5_1e-2_ep22",
}
KEYS = {"lin": "SemSegProbe/epochwise/val/best_Lin/iou", "blk": "SemSegProbe/epochwise/val/best_MT/iou"}
# file, table label, {0-based cell index: (dataset, head)}
TABLES = [
    ("main-inner.tex", "tab:main-results", {12: ("ade", "lin"), 13: ("city", "lin"), 14: ("coco", "lin")}),
    (
        "supplement-inner.tex",
        "tab:main-results-semseg",
        {
            6: ("ade", "lin"),
            7: ("ade", "blk"),
            9: ("city", "lin"),
            10: ("city", "blk"),
            11: ("coco", "lin"),
            12: ("coco", "blk"),
        },
    ),
]
HOLD = re.compile(r"^(% MSN-HOLD[^:]*: )(.*)$")  # commented-out rows kept up to date, but never ranked
GRAY = re.compile(r"^\{\\color\{gray\}(.*)\}$")
NAME_ALIASES = {"MoCo-v3": "MoCo v3"}


def fetch():
    api = wandb.Api(timeout=300)
    vals = {}
    for (ds, head), tag in TAGS.items():
        for enc in ("", "_enc"):
            runs = api.runs(
                f"{ENTITY}/{PROJECT}",
                filters={"display_name": {"$regex": f"^{re.escape(tag)}{enc}__"}, "state": "finished"},
                per_page=500,
            )
            for r in sorted(runs, key=lambda r: r.created_at):  # newest last, so it wins
                v = r.summary._json_dict.get(KEYS[head])
                if v is not None:
                    vals[ds, head, enc, r.name.split("__", 1)[1]] = float(v)
    return vals


def ungray(cell):
    m = GRAY.match(cell.strip())
    return (m.group(1), True) if m else (cell.strip(), False)


def fmt(v, mark, gray):
    s = f"{v:.1f}"
    if v < 10:
        s = r"\phantom{0}" + s
    if mark:
        s = rf"\{mark}{{{s}}}"
    return r"{\color{gray}" + s + "}" if gray else s


def marks(values):
    """best / sbest / '' per printed value; a tie for first suppresses second."""
    uniq = sorted(set(values), reverse=True)
    n_top = values.count(uniq[0])
    return [
        "best" if v == uniq[0] else "sbest" if (n_top == 1 and len(uniq) > 1 and v == uniq[1]) else "" for v in values
    ]


def update_table(path, label, cols, models, vals, dry_run):
    lines = open(path).read().split("\n")
    starts = [i for i, ln in enumerate(lines) if ln.strip() == rf"\label{{{label}}}"]
    start = starts[-1]  # earlier copies of the label sit in \begin{comment} blocks
    end = next(i for i in range(start, len(lines)) if lines[i].startswith(r"\end{tabular}"))
    arch, block, blocks, rows = None, [], [], {}
    for i in range(start, end):
        hold = HOLD.match(lines[i])
        body = hold.group(2) if hold else lines[i]
        is_row = body.rstrip().endswith(r"\\") and body.count(" & ") >= max(cols) and not body.lstrip().startswith("%")
        if not is_row or r"\multicolumn" in body or body.startswith("Arch "):
            if not hold and block:
                blocks.append(block)
                block = []
            continue
        cells = body.rstrip()[: -len(r"\\")].rstrip().split(" & ")
        a, _ = ungray(cells[0])
        arch = a or arch
        name, gray = ungray(cells[1])
        name = NAME_ALIASES.get(name.replace("$^{*}$", "").strip(), name.replace("$^{*}$", "").strip())
        match = [m for m in models if m["arch"] == arch and m["name"] == name]
        if len(match) != 1:
            raise SystemExit(f"{path}:{i + 1}: no unique model for ({arch!r}, {name!r})")
        m = match[0]
        new = {}
        for c, (ds, head) in cols.items():
            enc = "_enc" if m["student_encoder"] else ""
            v = next((vals[ds, head, enc, b] for b in m["basenames"] if (ds, head, enc, b) in vals), None)
            if v is None:
                raise SystemExit(f"{path}:{i + 1}: no finished {ds}/{head}{enc} run for {arch} {name}")
            new[c] = round(v, 1)
        rows[i] = (hold.group(1) if hold else "", cells, gray, new)
        if not hold:
            block.append(i)
    if block:
        blocks.append(block)
    ranked = {}
    for blk in blocks:
        for c in cols:
            for i, mk in zip(blk, marks([rows[i][3][c] for i in blk])):
                ranked[i, c] = mk
    n_changed = 0
    for i, (prefix, cells, gray, new) in rows.items():
        for c, v in new.items():
            s = fmt(v, ranked.get((i, c), ""), gray)
            n_changed += s != cells[c].strip()
            cells[c] = s
        lines[i] = prefix + " & ".join(cells) + r" \\"
    print(f"{path} [{label}]: {len(rows)} rows, {len(blocks)} blocks, {n_changed} cells changed")
    if not dry_run:
        open(path, "w").write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    models, vals = table_models(), fetch()
    for fname, label, cols in TABLES:
        update_table(os.path.join(args.paper, fname), label, cols, models, vals, args.dry_run)


if __name__ == "__main__":
    main()
