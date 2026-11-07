#!/usr/bin/env python
"""
Camera-ready tabulation: Table 1 (combined 2-level layout) with the added SSL baselines.

Executes the definition/data cells of notebooks/tabulate_revised.ipynb so every metric
definition, eval-tag fallback and best/second-best rule is *identical* to the notebook,
then appends the added ViT baselines (DINO, iBOT, MSN, MoCo v3, SimDINOv2) with the same
eval-tag set the existing third-party rows (DINOv2, Franca) use, and prints:
  - a plain-text summary of every cell (MISSING = tagged but no finished run),
  - the LaTeX for the combined table,
  - a JSON dump of the raw values (for checking against the paper).

Usage:
    cd /path/to/ijepa && PYTHONPATH=$PWD python scripts/tabulate_camera_ready.py [--out DIR]
"""

import argparse
import json
import os

NB = os.path.join(os.path.dirname(__file__), "..", "notebooks", "tabulate_revised.ipynb")

# Code-cell indices in tabulate_revised.ipynb (code cells only, 0-based).
SETUP_CELLS = list(range(0, 9))  # imports, MODELS, run fetch, extract helpers, model_results, format_val
SSL_CELLS = [19]  # SSL_EXTRA_MODELS definitions (+ sort key)
VTAB_CELL = 76  # VTAB task groups
COMBINED_DEF_CELL = 82  # COMBINED_EVAL_COLUMNS / COMBINED_COLUMN_GROUPS
COMBINED_COLLECT_CELL = 83  # collection loop over MODELS -> combined_results
COMBINED_LATEX_CELL = 85  # generate_combined_latex_table_2level + print


def cell_sources():
    nb = json.load(open(NB))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="Directory for .tex/.json outputs")
    args = ap.parse_args()
    src = cell_sources()
    ns = {"__name__": "__tabulate__"}
    for i in SETUP_CELLS:
        exec(compile(src[i], f"cell{i}", "exec"), ns)
    for i in SSL_CELLS:
        exec(compile(src[i], f"cell{i}", "exec"), ns)

    # Full Table-1 eval-tag set for the added baselines: the same keys/tags as the
    # DINOv2 rows, with the meddp IN-1k probe (the added rows were probed with it).
    full_tags = {
        "probe": ns["_PROBE_MEDDP"],
        "inat21-probe": ns["_INAT_PROBE_MEDDP"],
        "semseg_knn": ns["_SEMSEG_KNN"],
        "semseg_lin": ns["_SEMSEG_LIN_MEDDP"],
        "semseg_blk": ns["_SEMSEG_BLK_MEDDP"],
        "cityscapes_knn": ns["_CS_KNN"],
        "cityscapes_lin": ns["_CS_LIN"],
        "cityscapes_blk": ns["_CS_BLK"],
        "cocostuff_knn": ns["_COCO_KNN"],
        "cocostuff_lin": ns["_COCO_LIN"],
        "cocostuff_blk": ns["_COCO_BLK"],
        "vtab": ns["_VTAB_11X11"],
    }
    extra = []
    for m in ns["SSL_EXTRA_MODELS"]:
        if not m["arch"].startswith("ViT"):
            continue  # ResNet-50 rows are out of scope (dropped 2026-11-03)
        m = dict(m)
        m["eval_tags"] = full_tags
        m["category"] = "contrastive"  # joint-embedding / multi-view family (greyed by the generator)
        m["added"] = True
        extra.append(m)

    # Merge: insert each added row after the last existing row of the same arch group.
    models = list(ns["MODELS"])
    for m in extra:
        group = m["arch"].split("/")[0]
        idx = max((k for k, mm in enumerate(models) if mm["arch"].split("/")[0] == group), default=len(models) - 1)
        models.insert(idx + 1, m)
    ns["MODELS"] = models

    exec(compile(src[VTAB_CELL], "cell76", "exec"), ns)  # VTAB_GROUPS (+ vtab_results, unused here)
    exec(compile(src[COMBINED_DEF_CELL], "cell82", "exec"), ns)
    exec(compile(src[COMBINED_COLLECT_CELL], "cell83", "exec"), ns)

    import numpy as np

    rows = []
    for e in ns["combined_results"]:
        vals = {}
        for col in ns["COMBINED_EVAL_COLUMNS"]:
            s = e[col]
            if np.isnan(s["mean"]):
                vals[col] = "MISSING" if (s["has_tags"] and not s["has_run"]) else "--"
            else:
                vals[col] = round(float(s["mean"]), 2)
        rows.append({"arch": e["arch"], "name": e["name"], "epochs": e["epochs"], **vals})
        print(f"{e['arch']:10s} {e['name']:22s}", "  ".join(f"{str(vals[c]):>7s}" for c in vals))

    exec(compile(src[COMBINED_LATEX_CELL].replace("print(combined_latex)", ""), "cell85", "exec"), ns)
    latex = ns["combined_latex"]
    print("\n" + latex)
    if args.out:
        os.makedirs(args.out, exist_ok=True)
        open(os.path.join(args.out, "table1_combined.tex"), "w").write(latex + "\n")
        json.dump(rows, open(os.path.join(args.out, "table1_combined.json"), "w"), indent=1)
        print(f"\nWrote {args.out}/table1_combined.{{tex,json}}")


if __name__ == "__main__":
    main()
