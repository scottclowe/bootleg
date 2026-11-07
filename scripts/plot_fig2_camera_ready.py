#!/usr/bin/env python
"""
Regenerate Fig. 2 (left): ViT-S/16 I-JEPA config, attentive-probe accuracy vs self-distillation target,
"Layer only" and "Layer + final" series. Same run names, metric and plot styling as
notebooks/plot_results_vits16-ijepa-i.ipynb (cells 21, 27, 35), but looks the ~28 runs up by name
instead of pulling every finished run in the project.

Usage: python scripts/plot_fig2_camera_ready.py --out paper/figures
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import wandb  # noqa: E402

RESULT_KEY = "Probe/epochwise/val/best_attentive/top1"
RESULT_LAB = "Attentive probe acc (%)"
PREFIX = "probe-lrs_base-aug-bc__"

records = {"image": PREFIX + "in1k_vits16_ep300_g8b256_image_a100", "tok": PREFIX + "in1k_vits16_ep300_g8b256_tok_l40s"}
for b in range(11):
    records[f"b{b + 1}"] = PREFIX + f"in1k_vits16_ep300_g8b256_b{b}_l40s"
records["final"] = PREFIX + "in1k_vits16_ijepa_ep300_fin"

records_plus_fin = {
    "image": PREFIX + "in1k_vits16_ijepa_ep300_image-fin_i",
    "tok": PREFIX + "in1k_vits16_ijepa_ep300_tok-fin_i",
}
for b in range(11):
    records_plus_fin[f"b{b + 1}"] = PREFIX + f"in1k_vits16_ijepa_ep300_b{b}-fin_i"
records_plus_fin["final"] = PREFIX + "in1k_vits16_ijepa_ep300_fin"


def label2xtick(lab):
    return {"image": "img", "final": "b12"}.get(lab, lab)


def fetch(api, names):
    out = {}
    for lab, name in names.items():
        rs = [
            r
            for r in api.runs("scottclowe/bootleg", filters={"display_name": name})
            if r.state == "finished" and r.summary.get("Probe/stepwise/train/epoch_progress", 20.0) >= 20.0 - 1e-6
        ]
        vals = [r.summary.get(RESULT_KEY) for r in rs if r.summary.get(RESULT_KEY) is not None]
        out[lab] = float(np.mean(vals)) if vals else np.nan
        print(f"{lab:6s} n={len(vals)}  {out[lab]:.2f}  {name}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    api = wandb.Api(timeout=300)
    print("Layer only:")
    base = fetch(api, records)
    print("Layer + final:")
    plus = fetch(api, records_plus_fin)
    labels = list(records)
    values_base = np.array([base[k] for k in labels])
    values_plus_fin = np.array([plus[k] for k in labels])

    lw = 3
    plt.figure(figsize=(5.75, 4.25))
    xx = np.arange(1, len(labels) + 1)
    v = values_base
    plt.plot(xx[~np.isnan(v)], v[~np.isnan(v)], "o-", label="Layer only", lw=lw, markersize=7)
    v = values_plus_fin
    plt.plot(xx[~np.isnan(v)], v[~np.isnan(v)], "o-r", label="Layer + final", lw=lw, markersize=7, zorder=-1)
    plt.plot(xx[-1], values_base[-1], "ok", markersize=14, fillstyle="none")
    plt.text(xx[-1] - 0.15, values_base[-1] - 0.55, "I-JEPA", fontsize=12, ha="center", va="center")
    plt.xticks(ticks=xx, labels=[label2xtick(lab) for lab in labels])
    plt.ylabel(RESULT_LAB, fontsize=16)
    plt.xlabel("Self-distillation target", fontsize=16)
    plt.ylim(bottom=59.0)  # room for the legend below the curves
    plt.legend(fontsize=12, loc="lower right")
    plt.grid(axis="y")
    plt.title("ViT-S/16 (config: I-JEPA)", fontsize=18)
    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, "vits16-ijepa-i_attentiveprobe_solo-layers-both_nrw")
    for ext in ("pdf", "png"):
        plt.savefig(f"{stem}.{ext}", bbox_inches="tight", dpi=600)
    print(f"Saved {stem}.pdf/.png")


if __name__ == "__main__":
    main()
