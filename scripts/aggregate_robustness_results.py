#!/usr/bin/env python3
"""
Aggregate robustness evaluation results across models into summary tables.

Usage:
    python scripts/aggregate_robustness_results.py \
        --checkpoint-dirs path/to/model1 path/to/model2 \
        --model-names "Bootleg" "I-JEPA" "MAE" "DINOv2" \
        --output results/robustness_summary.csv

Expects checkpoint directories to contain:
    - robustness_eval/{tag}/robustness_results_r0.csv
    - domain_generalization/{tag}/domain_gen_{dataset}_r0.csv
    - t3a/{tag}/t3a_results_r0.csv
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch


def load_robustness_results(checkpoint_dir, eval_tag=None):
    """Load robustness eval results from a checkpoint directory."""
    base = os.path.join(checkpoint_dir, "robustness_eval")
    if eval_tag:
        base = os.path.join(base, eval_tag)

    results = {}

    # Try loading from the saved checkpoint (has all results including mCE)
    pth_files = [
        os.path.join(base, "robustness-latest.pth.tar"),
    ]
    for pth_file in pth_files:
        if os.path.exists(pth_file):
            data = torch.load(pth_file, map_location="cpu")
            if "robustness_results" in data and data["robustness_results"]:
                rob = data["robustness_results"]
                for key, values in rob.items():
                    if isinstance(values, list) and values:
                        results[key] = max(values)  # Best across classifiers
                return results

    # Fallback: try CSV
    csv_file = os.path.join(base, "robustness_results_r0.csv")
    if os.path.exists(csv_file):
        with open(csv_file, "r") as f:
            reader = csv.DictReader(f)
            best_per_dataset = {}
            for row in reader:
                ds = row["dataset"]
                acc = float(row["accuracy"])
                if ds not in best_per_dataset or acc > best_per_dataset[ds]:
                    best_per_dataset[ds] = acc
            results = best_per_dataset

    return results


def load_domain_gen_results(checkpoint_dir, dataset, eval_tag=None):
    """Load domain generalization results."""
    base = os.path.join(checkpoint_dir, "domain_generalization")
    if eval_tag:
        base = os.path.join(base, eval_tag)

    results = {}

    # Try .pth.tar file
    pth_file = os.path.join(base, f"domain_gen_{dataset}_results.pth.tar")
    if os.path.exists(pth_file):
        data = torch.load(pth_file, map_location="cpu")
        results["average"] = data.get("average_acc", 0.0)
        for domain, result in data.get("results", {}).items():
            results[domain] = result.get("best_acc", 0.0)
        return results

    # Fallback: CSV
    csv_file = os.path.join(base, f"domain_gen_{dataset}_r0.csv")
    if os.path.exists(csv_file):
        with open(csv_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                results[row["held_out_domain"]] = float(row["best_acc"])

    return results


def load_t3a_results(checkpoint_dir, eval_tag=None):
    """Load T3A results."""
    base = os.path.join(checkpoint_dir, "t3a")
    if eval_tag:
        base = os.path.join(base, eval_tag)

    results = {}

    pth_file = os.path.join(base, "t3a_results.pth.tar")
    if os.path.exists(pth_file):
        data = torch.load(pth_file, map_location="cpu")
        for ds, accs in data.get("results", {}).items():
            results[ds] = {
                "baseline": accs.get("baseline", 0.0),
                "t3a": accs.get("t3a", 0.0),
            }
        return results

    csv_file = os.path.join(base, "t3a_results_r0.csv")
    if os.path.exists(csv_file):
        with open(csv_file, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                results[row["dataset"]] = {
                    "baseline": float(row["baseline_acc"]),
                    "t3a": float(row["t3a_acc"]),
                }

    return results


def format_table(headers, rows, title=None):
    """Format a table as a string."""
    # Compute column widths
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(cell)))

    # Format
    lines = []
    if title:
        lines.append(f"\n{'=' * 60}")
        lines.append(title)
        lines.append("=" * 60)

    header_line = " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers))
    lines.append(header_line)
    lines.append("-" * len(header_line))

    for row in rows:
        row_line = " | ".join(str(cell).ljust(col_widths[i]) for i, cell in enumerate(row))
        lines.append(row_line)

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Aggregate robustness evaluation results")
    parser.add_argument(
        "--checkpoint-dirs",
        type=str,
        nargs="+",
        required=True,
        help="Paths to checkpoint directories",
    )
    parser.add_argument(
        "--model-names",
        type=str,
        nargs="+",
        required=True,
        help="Names for each model (same order as checkpoint-dirs)",
    )
    parser.add_argument(
        "--eval-tag",
        type=str,
        default=None,
        help="Eval tag subdirectory to look in",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output CSV file path",
    )
    parser.add_argument(
        "--domain-gen-datasets",
        type=str,
        nargs="*",
        default=["pacs", "vlcs", "officehome", "terraincognita"],
        help="DomainBed datasets to aggregate",
    )
    args = parser.parse_args()

    if len(args.checkpoint_dirs) != len(args.model_names):
        print("Error: --checkpoint-dirs and --model-names must have the same length")
        sys.exit(1)

    # ===================================================================== #
    # Table 1: ImageNet Robustness Variants
    # ===================================================================== #
    robustness_datasets = [
        "imagenet_clean",
        "imagenet-v2",
        "imagenet-r",
        "imagenet-sketch",
        "imagenet-a",
        "mCE",
    ]
    headers = ["Model"] + robustness_datasets
    rows = []
    for ckpt_dir, model_name in zip(args.checkpoint_dirs, args.model_names):
        results = load_robustness_results(ckpt_dir, args.eval_tag)
        row = [model_name]
        for ds in robustness_datasets:
            val = results.get(ds, None)
            if val is not None:
                if ds == "mCE":
                    row.append(f"{val:.1f}")
                else:
                    row.append(f"{val:.1f}")
            else:
                row.append("-")
        rows.append(row)

    table1 = format_table(headers, rows, "Table 1: ImageNet Robustness (Top-1 Accuracy / mCE)")
    print(table1)

    # ===================================================================== #
    # Table 2: Domain Generalization (Leave-One-Out)
    # ===================================================================== #
    for dg_dataset in args.domain_gen_datasets:
        headers_dg = ["Model", "Average"]
        rows_dg = []

        # Get domain names from first model that has results
        domain_names = []
        for ckpt_dir in args.checkpoint_dirs:
            results = load_domain_gen_results(ckpt_dir, dg_dataset, args.eval_tag)
            if results:
                domain_names = [k for k in results.keys() if k != "average"]
                break

        headers_dg += domain_names

        for ckpt_dir, model_name in zip(args.checkpoint_dirs, args.model_names):
            results = load_domain_gen_results(ckpt_dir, dg_dataset, args.eval_tag)
            row = [model_name]
            avg = results.get("average", None)
            row.append(f"{avg:.1f}" if avg else "-")
            for domain in domain_names:
                val = results.get(domain, None)
                row.append(f"{val:.1f}" if val else "-")
            rows_dg.append(row)

        if any(len(row) > 2 and row[1] != "-" for row in rows_dg):
            table_dg = format_table(
                headers_dg,
                rows_dg,
                f"Table: Domain Generalization — {dg_dataset.upper()} (Leave-One-Out Accuracy)",
            )
            print(table_dg)

    # ===================================================================== #
    # Table 3: T3A Results
    # ===================================================================== #
    t3a_datasets_set = set()
    all_t3a = {}
    for ckpt_dir, model_name in zip(args.checkpoint_dirs, args.model_names):
        results = load_t3a_results(ckpt_dir, args.eval_tag)
        all_t3a[model_name] = results
        t3a_datasets_set.update(results.keys())

    if t3a_datasets_set:
        t3a_datasets = sorted(t3a_datasets_set)
        # Only show a representative subset for the table
        headers_t3a = ["Model", "Method"]
        shown_datasets = [d for d in t3a_datasets if not d.startswith("imagenet_c_")]
        imagenet_c_datasets = [d for d in t3a_datasets if d.startswith("imagenet_c_")]
        if imagenet_c_datasets:
            shown_datasets.append("IN-C (avg)")
        headers_t3a += shown_datasets

        rows_t3a = []
        for model_name in args.model_names:
            results = all_t3a.get(model_name, {})
            if not results:
                continue

            # Baseline row
            row_base = [model_name, "Baseline"]
            for ds in shown_datasets:
                if ds == "IN-C (avg)":
                    inc_vals = [results[d]["baseline"] for d in imagenet_c_datasets if d in results]
                    row_base.append(f"{np.mean(inc_vals):.1f}" if inc_vals else "-")
                else:
                    val = results.get(ds, {}).get("baseline", None)
                    row_base.append(f"{val:.1f}" if val else "-")
            rows_t3a.append(row_base)

            # T3A row
            row_t3a = [model_name, "+T3A"]
            for ds in shown_datasets:
                if ds == "IN-C (avg)":
                    inc_vals = [results[d]["t3a"] for d in imagenet_c_datasets if d in results]
                    row_t3a.append(f"{np.mean(inc_vals):.1f}" if inc_vals else "-")
                else:
                    val = results.get(ds, {}).get("t3a", None)
                    row_t3a.append(f"{val:.1f}" if val else "-")
            rows_t3a.append(row_t3a)

        if rows_t3a:
            table_t3a = format_table(
                headers_t3a,
                rows_t3a,
                "Table: T3A Test-Time Adjustment (Top-1 Accuracy)",
            )
            print(table_t3a)

    # ===================================================================== #
    # Write combined CSV output
    # ===================================================================== #
    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "benchmark", "dataset", "metric", "value"])

            for ckpt_dir, model_name in zip(args.checkpoint_dirs, args.model_names):
                # Robustness
                results = load_robustness_results(ckpt_dir, args.eval_tag)
                for ds, val in results.items():
                    writer.writerow([model_name, "robustness", ds, "top1" if ds != "mCE" else "mCE", f"{val:.4f}"])

                # Domain generalization
                for dg_dataset in args.domain_gen_datasets:
                    results = load_domain_gen_results(ckpt_dir, dg_dataset, args.eval_tag)
                    for domain, val in results.items():
                        writer.writerow([model_name, f"domain_gen_{dg_dataset}", domain, "top1", f"{val:.4f}"])

                # T3A
                results = load_t3a_results(ckpt_dir, args.eval_tag)
                for ds, accs in results.items():
                    writer.writerow([model_name, "t3a", ds, "baseline", f"{accs['baseline']:.4f}"])
                    writer.writerow([model_name, "t3a", ds, "t3a", f"{accs['t3a']:.4f}"])

        print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
