#!/usr/bin/env python3
"""
Compare GPU and training metrics across wandb runs to diagnose cluster slowdowns.

Pulls system metrics (GPU temp, power, utilization) and training metrics
(duration/model, throughput) from wandb runs, computes summary statistics,
and optionally generates time-series overlay plots.

Usage:
    # Compare two runs by ID
    python scripts/compare_gpu_metrics.py RUN_ID_1 RUN_ID_2

    # Compare runs by name pattern
    python scripts/compare_gpu_metrics.py --name-pattern "ijepa-pred__*"

    # Generate time-series plots
    python scripts/compare_gpu_metrics.py RUN_ID_1 RUN_ID_2 --plot

    # Specify wandb project
    python scripts/compare_gpu_metrics.py --project scottclowe/bootleg RUN_ID_1 RUN_ID_2
"""

import argparse
import sys

import pandas as pd
import wandb

WANDB_PROJECT = "scottclowe/bootleg"

# System metrics from wandb (sampled ~every 15s)
SYSTEM_METRICS = [
    "system/gpu.0.temp",
    "system/gpu.0.powerWatts",
    "system/gpu.0.gpu",
    "system/gpu.0.memory",
]

# Training metrics from wandb (logged every log_freq steps)
TRAINING_METRICS = [
    "Pretraining/stepwise/duration/model",
    "Pretraining/stepwise/duration/overall",
    "Pretraining/stepwise/throughput-per-gpu",
    "Pretraining/stepwise/duration/encoder",
    "Pretraining/stepwise/duration/predictor",
    "Pretraining/stepwise/duration/backward",
    "Pretraining/stepwise/duration/dataloader",
]

# New diagnostic metrics (available after instrumentation)
DIAGNOSTIC_METRICS = [
    "Pretraining/stepwise/duration/compute_rank_max",
    "Pretraining/stepwise/duration/compute_rank_min",
    "Pretraining/stepwise/duration/compute_rank_spread",
    "Pretraining/stepwise/duration/iter_rank_max",
    "Pretraining/stepwise/duration/iter_rank_min",
    "Pretraining/stepwise/duration/iter_rank_spread",
    "Pretraining/stepwise/gpu/temperature",
    "Pretraining/stepwise/gpu/clock_sm_mhz",
    "Pretraining/stepwise/gpu/memory_allocated_mb",
    "Pretraining/stepwise/gpu/memory_reserved_mb",
]


def fetch_run_data(api, run_id, project=WANDB_PROJECT):
    """Fetch system and training metrics for a wandb run."""
    run = api.run(f"{project}/{run_id}")

    # Run metadata
    config = run.config
    meta = {
        "run_id": run_id,
        "name": run.name,
        "state": run.state,
        "hostname": config.get("node/hostname", config.get("host", "unknown")),
        "cluster": config.get("slurm_cluster", config.get("node/slurm_cluster", "unknown")),
        "gpu_name": config.get("gpu/name", "unknown"),
        "world_size": config.get("optimization", {}).get("world_size", "unknown"),
    }

    # Training metrics
    train_df = run.history(pandas=True, samples=10000)

    # System metrics (separate stream)
    try:
        system_df = run.history(stream="events", pandas=True, samples=10000)
    except Exception:
        system_df = pd.DataFrame()

    return meta, train_df, system_df


def compute_stats(series, name):
    """Compute summary statistics for a metric series."""
    s = series.dropna()
    if len(s) == 0:
        return {
            "metric": name,
            "count": 0,
            "mean": None,
            "median": None,
            "p5": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    return {
        "metric": name,
        "count": len(s),
        "mean": s.mean(),
        "median": s.median(),
        "p5": s.quantile(0.05),
        "p95": s.quantile(0.95),
        "min": s.min(),
        "max": s.max(),
    }


def print_comparison_table(stats_list, run_metas):
    """Print a side-by-side comparison table."""
    # Group by metric name
    metrics = {}
    for run_idx, stats in enumerate(stats_list):
        for s in stats:
            name = s["metric"]
            if name not in metrics:
                metrics[name] = {}
            metrics[name][run_idx] = s

    # Header
    labels = [f"{m['name']} ({m['cluster']})" for m in run_metas]
    header_fmt = "{:<50s}" + " | {:>12s} {:>12s} {:>12s}" * len(labels)
    row_fmt = "{:<50s}" + " | {:>12s} {:>12s} {:>12s}" * len(labels)
    header_parts = ["Metric"]
    for _label in labels:
        header_parts.extend(["mean", "p50", "p95"])
    # Truncate labels for display
    short_labels = [lb[:30] for lb in labels]

    print()
    print("=" * (50 + 42 * len(labels)))
    for i, _label in enumerate(short_labels):
        print(f"  Run {i}: {labels[i]}")
    print("=" * (50 + 42 * len(labels)))
    print(header_fmt.format("Metric", *[x for lb in short_labels for x in ("mean", "p50", "p95")]))
    print("-" * (50 + 42 * len(labels)))

    for name, runs_data in metrics.items():
        parts = [name[:50]]
        for run_idx in range(len(run_metas)):
            if run_idx in runs_data and runs_data[run_idx]["count"] > 0:
                s = runs_data[run_idx]
                parts.extend(
                    [
                        f"{s['mean']:.3f}" if s["mean"] is not None else "N/A",
                        f"{s['median']:.3f}" if s["median"] is not None else "N/A",
                        f"{s['p95']:.3f}" if s["p95"] is not None else "N/A",
                    ]
                )
            else:
                parts.extend(["N/A", "N/A", "N/A"])
        print(row_fmt.format(*parts))

    print("=" * (50 + 42 * len(labels)))


def plot_timeseries(train_dfs, system_dfs, run_metas, output_path=None):
    """Generate time-series overlay plots of GPU metrics vs iteration duration."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=False)

    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

    for i, (train_df, system_df, meta) in enumerate(zip(train_dfs, system_dfs, run_metas)):
        color = colors[i % len(colors)]
        label = f"{meta['name']} ({meta['cluster']})"

        # Plot 1: Iteration duration
        col = "Pretraining/stepwise/duration/model"
        if col in train_df.columns:
            # Convert to ms
            vals = train_df[col].dropna() * 1000
            axes[0].plot(vals.index, vals, color=color, alpha=0.6, label=label, linewidth=0.5)
        axes[0].set_ylabel("duration/model (ms)")
        axes[0].set_title("Iteration Duration (model)")
        axes[0].legend(fontsize=8)

        # Plot 2: GPU temperature
        # Try diagnostic metric first, fall back to system metric
        temp_col = "Pretraining/stepwise/gpu/temperature"
        if temp_col in train_df.columns:
            vals = train_df[temp_col].dropna()
            axes[1].plot(vals.index, vals, color=color, alpha=0.6, label=f"{label} (step)", linewidth=0.5)
        elif "system/gpu.0.temp" in system_df.columns:
            vals = system_df["system/gpu.0.temp"].dropna()
            axes[1].plot(vals.index, vals, color=color, alpha=0.6, label=f"{label} (sys)", linewidth=0.5)
        axes[1].set_ylabel("Temperature (C)")
        axes[1].set_title("GPU Temperature")
        axes[1].legend(fontsize=8)

        # Plot 3: SM clock (if available)
        clock_col = "Pretraining/stepwise/gpu/clock_sm_mhz"
        if clock_col in train_df.columns:
            vals = train_df[clock_col].dropna()
            axes[2].plot(vals.index, vals, color=color, alpha=0.6, label=label, linewidth=0.5)
        axes[2].set_ylabel("SM Clock (MHz)")
        axes[2].set_title("GPU SM Clock")
        axes[2].legend(fontsize=8)

        # Plot 4: Rank spread (if available)
        spread_col = "Pretraining/stepwise/duration/compute_rank_spread"
        iter_spread_col = "Pretraining/stepwise/duration/iter_rank_spread"
        if spread_col in train_df.columns:
            vals = train_df[spread_col].dropna() * 1000
            axes[3].plot(vals.index, vals, color=color, alpha=0.6, label=f"{label} (compute)", linewidth=0.5)
        if iter_spread_col in train_df.columns:
            vals = train_df[iter_spread_col].dropna() * 1000
            axes[3].plot(
                vals.index, vals, color=color, alpha=0.6, label=f"{label} (iter)", linewidth=0.5, linestyle="--"
            )
        axes[3].set_ylabel("Rank Spread (ms)")
        axes[3].set_title("Per-Rank Timing Spread")
        axes[3].legend(fontsize=8)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Plot saved to {output_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description="Compare GPU and training metrics across wandb runs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("run_ids", nargs="*", help="wandb run IDs to compare")
    parser.add_argument("--project", default=WANDB_PROJECT, help=f"wandb project (default: {WANDB_PROJECT})")
    parser.add_argument(
        "--name-pattern",
        help="Find runs matching this name pattern (e.g. 'ijepa-pred__*'). Uses wandb filters.",
    )
    parser.add_argument("--plot", action="store_true", help="Generate time-series overlay plots")
    parser.add_argument("--output", "-o", help="Save plot to this path (default: show interactively)")
    parser.add_argument(
        "--samples", type=int, default=10000, help="Max samples to fetch per metric stream (default: 10000)"
    )
    args = parser.parse_args()

    if not args.run_ids and not args.name_pattern:
        parser.error("Provide run IDs or --name-pattern")

    api = wandb.Api(timeout=120)

    # Resolve run IDs
    run_ids = list(args.run_ids)
    if args.name_pattern:
        pattern = args.name_pattern.replace("*", ".*")
        runs = api.runs(
            args.project,
            filters={"display_name": {"$regex": pattern}},
            order="-created_at",
        )
        for run in runs:
            if run.id not in run_ids:
                run_ids.append(run.id)
        if not run_ids:
            print(f"No runs found matching pattern: {args.name_pattern}")
            sys.exit(1)
        print(f"Found {len(run_ids)} runs matching '{args.name_pattern}'")

    if len(run_ids) < 1:
        parser.error("Need at least 1 run ID")

    # Fetch data for all runs
    run_metas = []
    train_dfs = []
    system_dfs = []
    all_stats = []

    for run_id in run_ids:
        print(f"Fetching run {run_id}...")
        meta, train_df, system_df = fetch_run_data(api, run_id, project=args.project)
        run_metas.append(meta)
        train_dfs.append(train_df)
        system_dfs.append(system_df)

        # Compute stats
        stats = []
        for col in TRAINING_METRICS + DIAGNOSTIC_METRICS:
            if col in train_df.columns:
                stats.append(compute_stats(train_df[col], col))
        for col in SYSTEM_METRICS:
            if col in system_df.columns:
                stats.append(compute_stats(system_df[col], col))
        all_stats.append(stats)

    # Print run info
    print("\n--- Run Info ---")
    for meta in run_metas:
        print(
            f"  {meta['run_id']}: {meta['name']} | {meta['cluster']} | "
            f"{meta['hostname']} | {meta['gpu_name']} | world_size={meta['world_size']} | {meta['state']}"
        )

    # Print comparison table
    print_comparison_table(all_stats, run_metas)

    # Generate plots if requested
    if args.plot:
        plot_timeseries(train_dfs, system_dfs, run_metas, output_path=args.output)


if __name__ == "__main__":
    main()
