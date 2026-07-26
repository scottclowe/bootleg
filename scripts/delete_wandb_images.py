#!/usr/bin/env python3
"""Delete media images from wandb runs to free up storage.

Targets all media/images/ files (logged prediction visualizations, masks, etc.)
while preserving run history (config, summary, output logs, metadata).

Uses direct GraphQL queries for fast file listing and bulk deletion.

Storage is reported in decimal GB (1e9 bytes) to match the wandb storage
dashboard, which quotes the quota that way. Do not compare these numbers with
`du -h` output, which is binary GiB and reads ~7% smaller.

Where the bytes live, per --group (measured 2026-07-26 from the server-side
storage tree; every family is ~100% media, and the named groups between them
leave only 0.05 GB unaccounted for):

    pretrain       1461 runs   166 GB   <- of which in1k1pc_* is 8 runs / 89 GB
    semseg          778 runs    86 GB
    vtab            785 runs    63 GB
    finetune        323 runs    13 GB
    probe          1467 runs     8 GB
    all            6377 runs   335 GB

Reclaim is extremely concentrated: two in1k1pc pretraining runs alone hold
74 GB, more than the whole probe family. So the default is to process the
biggest runs first and stop once --target-gb has been freed; on the numbers
above, "--group pretrain --target-gb 144" finishes after ~98 runs.

Usage:
    # Dry run (default) -- shows what would be deleted:
    python scripts/delete_wandb_images.py

    # See where all the storage is, then exit:
    python scripts/delete_wandb_images.py --group all --report-only

    # Delete media from pretraining runs (includes the 1%-subset runs):
    python scripts/delete_wandb_images.py --delete --group pretrain

    # Free a specific amount, largest runs first, across every family:
    python scripts/delete_wandb_images.py --delete --group all --target-gb 150

    # Actually delete from all sem-seg runs (ft + probe):
    python scripts/delete_wandb_images.py --delete --group semseg

    # Delete from a specific run:
    python scripts/delete_wandb_images.py --delete --run-ids killarney.1919542

    # Custom run filter (regex on display_name):
    python scripts/delete_wandb_images.py --delete --run-filter "^sem-seg-ft"

    # Custom patterns:
    python scripts/delete_wandb_images.py --delete --patterns "media/images/SemSegFinetune/"

    # Skip already-processed runs (resume after interruption):
    python scripts/delete_wandb_images.py --delete --skip 39

NOTE: deleting server-side does not touch the local offline run directories.
Re-syncing one re-uploads its media, so also run, on each cluster:
    find checkpoints*/ -path '*/wandb/run-*/files/media/images/*.png' -delete
"""

import argparse
import re
import sys
import time

import wandb
from wandb_gql import gql

ENTITY = "scottclowe"
PROJECT = "bootleg"

# Delete all logged images and masks
DEFAULT_PATTERNS = [
    "media/images/",
]

# Named run families, as regexes on display_name. Eval runs are named
# "{eval_tag}__{pretrain_id}", so anchoring on ^ keeps a pretrain pattern like
# "in1k" from also matching the eval runs that mention it after the "__".
RUN_GROUPS = {
    # Pretraining. "in1k" deliberately also matches "in1k1pc" (the 1%-subset
    # runs), which are individually the largest runs in the project.
    "pretrain": r"^(in1k|inst|galileo|killarney|test|vit[a-z]*\d*16)",
    "semseg": r"^(sem-seg-(ft|probe)|semseg_)",
    "probe": r"^probe-",
    "vtab": r"^vtab",
    "finetune": r"^(finetune|lora)",
    "all": r"",
}

# Both sem-seg finetune and probe runs have large media files
DEFAULT_RUN_FILTER = RUN_GROUPS["semseg"]

DELETE_BATCH_SIZE = 500  # Max file IDs per GraphQL delete call
RUN_PAGE_SIZE = 1000  # Runs per page when building the inventory

GB = 1e9  # decimal, to match the wandb storage dashboard
MB = 1e6

FILES_QUERY = gql(
    """
    query RunFiles($project: String!, $entity: String!, $runName: String!, $fileCursor: String, $fileLimit: Int!) {
        project(name: $project, entityName: $entity) {
            run(name: $runName) {
                files(first: $fileLimit, after: $fileCursor) {
                    edges {
                        node {
                            id
                            name
                            sizeBytes
                        }
                    }
                    pageInfo {
                        hasNextPage
                        endCursor
                    }
                }
            }
        }
    }
    """
)

# Lean id + display_name listing. Deliberately avoids wandb.Api().runs(), which
# materializes a full Run object (config + summary) per run and needs GBs of RAM
# across this project's ~6.5k runs.
RUNS_QUERY = gql(
    """
    query ProjectRuns($project: String!, $entity: String!, $cursor: String, $limit: Int!) {
        project(name: $project, entityName: $entity) {
            runs(first: $limit, after: $cursor) {
                edges {
                    node {
                        name
                        displayName
                    }
                }
                pageInfo {
                    hasNextPage
                    endCursor
                }
            }
        }
    }
    """
)

# Server-side per-run storage totals, so we can order largest-first without
# listing every file up front. Node "name" here is the run ID.
STORAGE_QUERY = gql(
    """
    query EntityStorage($entity: String!, $cursor: String, $limit: Int!) {
        entity(name: $entity) {
            storageBytes
            storageTree {
                projects(first: 100) {
                    edges {
                        node {
                            name
                            size
                            runs(first: $limit, after: $cursor) {
                                edges {
                                    node {
                                        name
                                        size
                                    }
                                }
                                pageInfo {
                                    hasNextPage
                                    endCursor
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    """
)

DELETE_MUTATION = gql(
    """
    mutation deleteFiles($files: [ID!]!) {
        deleteFiles(input: {
            files: $files
        }) {
            success
        }
    }
    """
)


def fetch_run_inventory(client, run_filter):
    """Return [(run_id, display_name)] for runs whose display_name matches run_filter."""
    pattern = re.compile(run_filter) if run_filter else None
    inventory = []
    cursor = None

    while True:
        result = client.execute(
            RUNS_QUERY,
            variable_values={
                "project": PROJECT,
                "entity": ENTITY,
                "cursor": cursor,
                "limit": RUN_PAGE_SIZE,
            },
        )
        runs_data = result["project"]["runs"]
        for edge in runs_data["edges"]:
            node = edge["node"]
            name = node["displayName"] or ""
            if pattern is None or pattern.search(name):
                inventory.append((node["name"], name))

        if not runs_data["pageInfo"]["hasNextPage"]:
            break
        cursor = runs_data["pageInfo"]["endCursor"]

    return inventory


def fetch_size_index(client):
    """Return ({run_id: total_bytes}, entity_bytes) from the server-side storage tree.

    Sizes are total run storage, not media-only. For this project the two are
    within a fraction of a percent (every family is ~100% media), so it is a
    sound basis for ordering and for --min-run-mb. Bytes actually freed are
    still measured exactly from the file listing.

    The storage tree is a periodically-recomputed snapshot and lags recent
    deletions (entity.storageBytes updates first), so treat these sizes as a
    ranking hint rather than a live figure.
    """
    sizes = {}
    entity_bytes = 0
    cursor = None

    while True:
        result = client.execute(
            STORAGE_QUERY,
            variable_values={"entity": ENTITY, "cursor": cursor, "limit": RUN_PAGE_SIZE},
        )
        entity = result["entity"]
        entity_bytes = entity["storageBytes"] or 0
        projects = entity["storageTree"]["projects"]["edges"]
        node = next((p["node"] for p in projects if p["node"]["name"] == PROJECT), None)
        if node is None:
            break

        for edge in node["runs"]["edges"]:
            sizes[edge["node"]["name"]] = edge["node"]["size"] or 0

        page_info = node["runs"]["pageInfo"]
        if not page_info["hasNextPage"]:
            break
        cursor = page_info["endCursor"]

    return sizes, entity_bytes


def list_matching_files(client, run_name, patterns):
    """List files matching patterns using direct GraphQL. Returns (file_ids, total_bytes).

    Returns bare ID strings rather than tuples: a single pretraining run can hold
    60k media files, and the per-tuple overhead is the bulk of this function's
    memory footprint.
    """
    file_ids = []
    total_bytes = 0
    cursor = None

    while True:
        result = client.execute(
            FILES_QUERY,
            variable_values={
                "project": PROJECT,
                "entity": ENTITY,
                "runName": run_name,
                "fileLimit": 10000,
                "fileCursor": cursor,
            },
        )
        files_data = result["project"]["run"]["files"]
        for edge in files_data["edges"]:
            node = edge["node"]
            if any(p in node["name"] for p in patterns):
                file_ids.append(node["id"])
                total_bytes += node["sizeBytes"] or 0

        if not files_data["pageInfo"]["hasNextPage"]:
            break
        cursor = files_data["pageInfo"]["endCursor"]

    return file_ids, total_bytes


def bulk_delete_files(client, file_ids):
    """Delete files in bulk. Returns (n_deleted, n_errors)."""
    n_deleted = 0
    n_errors = 0

    for i in range(0, len(file_ids), DELETE_BATCH_SIZE):
        batch = file_ids[i : i + DELETE_BATCH_SIZE]
        try:
            client.execute(DELETE_MUTATION, variable_values={"files": batch})
            n_deleted += len(batch)
        except Exception as e:
            print(f"    ERROR in batch {i // DELETE_BATCH_SIZE}: {e}", file=sys.stderr)
            n_errors += len(batch)

    return n_deleted, n_errors


def process_run(client, run_name, patterns, dry_run=True):
    """List and delete matching files from a run. Returns (n_files, n_errors, bytes)."""
    file_ids, total_bytes = list_matching_files(client, run_name, patterns)
    if not file_ids:
        return 0, 0, 0

    if dry_run:
        return len(file_ids), 0, total_bytes

    n_deleted, n_errors = bulk_delete_files(client, file_ids)
    return n_deleted, n_errors, total_bytes


def report_families(sizes, inventory):
    """Print storage by run-name family (leading token) for the matched runs."""
    totals = {}
    counts = {}
    for run_id, name in inventory:
        family = re.split(r"[_-]", name)[0] if name else "<unnamed>"
        totals[family] = totals.get(family, 0) + sizes.get(run_id, 0)
        counts[family] = counts.get(family, 0) + 1

    print("Storage by run-name family (leading token):")
    for family, total in sorted(totals.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  {total / GB:8.2f} GB  {counts[family]:>5} runs  {family}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Delete media images from wandb runs.")
    parser.add_argument("--delete", action="store_true", help="Actually delete files (default is dry run)")
    parser.add_argument(
        "--patterns",
        nargs="+",
        default=DEFAULT_PATTERNS,
        help="File path patterns to match for deletion",
    )
    parser.add_argument("--run-ids", nargs="+", default=None, help="Specific run IDs to process")
    parser.add_argument(
        "--group",
        choices=sorted(RUN_GROUPS),
        default=None,
        help="Named run family to target (mutually exclusive with --run-filter)",
    )
    parser.add_argument("--run-filter", default=None, help="Regex filter on run display_name")
    parser.add_argument("--skip", type=int, default=0, help="Skip first N runs (resume after interruption)")
    parser.add_argument(
        "--target-gb",
        type=float,
        default=None,
        help="Stop once this many GB have been freed (decimal GB, as the wandb dashboard reports)",
    )
    parser.add_argument(
        "--min-run-mb",
        type=float,
        default=0.0,
        help="Skip runs whose total storage is below this (needs the size index)",
    )
    parser.add_argument(
        "--order",
        choices=["size", "api"],
        default="size",
        help="Process largest runs first (default) or in wandb API order",
    )
    parser.add_argument("--no-size-index", action="store_true", help="Skip the storage-tree query")
    parser.add_argument("--report-only", action="store_true", help="Show the storage breakdown and exit")
    args = parser.parse_args()

    if args.group and args.run_filter:
        parser.error("--group and --run-filter are mutually exclusive")
    if args.group:
        run_filter = RUN_GROUPS[args.group]
    elif args.run_filter is not None:
        run_filter = args.run_filter
    else:
        run_filter = DEFAULT_RUN_FILTER

    dry_run = not args.delete

    if args.report_only:
        print("=== REPORT ONLY (no deletion) ===\n")
    elif dry_run:
        print("=== DRY RUN (use --delete to actually delete) ===\n")
    else:
        print("=== DELETING FILES ===\n")

    print(f"Patterns: {args.patterns}")
    print(f"Run filter: {run_filter!r}" + (f"  (--group {args.group})" if args.group else ""))
    print()

    api = wandb.Api()
    client = api.client

    # Per-run sizes, used for ordering, --min-run-mb and the up-front plan.
    sizes = {}
    entity_bytes = 0
    want_sizes = not args.no_size_index and (
        args.order == "size" or args.min_run_mb > 0 or args.target_gb or args.report_only
    )
    if want_sizes:
        print("Fetching storage tree...")
        try:
            sizes, entity_bytes = fetch_size_index(client)
            print(f"  {len(sizes)} runs indexed; entity total {entity_bytes / GB:.1f} GB")
        except Exception as e:
            print(f"  WARNING: storage tree query failed ({e}); falling back to API order", file=sys.stderr)
            sizes = {}
        print()

    # Collect run IDs
    if args.run_ids:
        inventory = [(rid, rid) for rid in args.run_ids]
    else:
        print(f"Fetching runs matching filter: {run_filter!r}")
        inventory = fetch_run_inventory(client, run_filter)
        print(f"Found {len(inventory)} runs")
        if sizes:
            matched = sum(sizes.get(rid, 0) for rid, _ in inventory)
            print(f"  holding {matched / GB:.1f} GB of run storage")
        print()

    if sizes and not args.run_ids:
        report_families(sizes, inventory)

    if args.report_only:
        return

    if sizes and args.min_run_mb > 0:
        before = len(inventory)
        inventory = [(rid, nm) for rid, nm in inventory if sizes.get(rid, 0) >= args.min_run_mb * MB]
        print(f"Dropped {before - len(inventory)} runs below {args.min_run_mb:.0f} MB")

    if sizes and args.order == "size":
        inventory.sort(key=lambda item: -sizes.get(item[0], 0))
        print("Ordering: largest runs first")

    if args.target_gb:
        print(f"Target: stop after freeing {args.target_gb:.1f} GB")
        if sizes:
            running = 0
            n_needed = 0
            for rid, _ in inventory:
                if running >= args.target_gb * GB:
                    break
                running += sizes.get(rid, 0)
                n_needed += 1
            if running >= args.target_gb * GB:
                print(f"  reachable after ~{n_needed} of {len(inventory)} runs")
            else:
                print(
                    f"  WARNING: matched runs hold only {running / GB:.1f} GB, "
                    f"short of the {args.target_gb:.1f} GB target"
                )

    if args.skip > 0:
        print(f"Skipping first {args.skip} runs")
        inventory = inventory[args.skip :]

    print(f"\nProcessing {len(inventory)} runs\n")

    total_files = 0
    total_bytes = 0
    total_errors = 0
    n_skipped = 0
    n_processed_runs = 0
    stopped_early = False
    t_start = time.time()

    for i, (run_id, display_name) in enumerate(inventory):
        if args.target_gb and total_bytes >= args.target_gb * GB:
            print(f"\nTarget of {args.target_gb:.1f} GB reached; stopping after {i} runs")
            stopped_early = True
            break

        n_files, n_errors, n_bytes = process_run(client, run_id, args.patterns, dry_run=dry_run)
        total_files += n_files
        total_bytes += n_bytes
        total_errors += n_errors
        n_processed_runs += 1

        elapsed = time.time() - t_start
        label = display_name if display_name != run_id else run_id

        if n_files == 0:
            n_skipped += 1
            print(f"  [{i + 1}/{len(inventory)}] {label}: no matching files (skipped)", flush=True)
        else:
            action = "would delete" if dry_run else "deleted"
            err_str = f" ({n_errors} errors)" if n_errors else ""
            print(
                f"  [{i + 1}/{len(inventory)}] {label}: {action} {n_files} files ({n_bytes / MB:.1f} MB){err_str}"
                f"  [cumulative: {total_bytes / GB:.1f} GB, elapsed: {elapsed:.0f}s]",
                flush=True,
            )

    elapsed = time.time() - t_start
    print()
    action = "Would delete" if dry_run else "Deleted"
    n_with_files = n_processed_runs - n_skipped
    print(
        f"{action} {total_files} files across {n_with_files} runs "
        f"({total_bytes / MB:.0f} MB / {total_bytes / GB:.1f} GB)"
    )
    print(f"  Elapsed: {elapsed:.0f}s ({elapsed / 60:.1f} min)")
    if n_with_files > 0:
        print(f"  (~{total_bytes / MB / n_with_files:.0f} MB/run average)")
    if n_skipped > 0:
        print(f"  ({n_skipped} runs had no matching files)")
    if stopped_early:
        print(f"  (stopped early at --target-gb; {len(inventory) - n_processed_runs} runs left unprocessed)")
    if entity_bytes and not dry_run:
        print(f"  Entity storage was {entity_bytes / GB:.1f} GB; expect ~{(entity_bytes - total_bytes) / GB:.1f} GB")
    if total_errors > 0:
        print(f"  WARNING: {total_errors} file deletion errors")


if __name__ == "__main__":
    main()
