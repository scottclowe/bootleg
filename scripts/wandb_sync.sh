#!/bin/bash
# Sync all offline wandb runs to the wandb server.
#
# Run from a login node (which has internet access) on clusters where
# compute nodes are offline (e.g. Narval, Rorqual).
#
# Usage:
#   bash scripts/wandb_sync.sh [ROOT_DIR...]
#
# If no ROOT_DIR is given, searches common checkpoint directories under
# the current working directory.
#
# Options (via environment variables):
#   WANDB_SYNC_RETRY=1  - Retry previously failed syncs (skipped by default)
#   WANDB_SYNC_RESYNC=1 - Re-sync all segments, ignoring .synced markers.
#                          Use to repair runs that were previously synced
#                          incorrectly (e.g. without --append).
#
# Handles resumed runs correctly: when a SLURM job is preempted and resumed,
# wandb creates multiple offline-run-* directories sharing the same run ID.
# This script groups them by run ID, sorts chronologically, and uses
# `wandb sync --append` so data is appended rather than overwriting earlier
# segments. --append uses resume="allow" internally, which safely creates the
# run if it doesn't exist yet or appends to it if it does.
#
# Can also be run via cron on a personal machine:
#   */30 * * * * ssh narval.alliancecan.ca "cd /path/to/project && bash scripts/wandb_sync.sh" >> ~/wandb_sync.log 2>&1

set -euo pipefail

RETRY_FAILED="${WANDB_SYNC_RETRY:-0}"
RESYNC_ALL="${WANDB_SYNC_RESYNC:-0}"

# Directories to search for offline wandb runs
if [ $# -gt 0 ]; then
    SEARCH_DIRS=("$@")
else
    # Default: search common checkpoint root patterns relative to CWD
    SEARCH_DIRS=()
    for pattern in checkpoints* mae data2vec dinov2 franca capi timm torchvision; do
        for d in $pattern; do
            [ -d "$d" ] && SEARCH_DIRS+=("$d")
        done
    done
    if [ ${#SEARCH_DIRS[@]} -eq 0 ]; then
        echo "No checkpoint directories found. Pass directories as arguments."
        echo "Usage: $0 [ROOT_DIR...]"
        exit 1
    fi
fi

echo "Searching for offline wandb runs in: ${SEARCH_DIRS[*]}"

# Find all offline run directories
OFFLINE_DIRS=()
for root in "${SEARCH_DIRS[@]}"; do
    while IFS= read -r -d '' dir; do
        OFFLINE_DIRS+=("$dir")
    done < <(find "$root" -type d -name 'offline-run-*' -print0 2>/dev/null)
done

if [ ${#OFFLINE_DIRS[@]} -eq 0 ]; then
    echo "No offline wandb runs found."
    exit 0
fi

echo "Found ${#OFFLINE_DIRS[@]} offline run(s) to check."

# Classify each directory: needs_sync, already_synced, or skip (failed)
# and group by run ID.
#
# Directory name format: offline-run-YYYYMMDD_HHMMSS-{RUN_ID}
# The run ID is the portion after the last hyphen.

# Associative arrays keyed by run_id
declare -A PENDING_BY_RUN  # space-separated list of directories needing sync
declare -A ALL_DIRS_BY_RUN # space-separated list of ALL directories (for summary repair)
declare -A TOTAL_BY_RUN    # count of all directories found (pending + synced)
declare -A PENDING_CT      # count of pending directories

SKIPPED=0

for run_dir in "${OFFLINE_DIRS[@]}"; do
    # Extract run ID from directory basename
    basename=$(basename "$run_dir")
    # Format: offline-run-YYYYMMDD_HHMMSS-RUN_ID
    run_id="${basename##*-}"

    # Skip previously failed syncs unless retrying
    if [ "$RETRY_FAILED" != "1" ] && [ -f "$run_dir/.sync-failed" ]; then
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    # Check sync status: already synced (valid marker) or needs sync
    needs_sync=0
    is_synced=0
    if ls "$run_dir"/*.wandb.synced 1>/dev/null 2>&1; then
        if [ "$RESYNC_ALL" = "1" ]; then
            # Force re-sync: remove .synced markers
            rm "$run_dir"/*.wandb.synced
            needs_sync=1
        else
            # Has .synced marker — check if stale
            for synced_file in "$run_dir"/*.wandb.synced; do
                wandb_file="${synced_file%.synced}"
                if [ -f "$wandb_file" ] && [ "$wandb_file" -nt "$synced_file" ]; then
                    needs_sync=1
                    # Remove stale .synced marker so wandb will re-sync
                    rm "$synced_file"
                    break
                fi
            done
            if [ "$needs_sync" -eq 0 ]; then
                is_synced=1
            fi
        fi
    else
        needs_sync=1
    fi

    TOTAL_BY_RUN["$run_id"]=$(( ${TOTAL_BY_RUN[$run_id]:-0} + 1 ))
    ALL_DIRS_BY_RUN["$run_id"]="${ALL_DIRS_BY_RUN[$run_id]:-} $run_dir"
    if [ "$is_synced" -eq 1 ]; then
        SKIPPED=$((SKIPPED + 1))
    elif [ "$needs_sync" -eq 1 ]; then
        PENDING_BY_RUN["$run_id"]="${PENDING_BY_RUN[$run_id]:-} $run_dir"
        PENDING_CT["$run_id"]=$(( ${PENDING_CT[$run_id]:-0} + 1 ))
    else
        SKIPPED=$((SKIPPED + 1))
    fi
done

# Collect all unique run IDs that have pending directories
RUN_IDS=("${!PENDING_BY_RUN[@]}")

if [ ${#RUN_IDS[@]} -eq 0 ]; then
    echo "No runs need syncing."
    echo "Done. Synced: 0, Skipped: $SKIPPED, Failed: 0"
    exit 0
fi

# Sync each run's pending directories in chronological order
SYNCED=0
FAILED=0

# repair_summary RUN_ID DIR [DIR ...]
# After syncing multiple segments, the wandb run summary may be stale
# because later segments can overwrite summary values from earlier
# (higher-epoch) segments, and `wandb sync --append` does not update
# the summary. This function reads ALL local binary logs for a run,
# finds the maximum-epoch epochwise record, and updates the wandb
# server summary if it's behind.
repair_summary() {
    local run_id="$1"
    shift
    local dirs=("$@")

    python3 - "$run_id" "${dirs[@]}" << 'PYEOF'
import sys, os, glob, json

run_id = sys.argv[1]
offline_dirs = sys.argv[2:]

from wandb.sdk.internal import datastore
from wandb.proto import wandb_internal_pb2


def get_nested_key(item):
    if item.nested_key:
        return "/".join(item.nested_key)
    return item.key


# Extract entity/project from the first segment's run record
entity, project = "", ""
for odir in offline_dirs:
    for wf in sorted(glob.glob(os.path.join(odir, "*.wandb"))):
        if wf.endswith(".synced"):
            continue
        ds = datastore.DataStore()
        try:
            ds.open_for_scan(wf)
        except Exception:
            continue
        while True:
            data = ds.scan_data()
            if data is None:
                break
            pb = wandb_internal_pb2.Record()
            pb.ParseFromString(data)
            if pb.WhichOneof("record_type") == "run":
                entity = pb.run.entity
                project = pb.run.project
                break
        if project:
            break
    if project:
        break

if not project:
    print(f"  Summary repair: could not find project for {run_id}")
    sys.exit(0)

# Find max-epoch epochwise record across all segments
max_epoch = None
max_epoch_items = {}

for odir in offline_dirs:
    for wf in sorted(glob.glob(os.path.join(odir, "*.wandb"))):
        if wf.endswith(".synced"):
            continue
        ds = datastore.DataStore()
        try:
            ds.open_for_scan(wf)
        except Exception:
            continue
        while True:
            try:
                data = ds.scan_data()
            except Exception:
                break
            if data is None:
                break
            pb = wandb_internal_pb2.Record()
            try:
                pb.ParseFromString(data)
            except Exception:
                continue
            if pb.WhichOneof("record_type") == "history":
                items = {}
                for item in pb.history.item:
                    items[get_nested_key(item)] = item.value_json
                # Find epochwise epoch key (e.g. Probe/epochwise/epoch)
                ep_key = None
                for k in items:
                    if "/epochwise/" in k and k.endswith("/epoch"):
                        ep_key = k
                        break
                if ep_key is not None:
                    ep_val = json.loads(items[ep_key])
                    if max_epoch is None or ep_val > max_epoch:
                        max_epoch = ep_val
                        epochwise_prefix = ep_key.rsplit("/epoch", 1)[0]
                        max_epoch_items = {
                            k: json.loads(v) for k, v in items.items()
                            if k.startswith(epochwise_prefix + "/")
                        }

if max_epoch is None:
    sys.exit(0)

# Check if summary needs updating
import wandb

api = wandb.Api()
run_path = f"{project}/{run_id}" if not entity else f"{entity}/{project}/{run_id}"
try:
    run = api.run(run_path)
except wandb.errors.CommError:
    print(f"  Summary repair: run {run_path} not found on server")
    sys.exit(0)

# Find the epoch key in summary
server_epoch = None
for k in max_epoch_items:
    if k.endswith("/epoch"):
        server_epoch = run.summary.get(k)
        break

if server_epoch is not None and server_epoch >= max_epoch:
    sys.exit(0)

# Update
for k, v in max_epoch_items.items():
    run.summary[k] = v
run.summary.update()
print(f"  Summary repaired: epoch {server_epoch} -> {max_epoch} ({len(max_epoch_items)} keys)")
PYEOF
}

# has_exit_record DIR
# Returns 0 (true) if the segment's .wandb log contains an exit record,
# indicating the run finished cleanly in this segment. Uses wandb's
# --view mode to scan the binary protobuf log.
has_exit_record() {
    local dir="$1"
    wandb sync --view --no-mark-synced "$dir" 2>/dev/null | grep -q "^Record: exit"
}

# sync_one_dir DIR [--append]
# Syncs a single offline run directory and handles error detection.
# When called with --append, uses resume="allow" internally, which creates
# the run if it doesn't exist on the server yet, or appends to it if it does.
# Sets SYNC_RESULT to "ok" or "fail".
sync_one_dir() {
    local dir="$1"
    local append_flag="${2:-}"
    SYNC_RESULT="ok"

    echo "Syncing${append_flag:+ (append)}: $dir"

    # Capture both stdout and stderr so we can detect thread exceptions
    # (wandb returns exit 0 even when sync fails due to AssertionError
    # in a background thread)
    local sync_output
    sync_output=$(wandb sync $append_flag "$dir" 2>&1) || true
    echo "$sync_output"

    if echo "$sync_output" | grep -q "AssertionError\|assert record_type"; then
        echo "  FAILED (corrupt .wandb log): $dir"
        echo "wandb sync failed: corrupt .wandb protobuf record (AssertionError)" > "$dir/.sync-failed"
        SYNC_RESULT="fail"
    elif echo "$sync_output" | grep -q "Exception in thread\|Traceback"; then
        echo "  FAILED (exception during sync): $dir"
        echo "wandb sync failed: exception during sync" > "$dir/.sync-failed"
        SYNC_RESULT="fail"
    fi

    # wandb only creates .synced markers for segments that contain an exit
    # record (i.e. clean finishes). Segments from preempted SLURM jobs are
    # killed before wandb can write the exit record, so they never get
    # marked — causing the script to re-sync them on every invocation.
    # Create the marker ourselves after a successful sync.
    if [ "$SYNC_RESULT" = "ok" ] && ! ls "$dir"/*.wandb.synced 1>/dev/null 2>&1; then
        for wandb_file in "$dir"/*.wandb; do
            touch "${wandb_file}.synced"
        done
    fi
}

for run_id in "${RUN_IDS[@]}"; do
    # Get pending directories and sort lexicographically (timestamp ensures chronological)
    IFS=$'\n' read -r -d '' -a sorted_dirs < <(
        echo "${PENDING_BY_RUN[$run_id]}" | tr ' ' '\n' | sed '/^$/d' | sort && printf '\0'
    )

    # Determine whether it's safe to do a clean (non-append) first sync.
    # A clean sync is only safe when we're confident we have the complete
    # run locally and there's no server-side data to preserve. We check:
    #   1. All segments for this run ID are pending (none previously synced)
    #   2. The last segment contains an exit record (the run finished here)
    # If either condition fails, the server may have data we don't have
    # locally (e.g. run was migrated from an online to offline cluster,
    # or earlier segments were synced in a previous invocation), so we
    # must use --append to preserve it.
    total=${TOTAL_BY_RUN[$run_id]:-0}
    pending=${PENDING_CT[$run_id]:-0}
    all_segments_pending=$(( total == pending ))

    run_complete_locally=0
    if [ "$all_segments_pending" -eq 1 ]; then
        last_dir="${sorted_dirs[-1]}"
        if has_exit_record "$last_dir"; then
            run_complete_locally=1
            echo "Run $run_id: complete locally ($total segment(s) with exit record) — clean sync"
        else
            echo "Run $run_id: last segment has no exit record — using append mode"
        fi
    else
        echo "Run $run_id: $pending of $total segment(s) pending — using append mode"
    fi

    first=1
    for dir in "${sorted_dirs[@]}"; do
        if [ "$first" -eq 1 ] && [ "$run_complete_locally" -eq 1 ]; then
            sync_one_dir "$dir"
        else
            sync_one_dir "$dir" "--append"
        fi
        first=0
        if [ "$SYNC_RESULT" = "ok" ]; then
            SYNCED=$((SYNCED + 1))
        else
            FAILED=$((FAILED + 1))
        fi
    done

    # For multi-segment runs, the wandb summary may be stale because
    # later segments can overwrite earlier (correct) values, or
    # --append doesn't update the summary at all. Read all local
    # binary logs and repair the summary if it's behind.
    if [ "$total" -gt 1 ]; then
        IFS=$'\n' read -r -d '' -a all_dirs_sorted < <(
            echo "${ALL_DIRS_BY_RUN[$run_id]}" | tr ' ' '\n' | sed '/^$/d' | sort && printf '\0'
        )
        repair_summary "$run_id" "${all_dirs_sorted[@]}" || true
    fi
done

echo "Done. Synced: $SYNCED, Skipped: $SKIPPED, Failed: $FAILED"
if [ $FAILED -gt 0 ]; then
    echo "Note: Failed syncs are marked with .sync-failed and will be skipped"
    echo "on future runs. Set WANDB_SYNC_RETRY=1 to retry them."
fi
