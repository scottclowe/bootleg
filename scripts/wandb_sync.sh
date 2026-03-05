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
#   WANDB_SYNC_RESYNC=1 - Re-sync all segments from scratch, ignoring .synced
#                          markers. Use to repair runs that were previously
#                          synced incorrectly (e.g. without --append).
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
}

for run_id in "${RUN_IDS[@]}"; do
    # Get pending directories and sort lexicographically (timestamp ensures chronological)
    IFS=$'\n' read -r -d '' -a sorted_dirs < <(
        echo "${PENDING_BY_RUN[$run_id]}" | tr ' ' '\n' | sed '/^$/d' | sort && printf '\0'
    )

    # Determine whether it's safe to do a clean (non-append) first sync.
    # If all segments for this run are pending (none previously synced),
    # we have the complete run locally and can safely overwrite whatever
    # may be on the server. If some segments were already synced and
    # skipped, the server has data we must preserve, so use --append
    # for everything.
    # In resync mode, all segments are forced to pending, so the first
    # always gets a clean sync.
    total=${TOTAL_BY_RUN[$run_id]:-0}
    pending=${PENDING_CT[$run_id]:-0}
    have_all_segments=$(( total == pending ))

    first=1
    for dir in "${sorted_dirs[@]}"; do
        if [ "$first" -eq 1 ] && [ "$have_all_segments" -eq 1 ]; then
            sync_one_dir "$dir"
            first=0
        else
            sync_one_dir "$dir" "--append"
            first=0
        fi
        if [ "$SYNC_RESULT" = "ok" ]; then
            SYNCED=$((SYNCED + 1))
        else
            FAILED=$((FAILED + 1))
        fi
    done
done

echo "Done. Synced: $SYNCED, Skipped: $SKIPPED, Failed: $FAILED"
if [ $FAILED -gt 0 ]; then
    echo "Note: Failed syncs are marked with .sync-failed and will be skipped"
    echo "on future runs. Set WANDB_SYNC_RETRY=1 to retry them."
fi
