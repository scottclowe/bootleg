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
#
# Can also be run via cron on a personal machine:
#   */30 * * * * ssh narval.alliancecan.ca "cd /path/to/project && bash scripts/wandb_sync.sh" >> ~/wandb_sync.log 2>&1

set -euo pipefail

RETRY_FAILED="${WANDB_SYNC_RETRY:-0}"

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

# Sync each offline run
SYNCED=0
SKIPPED=0
FAILED=0
for run_dir in "${OFFLINE_DIRS[@]}"; do
    # Skip already-synced runs (wandb creates a .synced marker file),
    # unless the .wandb log has been modified since the last sync
    # (i.e. the job was still running when we last synced).
    needs_sync=0
    if ls "$run_dir"/*.wandb.synced 1>/dev/null 2>&1; then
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
            SKIPPED=$((SKIPPED + 1))
            continue
        fi
    fi

    # Skip previously failed syncs (corrupt .wandb files) unless retrying
    if [ "$RETRY_FAILED" != "1" ] && [ -f "$run_dir/.sync-failed" ]; then
        SKIPPED=$((SKIPPED + 1))
        continue
    fi

    echo "Syncing: $run_dir"

    # Capture both stdout and stderr so we can detect thread exceptions
    # (wandb returns exit 0 even when sync fails due to AssertionError
    # in a background thread)
    sync_output=$(wandb sync "$run_dir" 2>&1) || true
    echo "$sync_output"

    if echo "$sync_output" | grep -q "AssertionError\|AssertionError\|assert record_type"; then
        echo "  FAILED (corrupt .wandb log): $run_dir"
        # Mark as failed to skip on future runs
        echo "wandb sync failed: corrupt .wandb protobuf record (AssertionError)" > "$run_dir/.sync-failed"
        FAILED=$((FAILED + 1))
    elif echo "$sync_output" | grep -q "Exception in thread\|Traceback"; then
        echo "  FAILED (exception during sync): $run_dir"
        echo "wandb sync failed: exception during sync" > "$run_dir/.sync-failed"
        FAILED=$((FAILED + 1))
    else
        SYNCED=$((SYNCED + 1))
    fi
done

echo "Done. Synced: $SYNCED, Skipped: $SKIPPED, Failed: $FAILED"
if [ $FAILED -gt 0 ]; then
    echo "Note: Failed syncs are marked with .sync-failed and will be skipped"
    echo "on future runs. Set WANDB_SYNC_RETRY=1 to retry them."
fi
