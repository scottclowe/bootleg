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
# Can also be run via cron on a personal machine:
#   */30 * * * * ssh narval.alliancecan.ca "cd /path/to/project && bash scripts/wandb_sync.sh" >> ~/wandb_sync.log 2>&1

set -euo pipefail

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

echo "Found ${#OFFLINE_DIRS[@]} offline run(s) to sync."

# Sync each offline run
SYNCED=0
FAILED=0
for run_dir in "${OFFLINE_DIRS[@]}"; do
    echo "Syncing: $run_dir"
    if wandb sync "$run_dir" 2>&1; then
        SYNCED=$((SYNCED + 1))
    else
        echo "  FAILED to sync: $run_dir"
        FAILED=$((FAILED + 1))
    fi
done

echo "Done. Synced: $SYNCED, Failed: $FAILED"
