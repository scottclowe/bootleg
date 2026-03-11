#!/bin/bash
# Resubmit failed SLURM jobs by their job IDs.
#
# Usage:
#   ./scripts/resubmit_jobs.sh [OPTIONS] JOB_ID [JOB_ID ...]
#
# Options:
#   -a, --account ACCOUNT   SLURM account (default: from existing script)
#   -t, --time TIME         Time limit in minutes or DD-HH:MM:SS (default: from existing script)
#   -d, --dir DIR           Slogs directory to search (default: auto-detect from all slogs*/)
#   -n, --dry-run           Print sbatch commands without executing
#
# Examples:
#   ./scripts/resubmit_jobs.sh 2319768 2319769 2319770
#   ./scripts/resubmit_jobs.sh -a aip-gwtaylor -t 360 2319768
#   ./scripts/resubmit_jobs.sh --dry-run 2319768

set -euo pipefail

ACCOUNT=""
TIME=""
SEARCH_DIR=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        -a|--account) ACCOUNT="$2"; shift 2 ;;
        -t|--time) TIME="$2"; shift 2 ;;
        -d|--dir) SEARCH_DIR="$2"; shift 2 ;;
        -n|--dry-run) DRY_RUN=true; shift ;;
        -h|--help)
            sed -n '2,/^$/s/^# //p' "$0"
            exit 0
            ;;
        -*) echo "Unknown option: $1" >&2; exit 1 ;;
        *) break ;;
    esac
done

if [[ $# -eq 0 ]]; then
    echo "Usage: $0 [OPTIONS] JOB_ID [JOB_ID ...]" >&2
    echo "Run '$0 --help' for more information." >&2
    exit 1
fi

# Find the submission script for a given job ID
find_submission_script() {
    local job_id="$1"
    local script=""
    if [[ -n "$SEARCH_DIR" ]]; then
        script=$(find "$SEARCH_DIR" -path "*/job_${job_id}/${job_id}_submission.sh" 2>/dev/null | head -1)
    else
        script=$(find slogs*/ -path "*/job_${job_id}/${job_id}_submission.sh" 2>/dev/null | head -1)
    fi
    echo "$script"
}

errors=0
for job_id in "$@"; do
    script=$(find_submission_script "$job_id")
    if [[ -z "$script" ]]; then
        echo "ERROR: No submission script found for job $job_id" >&2
        errors=$((errors + 1))
        continue
    fi

    old_job_dir=$(dirname "$script")
    slogs_dir=$(dirname "$old_job_dir")

    # Use CLI overrides, or fall back to values from the existing submission script
    job_account="$ACCOUNT"
    job_time="$TIME"
    if [[ -z "$job_account" ]]; then
        job_account=$(grep -oP '(?<=--account=)\S+' "$script" | head -1)
    fi
    if [[ -z "$job_time" ]]; then
        job_time=$(grep -oP '(?<=--time=)\S+' "$script" | head -1)
    fi

    cmd=(sbatch --parsable)
    [[ -n "$job_account" ]] && cmd+=(--account="$job_account")
    [[ -n "$job_time" ]] && cmd+=(--time="$job_time")
    cmd+=("$script")
    if $DRY_RUN; then
        echo "[dry-run] ${cmd[*]}"
        echo "[dry-run] copy pickle files from $old_job_dir -> $slogs_dir/job_<new_id>/"
    else
        echo "Resubmitting job $job_id: ${cmd[*]}"
        new_id=$("${cmd[@]}")
        echo "  Submitted as $new_id"
        # Copy submitit pickle files into the new job directory so submitit
        # can find them. SLURM creates job_<new_id>/ from the %j in #SBATCH
        # --output, so we can't symlink the whole directory.
        new_job_dir="$slogs_dir/job_$new_id"
        mkdir -p "$new_job_dir"
        cp "$old_job_dir"/*.pkl "$new_job_dir"/
        # Rename pickle files from old job ID to new job ID
        for f in "$new_job_dir"/${job_id}_*.pkl; do
            new_f="${f/${job_id}_/${new_id}_}"
            mv "$f" "$new_f"
        done
        echo "  Copied pickle files to $new_job_dir/"
    fi
done

if [[ $errors -gt 0 ]]; then
    echo "$errors job(s) could not be found." >&2
    exit 1
fi
