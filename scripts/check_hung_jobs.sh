#!/usr/bin/env bash
# check_hung_jobs.sh — Detect SLURM jobs that are RUNNING but appear hung.
#
# Checks for:
#   1. Tracebacks or fatal errors in the job's log file tail
#   2. Stale log files (no output for a long time)
#
# Usage:
#   bash scripts/check_hung_jobs.sh [--stale-minutes N] [--tail-lines N] [--log-dir DIR]
#
# Options:
#   --stale-minutes N   Flag jobs whose log hasn't been modified in N minutes (default: 30)
#   --tail-lines N      Number of lines from the end of the log to scan (default: 200)
#   --log-dir DIR       Extra directory to search for slogs*/job_* dirs (default: script's repo root)
#   --verbose           Print log excerpts for flagged jobs
#   --cancel            Prompt to cancel each hung job (interactive)

set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────────────────────
STALE_MINUTES=10
TAIL_LINES=200
VERBOSE=0
CANCEL=0
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
LOG_SEARCH_ROOTS=("$REPO_ROOT")

# ── Colours ───────────────────────────────────────────────────────────────────
if [[ -t 1 ]]; then
    RED='\033[0;31m'
    YELLOW='\033[0;33m'
    GREEN='\033[0;32m'
    CYAN='\033[0;36m'
    BOLD='\033[1m'
    RESET='\033[0m'
else
    RED='' YELLOW='' GREEN='' CYAN='' BOLD='' RESET=''
fi

# ── Parse arguments ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --stale-minutes) STALE_MINUTES="$2"; shift 2 ;;
        --tail-lines)    TAIL_LINES="$2"; shift 2 ;;
        --log-dir)       LOG_SEARCH_ROOTS+=("$2"); shift 2 ;;
        --verbose)       VERBOSE=1; shift ;;
        --cancel)        CANCEL=1; shift ;;
        -h|--help)
            sed -n '2,/^$/s/^# //p' "$0"
            exit 0
            ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# ── Error patterns ───────────────────────────────────────────────────────────
# These patterns in the tail of stdout or stderr indicate the job has hit a
# fatal error and is likely hung rather than doing useful work.
#
# We deliberately exclude common benign warnings (FutureWarning, UserWarning,
# DeprecationWarning, "slurmstepd: error: *** JOB ... CANCELLED") that appear
# in healthy jobs.

# Grep patterns for stdout (the main log stream in this codebase)
STDOUT_ERROR_PATTERNS=(
    'Traceback (most recent call last):'
    'assert not np.isnan(loss)'
    'AssertionError'
    'RuntimeError'
    'torch.cuda.OutOfMemoryError'
    'CUDA out of memory'
    'NCCL error'
    'NCCL WARN'
    'raise RuntimeError'
    'raise ValueError'
    'raise KeyError'
    'raise FileNotFoundError'
    'raise OSError'
    'raise TypeError'
    'raise NotImplementedError'
    'Segmentation fault'
    'Bus error'
    'Killed'
)

# Build a single grep -E pattern from the array
join_patterns() {
    local IFS='|'
    echo "$*"
}

STDOUT_PATTERN="$(join_patterns "${STDOUT_ERROR_PATTERNS[@]}")"

# ── Helper: find log files for a SLURM job ID ───────────────────────────────
find_log_files() {
    local job_id="$1"
    local stdout_log="" stderr_log=""

    # Strategy 1: scontrol show job (most reliable for running jobs)
    if command -v scontrol &>/dev/null; then
        local scontrol_out
        scontrol_out="$(scontrol show job "$job_id" 2>/dev/null)" || true
        stdout_log="$(echo "$scontrol_out" | grep -oP 'StdOut=\K\S+' | head -1)" || true
        stderr_log="$(echo "$scontrol_out" | grep -oP 'StdErr=\K\S+' | head -1)" || true
        # Resolve %j in the path (submitit uses job_%j)
        stdout_log="${stdout_log//%j/$job_id}"
        stderr_log="${stderr_log//%j/$job_id}"
    fi

    # Strategy 2: search slogs*/job_{id}/ directories
    if [[ -z "$stdout_log" || ! -f "$stdout_log" ]]; then
        for root in "${LOG_SEARCH_ROOTS[@]}"; do
            local candidate
            # submitit names: {job_id}_0_log.out / {job_id}_0_log.err
            for d in "$root"/slogs*/job_"$job_id"; do
                if [[ -d "$d" ]]; then
                    candidate="$d/${job_id}_0_log.out"
                    if [[ -f "$candidate" ]]; then
                        stdout_log="$candidate"
                        stderr_log="$d/${job_id}_0_log.err"
                        break 2
                    fi
                fi
            done
        done
    fi

    echo "$stdout_log"
    echo "$stderr_log"
}

# ── Helper: check file staleness ────────────────────────────────────────────
file_age_minutes() {
    # Returns age of file in minutes (integer)
    local file="$1"
    if [[ ! -f "$file" ]]; then
        echo "999999"
        return
    fi
    local now mtime
    now="$(date +%s)"
    mtime="$(stat -c %Y "$file" 2>/dev/null)" || mtime="$(stat -f %m "$file" 2>/dev/null)" || { echo "999999"; return; }
    echo $(( (now - mtime) / 60 ))
}

# ── Helper: format elapsed time ─────────────────────────────────────────────
format_minutes() {
    local m="$1"
    if (( m >= 1440 )); then
        echo "$((m / 1440))d $((m % 1440 / 60))h"
    elif (( m >= 60 )); then
        echo "$((m / 60))h $((m % 60))m"
    else
        echo "${m}m"
    fi
}

# ── Main ─────────────────────────────────────────────────────────────────────

if ! command -v squeue &>/dev/null; then
    echo "Error: squeue not found. Must be run on a SLURM cluster." >&2
    exit 1
fi

USER_NAME="${USER:-$(whoami)}"

# Get running jobs: job_id, job_name, elapsed time, nodes, nodelist
mapfile -t RUNNING_LINES < <(
    squeue -u "$USER_NAME" -t RUNNING -o "%i|%j|%M|%D|%R" --noheader 2>/dev/null
)

if [[ ${#RUNNING_LINES[@]} -eq 0 || -z "${RUNNING_LINES[0]}" ]]; then
    echo -e "${GREEN}No RUNNING jobs found for user ${USER_NAME}.${RESET}"
    exit 0
fi

echo -e "${BOLD}Checking ${#RUNNING_LINES[@]} running job(s) for user ${USER_NAME}...${RESET}"
echo -e "  Stale threshold: ${STALE_MINUTES} minutes"
echo -e "  Scanning last ${TAIL_LINES} lines of each log"
echo ""

HUNG_COUNT=0
OK_COUNT=0
UNKNOWN_COUNT=0

for line in "${RUNNING_LINES[@]}"; do
    [[ -z "$line" ]] && continue

    IFS='|' read -r JOB_ID JOB_NAME ELAPSED NODES NODELIST <<< "$line"

    # Find log files
    mapfile -t LOG_PATHS < <(find_log_files "$JOB_ID")
    STDOUT_LOG="${LOG_PATHS[0]:-}"
    STDERR_LOG="${LOG_PATHS[1]:-}"

    # Track issues found
    ISSUES=()

    # ── Check 1: Error patterns in stdout ────────────────────────────────
    HAS_ERROR=0
    ERROR_EXCERPT=""
    if [[ -n "$STDOUT_LOG" && -f "$STDOUT_LOG" ]]; then
        # Get the tail of the log
        LOG_TAIL="$(tail -n "$TAIL_LINES" "$STDOUT_LOG" 2>/dev/null)" || true

        if echo "$LOG_TAIL" | grep -qE "$STDOUT_PATTERN" 2>/dev/null; then
            HAS_ERROR=1
            # Extract the last traceback block (from last "Traceback" to end),
            # or fall back to matching lines
            if echo "$LOG_TAIL" | grep -q 'Traceback (most recent call last):'; then
                ERROR_EXCERPT="$(echo "$LOG_TAIL" | tac | sed '/^Traceback (most recent call last):/q' | tac | tail -20)"
            else
                ERROR_EXCERPT="$(echo "$LOG_TAIL" | grep -E "$STDOUT_PATTERN" | tail -5)"
            fi
        fi
    fi

    # ── Check 2: Error patterns in stderr ────────────────────────────────
    STDERR_ERROR=""
    if [[ -n "$STDERR_LOG" && -f "$STDERR_LOG" ]]; then
        STDERR_TAIL="$(tail -n "$TAIL_LINES" "$STDERR_LOG" 2>/dev/null)" || true
        # Look for fatal errors in stderr (exclude common benign warnings)
        STDERR_FATAL="$(echo "$STDERR_TAIL" | grep -iE 'Traceback|RuntimeError|CUDA out of memory|NCCL error|Segmentation fault|Bus error|core dumped|OSError|ConnectionAbortedError|ConnectionResetError|No space left' | grep -v 'FutureWarning\|UserWarning\|DeprecationWarning\|CANCELLED' | tail -5)" || true
        if [[ -n "$STDERR_FATAL" ]]; then
            HAS_ERROR=1
            # Get the last error block: from last "Traceback" to end of stderr tail
            STDERR_ERROR="$(echo "$STDERR_TAIL" | tac | sed '/^Traceback/q' | tac | tail -20)" || true
        fi
    fi

    # ── Check 3: Staleness ───────────────────────────────────────────────
    IS_STALE=0
    STALE_AGE=""
    if [[ -n "$STDOUT_LOG" && -f "$STDOUT_LOG" ]]; then
        AGE="$(file_age_minutes "$STDOUT_LOG")"
        if (( AGE >= STALE_MINUTES )); then
            IS_STALE=1
            STALE_AGE="$(format_minutes "$AGE")"
        fi
    fi

    # ── Check 4: Log file not found ──────────────────────────────────────
    NO_LOG=0
    if [[ -z "$STDOUT_LOG" || ! -f "$STDOUT_LOG" ]]; then
        NO_LOG=1
    fi

    # ── Classify the job ─────────────────────────────────────────────────
    if (( HAS_ERROR )); then
        ISSUES+=("ERROR in log")
    fi
    if (( IS_STALE )); then
        ISSUES+=("STALE log (${STALE_AGE} old)")
    fi
    if (( NO_LOG )); then
        ISSUES+=("log file not found")
    fi

    # ── Output ───────────────────────────────────────────────────────────
    if (( ${#ISSUES[@]} > 0 )); then
        if (( HAS_ERROR )); then
            echo -e "${RED}${BOLD}HUNG${RESET}  ${RED}Job ${JOB_ID}${RESET} (${JOB_NAME})"
            HUNG_COUNT=$((HUNG_COUNT + 1))
        elif (( IS_STALE && !NO_LOG )); then
            echo -e "${YELLOW}${BOLD}STALE${RESET} ${YELLOW}Job ${JOB_ID}${RESET} (${JOB_NAME})"
            HUNG_COUNT=$((HUNG_COUNT + 1))
        else
            echo -e "${YELLOW}${BOLD}UNKNOWN${RESET} ${YELLOW}Job ${JOB_ID}${RESET} (${JOB_NAME})"
            UNKNOWN_COUNT=$((UNKNOWN_COUNT + 1))
        fi

        echo "       Elapsed: ${ELAPSED}  Nodes: ${NODES}  NodeList: ${NODELIST}"

        for issue in "${ISSUES[@]}"; do
            echo -e "       ${RED}* ${issue}${RESET}"
        done

        if [[ -n "$STDOUT_LOG" ]]; then
            echo "       Log: ${STDOUT_LOG}"
        fi

        if (( VERBOSE )); then
            if [[ -n "$ERROR_EXCERPT" ]]; then
                echo ""
                echo "       --- stdout errors (last matches) ---"
                echo "$ERROR_EXCERPT" | sed 's/^/       | /'
            fi
            if [[ -n "$STDERR_ERROR" ]]; then
                echo ""
                echo "       --- stderr errors (last matches) ---"
                echo "$STDERR_ERROR" | sed 's/^/       | /'
            fi
            if (( IS_STALE )) && [[ -n "$STDOUT_LOG" && -f "$STDOUT_LOG" ]]; then
                echo ""
                echo "       --- last 5 lines of stdout ---"
                tail -5 "$STDOUT_LOG" 2>/dev/null | sed 's/^/       | /'
            fi
        fi

        if (( CANCEL && HAS_ERROR )); then
            echo ""
            read -rp "       Cancel job ${JOB_ID}? [y/N] " answer
            if [[ "$answer" =~ ^[Yy] ]]; then
                scancel "$JOB_ID"
                echo -e "       ${GREEN}Cancelled.${RESET}"
            fi
        fi

        echo ""
    else
        OK_COUNT=$((OK_COUNT + 1))
        if [[ -n "$STDOUT_LOG" && -f "$STDOUT_LOG" ]]; then
            AGE="$(file_age_minutes "$STDOUT_LOG")"
            echo -e "${GREEN}OK${RESET}    Job ${JOB_ID} (${JOB_NAME}) — log updated $(format_minutes "$AGE") ago"
        else
            echo -e "${GREEN}OK${RESET}    Job ${JOB_ID} (${JOB_NAME})"
        fi
    fi
done

# ── Summary ──────────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}Summary:${RESET}"
echo -e "  ${GREEN}OK:${RESET}      ${OK_COUNT}"
if (( HUNG_COUNT > 0 )); then
    echo -e "  ${RED}Hung:${RESET}    ${HUNG_COUNT}"
fi
if (( UNKNOWN_COUNT > 0 )); then
    echo -e "  ${YELLOW}Unknown:${RESET} ${UNKNOWN_COUNT}"
fi
echo "  Total:   ${#RUNNING_LINES[@]}"

if (( HUNG_COUNT > 0 )); then
    echo ""
    echo -e "${YELLOW}Tip: Run with --verbose to see error excerpts, or --cancel to interactively cancel hung jobs.${RESET}"
    exit 1
fi

exit 0
