#!/usr/bin/env python3

r"""
SLURM Node Failure Tracker

Tracks node failures over time and manages exclusion lists for job requeuing.
Automatically expires old failures and resets on successful runs.
Uses TSV append-only logging for concurrent safety without file locking.
Sends email notifications on errors when a mail address is available.
"""

import collections
import csv
import logging
import os
import random
import re
import socket
import string
import subprocess
import time
import traceback
from contextlib import contextmanager
from datetime import datetime, timedelta
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def _get_slurm_tracker_dir() -> Path:
    """Return the base directory for SLURM tracker files.

    Uses ``SLURM_TRACKER_DIR`` env var if set, otherwise ``Path.home()``.
    """
    return Path(os.environ.get("SLURM_TRACKER_DIR") or Path.home())


_DEFAULT_STATE_FILE = _get_slurm_tracker_dir() / ".slurm_node_failures.tsv"
_TSV_COLUMNS = ["timestamp", "status", "node", "job_id", "error_type"]


def _parse_naive_timestamp(ts_str: str) -> datetime:
    """Parse an ISO timestamp string, stripping any timezone info.

    The TSV file may contain timezone-aware timestamps (e.g. from manual
    entries) or naive ones (from ``datetime.now().isoformat()``).  Since all
    comparisons use ``datetime.now()`` (naive local time), we strip tzinfo to
    avoid ``TypeError: can't compare offset-naive and offset-aware datetimes``.
    """
    dt = datetime.fromisoformat(ts_str)
    return dt.replace(tzinfo=None)


class NodeFailureTracker:
    """Track and manage SLURM node failures with automatic expiration and exponential backoff."""

    def __init__(
        self,
        state_file: Path = _DEFAULT_STATE_FILE,
        history_window_days: float = 30.0,
        max_exclude_nodes: int = 32,
        min_failure_count: int = 1,
        backoff_base_hours: float = 3.0,
        backoff_multiplier: float = 2.0,
        backoff_max_hours: float = 168.0,  # 1 week
        clear_failures_on_success: bool = False,
        exclude_mode: str = "since_success",
        auto_cleanup: bool = False,
    ):
        """
        Initialize the node failure tracker.

        Parameters
        ----------
        state_file : Path, default="~/.slurm_node_failures.tsv"
            Path to TSV file for persisting failure data.
        history_window_days : float, default=30.0
            Historical window for tracking total failures (for backoff).
        max_exclude_nodes : int, default=32
            Maximum number of nodes to exclude at once.
        min_failure_count : int, default=1
            Minimum failures needed before excluding a node.
        backoff_base_hours : float, default=3.0
            Base exclusion duration for first failure.
        backoff_multiplier : float, default=2.0
            Multiplier for exponential backoff (e.g., 2.0 = double each time).
        backoff_max_hours : float, default=168.0
            Maximum exclusion duration (cap for exponential growth).
        clear_failures_on_success : bool, default=False
            Whether to clear failures for successful nodes.
        exclude_mode : str, default="since_success"
            Either "time_window" (fixed time period) or "since_success"
            (since last success within max period).
        auto_cleanup : bool, default=True
            Whether to auto-purge old entries on record_failure().
        """
        self.state_file = Path(state_file)
        self.history_window_days = history_window_days
        self.max_exclude_nodes = max_exclude_nodes
        self.min_failure_count = min_failure_count
        self.backoff_base_hours = backoff_base_hours
        self.backoff_multiplier = backoff_multiplier
        self.backoff_max_hours = backoff_max_hours
        self.clear_failures_on_success = clear_failures_on_success
        self.exclude_mode = exclude_mode
        self.auto_cleanup = auto_cleanup

        if exclude_mode not in ("time_window", "since_success"):
            raise ValueError("exclude_mode must be either 'time_window' or 'since_success'")

    def _calculate_exclusion_duration(self, failure_count: int) -> float:
        """
        Calculate how long to exclude a node based on failure count.

        Uses exponential backoff: base * (multiplier ^ (count - 1))

        Examples (with base=3h, multiplier=2.0):
        - 1 failure: 3 hours
        - 2 failures: 6 hours
        - 3 failures: 12 hours
        - 4 failures: 24 hours
        - 5 failures: 48 hours
        - 6 failures: 96 hours (4 days)
        - 7+ failures: 168 hours (1 week, capped)

        Parameters
        ----------
        failure_count : int
            Number of failures in history window.

        Returns
        -------
        float
            Exclusion duration in hours.
        """
        if failure_count < 1:
            return 0.0

        duration = self.backoff_base_hours * (self.backoff_multiplier ** (failure_count - 1))
        return min(duration, self.backoff_max_hours)

    def get_current_nodes(self) -> List[str]:
        """
        Get list of nodes currently allocated to this job.

        Returns
        -------
        list of str
            Node names (e.g., ``['kn084', 'kn101']``).
        """
        nodes = []

        # Method 1: Parse SLURM_NODELIST
        nodelist = os.environ.get("SLURM_NODELIST", "")
        if nodelist:
            nodes = self._parse_slurm_nodelist(nodelist)

        # Method 2: Fallback to hostname
        if not nodes:
            try:
                hostname = socket.gethostname().split(".")[0]
                nodes = [hostname]
            except Exception as e:
                logger.warning(f"Could not determine hostname: {e}")

        # Method 3: Try SLURM_JOB_NODELIST
        if not nodes:
            job_nodelist = os.environ.get("SLURM_JOB_NODELIST", "")
            if job_nodelist:
                nodes = self._parse_slurm_nodelist(job_nodelist)

        return nodes

    def _parse_slurm_nodelist(self, nodelist: str) -> List[str]:
        """
        Parse SLURM nodelist format into individual node names.

        Handles formats like:
        - "kn084" -> ["kn084"]
        - "kn[084,101]" -> ["kn084", "kn101"]
        - "kn[084-086]" -> ["kn084", "kn085", "kn086"]
        - "kn[084-086,101]" -> ["kn084", "kn085", "kn086", "kn101"]
        - "kn084,kn101" -> ["kn084", "kn101"]
        - "kn[084-086],gn[001-003]" -> ["kn084", "kn085", "kn086", "gn001", "gn002", "gn003"]

        Parameters
        ----------
        nodelist : str
            SLURM nodelist string.

        Returns
        -------
        list of str
            Individual node names.
        """
        if not nodelist:
            return []

        # Split on commas that are outside brackets
        groups = []
        depth = 0
        current = []
        for ch in nodelist:
            if ch == "[":
                depth += 1
            elif ch == "]":
                depth -= 1
            elif ch == "," and depth == 0:
                groups.append("".join(current))
                current = []
                continue
            current.append(ch)
        groups.append("".join(current))

        nodes = []
        for group in groups:
            if "[" in group:
                match = re.match(r"(\w+)\[([^\]]+)\]", group)
                if match:
                    prefix = match.group(1)
                    node_spec = match.group(2)

                    for part in node_spec.split(","):
                        if "-" in part:
                            start, end = part.split("-")
                            width = len(start)
                            for i in range(int(start), int(end) + 1):
                                nodes.append(f"{prefix}{i:0{width}d}")
                        else:
                            nodes.append(f"{prefix}{part}")
            else:
                nodes.append(group)

        return nodes

    def record_failure(self, nodes: Optional[List[str]] = None, job_id=None, error_type="unknown") -> None:
        """
        Record a failure for the given nodes (or current nodes if none specified).

        Parameters
        ----------
        nodes : list of str, optional
            Node names that failed. Default: uses current job nodes.
        job_id : str, optional
            SLURM job ID. Default: auto-detects from SLURM_JOB_ID env var.
        error_type : str, default="unknown"
            Type of error (e.g., "RuntimeError"). If None, defaults to "unknown".
        """
        if nodes is None:
            nodes = self.get_current_nodes()

        if not nodes:
            logger.warning("No nodes to record failure for")
            return

        if job_id is None:
            job_id = os.environ.get("SLURM_JOB_ID", "unknown")
        job_id = str(job_id)

        if error_type is None:
            error_type = "unknown"
        error_type = str(error_type)

        logger.info(f"Recording failure for nodes: {nodes} (job_id={job_id}, error_type={error_type})")

        current_time = datetime.now()

        new_rows = []
        for node in nodes:
            new_rows.append(
                {
                    "timestamp": current_time.isoformat(),
                    "node": node,
                    "status": "failure",
                    "job_id": job_id,
                    "error_type": error_type,
                }
            )

        if self.auto_cleanup:
            # Load existing rows, purge old ones, append new, atomic rewrite
            existing_rows = self._load_rows()
            existing_rows = self._purge_old_rows(existing_rows, current_time)
            all_rows = existing_rows + new_rows
            self._save_rows(all_rows)
        else:
            # Append-only: no read needed, concurrent-write safe
            self._append_rows(new_rows)

    def record_success(self) -> None:
        """Record a successful run. Intentionally a no-op (success tracking is disabled)."""
        return

    def _get_node_failure_cutoff(self, current_time: datetime) -> datetime:
        """
        Get the cutoff time for counting failures for a node.

        Parameters
        ----------
        current_time : datetime
            Current time.

        Returns
        -------
        datetime
            The cutoff point.
        """
        return current_time - timedelta(days=self.history_window_days)

    def get_excluded_nodes(self) -> List[str]:
        """
        Get list of nodes that should be excluded based on recent failures with exponential backoff.

        Nodes are excluded for a duration that increases exponentially with failure count:
        - More failures = longer exclusion period
        - Recent failures within the exponentially-calculated period trigger exclusion

        Returns
        -------
        list of str
            Node names to exclude.
        """
        rows = self._load_rows()
        current_time = datetime.now()
        grouped = self._group_failures_by_node(rows)
        excluded, node_scores = self._get_excluded_nodes_from_grouped(grouped, current_time)

        # Log exclusion info
        for item in node_scores[: self.max_exclude_nodes]:
            logger.info(
                f"Excluding {item['node']}: {item['failure_count']} failures, "
                f"failed {item['time_since_failure']:.1f}h ago, "
                f"exclusion period: {item['exclusion_hours']:.1f}h, "
                f"remaining: {item['remaining_hours']:.1f}h"
            )

        if len(node_scores) > self.max_exclude_nodes:
            logger.warning(f"Would exclude {len(node_scores)} nodes but limiting to {self.max_exclude_nodes}")

        return excluded

    def get_exclude_param(self) -> Optional[str]:
        """
        Get comma-separated exclude parameter for SLURM.

        Returns
        -------
        str or None
            Comma-separated node list for --exclude parameter, or None if no exclusions.
        """
        excluded = self.get_excluded_nodes()
        if excluded:
            return ",".join(excluded)
        return None

    def get_statistics(self) -> Dict:
        """
        Get statistics about tracked nodes.

        Returns
        -------
        dict
            Statistics including total nodes tracked, backoff details, and excluded nodes.
        """
        rows = self._load_rows()
        current_time = datetime.now()
        grouped = self._group_failures_by_node(rows)

        total_nodes = len(grouped)
        nodes_in_backoff = 0
        total_failures = 0
        backoff_details = []

        node_cutoff = self._get_node_failure_cutoff(current_time)

        for node_name, failures in grouped.items():
            # Filter failures to cutoff
            historical_failures = [f for f in failures if f[0] > node_cutoff]

            if not historical_failures:
                continue

            failure_count = len(historical_failures)
            total_failures += failure_count

            # Check if in backoff period
            most_recent = max(historical_failures, key=lambda f: f[0])
            most_recent_time = most_recent[0]
            time_since = (current_time - most_recent_time).total_seconds() / 3600
            exclusion_hours = self._calculate_exclusion_duration(failure_count)

            if time_since < exclusion_hours:
                nodes_in_backoff += 1
                backoff_details.append(
                    {
                        "node": node_name,
                        "failures": failure_count,
                        "hours_remaining": exclusion_hours - time_since,
                        "last_job_id": most_recent[1],
                        "last_error_type": most_recent[2],
                    }
                )

        return {
            "total_nodes_tracked": total_nodes,
            "nodes_in_backoff_period": nodes_in_backoff,
            "total_failures_in_history": total_failures,
            "history_window_days": self.history_window_days,
            "exclude_mode": self.exclude_mode,
            "backoff_base_hours": self.backoff_base_hours,
            "backoff_multiplier": self.backoff_multiplier,
            "excluded_nodes": self._get_excluded_nodes_from_grouped(grouped, current_time)[0],
            "backoff_details": backoff_details[:5],  # Show top 5
        }

    def get_all_tracked_nodes(self) -> set:
        """
        Get the set of all node names with any failure record within the history window.

        This identifies nodes whose presence in an ExcNodeList can be attributed to
        auto-exclusion by this tracker, as opposed to manual additions.

        Returns
        -------
        set of str
            Node names that have at least one failure record within the history window.
        """
        rows = self._load_rows()
        current_time = datetime.now()
        cutoff = self._get_node_failure_cutoff(current_time)
        tracked = set()
        for row in rows:
            try:
                ts = _parse_naive_timestamp(row["timestamp"])
                if ts > cutoff and row.get("status", "failure") == "failure":
                    tracked.add(row["node"])
            except (ValueError, TypeError, KeyError):
                continue
        return tracked

    def count_failures(self, job_id: str, error_type: Optional[str] = None) -> int:
        """
        Count failure records matching a job ID and optionally an error type.

        Parameters
        ----------
        job_id : str
            SLURM job ID to match.
        error_type : str, optional
            If provided, only count failures with this error type.

        Returns
        -------
        int
            Number of matching failure records.
        """
        rows = self._load_rows()
        count = 0
        for row in rows:
            if row.get("status", "failure") != "failure":
                continue
            if row.get("job_id") != job_id:
                continue
            if error_type is not None and row.get("error_type") != error_type:
                continue
            count += 1
        return count

    def cleanup_old_data(self) -> None:
        """
        Remove failure records older than the history window.
        """
        rows = self._load_rows()
        current_time = datetime.now()
        filtered = self._purge_old_rows(rows, current_time)

        removed_count = len(rows) - len(filtered)
        if removed_count > 0:
            logger.info(f"Cleaned up {removed_count} old failure records")

        self._save_rows(filtered)

    def _load_rows(self) -> List[Dict[str, str]]:
        """
        Load failure data from TSV state file.

        Returns
        -------
        list of dict
            Row dicts with keys from ``_TSV_COLUMNS``.
        """
        if not self.state_file.exists():
            return []

        try:
            with open(self.state_file, "r", newline="") as f:
                reader = csv.DictReader(f, delimiter="\t")
                rows = []
                for row in reader:
                    # Skip rows where timestamp doesn't parse (e.g., duplicate headers)
                    ts = row.get("timestamp", "")
                    try:
                        _parse_naive_timestamp(ts)
                    except (ValueError, TypeError):
                        continue
                    rows.append(row)
                return rows
        except Exception as e:
            logger.error(f"Error loading state file: {e}")
            return []

    def _save_rows(self, rows: List[Dict[str, str]]) -> None:
        """
        Atomically rewrite the TSV state file with the given rows.

        Parameters
        ----------
        rows : list of dict
            Row dicts to write.
        """
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

        # Write to temporary file first, in case of collision with other workers
        salt = "".join(random.choices(string.ascii_letters + string.digits, k=8))
        temp_file = str(self.state_file) + "." + salt + ".tmp"
        try:
            with open(temp_file, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=_TSV_COLUMNS, delimiter="\t")
                writer.writeheader()
                writer.writerows(rows)

            # Atomic rename
            os.rename(temp_file, str(self.state_file))

        except Exception as e:
            logger.error(f"Error saving state file: {e}")
            # Clean up temp file if it exists
            if os.path.exists(temp_file):
                try:
                    os.unlink(temp_file)
                except Exception:
                    pass

    def _append_rows(self, rows: List[Dict[str, str]]) -> None:
        """
        Append rows to the TSV state file. If the file doesn't exist, write header first.

        There is a TOCTOU race on the existence check, but worst case is a duplicate
        header line which ``_load_rows()`` silently skips.

        Parameters
        ----------
        rows : list of dict
            Row dicts to append.
        """
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

        write_header = not self.state_file.exists()
        try:
            with open(self.state_file, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=_TSV_COLUMNS, delimiter="\t")
                if write_header:
                    writer.writeheader()
                writer.writerows(rows)
        except Exception as e:
            logger.error(f"Error appending to state file: {e}")

    def _purge_old_rows(self, rows: List[Dict[str, str]], current_time: datetime = None) -> List[Dict[str, str]]:
        """
        Filter out rows older than history_window_days.

        Parameters
        ----------
        rows : list of dict
            Row dicts.
        current_time : datetime, optional
            Current time. If None, uses ``datetime.now()``.

        Returns
        -------
        list of dict
            Filtered rows.
        """
        if current_time is None:
            current_time = datetime.now()

        cutoff = current_time - timedelta(days=self.history_window_days)
        filtered = []
        for row in rows:
            try:
                ts = _parse_naive_timestamp(row["timestamp"])
                if ts > cutoff:
                    filtered.append(row)
            except (ValueError, TypeError, KeyError):
                continue
        return filtered

    def _group_failures_by_node(self, rows: List[Dict[str, str]]) -> Dict[str, List[Tuple[datetime, str, str]]]:
        """
        Group failure rows by node name into (datetime, job_id, error_type) tuples.

        Only rows with status "failure" (or missing status) are included.

        Parameters
        ----------
        rows : list of dict
            Row dicts from ``_load_rows()``.

        Returns
        -------
        dict of {str: list of tuple}
            Maps node name to list of ``(datetime, job_id, error_type)`` tuples.
        """
        grouped = collections.defaultdict(list)
        for row in rows:
            try:
                status = row.get("status", "failure")
                if status != "failure":
                    continue
                ts = _parse_naive_timestamp(row["timestamp"])
                node = row["node"]
                job_id = row.get("job_id", "unknown")
                error_type = row.get("error_type", "unknown")
                grouped[node].append((ts, job_id, error_type))
            except (ValueError, TypeError, KeyError):
                continue
        return dict(grouped)

    def _get_excluded_nodes_from_grouped(
        self, grouped: Dict[str, List[Tuple[datetime, str, str]]], current_time: datetime
    ) -> Tuple[List[str], List[Dict]]:
        """
        Compute excluded nodes from pre-grouped failure data.

        Parameters
        ----------
        grouped : dict of {str: list of tuple}
            Grouped failures from ``_group_failures_by_node()``.
        current_time : datetime
            Current time.

        Returns
        -------
        excluded : list of str
            Node names to exclude.
        node_scores : list of dict
            Scored node details (for logging).
        """
        node_scores = []
        node_cutoff = self._get_node_failure_cutoff(current_time)

        for node_name, failures in grouped.items():
            historical_failures = [f for f in failures if f[0] > node_cutoff]
            if not historical_failures or len(historical_failures) < self.min_failure_count:
                continue

            failure_count = len(historical_failures)
            exclusion_hours = self._calculate_exclusion_duration(failure_count)
            most_recent_failure = max(f[0] for f in historical_failures)
            time_since_failure = (current_time - most_recent_failure).total_seconds() / 3600

            if time_since_failure < exclusion_hours:
                remaining_hours = exclusion_hours - time_since_failure
                node_scores.append(
                    {
                        "node": node_name,
                        "failure_count": failure_count,
                        "exclusion_hours": exclusion_hours,
                        "time_since_failure": time_since_failure,
                        "remaining_hours": remaining_hours,
                        "most_recent": most_recent_failure,
                    }
                )

        node_scores.sort(key=lambda x: (-x["failure_count"], x["time_since_failure"]))
        excluded = [item["node"] for item in node_scores[: self.max_exclude_nodes]]
        return excluded, node_scores


def is_recoverable_error(exception: Exception) -> bool:
    """
    Determine if an exception is recoverable (should trigger requeue).

    Walks the exception chain (``__cause__`` / ``__context__``) so that
    wrapped errors are detected too.

    Parameters
    ----------
    exception : Exception
        The exception to check.

    Returns
    -------
    bool
        True if the error is recoverable, False otherwise.
    """
    # Recoverable error patterns (must be specified in lowercase for case-insensitive matching)
    recoverable_patterns = [
        "nccl",
        "cuda error: uncorrectable ecc error",
        "timeout",
        "collective",
        "default process group has not been initialized, please make sure to call init_process_group",
        "processgroup",
        "watchdog",
        "brokenpipeerror",
        "broken pipe",
        "connectionerror",
        "connection refused",
        "connection failed",
        "could not connect",
        "error communicating",
        "wandb sync failed",
        "run initialization has timed out",
        # DataLoader worker crashes (e.g. CVMFS/filesystem errors in workers)
        "dataloader worker",
        "exited unexpectedly",
        # Filesystem errors indicating node-level issues
        "transport endpoint is not connected",
        "software caused connection abort",
        "no space left on device",
        "bus error",
        # GPU hardware availability errors
        "cuda-capable device(s) is/are busy or unavailable",
    ]

    # Recoverable error types
    recoverable_types = [
        "BrokenPipeError",
        "ConnectionError",
        "ConnectionAbortedError",
        "TimeoutError",
        "wandb.errors.CommError",
    ]

    # Walk the exception chain
    seen = set()
    exc = exception
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        error_str = str(exc).lower()
        error_type = type(exc).__name__

        if any(pattern in error_str for pattern in recoverable_patterns):
            return True
        if error_type in recoverable_types:
            return True

        exc = exc.__cause__ if exc.__cause__ else exc.__context__

    return False


def _is_external_connection_error(exception: Exception) -> bool:
    """
    Check whether an exception is about external service connectivity.

    Distinguishes external/internet-dependent errors (e.g. wandb API) from
    internal/inter-node communication errors (e.g. NCCL). Walks the
    exception chain.

    Parameters
    ----------
    exception : Exception
        The exception to check.

    Returns
    -------
    bool
        True if the error is about external connectivity, False otherwise.
    """
    external_patterns = [
        "wandb",
    ]
    # If an inter-node pattern appears anywhere in the chain, it's not external
    internal_patterns = [
        "nccl",
        "collective",
        "processgroup",
        "process group",
    ]

    seen = set()
    found_external = False
    exc = exception
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        error_str = str(exc).lower()

        if any(p in error_str for p in internal_patterns):
            return False

        if not found_external:
            if any(p in error_str for p in external_patterns):
                found_external = True
            else:
                type_module = getattr(type(exc), "__module__", "") or ""
                if any(p in type_module.lower() for p in external_patterns):
                    found_external = True

        exc = exc.__cause__ if exc.__cause__ else exc.__context__

    return found_external


def _is_inter_node_error(exception: Exception) -> bool:
    """
    Check whether an exception is related to inter-node communication.

    These errors indicate that the problem could be on ANY node in the job,
    not just the reporting one. For example, if node B fails to initialize
    DDP because node A never booted, node B reports the error but node A
    is the actual culprit.

    Parameters
    ----------
    exception : Exception
        The exception to check.

    Returns
    -------
    bool
        True if the error could be caused by a different node in the job.
    """
    inter_node_patterns = [
        "nccl",
        "process group",
        "init_process_group",
        "c10d",
        "collective",
        "rendezvous",
        "processgroup",
    ]

    seen = set()
    exc = exception
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        error_str = str(exc).lower()

        if any(p in error_str for p in inter_node_patterns):
            return True

        exc = exc.__cause__ if exc.__cause__ else exc.__context__

    return False


def _has_internet_access(timeout: float = 3.0) -> bool:
    """
    Quick check for internet connectivity.

    Attempts a TCP connection to Google Public DNS (8.8.8.8:53).

    Parameters
    ----------
    timeout : float, default=3.0
        Connection timeout in seconds.

    Returns
    -------
    bool
        True if the connection succeeded, False otherwise.
    """
    try:
        conn = socket.create_connection(("8.8.8.8", 53), timeout=timeout)
        conn.close()
        return True
    except OSError:
        return False


@contextmanager
def once_lock(lock_fname):
    """
    Context manager for creating and cleaning up a lock file.

    Uses atomic ``os.open(O_CREAT | O_EXCL)`` to avoid the TOCTOU race
    between ``os.path.exists()`` and ``open()``.

    Parameters
    ----------
    lock_fname : str
        Path to the lock file.

    Yields
    ------
    created_lock : bool
        Whether this process created the lock, False if it already existed.
    """
    created_lock = False
    try:
        fd = os.open(lock_fname, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        created_lock = True
    except FileExistsError:
        pass

    try:
        yield created_lock
    finally:
        if created_lock:
            try:
                os.unlink(lock_fname)
            except Exception as e:
                logger.warning(f"Could not delete lock file {lock_fname}: {e}")


def _resolve_cluster_name() -> str:
    """
    Resolve the SLURM cluster name.

    Tries ``SLURM_CLUSTER_NAME`` env var first, then parses
    ``scontrol show config`` for the ``ClusterName`` field.

    Returns
    -------
    str
        Cluster name, or empty string if unable to determine.
    """
    cluster = os.environ.get("SLURM_CLUSTER_NAME", "")
    if cluster:
        return cluster
    try:
        result = subprocess.run(
            ["scontrol", "show", "config"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            match = re.search(r"ClusterName\s*=\s*(\S+)", result.stdout)
            if match:
                return match.group(1)
    except Exception:
        pass
    return ""


def _query_scontrol_job(job_id: str) -> Optional[str]:
    """
    Query scontrol for job information.

    Parameters
    ----------
    job_id : str
        SLURM job ID to query.

    Returns
    -------
    str or None
        The scontrol output, or None if the query failed.
    """
    try:
        result = subprocess.run(
            ["scontrol", "show", "job", str(job_id)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return result.stdout
    except Exception:
        pass
    return None


def _expand_hostlist(hostlist: str) -> str:
    """
    Expand a SLURM compressed hostlist into a comma-separated list of individual hostnames.

    SLURM compresses node lists like ``kn057,kn064,kn112`` into ``kn[057,064,112]``.
    Splitting compressed notation on commas produces broken fragments, so this function
    expands via ``scontrol show hostnames``. Falls back to the original string if
    scontrol is unavailable or fails.

    Parameters
    ----------
    hostlist : str
        A SLURM hostlist string, possibly in compressed notation.

    Returns
    -------
    str
        Comma-separated list of individual hostnames.
    """
    if "[" not in hostlist:
        return hostlist
    try:
        result = subprocess.run(
            ["scontrol", "show", "hostnames", hostlist],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            return ",".join(result.stdout.strip().split("\n"))
    except Exception:
        pass
    return hostlist


def _get_job_exc_node_list(job_id: str, scontrol_output: Optional[str] = None) -> Optional[str]:
    """
    Parse ExcNodeList from a SLURM job's scontrol output.

    Parameters
    ----------
    job_id : str
        SLURM job ID to query.
    scontrol_output : str, optional
        Pre-fetched ``scontrol show job`` output. If None, queries scontrol.

    Returns
    -------
    str or None
        Comma-separated node list (expanded from any compressed hostlist notation),
        or None if empty/unset.
    """
    if scontrol_output is None:
        scontrol_output = _query_scontrol_job(job_id)
    if scontrol_output is not None:
        match = re.search(r"ExcNodeList=(\S+)", scontrol_output)
        if match:
            value = match.group(1)
            if value and value != "(null)":
                return _expand_hostlist(value)
    return None


def _merge_exclude_params(*params: Optional[str]) -> Optional[str]:
    """
    Union multiple comma-separated node lists into a single deduplicated, sorted string.

    Parameters
    ----------
    *params : str or None
        Comma-separated node list strings. None values are ignored.

    Returns
    -------
    str or None
        Merged comma-separated node list, or None if the result is empty.
    """
    nodes = set()
    for param in params:
        if param:
            for node in param.split(","):
                node = node.strip()
                if node:
                    nodes.add(node)
    if not nodes:
        return None
    return ",".join(sorted(nodes))


def _dynamic_merge_exclude_params(new_exclude, existing_exclude, tracked_nodes):
    """
    Merge exclude lists using tracker knowledge to drop expired auto-exclusions.

    For each node in ``existing_exclude``:

    - **Not in tracked_nodes** → manually added → always keep
    - **In tracked_nodes and in new_exclude** → still in backoff → keep
    - **In tracked_nodes but not in new_exclude** → backoff expired → drop

    Parameters
    ----------
    new_exclude : str or None
        Comma-separated node list from the tracker (currently in backoff).
    existing_exclude : str or None
        Comma-separated node list currently set on the job.
    tracked_nodes : set of str
        All node names the tracker has ever recorded failures for
        (within the history window).

    Returns
    -------
    str or None
        Merged comma-separated node list, or None if the result is empty.
    """
    new_nodes = set()
    if new_exclude:
        for node in new_exclude.split(","):
            node = node.strip()
            if node:
                new_nodes.add(node)

    existing_nodes = set()
    if existing_exclude:
        for node in existing_exclude.split(","):
            node = node.strip()
            if node:
                existing_nodes.add(node)

    # Start with all new exclusions
    result = set(new_nodes)

    # Add existing nodes that are manually added (not tracked by us)
    for node in existing_nodes:
        if node not in tracked_nodes:
            result.add(node)
        # If in tracked_nodes but not in new_nodes → backoff expired → drop

    if not result:
        return None
    return ",".join(sorted(result))


def _is_job_requeueable(job_id: str, scontrol_output: Optional[str] = None) -> Optional[bool]:
    """
    Check whether a SLURM job is requeueable.

    Queries ``scontrol show job`` for the ``Requeue`` field.
    ``Requeue=1`` means requeueable (``sbatch --requeue``),
    ``Requeue=0`` means not (``sbatch --no-requeue`` or cluster default).

    Parameters
    ----------
    job_id : str
        SLURM job ID to query.
    scontrol_output : str, optional
        Pre-fetched ``scontrol show job`` output. If None, queries scontrol.

    Returns
    -------
    bool or None
        True if requeueable, False if not, None if unable to determine.
    """
    if scontrol_output is None:
        scontrol_output = _query_scontrol_job(job_id)
    if scontrol_output is not None:
        match = re.search(r"Requeue=([01])", scontrol_output)
        if match:
            return match.group(1) == "1"
    return None


_DEFAULT_EMAIL_FILE = _get_slurm_tracker_dir() / ".slurm_error_email"
_MAX_LOG_ATTACH_BYTES = 102400  # 100 KB tail per log file


def _extract_pre_error_context(
    filepath: str, error_type: str, n_lines: int = 20, max_search_lines: int = 500
) -> Optional[str]:
    """
    Extract lines from a log file just before the error occurred.

    Searches the tail of the file for the first error marker (traceback or
    error type), then returns the ``n_lines`` immediately preceding it.
    If no marker is found, returns the last ``n_lines`` of the file.

    Parameters
    ----------
    filepath : str
        Path to the log file (typically the StdOut file).
    error_type : str
        Exception class name (e.g., ``"ValueError"``).
    n_lines : int, default=20
        Number of context lines to extract.
    max_search_lines : int, default=500
        How many lines from the end of the file to search.

    Returns
    -------
    str or None
        The context lines, or None if the file is empty or unreadable.
    """
    try:
        with open(filepath, "r", errors="replace") as f:
            lines = f.readlines()
    except Exception:
        return None

    if not lines:
        return None

    # Only search the tail of the file
    tail_offset = max(0, len(lines) - max_search_lines)
    tail = lines[tail_offset:]

    # Search forward for error markers (first match = real error, not re-prints from handler)
    markers = [
        "Traceback (most recent call last):",
        f"{error_type}:",
        f"({error_type}):",
    ]
    # Prefixes to skip — these are from the error handler or subprocess output,
    # not from the application. Application log lines (INFO:root:, WARNING:root:)
    # are kept since they show what the job was doing.
    _handler_module = "src.slurm_node_tracker"
    noise_prefixes = (
        f"INFO:{_handler_module}:",
        f"WARNING:{_handler_module}:",
        f"ERROR:{_handler_module}:",
        f"DEBUG:{_handler_module}:",
        f"CRITICAL:{_handler_module}:",
        "sendmail:",
        "srun:",
        "submitit ",
    )
    error_idx = None
    for i, line in enumerate(tail):
        if any(marker in line for marker in markers):
            error_idx = i
            break

    if error_idx is not None:
        # Walk backwards from the error marker, collecting non-log lines, then append marker
        context = []
        for i in range(error_idx - 1, -1, -1):
            stripped = tail[i].lstrip()
            if any(stripped.startswith(p) for p in noise_prefixes):
                continue
            context.append(tail[i])
            if len(context) >= n_lines:
                break
        context.reverse()
        context.append(tail[error_idx])  # Include the marker line at the end
    else:
        # No marker found; take the last n_lines of non-log output
        context = []
        for line in reversed(tail):
            stripped = line.lstrip()
            if any(stripped.startswith(p) for p in noise_prefixes):
                continue
            context.append(line)
            if len(context) >= n_lines:
                break
        context.reverse()

    if not context:
        return None

    return "".join(context).rstrip("\n")


def _resolve_stdout_path(job_id: str, scontrol_output: Optional[str] = None) -> Optional[str]:
    """
    Get the StdOut file path for a SLURM job.

    Parameters
    ----------
    job_id : str
        SLURM job ID.
    scontrol_output : str, optional
        Pre-fetched ``scontrol show job`` output. If None, queries scontrol.

    Returns
    -------
    str or None
        Path to the stdout log file, or None if not found.
    """
    if scontrol_output is None:
        scontrol_output = _query_scontrol_job(job_id)
    if scontrol_output is not None:
        match = re.search(r"StdOut=(\S+)", scontrol_output)
        if match and os.path.isfile(match.group(1)):
            return match.group(1)
    return None


def _resolve_log_files(job_id: str, scontrol_output: Optional[str] = None) -> List[str]:
    """
    Find SLURM job log files (.out and .err).

    Parses ``StdOut``/``StdErr`` paths from ``scontrol show job``, then also
    discovers sibling task-specific logs in the same directory.

    Parameters
    ----------
    job_id : str
        SLURM job ID.
    scontrol_output : str, optional
        Pre-fetched ``scontrol show job`` output. If None, queries scontrol.

    Returns
    -------
    list of str
        Paths to existing log files, sorted alphabetically.
    """
    if scontrol_output is None:
        scontrol_output = _query_scontrol_job(job_id)

    paths = set()
    log_dir = None

    if scontrol_output is not None:
        for field in ("StdOut", "StdErr"):
            match = re.search(rf"{field}=(\S+)", scontrol_output)
            if match:
                path = Path(match.group(1))
                if path.is_file():
                    paths.add(path)
                    if log_dir is None:
                        log_dir = path.parent

    # Also discover sibling log files for the same job ID in the same directory
    if log_dir is not None and log_dir.is_dir():
        for ext in (f"*{job_id}*.out", f"*{job_id}*.err"):
            for path in log_dir.glob(ext):
                if path.is_file():
                    paths.add(path)

    return sorted(str(p) for p in paths)


def _read_file_tail(filepath: str, max_bytes: int = _MAX_LOG_ATTACH_BYTES) -> str:
    """
    Read the tail of a file, up to ``max_bytes``.

    Parameters
    ----------
    filepath : str
        Path to the file.
    max_bytes : int, default=102400
        Maximum number of bytes to read from the end of the file.

    Returns
    -------
    str
        File content (possibly truncated with a header noting the truncation).
    """
    file_size = os.path.getsize(filepath)
    with open(filepath, "r", errors="replace") as f:
        if file_size > max_bytes:
            f.seek(file_size - max_bytes)
            f.readline()  # Skip partial first line
            content = f.read()
            return f"[... truncated, showing last {len(content)} bytes of {file_size} ...]\n{content}"
        return f.read()


def _resolve_job_name(job_id: str, scontrol_output: Optional[str] = None) -> str:
    """
    Resolve the SLURM job name.

    Tries sources in order:

    1. ``JobName`` field from ``scontrol show job`` output
    2. ``SLURM_JOB_NAME`` environment variable

    Parameters
    ----------
    job_id : str
        SLURM job ID to query.
    scontrol_output : str, optional
        Pre-fetched ``scontrol show job`` output. If None, queries scontrol.

    Returns
    -------
    str
        Job name, or ``"unknown"`` if not found.
    """
    if scontrol_output is None:
        scontrol_output = _query_scontrol_job(job_id)
    if scontrol_output is not None:
        match = re.search(r"JobName=(\S+)", scontrol_output)
        if match:
            return match.group(1)
    return os.environ.get("SLURM_JOB_NAME", "unknown")


def _resolve_email_address(job_id: str, scontrol_output: Optional[str] = None) -> Optional[str]:
    """
    Resolve the email address for error notifications.

    Tries sources in order:

    1. SLURM job config (``MailUser`` field from ``scontrol show job``)
    2. ``SLURM_ERROR_EMAIL`` environment variable
    3. ``~/.slurm_error_email`` config file (first non-empty, non-comment line)

    The config file is useful for enabling email on already-running jobs,
    since it is read at error time rather than at job submission.

    Parameters
    ----------
    job_id : str
        SLURM job ID to query.
    scontrol_output : str, optional
        Pre-fetched ``scontrol show job`` output. If None, queries scontrol.

    Returns
    -------
    str or None
        Email address, or None if no address found.
    """
    # Method 1: Query SLURM job config
    if scontrol_output is None:
        scontrol_output = _query_scontrol_job(job_id)
    if scontrol_output is not None:
        match = re.search(r"MailUser=(\S+)", scontrol_output)
        if match:
            addr = match.group(1)
            if addr != "(null)" and "@" in addr:
                return addr

    # Method 2: Environment variable fallback
    addr = os.environ.get("SLURM_ERROR_EMAIL", "")
    if addr and "@" in addr:
        return addr

    # Method 3: Config file fallback (~/.slurm_error_email)
    try:
        if _DEFAULT_EMAIL_FILE.exists():
            for line in _DEFAULT_EMAIL_FILE.read_text().splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "@" in line:
                    return line
    except Exception:
        pass

    return None


def _send_error_email(to_address: str, subject: str, body: str, logger_instance=None, attachments=None) -> bool:
    """
    Send an error notification email, optionally with file attachments.

    When attachments are provided, constructs a MIME multipart message and
    sends via ``sendmail``.  Falls back to plain-text (no attachments) via
    ``mail`` or ``sendmail`` if MIME delivery fails.

    Parameters
    ----------
    to_address : str
        Recipient email address.
    subject : str
        Email subject line.
    body : str
        Email body text.
    logger_instance : logging.Logger, optional
        Logger for warnings. If None, uses the module logger.
    attachments : list of str, optional
        Paths to files to attach. Each file is tail-truncated to
        ``_MAX_LOG_ATTACH_BYTES``.

    Returns
    -------
    bool
        True if email was sent successfully, False otherwise.
    """
    _log = logger_instance or logging.getLogger(__name__)

    # Try MIME with attachments first (via sendmail)
    if attachments:
        try:
            if _send_mime_email(to_address, subject, body, attachments, _log):
                return True
        except Exception as exc:
            _log.warning(f"MIME email raised exception: {exc}")
        _log.warning("MIME email with attachments failed, falling back to plain text")

    # Plain-text fallback (no attachments)
    # Method 1: mail command
    try:
        result = subprocess.run(
            ["mail", "-s", subject, to_address],
            input=body,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            _log.info(f"Error notification email sent to {to_address}")
            return True
    except FileNotFoundError:
        pass
    except Exception as exc:
        _log.warning(f"mail command failed: {exc}")

    # Method 2: sendmail fallback (try both recipient-as-arg and -t flag)
    full_message = f"To: {to_address}\nSubject: {subject}\n\n{body}"
    for sendmail_cmd in (["sendmail", to_address], ["sendmail", "-t"]):
        try:
            result = subprocess.run(
                sendmail_cmd,
                input=full_message,
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                _log.info(f"Error notification email sent via sendmail to {to_address}")
                return True
            _log.warning(
                f"sendmail {' '.join(sendmail_cmd[1:])} failed (rc={result.returncode}): {result.stderr.strip()}"
            )
        except FileNotFoundError:
            break  # sendmail not installed, no point trying the other variant
        except Exception as exc:
            _log.warning(f"sendmail command failed: {exc}")

    _log.warning(
        f"Could not send error notification email to {to_address}."
        " Neither 'mail' nor 'sendmail' are available or working on this cluster."
        " Error details have been logged to stderr and the node failure TSV."
    )
    return False


def _send_mime_email(to_address: str, subject: str, body: str, attachments: List[str], _log) -> bool:
    """
    Send a MIME multipart email with attachments via ``sendmail``.

    Parameters
    ----------
    to_address : str
        Recipient email address.
    subject : str
        Email subject line.
    body : str
        Email body text.
    attachments : list of str
        Paths to files to attach.
    _log : logging.Logger
        Logger instance.

    Returns
    -------
    bool
        True if email was sent successfully, False otherwise.
    """
    msg = MIMEMultipart()
    msg["To"] = to_address
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    for filepath in attachments:
        try:
            content = _read_file_tail(filepath, _MAX_LOG_ATTACH_BYTES)
            part = MIMEText(content, "plain")
            part.add_header("Content-Disposition", "attachment", filename=os.path.basename(filepath))
            msg.attach(part)
        except Exception as exc:
            _log.warning(f"Could not attach {filepath}: {exc}")

    try:
        result = subprocess.run(
            ["sendmail", "-t"],
            input=msg.as_string(),
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode == 0:
            _log.info(f"MIME email with attachments sent to {to_address}")
            return True
        _log.warning(f"sendmail MIME failed (rc={result.returncode}): {result.stderr.strip()}")
    except FileNotFoundError:
        pass
    except Exception as exc:
        _log.warning(f"sendmail MIME failed: {exc}")

    return False


def update_pending_jobs_exclude_list(
    exclude_param, current_job_id=None, merge="dynamic", tracked_nodes=None, logger=None
):
    """
    Update ExcNodeList on all of the user's other pending SLURM jobs.

    This propagates the exclude list to jobs sitting in the queue so they
    don't get scheduled onto a node that just failed.

    Parameters
    ----------
    exclude_param : str
        Comma-separated node list to set as ExcNodeList.
    current_job_id : str, optional
        Job ID to skip (e.g. the caller's own job). If None, all pending
        jobs are updated.
    merge : str, default="dynamic"
        Merge strategy for combining with each job's existing ExcNodeList:

        - ``"dynamic"`` — use tracker history to drop expired auto-exclusions
          while preserving manually-added nodes. Falls back to ``"union"``
          if ``tracked_nodes`` is None.
        - ``"union"`` — simple union of new and existing lists.
        - ``"overwrite"`` — replace existing list entirely.
    tracked_nodes : set of str, optional
        All node names the tracker has recorded failures for (within the
        history window). Required for ``merge="dynamic"``.
    logger : logging.Logger, optional
        Logger instance. If None, uses the module logger.

    Returns
    -------
    str
        Summary string describing what happened.
    """
    _log = logger or logging.getLogger(__name__)

    result = subprocess.run(
        ["squeue", "--me", "--states=PENDING", "-h", "-o", "%i"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if result.returncode != 0:
        _log.warning(f"squeue query failed (rc={result.returncode}): {result.stderr.strip()}")
        return "Could not query pending jobs."

    pending_ids = [jid.strip() for jid in result.stdout.strip().splitlines() if jid.strip()]
    # Filter out the current job if provided
    if current_job_id is not None:
        pending_ids = [jid for jid in pending_ids if jid != str(current_job_id)]

    if not pending_ids:
        _log.info("No pending jobs to update.")
        return "No pending jobs to update."

    updated = []
    failed = []
    for jid in pending_ids:
        try:
            effective_param = exclude_param
            if merge == "dynamic" and tracked_nodes is not None:
                existing = _get_job_exc_node_list(jid)
                if existing:
                    effective_param = _dynamic_merge_exclude_params(exclude_param, existing, tracked_nodes)
                    _log.info(f"Dynamic-merged ExcNodeList for job {jid}: existing={existing} -> {effective_param}")
            elif merge in ("dynamic", "union"):
                existing = _get_job_exc_node_list(jid)
                if existing:
                    effective_param = _merge_exclude_params(exclude_param, existing)
                    _log.info(f"Merged ExcNodeList for job {jid}: existing={existing} -> {effective_param}")
            # merge == "overwrite": use exclude_param as-is
            upd = subprocess.run(
                ["scontrol", "update", f"jobid={jid}", f"ExcNodeList={effective_param}"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            upd_output = (upd.stdout.strip() + " " + upd.stderr.strip()).strip()
            if upd.returncode == 0 and not upd_output:
                updated.append(jid)
                _log.info(f"Updated ExcNodeList={effective_param} for pending job {jid}")
            else:
                failed.append(jid)
                _log.warning(
                    f"ExcNodeList update for job {jid} may have failed" f" (rc={upd.returncode}, output={upd_output!r})"
                )
        except Exception as exc:
            failed.append(jid)
            _log.warning(f"ExcNodeList update for job {jid} raised exception: {exc}")

    parts = []
    if updated:
        parts.append(f"Updated ExcNodeList on {len(updated)} pending job(s): {', '.join(updated)}")
    if failed:
        parts.append(f"Failed to update ExcNodeList on {len(failed)} pending job(s): {', '.join(failed)}")
    summary = "; ".join(parts) if parts else "No pending jobs for which to update ExcNodeList."
    _log.info(summary)
    return summary


def _compute_effective_exclude_param(
    exclude_param, job_id, merge_exc_node_list, tracked_nodes=None, scontrol_output=None, logger=None
):
    """Compute the effective ExcNodeList by merging new exclusions with existing ones.

    Parameters
    ----------
    exclude_param : str
        Comma-separated new exclude list from the tracker.
    job_id : str
        SLURM job ID.
    merge_exc_node_list : str
        Merge strategy: ``"dynamic"``, ``"union"``, or ``"overwrite"``.
    tracked_nodes : set, optional
        All nodes tracked by the failure tracker (for dynamic merge).
    scontrol_output : str, optional
        Pre-fetched scontrol output for the job.
    logger : logging.Logger, optional

    Returns
    -------
    str
        The effective ExcNodeList parameter.
    """
    _log = logger if logger is not None else logging.getLogger(__name__)
    effective_param = exclude_param

    if merge_exc_node_list == "dynamic" and tracked_nodes is not None:
        existing = _get_job_exc_node_list(job_id, scontrol_output=scontrol_output)
        if existing:
            effective_param = _dynamic_merge_exclude_params(exclude_param, existing, tracked_nodes)
            _log.info(f"Dynamic-merged ExcNodeList for job {job_id}: existing={existing} -> {effective_param}")
    elif merge_exc_node_list in ("dynamic", "union"):
        existing = _get_job_exc_node_list(job_id, scontrol_output=scontrol_output)
        if existing:
            effective_param = _merge_exclude_params(exclude_param, existing)
            _log.info(f"Merged ExcNodeList for job {job_id}: existing={existing} -> {effective_param}")
    # merge_exc_node_list == "overwrite": use exclude_param as-is

    return effective_param


def _apply_exc_node_list_update(job_id, effective_param, n_tries=4, logger=None):
    """Apply an ExcNodeList update to a SLURM job, retrying on failure.

    Parameters
    ----------
    job_id : str
        SLURM job ID (must be in PENDING state).
    effective_param : str
        Comma-separated node list to set as ExcNodeList.
    n_tries : int
        Number of retry attempts.
    logger : logging.Logger, optional

    Returns
    -------
    bool
        True if the update succeeded, False otherwise.
    """
    _log = logger if logger is not None else logging.getLogger(__name__)

    for attempt in range(n_tries):
        if attempt > 0:
            time.sleep(3)
        upd = subprocess.run(
            ["scontrol", "update", f"jobid={job_id}", f"ExcNodeList={effective_param}"],
            capture_output=True,
            text=True,
        )
        upd_output = (upd.stdout.strip() + " " + upd.stderr.strip()).strip()
        if upd.returncode == 0 and not upd_output:
            _log.info(f"Updated ExcNodeList={effective_param} for job {job_id}")
            return True
        # scontrol may return 0 but print an error/warning.
        # Verify the update by querying the job.
        # Compare expanded node sets since SLURM may compress the hostlist.
        verify = _query_scontrol_job(job_id)
        verify_excl = _get_job_exc_node_list(job_id, scontrol_output=verify) if verify else None
        if verify_excl and set(verify_excl.split(",")) == set(effective_param.split(",")):
            _log.info(f"Updated ExcNodeList={effective_param} for job {job_id} (scontrol output: {upd_output!r})")
            return True
        _log.warning(
            f"ExcNodeList update attempt {attempt + 1}/{n_tries} failed (rc={upd.returncode}, output={upd_output!r})"
        )

    _log.error(f"Failed to update ExcNodeList for job {job_id} after {n_tries} attempts.")
    return False


def _get_job_state(job_id):
    """Query the SLURM accounting database for a job's state.

    Returns
    -------
    str or None
        Job state string (e.g. ``"FAILED"``, ``"CANCELLED"``, ``"COMPLETED"``),
        or None if the query fails.
    """
    try:
        result = subprocess.run(
            ["sacct", "-j", str(job_id), "--format=State", "--noheader", "--parsable2", "--allocations"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode == 0 and result.stdout.strip():
            # sacct may return e.g. "CANCELLED by 12345" — take the first word
            return result.stdout.strip().splitlines()[0].split()[0]
    except Exception:
        pass
    return None


_DDP_SENTINEL_DIR = _get_slurm_tracker_dir() / ".slurm_ddp_sentinels"


def write_ddp_sentinel():
    """Write a sentinel file before DDP init to detect SIGABRT kills.

    When NCCL times out during DDP initialization, the watchdog thread calls
    ``std::terminate()`` → ``abort()`` → SIGABRT, killing the process at the
    C level and bypassing Python's ``try/except``.  Writing a sentinel before
    DDP init and removing it afterwards lets the *next* job attempt detect
    that DDP init never completed (via :func:`check_stale_ddp_sentinels`).

    Only the local-rank-0 process on each node writes a sentinel (one per
    node is sufficient).

    Returns
    -------
    Path or None
        The sentinel file path, or None if not running under SLURM or not
        local-rank 0.
    """
    job_id = os.environ.get("SLURM_JOB_ID")
    local_rank = int(os.environ.get("SLURM_LOCALID", "0"))
    node = os.environ.get("SLURMD_NODENAME", "unknown")

    if not job_id or local_rank != 0:
        return None

    try:
        sentinel_dir = _DDP_SENTINEL_DIR
        sentinel_dir.mkdir(parents=True, exist_ok=True)

        sentinel_file = sentinel_dir / f"{job_id}_{node}.sentinel"
        sentinel_file.write_text(f"{datetime.now().isoformat()}\n")
        return sentinel_file
    except Exception as exc:
        logger.warning(f"Failed to write DDP sentinel: {exc}")
        return None


def remove_ddp_sentinel():
    """Remove sentinel file after DDP init succeeds.

    Counterpart to :func:`write_ddp_sentinel`.  Only acts for local-rank 0.
    """
    job_id = os.environ.get("SLURM_JOB_ID")
    local_rank = int(os.environ.get("SLURM_LOCALID", "0"))
    node = os.environ.get("SLURMD_NODENAME", "unknown")

    if not job_id or local_rank != 0:
        return

    sentinel_file = _DDP_SENTINEL_DIR / f"{job_id}_{node}.sentinel"
    try:
        sentinel_file.unlink(missing_ok=True)
    except Exception:
        pass


@contextmanager
def ddp_init_sentinel():
    """Context manager that brackets DDP init with sentinel file write/remove.

    Usage::

        with ddp_init_sentinel():
            model_ddp = DistributedDataParallel(model, ...)

    On success (or a Python-level exception), the sentinel is removed.
    If the process is killed by SIGABRT (NCCL watchdog abort), the sentinel
    remains and is detected on the next job attempt by
    :func:`check_stale_ddp_sentinels`.
    """
    write_ddp_sentinel()
    try:
        yield
    finally:
        remove_ddp_sentinel()


def check_stale_ddp_sentinels(node_tracker=None, max_age_days=7):
    """Check for stale DDP sentinels and record failures.

    Called at the start of a job (before training) to detect nodes that
    were killed by SIGABRT during a previous DDP init.

    Sentinels older than *max_age_days* are cleaned up without recording
    a failure (they are from jobs that were never retried).

    Parameters
    ----------
    node_tracker : NodeFailureTracker, optional
        Tracker instance.  If None, creates a default one.
    max_age_days : float
        Maximum age for a sentinel to be considered actionable.

    Returns
    -------
    list of tuple
        ``(job_id, node, state)`` triples for which failures were recorded.
        *state* is the sacct job state string (e.g. ``"FAILED"``) or None.
    """
    sentinel_dir = _DDP_SENTINEL_DIR
    if not sentinel_dir.exists():
        return []

    if node_tracker is None:
        node_tracker = NodeFailureTracker()

    cutoff = datetime.now() - timedelta(days=max_age_days)
    # Collect sentinels grouped by job_id
    pending = collections.defaultdict(list)  # job_id -> [(node, sentinel_path)]

    for sentinel in sentinel_dir.glob("*.sentinel"):
        # Parse filename: {job_id}_{node}.sentinel
        stem = sentinel.stem
        sep_idx = stem.find("_")
        if sep_idx < 0:
            sentinel.unlink(missing_ok=True)
            continue

        job_id = stem[:sep_idx]
        node = stem[sep_idx + 1 :]

        # Check age
        try:
            ts_str = sentinel.read_text().strip()
            ts = _parse_naive_timestamp(ts_str)
        except Exception:
            ts = None

        # Clean up ancient sentinels without recording failure
        if ts is not None and ts < cutoff:
            logger.info(f"Removing expired DDP sentinel (age > {max_age_days}d): {sentinel.name}")
            sentinel.unlink(missing_ok=True)
            continue

        pending[job_id].append((node, sentinel))

    # Query job state for each job to distinguish SIGABRT (FAILED) from
    # user cancellation (CANCELLED) or still-active jobs (RUNNING).
    # Only FAILED/TIMEOUT jobs are real DDP-init failures.
    _IGNORE_STATES = {"CANCELLED", "COMPLETED", "COMPLETING", "RUNNING", "PENDING"}
    failures = []  # (job_id, node, state) tuples
    jobs = collections.defaultdict(set)
    job_states = {}  # job_id -> state

    for job_id, entries in pending.items():
        state = _get_job_state(job_id)

        if state in _IGNORE_STATES:
            logger.info(f"DDP sentinel for job {job_id} has state {state}; cleaning up without recording failure.")
            for _node, sentinel in entries:
                sentinel.unlink(missing_ok=True)
            continue

        if state is not None and state != "FAILED" and state != "TIMEOUT":
            # Unknown state — log but still treat as potential failure
            logger.info(f"DDP sentinel for job {job_id} has unexpected state {state!r}; treating as failure.")

        job_states[job_id] = state
        for node, sentinel in entries:
            failures.append((job_id, node, state))
            jobs[job_id].add(node)
            sentinel.unlink(missing_ok=True)

    # Record failures grouped by job
    for job_id, nodes in jobs.items():
        logger.warning(f"Detected DDP init failure (SIGABRT/NCCL timeout) from job {job_id} on nodes: {sorted(nodes)}")
        node_tracker.record_failure(
            list(nodes),
            job_id=job_id,
            error_type="SIGABRT_NCCL_DDP_init",
        )

    return failures


def _handle_stale_sentinels(stale_failures, node_tracker, merge_exc_node_list="dynamic", logger=None):
    """After recording stale-sentinel failures, send email, propagate exclude lists, and self-requeue.

    1. Send an email notification about the detected SIGABRT failure(s).
    2. Update ExcNodeList on all pending jobs owned by this user.
    3. Check whether the *current* job is running on a now-excluded node.
       If so, requeue this job and update its ExcNodeList so it avoids
       the bad node on the next attempt.

    This is called from :func:`slurm_error_handler` when stale DDP sentinels
    are found.  It runs on every rank, but only the first local-rank-0 process
    that acquires the lock performs the actual requeue/update.

    Parameters
    ----------
    stale_failures : list of tuple
        ``(job_id, node, state)`` triples from :func:`check_stale_ddp_sentinels`.
    node_tracker : NodeFailureTracker
        Tracker instance.
    merge_exc_node_list : str
        Merge strategy for ExcNodeList updates.
    logger : logging.Logger, optional
        Logger instance.
    """
    _log = logger if logger is not None else logging.getLogger(__name__)

    SLURM_JOB_ID = os.environ.get("SLURM_JOB_ID")
    if not SLURM_JOB_ID:
        return

    exclude_param = node_tracker.get_exclude_param()
    if not exclude_param:
        return

    excluded_set = set(exclude_param.split(","))

    # (0) Send email about the detected SIGABRT failure(s) from the previous job
    cluster = _resolve_cluster_name()
    cluster_prefix = f"[{cluster}] " if cluster else ""
    scontrol_output = _query_scontrol_job(SLURM_JOB_ID)
    email_addr = _resolve_email_address(SLURM_JOB_ID, scontrol_output=scontrol_output)
    job_name = _resolve_job_name(SLURM_JOB_ID, scontrol_output=scontrol_output)

    # Group failures by job_id for a clearer email
    failed_jobs = collections.defaultdict(set)
    job_states = {}
    for job_id, node, state in stale_failures:
        failed_jobs[job_id].add(node)
        job_states[job_id] = state

    if email_addr:
        failure_lines = []
        for job_id, nodes in sorted(failed_jobs.items()):
            state = job_states.get(job_id)
            state_str = f" (sacct state: {state})" if state else " (sacct state: unknown)"
            failure_lines.append(f"  Job {job_id}: nodes {sorted(nodes)}{state_str}")
        failure_detail = "\n".join(failure_lines)

        all_nodes = sorted({n for _, n, _s in stale_failures})
        all_job_ids = sorted(failed_jobs.keys())
        subject_jobs = ", ".join(all_job_ids)
        subject_nodes = ", ".join(all_nodes)

        log_files = _resolve_log_files(SLURM_JOB_ID, scontrol_output=scontrol_output)
        _send_error_email(
            email_addr,
            f"{cluster_prefix}Job {subject_jobs} SIGABRT/NCCL timeout on {subject_nodes}",
            f"Cluster: {cluster}\n"
            f"Detected by: Job {SLURM_JOB_ID}\n"
            f"Job name: {job_name}\n"
            f"Error type: SIGABRT_NCCL_DDP_init\n"
            f"\n"
            f"The following job(s) were killed by SIGABRT during DDP init\n"
            f"(NCCL watchdog timeout, bypassed Python error handling):\n"
            f"\n"
            f"{failure_detail}\n"
            f"\n"
            f"These failures have been recorded. Updated exclude list: {exclude_param}\n"
            f"Statistics: {node_tracker.get_statistics()}\n",
            logger_instance=_log,
            attachments=log_files,
        )

    # Compute tracked nodes once for dynamic merge
    tracked_nodes = None
    if merge_exc_node_list == "dynamic":
        tracked_nodes = node_tracker.get_all_tracked_nodes()

    # (1) Propagate ExcNodeList to other pending jobs
    try:
        pending_summary = update_pending_jobs_exclude_list(
            exclude_param,
            SLURM_JOB_ID,
            merge=merge_exc_node_list,
            tracked_nodes=tracked_nodes,
            logger=_log,
        )
        _log.info(f"[stale-sentinel] {pending_summary}")
    except Exception as exc:
        _log.warning(f"[stale-sentinel] Failed to update pending jobs: {exc}")

    # (2) Check whether this job is running on a now-excluded node
    current_nodes = node_tracker.get_current_nodes()
    bad_nodes = excluded_set.intersection(current_nodes)
    if not bad_nodes:
        _log.info(
            f"[stale-sentinel] Current nodes {current_nodes} are not in exclude list {sorted(excluded_set)}; "
            "continuing normally."
        )
        return

    _log.warning(
        f"[stale-sentinel] Current job {SLURM_JOB_ID} is running on excluded node(s): {sorted(bad_nodes)}. "
        "Will requeue to avoid the bad node(s)."
    )

    # Only one rank per job should requeue.  Use a lock keyed on job ID.
    local_rank = int(os.environ.get("SLURM_LOCALID", "0"))
    lock_fname = f".{SLURM_JOB_ID}.stale_sentinel_requeue.lock"

    # Stagger so local-rank 0 goes first
    local_size = int(os.environ.get("SLURM_NTASKS_PER_NODE", "1"))
    t_sleep_max = min(local_size, 30)
    t_sleep = t_sleep_max * local_rank / max(local_size, 1)
    time.sleep(t_sleep)

    requeue_succeeded = False
    requeue_signal = f".{SLURM_JOB_ID}.stale_sentinel_requeued"

    with once_lock(lock_fname) as created_lock:
        if not created_lock:
            _log.info("[stale-sentinel] Another rank is handling the requeue.")
        else:
            requeueable = _is_job_requeueable(SLURM_JOB_ID, scontrol_output=scontrol_output)

            if requeueable is False:
                _log.warning(
                    f"[stale-sentinel] Job {SLURM_JOB_ID} is not requeueable (Requeue=0). "
                    "Cannot self-requeue to avoid bad node(s)."
                )
                if email_addr:
                    _send_error_email(
                        email_addr,
                        f"{cluster_prefix}Job {SLURM_JOB_ID} on excluded node(s): {sorted(bad_nodes)}",
                        f"Cluster: {cluster}\n"
                        f"Job ID: {SLURM_JOB_ID}\n"
                        f"Job name: {job_name}\n"
                        f"Current nodes: {current_nodes}\n"
                        f"Excluded node(s): {sorted(bad_nodes)}\n"
                        f"\n"
                        f"This job landed on node(s) that previously failed with NCCL/SIGABRT,\n"
                        f"but the job is not requeueable (Requeue=0).\n"
                        f"Consider resubmitting with: sbatch --requeue\n"
                        f"\n"
                        f"Exclude list: {exclude_param}\n",
                        logger_instance=_log,
                    )
                # Wait before deleting lock
                time.sleep(t_sleep_max - t_sleep + 5)
            else:
                # Requeue, then update ExcNodeList
                _log.info(f"[stale-sentinel] Requeuing job {SLURM_JOB_ID}...")
                result = subprocess.run(
                    ["scontrol", "requeue", SLURM_JOB_ID],
                    capture_output=True,
                    text=True,
                )
                if result.returncode != 0 and "pending" not in result.stderr.strip().lower():
                    _log.error(
                        f"[stale-sentinel] Failed to requeue job {SLURM_JOB_ID}"
                        f" (rc={result.returncode}): {result.stderr.strip()}"
                    )
                    # Wait before deleting lock
                    time.sleep(t_sleep_max - t_sleep + 5)
                else:
                    requeue_succeeded = True
                    # Signal to other ranks that requeue succeeded
                    try:
                        Path(requeue_signal).touch()
                    except Exception:
                        pass
                    _log.info(f"[stale-sentinel] Job {SLURM_JOB_ID} requeued successfully.")

                    # Update ExcNodeList on the now-PENDING job
                    effective_param = _compute_effective_exclude_param(
                        exclude_param,
                        SLURM_JOB_ID,
                        merge_exc_node_list,
                        tracked_nodes=tracked_nodes,
                        scontrol_output=scontrol_output,
                        logger=_log,
                    )
                    _apply_exc_node_list_update(SLURM_JOB_ID, effective_param, logger=_log)

                    if email_addr:
                        _send_error_email(
                            email_addr,
                            f"{cluster_prefix}Job {SLURM_JOB_ID} self-requeued:"
                            f" landed on excluded node(s) {sorted(bad_nodes)}",
                            f"Cluster: {cluster}\n"
                            f"Job ID: {SLURM_JOB_ID}\n"
                            f"Job name: {job_name}\n"
                            f"Current nodes: {current_nodes}\n"
                            f"Excluded node(s) detected: {sorted(bad_nodes)}\n"
                            f"\n"
                            f"A previous job failed with NCCL timeout (SIGABRT) on these node(s).\n"
                            f"This job was automatically requeued to avoid them.\n"
                            f"\n"
                            f"ExcNodeList: {effective_param}\n"
                            f"Statistics: {node_tracker.get_statistics()}\n",
                            logger_instance=_log,
                        )

                    # Wait before deleting lock, to block other ranks from also requeuing
                    time.sleep(t_sleep_max - t_sleep + 5)

    # For non-lock-holding ranks, check the signal file to see if requeue happened.
    if not created_lock:
        requeue_succeeded = Path(requeue_signal).exists()

    if requeue_succeeded:
        # Requeue happened (by this rank or another).
        # Wait for SLURM to kill us, then exit gracefully.
        _log.info("[stale-sentinel] Waiting for requeued job to start...")
        time.sleep(300)
        raise SystemExit("[stale-sentinel] Exiting: job was requeued to avoid excluded node(s).")


def _run_sacct_query(cmd, _log):
    """
    Run a sacct command and return stdout, or empty string on failure.

    Parameters
    ----------
    cmd : list of str
        The sacct command and arguments.
    _log : logging.Logger
        Logger instance.

    Returns
    -------
    str
        The stdout output, or empty string on failure.
    """
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            _log.warning(f"sacct query failed (rc={result.returncode}): {result.stderr.strip()}")
            return ""
        return result.stdout
    except FileNotFoundError:
        _log.debug("sacct not available")
        return ""
    except Exception as exc:
        _log.warning(f"sacct query failed: {exc}")
        return ""


def check_instant_job_failures(
    node_tracker=None,
    lookback_minutes=60,
    user_lookback_minutes=1440,
    max_duration_seconds=1,
    error_type="SLURM_INSTANT_FAIL",
    _log=None,
):
    """
    Detect recent SLURM jobs that failed instantly (before Python code could run).

    Queries ``sacct`` for jobs that FAILED/NODE_FAIL with very short duration,
    indicating broken nodes that kill jobs before any error handler runs.
    Records failures for the nodes involved so they get excluded from future jobs.

    Runs two queries:

    1. **All users, recent** (last ``lookback_minutes``): catches broken nodes
       regardless of who hit them first.
    2. **Current user, longer window** (last ``user_lookback_minutes``): catches
       our own instant failures even if they happened hours ago.

    Should be called from the submission script (e.g. ``main_distributed.py``)
    before computing the exclude list, since these failures happen before
    ``slurm_error_handler`` has a chance to run.

    Parameters
    ----------
    node_tracker : NodeFailureTracker, optional
        Tracker instance. If None, creates a default one.
    lookback_minutes : int, default=60
        How far back to search for all-user failures.
    user_lookback_minutes : int, default=1440
        How far back to search for current user's failures (default: 24h).
    max_duration_seconds : int, default=1
        Maximum job duration (in seconds) to consider as an "instant" failure.
    error_type : str, default="SLURM_INSTANT_FAIL"
        Error type string to record in the TSV.
    _log : logging.Logger, optional
        Logger instance. If None, uses the module logger.

    Returns
    -------
    list of tuple
        ``(job_id, nodes, state, exit_code)`` for each instant failure detected.
    """
    if _log is None:
        _log = logging.getLogger(__name__)
    if node_tracker is None:
        node_tracker = NodeFailureTracker()

    sacct_format = "--format=JobIDRaw,State,ExitCode,NodeList,Elapsed"
    # Don't use --state filter; some SLURM versions silently return nothing.
    # Filter by state in Python instead.
    sacct_common = ["sacct", sacct_format, "--noheader", "--parsable2"]

    # Query 1: All users, recent window
    all_users_output = _run_sacct_query(
        sacct_common + ["--allusers", f"--starttime=now-{lookback_minutes}minutes"],
        _log,
    )

    # Query 2: Current user, longer window
    user = os.environ.get("USER", os.environ.get("SLURM_JOB_USER", ""))
    user_output = ""
    if user:
        user_output = _run_sacct_query(
            sacct_common + ["--user", user, f"--starttime=now-{user_lookback_minutes}minutes"],
            _log,
        )

    # Track which job IDs are from our own user (trusted) vs other users (need validation)
    own_job_ids = set()
    for line in user_output.strip().splitlines():
        parts = line.split("|")
        if parts and "." not in parts[0]:
            own_job_ids.add(parts[0])

    # Merge and deduplicate lines
    all_lines = set()
    for output in (all_users_output, user_output):
        for line in output.strip().splitlines():
            if line:
                all_lines.add(line)

    instant_failures = []
    seen_job_ids = set()

    for line in sorted(all_lines):
        parts = line.split("|")
        if len(parts) < 5:
            continue

        job_id_raw, state, exit_code, nodelist, elapsed = parts[:5]

        # Skip sub-steps (batch, extern, etc.)
        if "." in job_id_raw:
            continue

        # Filter by state in Python (sacct --state is unreliable on some clusters)
        state_upper = state.split()[0].upper()  # Handle "CANCELLED by 12345"
        if state_upper not in ("FAILED", "NODE_FAIL"):
            continue

        if job_id_raw in seen_job_ids:
            continue
        seen_job_ids.add(job_id_raw)

        # Parse elapsed time (format: [D-]HH:MM:SS)
        try:
            time_parts = elapsed.split("-")
            if len(time_parts) == 2:
                days = int(time_parts[0])
                hms = time_parts[1]
            else:
                days = 0
                hms = time_parts[0]
            h, m, s = hms.split(":")
            total_seconds = days * 86400 + int(h) * 3600 + int(m) * 60 + int(s)
        except (ValueError, IndexError):
            continue

        if total_seconds > max_duration_seconds:
            continue

        # Skip if no node info or unassigned
        if not nodelist or nodelist in ("None", "None assigned"):
            continue

        # Expand compressed nodelist (e.g., "kn[107,164]" -> "kn107,kn164")
        expanded = _expand_hostlist(nodelist)
        nodes = [n.strip() for n in expanded.split(",") if n.strip()]

        if not nodes:
            continue

        # Skip if already recorded (any error type — avoids double-recording
        # jobs already handled by slurm_error_handler with a different error_type)
        existing_count = node_tracker.count_failures(job_id_raw)
        if existing_count > 0:
            continue

        if job_id_raw in own_job_ids:
            # For our own jobs, check if the log file exists. If it does,
            # Python ran and slurm_error_handler should have caught the error.
            # Only report as instant failure if no log file was created.
            stdout_path = _resolve_stdout_path(job_id_raw)
            if stdout_path:
                _log.debug(f"Skipping own job {job_id_raw}: log file exists ({stdout_path})")
                continue
        else:
            # Check each node for recent successful jobs via sacct
            still_bad = []
            for n in nodes:
                check_output = _run_sacct_query(
                    sacct_common + ["--allusers", f"--starttime=now-{lookback_minutes}minutes", f"--nodelist={n}"],
                    _log,
                )
                node_had_success = False
                for check_line in check_output.strip().splitlines():
                    check_parts = check_line.split("|")
                    if len(check_parts) < 5 or "." in check_parts[0]:
                        continue
                    if check_parts[1].split()[0].upper() == "COMPLETED":
                        node_had_success = True
                        break
                if not node_had_success:
                    still_bad.append(n)
            if not still_bad:
                _log.debug(f"Skipping other-user job {job_id_raw}: all nodes have had successful jobs since")
                continue
            nodes = still_bad

        _log.warning(
            f"Detected instant job failure: job={job_id_raw} state={state}"
            f" exit={exit_code} nodes={nodes} elapsed={elapsed}"
        )
        node_tracker.record_failure(nodes, job_id=job_id_raw, error_type=error_type)

        # Fetch detailed sacct output for the email
        sacct_detail = _run_sacct_query(
            [
                "sacct",
                "-j",
                job_id_raw,
                "--format=JobID,JobName,State,ExitCode,Reason,NodeList,Start,End",
            ],
            _log,
        ).strip()
        instant_failures.append((job_id_raw, nodes, state, exit_code, sacct_detail))

    if instant_failures:
        _log.warning(f"Recorded {len(instant_failures)} instant job failure(s) from sacct")

        # Send a single summary email for all detected instant failures
        cluster = _resolve_cluster_name()
        cluster_prefix = f"[{cluster}] " if cluster else ""
        current_job_id = os.environ.get("SLURM_JOB_ID")
        # Resolve email: use current job's scontrol if available, otherwise
        # skip scontrol (no job to query on the login node) and rely on
        # env var / config file fallbacks.
        email_addr = _resolve_email_address(current_job_id or "0", scontrol_output="" if not current_job_id else None)
        if email_addr:
            all_nodes = sorted({n for _, nodes, _, _, _ in instant_failures for n in nodes})

            detail_sections = []
            for jid, nodes, st, ec, sacct_out in instant_failures:
                section = f"  Job {jid}: nodes {nodes} (state={st}, exit={ec})"
                if sacct_out:
                    section += f"\n\n{sacct_out}"
                detail_sections.append(section)
            detail = "\n\n".join(detail_sections)

            exclude_param = node_tracker.get_exclude_param()

            _send_error_email(
                email_addr,
                f"{cluster_prefix}Instant job failure(s) detected on {','.join(all_nodes)}",
                f"Cluster: {cluster}\n"
                f"Detected by: Job {current_job_id or 'submission script'}\n"
                f"Error type: {error_type}\n"
                f"\n"
                f"The following job(s) failed instantly (Elapsed <= {max_duration_seconds}s),\n"
                f"indicating broken nodes that killed the job before Python could run:\n"
                f"\n"
                f"{detail}\n"
                f"\n"
                f"These failures have been recorded. Updated exclude list: {exclude_param}\n"
                f"Statistics: {node_tracker.get_statistics()}\n",
                logger_instance=_log,
            )

    return instant_failures


@contextmanager
def slurm_error_handler(logger=None, node_tracker=None, merge_exc_node_list="dynamic", max_restarts=3):
    """
    Context manager for handling SLURM job errors with automatic requeue on hardware errors.

    Parameters
    ----------
    logger : logging.Logger, optional
        Logger instance. If None, uses the module logger.
    node_tracker : NodeFailureTracker, optional
        Tracker instance. If None, creates a default one.
    merge_exc_node_list : str, default="dynamic"
        Merge strategy for combining the tracker's exclude list with each
        job's existing ExcNodeList:

        - ``"dynamic"`` — use tracker history to drop expired auto-exclusions
          while preserving manually-added nodes.
        - ``"union"`` — simple union of new and existing lists.
        - ``"overwrite"`` — replace existing list entirely.
    max_restarts : int, default=3
        Maximum number of restarts before treating a recoverable error as
        unrecoverable. Prevents infinite requeue loops when the error is
        caused by code/configuration rather than a bad node. Set to None
        to disable.
    """
    _log = logger if logger is not None else logging.getLogger(__name__)

    if node_tracker is None:
        node_tracker = NodeFailureTracker()

    # Only rank 0 runs pre-flight checks (sentinel detection, sacct queries,
    # TSV writes, email notifications). Other ranks skip to avoid races and
    # duplicate recordings.
    global_rank = int(os.environ.get("SLURM_PROCID", "0"))
    if global_rank == 0:
        # Check for stale DDP sentinels from a previous NCCL abort (SIGABRT).
        # These are left behind when the NCCL watchdog kills the process during
        # DDP init, bypassing Python's try/except.
        try:
            stale = check_stale_ddp_sentinels(node_tracker=node_tracker)
            if stale:
                _log.warning(f"Recorded {len(stale)} stale DDP sentinel(s) from prior NCCL abort")
                _handle_stale_sentinels(
                    stale_failures=stale,
                    node_tracker=node_tracker,
                    merge_exc_node_list=merge_exc_node_list,
                    logger=_log,
                )
        except Exception as exc:
            _log.warning(f"Failed to check stale DDP sentinels: {exc}")

        # Check sacct for recent jobs that died instantly (broken nodes that kill
        # jobs before Python runs). Also runs at submission time in main_distributed.py,
        # but running here too covers jobs launched directly via sbatch.
        try:
            check_instant_job_failures(node_tracker=node_tracker, _log=_log)
        except Exception as exc:
            _log.warning(f"Failed to check instant job failures: {exc}")

    try:
        yield
        # Success path - only executes if no exception was raised
        node_tracker.record_success()

    except Exception as e:
        error_type = type(e).__name__
        tb_str = traceback.format_exc()

        SLURM_JOB_ID = os.environ.get("SLURM_JOB_ID", "unknown")
        node = os.environ.get("SLURMD_NODENAME", "unknown")
        cluster = _resolve_cluster_name()
        cluster_prefix = f"[{cluster}] " if cluster else ""

        if SLURM_JOB_ID == "unknown" or node == "unknown":
            _log.warning(
                f"SLURM env vars missing (SLURM_JOB_ID={SLURM_JOB_ID}, SLURMD_NODENAME={node});"
                " skipping requeue/scancel"
            )
            raise

        recoverable = is_recoverable_error(e)
        scontrol_output = _query_scontrol_job(SLURM_JOB_ID)
        reclassify_reason = None
        inter_node = _is_inter_node_error(e)
        if inter_node:
            all_job_nodes = node_tracker.get_current_nodes() or [node]
            node_display = ",".join(all_job_nodes)
        else:
            all_job_nodes = [node]
            node_display = node

        if recoverable:
            # Check if this job+error_type has already failed too many times
            if max_restarts is not None:
                prior_failures = node_tracker.count_failures(SLURM_JOB_ID, error_type=error_type)
                failure_number = prior_failures + 1  # Including this attempt
                if failure_number >= max_restarts:
                    reclassify_reason = (
                        f"This is failure #{failure_number} with {error_type} for this job"
                        f" (limit: {max_restarts}).\n"
                        f"The error is likely caused by code or configuration, not a bad node.\n"
                    )
                    _log.error(
                        f"Job {SLURM_JOB_ID}: {error_type} failure #{failure_number}"
                        f" (max_restarts={max_restarts}), treating as unrecoverable"
                    )
                    recoverable = False

            # Check if this is an external connectivity error on a node without internet
            if recoverable and _is_external_connection_error(e) and not _has_internet_access():
                reclassify_reason = (
                    "This node has no internet access. The connection error is a\n"
                    "configuration issue, not a node-specific hardware problem.\n"
                    "Hint: run 'wandb offline' before submitting jobs on clusters\n"
                    "without internet on compute nodes.\n"
                )
                _log.error("No internet on this node; external connection error is a configuration issue")
                recoverable = False

        if not recoverable:
            _log.error(f"Unrecoverable error detected for job={SLURM_JOB_ID} node={node} error={error_type}")
            _log.error(f"({error_type}): {e}")
            _log.info("Job will not be requeued")

            # Send email notification before cancelling (must not prevent scancel)
            try:
                email_addr = _resolve_email_address(SLURM_JOB_ID, scontrol_output=scontrol_output)
                if email_addr:
                    job_name = _resolve_job_name(SLURM_JOB_ID, scontrol_output=scontrol_output)
                    log_files = _resolve_log_files(SLURM_JOB_ID, scontrol_output=scontrol_output)
                    reason_msg = reclassify_reason or (
                        "This error type appears to be unrecoverable and requires manual investigation.\n"
                    )
                    context_str = ""
                    stdout_path = _resolve_stdout_path(SLURM_JOB_ID, scontrol_output=scontrol_output)
                    if stdout_path:
                        context = _extract_pre_error_context(stdout_path, error_type)
                        if context:
                            context_str = f"\n--- stdout context (last lines before error) ---\n{context}\n---\n"
                    _send_error_email(
                        email_addr,
                        f"{cluster_prefix}Job {SLURM_JOB_ID} CRASHED: {error_type} on {node_display}",
                        f"Cluster: {cluster}\n"
                        f"Job ID: {SLURM_JOB_ID}\n"
                        f"Job name: {job_name}\n"
                        f"Reporting node: {node}\n"
                        f"Job nodes: {node_display}\n"
                        f"Error type: {error_type}\n"
                        f"Error message: {e}\n"
                        f"\n"
                        f"{reason_msg}"
                        f"{context_str}"
                        f"\nTraceback:\n{tb_str}",
                        logger_instance=_log,
                        attachments=log_files,
                    )
            except Exception as email_exc:
                _log.warning(f"Failed to send error notification email: {email_exc}")

            subprocess.run(["scancel", SLURM_JOB_ID], check=True)
            raise

        _log.error(f"Recoverable error detected for job={SLURM_JOB_ID} node={node} error={error_type}")
        _log.error(f"({error_type}): {e}")

        local_rank = int(os.environ["SLURM_LOCALID"])
        world_size = int(os.environ["SLURM_NTASKS"])
        local_size = int(os.environ.get("SLURM_NTASKS_PER_NODE", world_size))

        t_sleep_max = min(local_size, 30)
        t_sleep = t_sleep_max * local_rank / local_size
        time.sleep(t_sleep)

        # For inter-node errors, use a job-level lock so only one node handles
        # recording/requeuing (avoids N nodes each recording all N nodes).
        # For single-node errors, use a per-node lock as before.
        if inter_node:
            nodes_key = "_".join(sorted(all_job_nodes))
            lock_fname = f".{SLURM_JOB_ID}.{nodes_key}.lock"
        else:
            lock_fname = f".{SLURM_JOB_ID}.{node}.lock"
        requeue_succeeded = False

        with once_lock(lock_fname) as created_lock:
            if not created_lock:
                _log.info("Another worker is already handling the failure report")
            else:
                # For inter-node errors, record failure for all nodes in the job
                # since the problem could be on any node (e.g., node A didn't boot,
                # node B reports the DDP init failure).
                if inter_node:
                    _log.info(f"Inter-node error: recording failure for all job nodes {all_job_nodes}")
                else:
                    _log.info(f"Recording failure on node {node}")
                node_tracker.record_failure(all_job_nodes, job_id=SLURM_JOB_ID, error_type=error_type)
                stats = node_tracker.get_statistics()
                _log.info(f"Updated failure statistics: {stats}")

                # Query scontrol once for both requeueability check and email resolution
                scontrol_output = _query_scontrol_job(SLURM_JOB_ID)

                # Check if the job is requeueable
                requeueable = _is_job_requeueable(SLURM_JOB_ID, scontrol_output=scontrol_output)

                exclude_str = "ExcNodeList was not updated."
                exclude_param = node_tracker.get_exclude_param()

                # Compute tracked nodes once for dynamic merge (used for both current and pending jobs)
                tracked_nodes = None
                if merge_exc_node_list == "dynamic":
                    tracked_nodes = node_tracker.get_all_tracked_nodes()

                if requeueable is False:
                    _log.warning(
                        f"Job {SLURM_JOB_ID} is not requeueable (Requeue=0)."
                        " Submit with 'sbatch --requeue' to enable automatic requeuing."
                    )
                    status = "failed (not requeueable)"
                    requeue_str = (
                        "but could not be requeued because the job was not marked as requeueable.\n"
                        "To enable automatic requeuing on node failures, resubmit with: sbatch --requeue"
                    )
                else:
                    _log.info(f"Requeuing job {SLURM_JOB_ID}...")

                    # Requeue first, then update ExcNodeList.
                    # scontrol update ExcNodeList only works on PENDING jobs (not RUNNING), so we must requeue to
                    # transition the job to PENDING first. SLURM adds a delay before the requeued job is eligible
                    # to run, giving us time to update ExcNodeList.
                    result = subprocess.run(
                        ["scontrol", "requeue", SLURM_JOB_ID],
                        capture_output=True,
                        text=True,
                    )
                    if result.returncode != 0:
                        stderr = result.stderr.strip().lower()
                        if "pending" in stderr:
                            # Another worker already requeued this job — treat as success
                            _log.info(f"Job {SLURM_JOB_ID} is already pending (requeued by another worker)")
                            requeue_succeeded = True
                            status = "failed and requeued"
                            requeue_str = "and was already requeued by another worker."
                        else:
                            _log.error(f"Failed to requeue job {SLURM_JOB_ID} (rc={result.returncode})")
                            status = "FAILED (requeue failed)"
                            requeue_str = f"but could not be requeued.\nRequeue error: {result.stderr.strip()}"
                    else:
                        requeue_succeeded = True
                        status = "failed and requeued"
                        requeue_str = "and was successfully requeued."

                if requeue_succeeded and exclude_param:
                    # Now the job is PENDING — update ExcNodeList.
                    effective_param = _compute_effective_exclude_param(
                        exclude_param,
                        SLURM_JOB_ID,
                        merge_exc_node_list,
                        tracked_nodes=tracked_nodes,
                        scontrol_output=scontrol_output,
                        logger=_log,
                    )
                    if _apply_exc_node_list_update(SLURM_JOB_ID, effective_param, logger=_log):
                        exclude_str = f"ExcNodeList updated to: {effective_param}"
                    else:
                        exclude_str = (
                            f"WARNING: Failed to update ExcNodeList."
                            " The job may run on excluded nodes."
                            " To manually fix run:\nscontrol update"
                            f" jobid={SLURM_JOB_ID}"
                            f" ExcNodeList={effective_param}"
                        )

                # Propagate ExcNodeList to other pending jobs
                if exclude_param:
                    try:
                        pending_summary = update_pending_jobs_exclude_list(
                            exclude_param,
                            SLURM_JOB_ID,
                            merge=merge_exc_node_list,
                            tracked_nodes=tracked_nodes,
                            logger=_log,
                        )
                    except Exception as exc:
                        pending_summary = f"Error updating ExcNodeList for pending jobs: {exc}"
                        _log.warning(pending_summary)
                    exclude_str += "\n" + pending_summary

                # Send email notification (must not prevent requeue)
                try:
                    email_addr = _resolve_email_address(SLURM_JOB_ID, scontrol_output=scontrol_output)
                    if email_addr:
                        job_name = _resolve_job_name(SLURM_JOB_ID, scontrol_output=scontrol_output)
                        log_files = _resolve_log_files(SLURM_JOB_ID, scontrol_output=scontrol_output)
                        context_str = ""
                        stdout_path = _resolve_stdout_path(SLURM_JOB_ID, scontrol_output=scontrol_output)
                        if stdout_path:
                            context = _extract_pre_error_context(stdout_path, error_type)
                            if context:
                                context_str = f"\n--- stdout context (last lines before error) ---\n{context}\n---\n"
                        inter_node_str = ""
                        if inter_node:
                            inter_node_str = (
                                f"\nInter-node communication error:"
                                f" all job nodes {all_job_nodes} recorded as failed.\n"
                            )
                        _send_error_email(
                            email_addr,
                            f"{cluster_prefix}Job {SLURM_JOB_ID} {status}: {error_type} on {node_display}",
                            f"Cluster: {cluster}\n"
                            f"Job ID: {SLURM_JOB_ID}\n"
                            f"Job name: {job_name}\n"
                            f"Reporting node: {node}\n"
                            f"Job nodes: {node_display}\n"
                            f"Error type: {error_type}\n"
                            f"Error message: {e}\n"
                            f"{inter_node_str}"
                            f"\n"
                            f"The job failed on {node} {requeue_str}\n"
                            f"{exclude_str}\n"
                            f"\n"
                            f"Excluded nodes: {stats.get('excluded_nodes', [])}\n"
                            f"Statistics: {stats}\n"
                            f"{context_str}"
                            f"\nTraceback:\n{tb_str}",
                            logger_instance=_log,
                            attachments=log_files,
                        )
                except Exception as email_exc:
                    _log.warning(f"Failed to send error notification email: {email_exc}")

                # Wait before deleting the lock file, to block other workers on the node from reporting the error
                time.sleep(t_sleep_max - t_sleep + 5)

        if requeue_succeeded or not created_lock:
            _log.info("Waiting for job to be requeued.")
            time.sleep(300)
        raise


def api():
    import argparse

    parser = argparse.ArgumentParser(description="Manually report a SLURM failure event.")
    parser.add_argument(
        "nodes",
        type=str,
        nargs="+",
        help="Nodes involved in the event",
    )
    parser.add_argument(
        "--job-id",
        type=str,
        default=None,
        help="SLURM job ID (default: auto-detect from SLURM_JOB_ID env var)",
    )
    parser.add_argument(
        "--error-type",
        type=str,
        default=None,
        help="Error type (default: 'unknown')",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    logger.info(f"Recording failure for nodes: {args.nodes}")
    node_tracker = NodeFailureTracker()
    node_tracker.record_failure(nodes=args.nodes, job_id=args.job_id, error_type=args.error_type)

    stats = node_tracker.get_statistics()
    logger.info(f"Node failure statistics: {stats}")


if __name__ == "__main__":
    api()
