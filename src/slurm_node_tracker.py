#!/usr/bin/env python3

r"""
SLURM Node Failure Tracker

Tracks node failures over time and manages exclusion lists for job requeuing.
Automatically expires old failures and resets on successful runs.
Thread-safe and multi-process safe using filelock.
"""

import json
import logging
import os
import random
import re
import socket
import string
import subprocess
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

_DEFAULT_STATE_FILE = Path.home() / ".slurm_node_failures.json"


class NodeFailureTracker:
    """Track and manage SLURM node failures with automatic expiration and exponential backoff."""

    def __init__(
        self,
        state_file: Path = _DEFAULT_STATE_FILE,
        history_window_days: float = 30.0,
        max_exclude_nodes: int = 32,
        min_failure_count: int = 1,
        backoff_base_hours: float = 12.0,
        backoff_multiplier: float = 2.0,
        backoff_max_hours: float = 336.0,  # 2 weeks
        clear_failures_on_success: bool = False,
        exclude_mode: str = "since_success",
    ):
        """
        Initialize the node failure tracker.

        Args:
            state_file: Path to JSON file for persisting failure data
            history_window_days: Historical window for tracking total failures (for backoff)
            max_exclude_nodes: Maximum number of nodes to exclude at once
            min_failure_count: Minimum failures needed before excluding a node
            backoff_base_hours: Base exclusion duration for first failure
            backoff_multiplier: Multiplier for exponential backoff (e.g., 2.0 = double each time)
            backoff_max_hours: Maximum exclusion duration (cap for exponential growth)
            clear_failures_on_success: Whether to clear failures for successful nodes
            exclude_mode: Either "time_window" (fixed time period) or "since_success"
                (since last success within max period)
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

        if exclude_mode not in ("time_window", "since_success"):
            raise ValueError("exclude_mode must be either 'time_window' or 'since_success'")

    def _calculate_exclusion_duration(self, failure_count: int) -> float:
        """
        Calculate how long to exclude a node based on failure count.

        Uses exponential backoff: base * (multiplier ^ (count - 1))

        Examples (with base=12h, multiplier=2.0):
        - 1 failure: 12 hours
        - 2 failures: 24 hours
        - 3 failures: 48 hours
        - 4 failures: 96 hours
        - 5 failures: 192 hours (8 days)
        - 6+ failures: 336 hours (2 weeks, capped)

        Args:
            failure_count: Number of failures in history window

        Returns:
            Exclusion duration in hours
        """
        if failure_count < 1:
            return 0.0

        duration = self.backoff_base_hours * (self.backoff_multiplier ** (failure_count - 1))
        return min(duration, self.backoff_max_hours)

    def get_current_nodes(self) -> List[str]:
        """
        Get list of nodes currently allocated to this job.

        Returns:
            List of node names (e.g., ['kn084', 'kn101'])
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

        Args:
            nodelist: SLURM nodelist string

        Returns:
            List of individual node names
        """
        nodes = []

        if not nodelist:
            return nodes

        # Handle bracket notation
        if "[" in nodelist:
            match = re.match(r"(\w+)\[([^\]]+)\]", nodelist)
            if match:
                prefix = match.group(1)
                node_spec = match.group(2)

                for part in node_spec.split(","):
                    if "-" in part:
                        # Range: 084-086
                        start, end = part.split("-")
                        # Preserve leading zeros
                        width = len(start)
                        for i in range(int(start), int(end) + 1):
                            nodes.append(f"{prefix}{i:0{width}d}")
                    else:
                        # Single node: 084
                        nodes.append(f"{prefix}{part}")
        else:
            # Single node without brackets
            nodes.append(nodelist)

        return nodes

    def record_failure(self, nodes: Optional[List[str]] = None) -> None:
        """
        Record a failure for the given nodes (or current nodes if none specified).

        Args:
            nodes: List of node names that failed. If None, uses current job nodes.
        """
        if nodes is None:
            nodes = self.get_current_nodes()

        if not nodes:
            logger.warning("No nodes to record failure for")
            return

        logger.info(f"Recording failure for nodes: {nodes}")

        # Load existing data
        data = self._load_data()

        current_time = datetime.now()

        # Update failure records
        for node in nodes:
            if node not in data["nodes"]:
                data["nodes"][node] = {
                    "node": node,
                    "failures": [],
                }

            # Add this failure with timestamp
            data["nodes"][node]["failures"].append(current_time.isoformat())

        data["last_updated"] = current_time.isoformat()

        # Save
        self._save_data(data)

    def record_success(self) -> None:
        """
        Record a successful run for the current node(s), clearing failures if configured.
        """
        # Don't do anything on a  success
        return
        current_nodes = self.get_current_nodes()
        if not current_nodes:
            logger.warning("No current nodes to record success for")
            return

        logger.info(f"Recording successful run for nodes: {current_nodes}")

        data = self._load_data()

        current_time = datetime.now()

        # Record success for the current nodes
        for node in current_nodes:
            if node not in data["nodes"]:
                data["nodes"][node] = {
                    "node": node,
                    "failures": [],
                    "successes": [],
                }

            # Record the success timestamp
            if "successes" not in data["nodes"][node]:
                data["nodes"][node]["successes"] = []
            data["nodes"][node]["successes"].append(current_time.isoformat())

            # Optionally clear failures
            if self.clear_failures_on_success:
                data["nodes"][node]["failures"] = []
                logger.info(f"Cleared failures for node {node}")
            else:
                logger.info(f"Recorded success for node {node}")

        data["last_updated"] = current_time.isoformat()
        self._save_data(data)

    def _get_node_failure_cutoff(self, node_data: Dict, current_time: datetime) -> datetime:
        """
        Get the cutoff time for counting failures for a node based on exclude mode.

        Args:
            node_data: The node's data dictionary
            current_time: Current time

        Returns:
            datetime of the cutoff point
        """
        max_history_cutoff = current_time - timedelta(days=self.history_window_days)

        if self.exclude_mode == "time_window":
            return max_history_cutoff

        # "since_success" mode: use most recent success or max history, whichever is later
        successes = node_data.get("successes", [])
        if not successes:
            return max_history_cutoff

        try:
            last_success = max(datetime.fromisoformat(ts) for ts in successes)
            return max(last_success, max_history_cutoff)
        except (ValueError, TypeError):
            return max_history_cutoff

    def get_excluded_nodes(self) -> List[str]:
        """
        Get list of nodes that should be excluded based on recent failures with exponential backoff.

        Exclusion mode determines how failures are counted:
        - "time_window": Count failures in last history_window_days (fixed time period)
        - "since_success": Count failures since last success or history_window_days, whichever is more recent

        Nodes are excluded for a duration that increases exponentially with failure count:
        - More failures = longer exclusion period
        - Recent failures within the exponentially-calculated period trigger exclusion

        Returns:
            List of node names to exclude
        """
        data = self._load_data()
        current_time = datetime.now()
        node_scores = []

        for node_name, node_data in data["nodes"].items():
            node_cutoff = self._get_node_failure_cutoff(node_data, current_time)

            # Parse and filter failures to cutoff
            historical_failures = []
            for failure_timestamp in node_data.get("failures", []):
                try:
                    fail_time = datetime.fromisoformat(failure_timestamp)
                    if fail_time > node_cutoff:
                        historical_failures.append(fail_time)
                except (ValueError, TypeError):
                    logger.warning(f"Invalid failure timestamp for {node_name}: {failure_timestamp}")

            if not historical_failures or len(historical_failures) < self.min_failure_count:
                continue

            # Calculate exclusion period based on failure count
            failure_count = len(historical_failures)
            exclusion_hours = self._calculate_exclusion_duration(failure_count)
            most_recent_failure = max(historical_failures)
            time_since_failure = (current_time - most_recent_failure).total_seconds() / 3600

            # Only exclude if still within backoff period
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

        # Sort by failure count (descending), then by recency (ascending)
        node_scores.sort(key=lambda x: (-x["failure_count"], x["time_since_failure"]))

        # Limit to max_exclude_nodes
        excluded = [item["node"] for item in node_scores[: self.max_exclude_nodes]]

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

        Returns:
            Comma-separated node list for --exclude parameter, or None if no exclusions
        """
        excluded = self.get_excluded_nodes()
        if excluded:
            return ",".join(excluded)
        return None

    def get_statistics(self) -> Dict:
        """
        Get statistics about tracked nodes.

        Returns:
            Dictionary with statistics
        """
        data = self._load_data()
        current_time = datetime.now()

        total_nodes = len(data["nodes"])
        nodes_in_backoff = 0
        total_failures = 0
        backoff_details = []

        for node_name, node_data in data["nodes"].items():
            node_cutoff = self._get_node_failure_cutoff(node_data, current_time)

            # Parse and filter failures to cutoff
            historical_failures = []
            for failure_timestamp in node_data.get("failures", []):
                try:
                    fail_time = datetime.fromisoformat(failure_timestamp)
                    if fail_time > node_cutoff:
                        historical_failures.append(fail_time)
                except (ValueError, TypeError):
                    continue

            if not historical_failures:
                continue

            failure_count = len(historical_failures)
            total_failures += failure_count

            # Check if in backoff period
            most_recent = max(historical_failures)
            time_since = (current_time - most_recent).total_seconds() / 3600
            exclusion_hours = self._calculate_exclusion_duration(failure_count)

            if time_since < exclusion_hours:
                nodes_in_backoff += 1
                backoff_details.append(
                    {"node": node_name, "failures": failure_count, "hours_remaining": exclusion_hours - time_since}
                )

        return {
            "total_nodes_tracked": total_nodes,
            "nodes_in_backoff_period": nodes_in_backoff,
            "total_failures_in_history": total_failures,
            "history_window_days": self.history_window_days,
            "exclude_mode": self.exclude_mode,
            "backoff_base_hours": self.backoff_base_hours,
            "backoff_multiplier": self.backoff_multiplier,
            "excluded_nodes": self.get_excluded_nodes(),
            "backoff_details": backoff_details[:5],  # Show top 5
        }

    def cleanup_old_data(self) -> None:
        """
        Remove failure records older than the history window.
        """
        data = self._load_data()

        current_time = datetime.now()
        history_cutoff = current_time - timedelta(days=self.history_window_days)

        nodes_to_remove = []

        for node_name, node_data in data["nodes"].items():
            # Filter to only failures in history window
            recent_failures = []
            for failure_timestamp in node_data.get("failures", []):
                try:
                    fail_time = datetime.fromisoformat(failure_timestamp)
                    if fail_time > history_cutoff:
                        recent_failures.append(failure_timestamp)
                except (ValueError, TypeError):
                    continue

            if recent_failures:
                node_data["failures"] = recent_failures
            else:
                # No failures in history window - mark for removal
                nodes_to_remove.append(node_name)

        # Remove nodes with no recent failures
        for node_name in nodes_to_remove:
            del data["nodes"][node_name]

        if nodes_to_remove:
            logger.info(
                f"Cleaned up {len(nodes_to_remove)} nodes with no failures in last {self.history_window_days} days"
            )

        data["last_updated"] = current_time.isoformat()
        self._save_data(data)

    def _load_data(self) -> Dict:
        """
        Load failure data from state file.

        Returns:
            Dictionary with node failure data
        """
        if not self.state_file.exists():
            return {
                "nodes": {},
                "created": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
            }

        try:
            with open(self.state_file, "r") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"Corrupted state file, creating new one: {e}")
            return {
                "nodes": {},
                "created": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
            }
        except Exception as e:
            logger.error(f"Error loading state file: {e}")
            return {
                "nodes": {},
                "created": datetime.now().isoformat(),
                "last_updated": datetime.now().isoformat(),
            }

    def _save_data(self, data: Dict) -> None:
        """
        Save failure data to state file.

        Args:
            data: Dictionary with node failure data to save
        """
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

        # Write to temporary file first, in case of collision with other workers
        salt = "".join(random.choices(string.ascii_letters + string.digits, k=8))
        temp_file = str(self.state_file) + "." + salt + ".tmp"
        try:
            with open(temp_file, "w") as f:
                json.dump(data, f, indent=2)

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


def is_recoverable_error(exception: Exception) -> bool:
    """
    Determine if an exception is recoverable (should trigger requeue).

    Args:
        exception: The exception to check

    Returns:
        True if the error is recoverable, False otherwise
    """
    error_str = str(exception).lower()
    error_type = type(exception).__name__

    # Recoverable error patterns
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
        "Run initialization has timed out",
    ]

    # Recoverable error types
    recoverable_types = [
        "BrokenPipeError",
        "ConnectionError",
        "TimeoutError",
        "wandb.errors.CommError",
    ]

    # Check patterns
    if any(pattern in error_str for pattern in recoverable_patterns):
        return True

    # Check types
    if error_type in recoverable_types:
        return True

    return False


@contextmanager
def once_lock(lock_fname):
    """
    Context manager for creating and cleaning up a lock file.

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
    if not os.path.exists(lock_fname):
        with open(lock_fname, "w"):
            pass
        created_lock = True

    try:
        yield created_lock
    finally:
        if created_lock:
            try:
                os.unlink(lock_fname)
            except Exception as e:
                # Log but don't fail if we can't delete the lock file
                print(f"Warning: Could not delete lock file {lock_fname}: {e}")


@contextmanager
def slurm_error_handler(logger=None, node_tracker=None):
    """Context manager for handling SLURM job errors with automatic requeue on hardware errors."""
    if logger is None:
        logger = logging.getLogger(__name__)

    if node_tracker is None:
        node_tracker = NodeFailureTracker()

    try:
        yield
        # Success path - only executes if no exception was raised
        node_tracker.record_success()

    except Exception as e:
        error_type = type(e).__name__
        if logger:
            logger.setLevel(logging.DEBUG)

        SLURM_JOB_ID = os.environ["SLURM_JOB_ID"]
        node = os.environ["SLURMD_NODENAME"]

        if is_recoverable_error(e):
            if logger:
                logger.error(f"Recoverable error detected for job={SLURM_JOB_ID} node={node} error={error_type}")
                logger.error(f"({error_type}): {e}")
            else:
                print(f"Recoverable error detected for job={SLURM_JOB_ID} node={node} error={error_type}")
                print(f"({error_type}): {e}")

            local_rank = int(os.environ["SLURM_LOCALID"])
            world_size = int(os.environ["SLURM_NTASKS"])
            local_size = int(os.environ.get("SLURM_NTASKS_PER_NODE", world_size))

            t_sleep_max = min(local_size, 30)
            t_sleep = t_sleep_max * local_rank / local_size
            time.sleep(t_sleep)

            lock_fname = f".{SLURM_JOB_ID}.{node}.lock"

            with once_lock(lock_fname) as created_lock:
                if not created_lock:
                    if logger:
                        logger.info(f"Another worker is reporting the failure on {node}")
                    else:
                        print(f"Another worker is reporting the failure on {node}")
                else:
                    if logger:
                        logger.info(f"Recording failure on node {node}")
                    else:
                        print(f"Recording failure on node {node}")
                    node_tracker.record_failure([node])
                    stats = node_tracker.get_statistics()
                    if logger:
                        logger.info(f"Updated failure statistics: {stats}")
                    else:
                        print(f"Updated failure statistics: {stats}")

                    if logger:
                        logger.info(f"Requeuing job {SLURM_JOB_ID}...")
                    else:
                        print(f"Requeuing job {SLURM_JOB_ID}...")
                    subprocess.run(
                        [
                            "scontrol",
                            "update",
                            f"jobid={SLURM_JOB_ID}",
                            f"ExcNodeList={node_tracker.get_exclude_param()}",
                        ]
                    )
                    subprocess.run(["scontrol", "requeue", SLURM_JOB_ID], check=True)
                    # Wait before deleting the lock file, to block other workers on the node from reporting the error
                    time.sleep(t_sleep_max - t_sleep + 5)

            if logger:
                logger.info("Waiting for job to be requeued.")
            else:
                print("Waiting for job to be requeued.")
            time.sleep(300)
            raise

        else:
            if logger:
                logger.error(f"Unrecoverable error detected for job={SLURM_JOB_ID} node={node} error={error_type}")
                logger.error(f"({error_type}): {e}")
                logger.info("Job will not be requeued")
            else:
                print(f"Unrecoverable error detected for job={SLURM_JOB_ID} node={node} error={error_type}")
                print(f"({error_type}): {e}")
                print("Job will not be requeued")
            subprocess.run(["scancel", SLURM_JOB_ID], check=True)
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
    args = parser.parse_args()

    print(f"Recording failure for nodes: {args.nodes}")
    node_tracker = NodeFailureTracker()
    node_tracker.record_failure(nodes=args.nodes)

    stats = node_tracker.get_statistics()
    print(f"Node failure statistics: {stats}")


if __name__ == "__main__":
    api()
