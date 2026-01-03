# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import argparse
import logging
import os
import pprint
import subprocess
import sys
import time

import submitit
import yaml

from src.slurm_node_tracker import NodeFailureTracker, is_recoverable_error
from src.train import main as app_main

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


parser = argparse.ArgumentParser()
parser.add_argument("--folder", type=str, default="slogs", help="location to save submitit logs")
parser.add_argument(
    "--batch-launch", action="store_true", help="whether fname points to a file to batch-lauch several config files"
)
parser.add_argument(
    "--fname", type=str, help="yaml file containing config file names to launch", default="configs.yaml"
)
parser.add_argument("--partition", type=str, help="cluster partition to submit jobs on")
parser.add_argument("--nodes", type=int, default=1, help="num. nodes to request for job")
parser.add_argument("--tasks-per-node", type=int, default=1, help="num. procs to per node")
parser.add_argument("--time", type=int, default=4300, help="time in minutes to run job")
group = parser.add_mutually_exclusive_group()
group.add_argument("--mem", "--mem-per-node", type=str, help="memory per node to request for job")
group.add_argument("--mem-per-gpu", type=str, help="memory per gpu to request for job")
parser.add_argument("--cpus-per-task", type=int, default=8, help="num. cpus to request for each task")
parser.add_argument("--gres", type=str, help="generic resources to request for job, e.g. gpu:a40:2")
parser.add_argument("--qos", type=str, help="quality of service to request for job")
parser.add_argument("--account", type=str, help="account to use for job")
parser.add_argument(
    "--exclude", type=str, help="Explicitly exclude certain nodes from the resources granted to the job."
)
parser.add_argument("--nodelist", type=str, help="Explicitly restrict to using certain nodes only.")
parser.add_argument(
    "--dependency",
    type=str,
    default=None,
    help="job id to depend on, e.g. afterok:1234",
)
parser.add_argument("--resume-from", type=str, help="path to checkpoint to resume from")
parser.add_argument("--fork-from", type=str, help="path to checkpoint to resume from")
parser.add_argument("--replace", type=str, help="ID of job(s) to replace in the queue")


class Trainer:

    def __init__(
        self,
        fname="configs.yaml",
        load_model=None,
        cpus_per_task=8,
        timeout=None,
        fork_path=None,
        replace=None,
    ):
        self.fname = fname
        self.load_model = load_model
        self.cpus_per_task = cpus_per_task
        self.timeout = timeout
        self.fork_path = fork_path
        self.replace = replace

        # Initialize node tracker
        self.node_tracker = NodeFailureTracker()

    def __call__(self):
        fname = self.fname
        load_model = self.load_model
        logger.info(f"called-params {fname}")

        if self.replace is not None:
            # Mark nodes from the replaced job as bad
            logger.info(
                f"This job ({os.environ['SLURM_JOB_ID']}) replaces job {self.replace}. Cancelling {self.replace}..."
            )
            subprocess.run(["scancel", str(self.replace)])
            logger.info(f"Waiting for job {self.replace} to be cancelled.")
            time.sleep(120)  # wait for the job to be cancelled
            logger.info("Continuing with training.")

        # Log current node info
        current_nodes = self.node_tracker.get_current_nodes()
        logger.info(f"Running on nodes: {current_nodes}")

        # Show exclusion statistics
        stats = self.node_tracker.get_statistics()
        logger.info(f"Node failure statistics: {stats}")

        # -- load script params
        params = None
        with open(fname, "r") as y_file:
            self.params = params = yaml.load(y_file, Loader=yaml.FullLoader)
            logger.info("loaded params...")
            pp = pprint.PrettyPrinter(indent=4)
            pp.pprint(params)

        # -- overwrite number of data workers
        params["data"]["num_workers"] = min(params["data"]["num_workers"], self.cpus_per_task)

        # -- add config file name to params
        params["config_file"] = fname

        resume_preempt = False if load_model is None else load_model

        try:
            # Run training
            app_main(args=params, resume_preempt=resume_preempt, timeout=self.timeout, fork_path=self.fork_path)

            # Success! Clear failure records
            logger.info("Training completed successfully!")
            self.node_tracker.record_success()

        except Exception as e:
            error_type = type(e).__name__

            # Increase verbosity of logger
            logger.setLevel(logging.DEBUG)

            # Clean up old data
            # self.node_tracker.cleanup_old_data()

            SLURM_JOB_ID = os.environ["SLURM_JOB_ID"]
            node = os.environ["SLURMD_NODENAME"]

            if is_recoverable_error(e):
                logger.info(f"Recoverable error detected for job={SLURM_JOB_ID} node={node} error={error_type}")
                logger.error(f"Recoverable error detected for job={SLURM_JOB_ID} node={node} error={error_type}")
                logger.error(f"({error_type}): {e}")

                local_rank = int(os.environ["SLURM_LOCALID"])
                world_size = int(os.environ["SLURM_NTASKS"])
                local_size = int(os.environ.get("SLURM_NTASKS_PER_NODE", world_size))

                # Report the failure on this worker's node.
                # Note: Some jobs will only die on a single worker, so that worker needs to report the error.
                # But other jobs will die on multiple workers and we only want to generate a single report.
                # Handle race condition between workers with a lockfile.
                t_sleep_max = min(local_size, 30)
                t_sleep = t_sleep_max * local_rank / local_size
                time.sleep(t_sleep)
                lock_fname = f".{SLURM_JOB_ID}.{node}.lock"
                created_lock = False
                if not os.path.exists(lock_fname):
                    with open(lock_fname, "w"):
                        pass
                    created_lock = True
                    # Record failure for this node
                    logger.info(f"Recording failure on node {node}")
                    self.node_tracker.record_failure([node])
                    # Show updated statistics
                    stats = self.node_tracker.get_statistics()
                    logger.info(f"Updated failure statistics: {stats}")

                # Trigger requeue
                logger.info(f"Requeuing job {SLURM_JOB_ID}...")
                subprocess.run(
                    [
                        "scontrol",
                        "update",
                        f"jobid={SLURM_JOB_ID}",
                        f"ExcNodeList={self.node_tracker.get_exclude_param()}",
                    ]
                )
                subprocess.run(["scontrol", "requeue", SLURM_JOB_ID], check=True)

                # Clean-up lockfile
                if created_lock:
                    time.sleep(t_sleep_max - t_sleep + 5)
                    try:
                        os.unlink(lock_fname)
                    except Exception as e:
                        print(e)
                        pass

                # Wait for the job to be requeued
                logger.info("Waiting for job to be requeued.")
                time.sleep(300)
                raise submitit.core.utils.UncompletedJobError(f"Job failed with {error_type}, requeuing") from e
            else:
                # Unrecoverable error
                logger.info(f"Unrecoverable error detected for job={SLURM_JOB_ID} node={node} error={error_type}")
                logger.error(f"Unrecoverable error detected for job={SLURM_JOB_ID} node={node} error={error_type}")
                logger.error(f"({error_type}): {e}")
                logger.info("Job will not be requeued")
                logger.error("Job will not be requeued")

                # Cancel the job to ensure the whole job dies and not just this one worker
                subprocess.run(["scancel", SLURM_JOB_ID], check=True)

                raise

    def checkpoint(self):
        # Get nodes to exclude for next attempt
        exclude_param = self.node_tracker.get_exclude_param()
        if exclude_param:
            logger.info(f"Will exclude nodes on requeue: {exclude_param}")
            os.environ["REQUEUE_EXCLUDE_NODES"] = exclude_param

        # Create new trainer with same settings
        # Don't need to pass forward the replace argument because those jobs were
        # already cancelled.
        fb_trainer = Trainer(
            self.fname,
            True,
            cpus_per_task=self.cpus_per_task,
            timeout=self.timeout,
        )
        return submitit.helpers.DelayedSubmission(
            fb_trainer,
        )


def launch():
    # Check for nodes to exclude from previous failures
    node_tracker = NodeFailureTracker()
    exclude_param = node_tracker.get_exclude_param()
    logger.info(f"Excluding nodes from previous failures: {exclude_param}")
    if args.exclude:
        args.exclude = f"{args.exclude},{exclude_param}"
    else:
        args.exclude = exclude_param

    executor = submitit.AutoExecutor(
        folder=os.path.join(args.folder, "job_%j"),
        slurm_max_num_timeout=200,
    )
    job_name = os.path.splitext(os.path.basename(args.fname))[0]
    add_params = {"requeue": True}
    if args.nodelist is not None:
        add_params["nodelist"] = args.nodelist
    executor.update_parameters(
        name=job_name,
        slurm_partition=args.partition,
        timeout_min=args.time,
        nodes=args.nodes,
        tasks_per_node=args.tasks_per_node,
        cpus_per_task=args.cpus_per_task,
        gpus_per_node=args.tasks_per_node if args.gres is None else None,
        slurm_gres=args.gres,
        slurm_qos=args.qos,
        slurm_account=args.account,
        slurm_exclude=args.exclude,
        slurm_dependency=args.dependency,
        slurm_additional_parameters=add_params,
    )
    if args.mem is not None:
        executor.update_parameters(slurm_mem=args.mem)
    elif args.mem_per_gpu is not None:
        executor.update_parameters(slurm_mem_per_gpu=args.mem_per_gpu)
    else:
        executor.update_parameters(slurm_mem_per_gpu="40G")

    config_fnames = [args.fname]

    jobs, trainers = [], []
    with executor.batch():
        for cf in config_fnames:
            fb_trainer = Trainer(
                cf,
                args.resume_from,
                cpus_per_task=args.cpus_per_task,
                timeout=args.time,
                fork_path=args.fork_from,
                replace=args.replace,
            )
            job = executor.submit(
                fb_trainer,
            )
            trainers.append(fb_trainer)
            jobs.append(job)

    for job in jobs:
        print(job.job_id)


if __name__ == "__main__":
    args = parser.parse_args()
    launch()
