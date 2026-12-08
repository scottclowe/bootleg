# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright (c) Scott C. Lowe.
#
# This file is derived from https://github.com/facebookresearch/ijepa
# and has been modified from the original.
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

from src.slurm_node_tracker import (
    NodeFailureTracker,
    check_instant_job_failures,
    slurm_error_handler,
)
from src.train import main as app_main

_stdout_handler = logging.StreamHandler(sys.stdout)
_stdout_handler.setLevel(logging.DEBUG)
_stderr_handler = logging.StreamHandler(sys.stderr)
_stderr_handler.setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, handlers=[_stdout_handler, _stderr_handler])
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
parser.add_argument(
    "--sbatch",
    action="append",
    default=None,
    help="Additional sbatch parameters as key=value pairs, e.g. --sbatch switches=1",
)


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

        with slurm_error_handler(node_tracker=self.node_tracker):
            # Run training
            app_main(args=params, resume_preempt=resume_preempt, timeout=self.timeout, fork_path=self.fork_path)
            # Success!
            logger.info("Training completed successfully!")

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
    # Check that the config file exists
    if not os.path.isfile(args.fname):
        raise FileNotFoundError(f"Config file not found: {args.fname}")

    # Check for nodes to exclude from previous failures
    node_tracker = NodeFailureTracker()
    check_instant_job_failures(node_tracker=node_tracker, _log=logger)
    exclude_param = node_tracker.get_exclude_param()
    logger.info(f"Excluding nodes from previous failures: {exclude_param}")
    if args.exclude and exclude_param:
        args.exclude = f"{args.exclude},{exclude_param}"
    elif exclude_param:
        args.exclude = exclude_param

    executor = submitit.AutoExecutor(
        folder=os.path.join(args.folder, "job_%j"),
        slurm_max_num_timeout=200,
    )
    job_name = os.path.splitext(os.path.basename(args.fname))[0]
    add_params = {"requeue": True}
    if args.nodelist is not None:
        add_params["nodelist"] = args.nodelist
    if args.sbatch is not None:
        for item in args.sbatch:
            key, _, value = item.partition("=")
            add_params[key] = value if value else True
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
    if args.mem is not None and args.mem != "0":
        executor.update_parameters(slurm_mem=args.mem)
    elif args.mem_per_gpu is not None and args.mem_per_gpu != "0":
        executor.update_parameters(slurm_mem_per_gpu=args.mem_per_gpu)
    elif args.mem is None and args.mem_per_gpu is None:
        executor.update_parameters(slurm_mem_per_gpu="40G")
    # else: --mem 0 or --mem-per-gpu 0 means don't specify memory (e.g. Trillium)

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
        logger.info(f"Launched pretraining job with id {job.job_id}")


if __name__ == "__main__":
    args = parser.parse_args()
    launch()
