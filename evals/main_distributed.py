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
from inspect import getsourcefile

import submitit
import yaml

DIRNAME = os.path.dirname(os.path.dirname(os.path.abspath(getsourcefile(lambda: 0))))
sys.path.insert(0, DIRNAME)
from evals.scaffold import main as eval_main
from src.slurm_node_tracker import NodeFailureTracker, is_recoverable_error

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()

parser = argparse.ArgumentParser()
parser.add_argument("--folder", type=str, help="location to save submitit logs", default="slogs_eval")
parser.add_argument("--exclude", type=str, help="nodes to exclude from training", default=None)
parser.add_argument(
    "--batch-launch", action="store_true", help="whether fname points to a file to batch-lauch several config files"
)
parser.add_argument(
    "--fname", type=str, help="yaml file containing config file names to launch", default="configs.yaml"
)
parser.add_argument("--pretrained-checkpoint", type=str, help="path to pretrained checkpoint")
parser.add_argument("--third-party-checkpoint", type=str, help="load a third-party checkpoint")
parser.add_argument("--partition", type=str, help="cluster partition to submit jobs on")
parser.add_argument("--time", type=int, default=4300, help="time in minutes to run job")
parser.add_argument("--nodes", type=int, default=1, help="num. nodes to request for job")
parser.add_argument("--tasks-per-node", type=int, default=1, help="num. procs to per node")
group = parser.add_mutually_exclusive_group()
group.add_argument("--mem", "--mem-per-node", type=str, help="memory per node to request for job")
group.add_argument("--mem-per-gpu", type=str, default="40G", help="memory per gpu to request for job")
parser.add_argument("--cpus-per-task", type=int, default=8, help="num. cpus to request for each task")
parser.add_argument("--gres", type=str, help="generic resources to request for job, e.g. gpu:a40:2")
parser.add_argument("--qos", type=str, help="quality of service to request for job")
parser.add_argument("--account", type=str, help="account to use for job")
parser.add_argument(
    "--dependency",
    type=str,
    default=None,
    help="job id to depend on, e.g. afterok:1234",
)
parser.add_argument("--replace", type=str, help="ID of job(s) to replace in the queue")


class Trainer:

    def __init__(
        self,
        args_eval=None,
        resume_preempt=None,
        cpus_per_task=8,
        timeout=None,
        pretrained_checkpoint=None,
        third_party_checkpoint=None,
        replace=None,
    ):
        self.eval_name = args_eval["eval_name"]
        self.args_eval = args_eval
        self.resume_preempt = resume_preempt
        self.cpus_per_task = cpus_per_task
        self.timeout = timeout
        self.pretrained_checkpoint = pretrained_checkpoint
        self.third_party_checkpoint = third_party_checkpoint
        self.replace = replace

        # Initialize node tracker
        self.node_tracker = NodeFailureTracker()

    def __call__(self):
        eval_name = self.eval_name
        args_eval = self.args_eval
        resume_preempt = self.resume_preempt

        # Log current node info
        current_nodes = self.node_tracker.get_current_nodes()
        logger.info(f"Running on nodes: {current_nodes}")

        if self.replace is not None:
            # Mark nodes from the replaced job as bad
            logger.info(
                f"This job ({os.environ['SLURM_JOB_ID']}) replaces job {self.replace}. Cancelling {self.replace}..."
            )
            subprocess.run(["scancel", str(self.replace)])
            logger.info(f"Waiting for job {self.replace} to be cancelled.")
            time.sleep(120)  # wait for the job to be cancelled
            logger.info("Continuing with training.")

        # Show exclusion statistics
        stats = self.node_tracker.get_statistics()
        logger.info(f"Node failure statistics: {stats}")

        logger.info("loaded eval params...")
        pp = pprint.PrettyPrinter(indent=4)
        pp.pprint(args_eval)

        # -- overwrite number of data workers
        args_eval["data"]["num_workers"] = min(args_eval["data"]["num_workers"], self.cpus_per_task)

        try:
            # Run training
            eval_main(
                eval_name,
                args_eval=args_eval,
                resume_preempt=resume_preempt,
                timeout=self.timeout,
                pretrained_checkpoint=self.pretrained_checkpoint,
                third_party_checkpoint=self.third_party_checkpoint,
            )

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
        fb_trainer = Trainer(
            self.args_eval,
            True,
            timeout=self.timeout,
            pretrained_checkpoint=self.pretrained_checkpoint,
        )
        return submitit.helpers.DelayedSubmission(
            fb_trainer,
        )


def launch_evals_with_parsed_args(
    args_for_evals,
    submitit_folder,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
    timeout=4300,
    delay_seconds=0,
    mem_per_node=None,
    mem_per_gpu=None,
    **kwargs,
):
    if not isinstance(args_for_evals, list):
        logger.info(f"Passed in eval-args of type {type(args_for_evals)}")
        args_for_evals = [args_for_evals]

    time.sleep(delay_seconds)
    logger.info("Launching evaluations in separate jobs...")
    executor = submitit.AutoExecutor(folder=os.path.join(submitit_folder, "job_%j"), slurm_max_num_timeout=20)
    executor.update_parameters(
        timeout_min=timeout,
        slurm_additional_parameters={"requeue": True},
        **kwargs,
    )
    if mem_per_node is not None:
        executor.update_parameters(slurm_mem=mem_per_node)
    elif mem_per_gpu is not None:
        executor.update_parameters(slurm_mem_per_gpu=mem_per_gpu)
    else:
        executor.update_parameters(slurm_mem_per_gpu="40G")

    jobs, trainers = [], []
    with executor.batch():
        for ae in args_for_evals:
            fb_trainer = Trainer(
                ae,
                cpus_per_task=kwargs["cpus_per_task"],
                timeout=timeout,
                pretrained_checkpoint=pretrained_checkpoint,
                third_party_checkpoint=third_party_checkpoint,
                replace=args.replace,
            )
            job = executor.submit(
                fb_trainer,
            )
            trainers.append(fb_trainer)
            jobs.append(job)

    for job in jobs:
        logger.info(f"Launched eval job with id {job.job_id}")


def launch_evals():
    # Check for nodes to exclude from previous failures
    node_tracker = NodeFailureTracker()
    exclude_param = node_tracker.get_exclude_param()
    logger.info(f"Excluding nodes from previous failures: {exclude_param}")
    if args.exclude:
        args.exclude = f"{args.exclude},{exclude_param}"
    else:
        args.exclude = exclude_param

    # ---------------------------------------------------------------------- #
    # 1. Put config file names in a list
    # ---------------------------------------------------------------------- #
    config_fnames = [args.fname]

    # -- If batch-launch is True, then the args.fname yaml file is not a
    # -- config, but actually specifies a list of other config files
    # -- to run in a slurm job array
    if args.batch_launch:
        with open(args.fname, "r") as y_file:
            config_fnames = yaml.load(y_file, Loader=yaml.FullLoader)
    # ---------------------------------------------------------------------- #

    # ---------------------------------------------------------------------- #
    # 2. Parse each yaml config file as a dict and place in list
    # ---------------------------------------------------------------------- #
    nodes, tasks_per_node = args.nodes, args.tasks_per_node
    configs = []
    for f in config_fnames:
        with open(f, "r") as y_file:
            _params = yaml.load(y_file, Loader=yaml.FullLoader)
            _params["config_file"] = os.path.splitext(os.path.basename(f))[0]
            nodes = int(_params.get("nodes", nodes))
            tasks_per_node = int(_params.get("tasks_per_node", tasks_per_node))
            configs += [_params]
    logger.info(f"Loaded {len(configs)} config files")
    logger.info(f"Running all jobs with {nodes=} / {tasks_per_node=}")
    # ---------------------------------------------------------------------- #

    # ---------------------------------------------------------------------- #
    # 3. Launch evals with parsed config files
    # ---------------------------------------------------------------------- #
    job_name = f"{os.path.splitext(os.path.basename(args.fname))[0]}"
    launch_evals_with_parsed_args(
        args_for_evals=configs,
        submitit_folder=args.folder,
        pretrained_checkpoint=args.pretrained_checkpoint,
        third_party_checkpoint=args.third_party_checkpoint,
        timeout=args.time,
        name=job_name,
        slurm_partition=args.partition,
        nodes=nodes,
        tasks_per_node=tasks_per_node,
        cpus_per_task=args.cpus_per_task,
        gpus_per_node=args.tasks_per_node if args.gres is None else None,
        slurm_gres=args.gres,
        mem_per_node=args.mem,
        mem_per_gpu=args.mem_per_gpu,
        slurm_qos=args.qos,
        slurm_account=args.account,
        slurm_exclude=args.exclude,
        slurm_dependency=args.dependency,
    )
    # ---------------------------------------------------------------------- #


if __name__ == "__main__":
    args = parser.parse_args()
    launch_evals()
