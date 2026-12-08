# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# Copyright (c) Scott C. Lowe.
#
# This file is derived from https://github.com/facebookresearch/jepa
# and has been modified from the original.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import argparse
import copy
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
from evals.scaffold import derive_default_replicas_per_gpu
from evals.scaffold import main as eval_main
from src.slurm_node_tracker import (
    NodeFailureTracker,
    check_instant_job_failures,
    slurm_error_handler,
)

os.environ["NCCL_MIN_NCHANNELS"] = "8"  # Force 8 channels (auto-detects 2 on L40S; 8 rescues slow allocations)

_stdout_handler = logging.StreamHandler(sys.stdout)
_stdout_handler.setLevel(logging.DEBUG)
_stderr_handler = logging.StreamHandler(sys.stderr)
_stderr_handler.setLevel(logging.WARNING)
logging.basicConfig(level=logging.INFO, handlers=[_stdout_handler, _stderr_handler])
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
parser.add_argument(
    "--vtab-dataset",
    type=str,
    help="VTAB task name (e.g., 'cifar100', 'dtd', 'clevr_count'). Overrides data.dataset_name to vtab/{name}.",
)
parser.add_argument("--partition", type=str, help="cluster partition to submit jobs on")
parser.add_argument("--time", type=int, default=4300, help="time in minutes to run job")
parser.add_argument("--nodes", type=int, default=1, help="num. nodes to request for job")
parser.add_argument("--tasks-per-node", type=int, default=1, help="num. procs to per node")
parser.add_argument(
    "--replicas-per-gpu",
    type=int,
    default=None,
    help=(
        "Number of processes to share each GPU (multiplies --tasks-per-node while "
        "keeping gpus_per_node fixed). Default: model-size-aware for TTT "
        "(vits=5, vitb=3, vitl=2; inferred from --pretrained-checkpoint), 1 elsewhere."
    ),
)
group = parser.add_mutually_exclusive_group()
group.add_argument("--mem", "--mem-per-node", type=str, help="memory per node to request for job")
group.add_argument("--mem-per-gpu", type=str, help="memory per gpu to request for job")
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
parser.add_argument(
    "--sbatch",
    action="append",
    default=None,
    help="Additional sbatch parameters as key=value pairs, e.g. --sbatch switches=1",
)


class Trainer:

    def __init__(
        self,
        args_eval=None,
        resume_preempt=None,
        cpus_per_task=8,
        timeout=None,
        pretrained_checkpoint=None,
        third_party_checkpoint=None,
        vtab_dataset=None,
        replace=None,
    ):
        self.eval_name = args_eval["eval_name"]
        self.args_eval = args_eval
        self.resume_preempt = resume_preempt
        self.cpus_per_task = cpus_per_task
        self.timeout = timeout
        self.pretrained_checkpoint = pretrained_checkpoint
        self.third_party_checkpoint = third_party_checkpoint
        self.vtab_dataset = vtab_dataset
        self.replace = replace

        # Initialize node tracker
        self.node_tracker = NodeFailureTracker()

    def __call__(self):
        eval_name = self.eval_name
        # Deep copy so in-place mutations by eval code don't affect
        # self.args_eval, which checkpoint() passes to the requeued job.
        args_eval = copy.deepcopy(self.args_eval)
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

        with slurm_error_handler(node_tracker=self.node_tracker):
            # Run training
            eval_main(
                eval_name,
                args_eval=args_eval,
                resume_preempt=resume_preempt,
                timeout=self.timeout,
                pretrained_checkpoint=self.pretrained_checkpoint,
                third_party_checkpoint=self.third_party_checkpoint,
                vtab_dataset=self.vtab_dataset,
            )
            # Success
            logger.info("Training completed successfully!")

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
            cpus_per_task=self.cpus_per_task,
            timeout=self.timeout,
            pretrained_checkpoint=self.pretrained_checkpoint,
            third_party_checkpoint=self.third_party_checkpoint,
            vtab_dataset=self.vtab_dataset,
        )
        return submitit.helpers.DelayedSubmission(
            fb_trainer,
        )


def launch_evals_with_parsed_args(
    args_for_evals,
    submitit_folder,
    pretrained_checkpoint=None,
    third_party_checkpoint=None,
    vtab_dataset=None,
    timeout=4300,
    delay_seconds=0,
    mem_per_node=None,
    mem_per_gpu=None,
    slurm_additional_parameters=None,
    **kwargs,
):
    if not isinstance(args_for_evals, list):
        logger.info(f"Passed in eval-args of type {type(args_for_evals)}")
        args_for_evals = [args_for_evals]

    time.sleep(delay_seconds)
    logger.info("Launching evaluations in separate jobs...")
    add_params = {"requeue": True}
    if slurm_additional_parameters is not None:
        add_params.update(slurm_additional_parameters)
    executor = submitit.AutoExecutor(folder=os.path.join(submitit_folder, "job_%j"), slurm_max_num_timeout=20)
    executor.update_parameters(
        timeout_min=timeout,
        slurm_additional_parameters=add_params,
        **kwargs,
    )
    if mem_per_node is not None and mem_per_node != "0":
        executor.update_parameters(slurm_mem=mem_per_node)
    elif mem_per_gpu is not None and mem_per_gpu != "0":
        executor.update_parameters(slurm_mem_per_gpu=mem_per_gpu)
    elif mem_per_node is None and mem_per_gpu is None:
        executor.update_parameters(slurm_mem_per_gpu="40G")
    # else: "0" means don't specify memory (e.g. Trillium)

    jobs, trainers = [], []
    with executor.batch():
        for ae in args_for_evals:
            fb_trainer = Trainer(
                ae,
                cpus_per_task=kwargs["cpus_per_task"],
                timeout=timeout,
                pretrained_checkpoint=pretrained_checkpoint,
                third_party_checkpoint=third_party_checkpoint,
                vtab_dataset=vtab_dataset,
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
        # Check that all config files listed in the batch file exist
        missing = [f for f in config_fnames if not os.path.isfile(f)]
        if missing:
            raise FileNotFoundError(f"Config file(s) not found: {missing}")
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

    # Per-GPU replica multiplier: keep gpus_per_node = tasks_per_node (one
    # GPU per "rank slot"), but ask SLURM for replicas_per_gpu × tasks_per_node
    # processes. The eval module maps SLURM_LOCALID -> GPU via modulo so the
    # extra ranks share the existing GPU set.
    replicas_per_gpu = args.replicas_per_gpu
    if replicas_per_gpu is None:
        replicas_per_gpu = derive_default_replicas_per_gpu(args.pretrained_checkpoint, configs[0].get("eval_name"))
    if replicas_per_gpu < 1:
        raise ValueError(f"--replicas-per-gpu must be >=1, got {replicas_per_gpu}")
    gpus_per_node = tasks_per_node
    total_tasks_per_node = tasks_per_node * replicas_per_gpu
    if replicas_per_gpu > 1:
        logger.info(
            f"Multi-replica per GPU enabled: {replicas_per_gpu} replicas/GPU "
            f"-> {total_tasks_per_node} SLURM tasks across {gpus_per_node} GPUs/node."
        )
    # ---------------------------------------------------------------------- #

    # ---------------------------------------------------------------------- #
    # 3. Construct job name to match wandb run name pattern:
    #    {eval_tag}{_vtab_dataset}__{ckpt_name}
    # ---------------------------------------------------------------------- #
    if args.batch_launch:
        # For batch launches, use the batch config filename as base
        eval_tag = os.path.splitext(os.path.basename(args.fname))[0]
    else:
        # For single config, derive eval_tag the same way eval modules do
        cfg = configs[0]
        _logging = cfg.get("logging", {})
        eval_tag = _logging.get("tag", cfg.get("tag", None))
        if eval_tag is None:
            eval_tag = cfg.get("config_file", os.path.splitext(os.path.basename(args.fname))[0])

    job_name = eval_tag
    if args.vtab_dataset:
        job_name += f"_{args.vtab_dataset}"
    if args.pretrained_checkpoint:
        ckpt = args.pretrained_checkpoint.rstrip("/")
        if os.sep in ckpt or ckpt.endswith((".tar", ".pth")):
            # File path — use parent directory name as checkpoint identifier
            ckpt_name = os.path.basename(os.path.dirname(ckpt))
        else:
            # Model name (third-party)
            ckpt_name = ckpt
        if ckpt_name:
            job_name += f"__{ckpt_name}"
    sbatch_params = None
    if args.sbatch is not None:
        sbatch_params = {}
        for item in args.sbatch:
            key, _, value = item.partition("=")
            sbatch_params[key] = value if value else True

    launch_evals_with_parsed_args(
        args_for_evals=configs,
        submitit_folder=args.folder,
        pretrained_checkpoint=args.pretrained_checkpoint,
        third_party_checkpoint=args.third_party_checkpoint,
        vtab_dataset=args.vtab_dataset,
        timeout=args.time,
        name=job_name,
        slurm_partition=args.partition,
        nodes=nodes,
        tasks_per_node=total_tasks_per_node,
        cpus_per_task=args.cpus_per_task,
        gpus_per_node=gpus_per_node if args.gres is None else None,
        slurm_gres=args.gres,
        mem_per_node=args.mem,
        mem_per_gpu=args.mem_per_gpu,
        slurm_qos=args.qos,
        slurm_account=args.account,
        slurm_exclude=args.exclude,
        slurm_dependency=args.dependency,
        slurm_additional_parameters=sbatch_params,
    )
    # ---------------------------------------------------------------------- #


if __name__ == "__main__":
    args = parser.parse_args()
    launch_evals()
