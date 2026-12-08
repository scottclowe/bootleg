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
import multiprocessing as mp
import os
import pprint
import sys
from inspect import getsourcefile

import yaml

DIRNAME = os.path.dirname(os.path.dirname(os.path.abspath(getsourcefile(lambda: 0))))
sys.path.insert(0, DIRNAME)
from evals.scaffold import derive_default_replicas_per_gpu
from evals.scaffold import main as eval_main
from src.utils.distributed import init_distributed

parser = argparse.ArgumentParser()
parser.add_argument("--fname", type=str, help="name of config file to load", default="configs.yaml")
parser.add_argument("--devices", type=str, nargs="+", default=["cuda:0"], help="which devices to use on local machine")
parser.add_argument("--pretrained-checkpoint", type=str, help="path to pretrained checkpoint")
parser.add_argument(
    "--third-party-checkpoint",
    type=str,
    help=(
        "load a third-party checkpoint (e.g., 'dinov2', 'mae', 'capi', 'data2vec', 'ijepa',"
        " or 'True' to auto-infer from name)"
    ),
)
parser.add_argument(
    "--vtab-dataset",
    type=str,
    help="VTAB task name (e.g., 'cifar100', 'dtd', 'clevr_count'). Overrides data.dataset_name to vtab/{name}.",
)
parser.add_argument(
    "--replicas-per-gpu",
    type=int,
    default=None,
    help=(
        "Number of processes to spawn per --devices entry. Default: model-size-aware "
        "for TTT (vits=5, vitb=3, vitl=2; inferred from --pretrained-checkpoint), 1 elsewhere."
    ),
)


def process_main(
    rank, fname, world_size, devices, pretrained_checkpoint=None, third_party_checkpoint=None, vtab_dataset=None
):
    import os

    os.environ["CUDA_VISIBLE_DEVICES"] = str(devices[rank].split(":")[-1])

    from src.utils.diagnostics import bind_to_gpu_numa

    bind_to_gpu_numa()

    import logging

    logging.basicConfig()
    logger = logging.getLogger()
    if rank == 0:
        logger.setLevel(logging.INFO)
    else:
        logger.setLevel(logging.WARNING)

    logger.info(f"called-params {fname}")

    # Load config
    params = None
    with open(fname, "r") as y_file:
        params = yaml.load(y_file, Loader=yaml.FullLoader)
        logger.info("loaded params...")
        pp = pprint.PrettyPrinter(indent=4)
        pp.pprint(params)

    # -- add config file name to params
    params["config_file"] = fname

    # Init distributed (access to comm between GPUS on same machine)
    world_size, rank = init_distributed(rank_and_world_size=(rank, world_size))
    logger.info(f"Running... (rank: {rank}/{world_size})")

    # Launch the eval with loaded config
    eval_main(
        params["eval_name"],
        args_eval=params,
        pretrained_checkpoint=pretrained_checkpoint,
        third_party_checkpoint=third_party_checkpoint,
        vtab_dataset=vtab_dataset,
    )


if __name__ == "__main__":
    args = parser.parse_args()

    replicas = args.replicas_per_gpu
    if replicas is None:
        with open(args.fname, "r") as _y:
            _cfg = yaml.safe_load(_y) or {}
        replicas = derive_default_replicas_per_gpu(args.pretrained_checkpoint, _cfg.get("eval_name"))
    if replicas < 1:
        raise ValueError(f"--replicas-per-gpu must be >=1, got {replicas}")
    expanded_devices = [d for d in args.devices for _ in range(replicas)]
    num_procs = len(expanded_devices)
    if replicas > 1:
        print(f"Spawning {replicas} processes per device -> {num_procs} total processes on {expanded_devices}")

    mp.set_start_method("spawn")
    for rank in range(num_procs):
        mp.Process(
            target=process_main,
            args=(
                rank,
                args.fname,
                num_procs,
                expanded_devices,
                args.pretrained_checkpoint,
                args.third_party_checkpoint,
                args.vtab_dataset,
            ),
        ).start()
