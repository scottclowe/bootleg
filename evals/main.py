# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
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
from evals.scaffold import main as eval_main
from src.utils.distributed import init_distributed

parser = argparse.ArgumentParser()
parser.add_argument("--fname", type=str, help="name of config file to load", default="configs.yaml")
parser.add_argument("--devices", type=str, nargs="+", default=["cuda:0"], help="which devices to use on local machine")
parser.add_argument("--pretrained-checkpoint", type=str, help="path to pretrained checkpoint")
parser.add_argument(
    "--third-party-checkpoint",
    type=str,
    help="load a third-party checkpoint (e.g., 'dinov2', 'mae', 'capi', 'data2vec', or 'True' to auto-infer from name)",
)
parser.add_argument(
    "--vtab-dataset",
    type=str,
    help="VTAB task name (e.g., 'cifar100', 'dtd', 'clevr_count'). Overrides data.dataset_name to vtab/{name}.",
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
    num_gpus = len(args.devices)
    mp.set_start_method("spawn")
    for rank in range(num_gpus):
        mp.Process(
            target=process_main,
            args=(
                rank,
                args.fname,
                num_gpus,
                args.devices,
                args.pretrained_checkpoint,
                args.third_party_checkpoint,
                args.vtab_dataset,
            ),
        ).start()
