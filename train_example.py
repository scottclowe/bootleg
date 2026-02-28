"""
Example PyTorch training script.

Features:
- Checkpointing and automatic requeuing on SLURM clusters
- Distributed training via torch.distributed
- Mixed precision training with bfloat16
- Logging with wandb

See also: https://github.com/scottclowe/pytorch-experiment-template/

Scott C. Lowe, 2025
"""

import time

_GLOBAL_T0 = time.time()

import logging
import os
import random
import subprocess
import sys

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from src.utils.checkpoint import safe_torch_save

# -- SET ENV VARS FOR NCCL
os.environ["TORCH_NCCL_TRACE_BUFFER_SIZE"] = "1048576"  # 1MB buffer size

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    # -- WARNING: IF DOING DISTRIBUTED TRAINING ON A NON-SLURM CLUSTER, MAKE
    # --          SURE TO UPDATE THIS TO GET LOCAL-RANK ON NODE, OR ENSURE
    # --          THAT YOUR JOBS ARE LAUNCHED WITH ONLY 1 DEVICE VISIBLE
    # --          TO EACH PROCESS
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
except Exception:
    pass


logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def parse_slurm_time(time_str):
    """Parse SLURM time format (d-H:M:S) to seconds"""
    if not time_str or "UNLIMITED" in time_str:
        return None

    # Examples: "2-12:34:56", "0-0:34:56", "0:0:56", "34:56", "56"
    if "-" in time_str:
        days_part, time_part = time_str.split("-", 1)
        days = int(days_part)
    else:
        days = 0
        time_part = time_str

    time_components = time_part.split(":")
    if len(time_components) == 3:
        hours, minutes, seconds = map(int, time_components)
    elif len(time_components) == 2:
        # Assume M:S if only 2 components
        hours = 0
        minutes, seconds = map(int, time_components)
    else:
        # Single component assumed to be *minutes* (not seconds)
        hours = seconds = 0
        minutes = int(time_components[0])

    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def get_slurm_remaining_seconds(job_id=None):
    """
    Get remaining time for SLURM job.

    Returns seconds remaining or None if unlimited/error.
    """
    if job_id is None:
        job_id = os.environ.get("SLURM_JOB_ID")

    if not job_id:
        return None

    try:
        result = subprocess.run(
            ["squeue", "-h", "-j", job_id, "-O", "TimeLeft"], capture_output=True, text=True, check=True
        )
        time_str = result.stdout.strip()
        if not time_str or "UNLIMITED" in time_str:
            return None
        return parse_slurm_time(time_str)

    except Exception:
        return None


def init_distributed(port=None, rank_and_world_size=(None, None)):

    if port is not None:
        pass
    elif "MASTER_PORT" in os.environ:
        port = int(os.environ.get("MASTER_PORT"))
    elif "SLURM_JOB_ID" in os.environ:
        # Use SLURM_JOB_ID to create a unique port number.
        # We map the job ID to a port instead of using a static port across
        # all jobs to avoid collisions with your own jobs when you have more
        # than one allocated to the same node.
        # 49152 - 65535 is the dynamic/private port range
        port = 49152 + (int(os.environ["SLURM_JOB_ID"]) % 16384)
    else:
        port = 40113

    if dist.is_available() and dist.is_initialized():
        return dist.get_world_size(), dist.get_rank()

    rank, world_size = rank_and_world_size
    os.environ["MASTER_ADDR"] = "localhost"

    if (rank is None) or (world_size is None):
        try:
            world_size = int(os.environ["SLURM_NTASKS"])
            rank = int(os.environ["SLURM_PROCID"])
            os.environ["MASTER_ADDR"] = os.environ["HOSTNAME"]
        except Exception:
            logger.info("SLURM vars not set (distributed training not available)")
            world_size, rank = 1, 0
            return world_size, rank

    try:
        os.environ["MASTER_PORT"] = str(port)
        torch.distributed.init_process_group(
            backend="nccl",
            world_size=world_size,
            rank=rank,
        )
    except Exception as e:
        world_size, rank = 1, 0
        logger.info(f"distributed training not available {e}")

    return world_size, rank


def load_checkpoint(
    load_path,
    model,
    opt,
    scaler,
):
    try:
        checkpoint = torch.load(load_path, map_location=torch.device("cpu"))
        epoch = checkpoint["epoch"]
        run_id = checkpoint.get("run_id", None)

        msg = model.load_state_dict(checkpoint["model"], strict=True)
        logger.info(f"loaded pretrained model from epoch {epoch} with msg: {msg}")

        # -- loading optimizer
        opt.load_state_dict(checkpoint["optimizer"])
        if scaler is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        logger.info(f"loaded optimizer from epoch {epoch}")
        del checkpoint

    except Exception as e:
        logger.info(f"Encountered exception when loading checkpoint {e}")
        epoch = 0

    return model, opt, scaler, epoch, run_id


def main(args):

    # Parse arguments
    global_seed = args["seed"] = args.get("seed", 0)
    run_name = args["run_name"]
    total_batch_size = args["batch_size"]  # Batch size across all GPU workers
    num_epochs = args["num_epochs"]
    resume_path = args.get("resume_path", None)  # For forking a previous run

    use_bfloat16 = True
    log_timings = True
    log_freq = 10
    checkpoint_freq = 50

    if not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    # Seed each GPU worker with the same seed, so we generate the same initial parameters (reseeded later)
    random.seed(global_seed)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    # Initialize torch distributed backend
    world_size, rank = init_distributed()
    if total_batch_size % world_size != 0:
        raise ValueError(f"Total batch size {total_batch_size} must be divisible by world size {world_size}")
    local_batch_size = total_batch_size // world_size  # noqa: F841
    args["world_size"] = world_size
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")

    # Only log from the main worker at rank 0
    if rank > 0:
        logger.setLevel(logging.WARNING)
        use_wandb = False
    else:
        use_wandb = True

    # Set-up log/checkpointing paths
    folder = os.path.join("checkpoints", run_name)
    save_path = os.path.join(folder, "model-ep{epoch}.pt")
    latest_path = os.path.join(folder, "model-latest.pt")
    load_path = None
    if os.path.exists(latest_path):
        load_path = latest_path
        logger.info(f"Will load latest checkpoint from {load_path}")
    elif resume_path is not None and os.path.exists(resume_path):
        load_path = resume_path
        logger.info(f"Will fork existing checkpoint from {load_path}")

    # Initialize model
    model, loss_fn = ...  # init model

    # Seed each GPU worker's RNG with a different seed, to remove correlated randomness
    random.seed(global_seed + rank)
    np.random.seed(global_seed + rank)
    torch.manual_seed(global_seed + rank)

    # Initialize dataloader
    dataloader = ...  # init dataloader

    # Initialize optimizer, scaler, and scheduler
    optimizer, scaler, scheduler = ...

    # Wrap the model in DDP for distributed training
    model = DistributedDataParallel(model, static_graph=True, bucket_cap_mb=100)

    start_epoch = 0
    ipe = len(dataloader)  # iterations per epoch
    wandb_run_id = None

    # -- load training checkpoint
    if load_path:
        model, optimizer, scaler, start_epoch, wandb_run_id = load_checkpoint(
            load_path=load_path, model=model, optimizer=optimizer, scaler=scaler, opt=optimizer, scaler=scaler
        )
        for _ in range(start_epoch * ipe):
            scheduler.step()

    # -- make wandb logger
    if use_wandb:
        import wandb

        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        wandb_args = {
            "project": "your_project_name",
            "name": run_name,
            "id": wandb_run_id,
            "config": dict(args, slurm_cluster=os.environ.get("SLURM_CLUSTER_NAME", "")),
            "dir": folder,
        }
        if start_epoch == 0:
            wandb_args["resume"] = "never"
        else:
            total_batches = start_epoch * ipe
            # If your wandb project has resume_from enabled, you could use this:
            # wandb_args["resume_from"] = f"{wandb_run_id}?_step={total_batches}"
            # Otherwise:
            wandb_args["resume"] = "must"
        wandb.init(**wandb_args)

    def save_checkpoint(epoch):
        # epoch: number of completed epochs
        if rank != 0:
            return
        save_dict = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": None if scaler is None else scaler.state_dict(),
            "epoch": epoch,
            "config": args,
            "run_id": wandb_run_id,
        }
        safe_torch_save(save_dict, latest_path)
        if epoch % checkpoint_freq == 0:
            safe_torch_save(save_dict, save_path.format(epoch=epoch))

    # TRAINING LOOP
    for epoch in range(start_epoch, num_epochs):
        # Initialize epoch timer
        t_start_epoch = time.time()

        logger.info(f"Epoch {epoch + 1}")

        if hasattr(dataloader.sampler, "set_epoch"):
            # Update DistributedSampler's epoch value
            dataloader.sampler.set_epoch(epoch)

        # Seed each GPU worker's RNG with a seed based on the epoch number to
        # ensure we get the same behaviour whether or not we get preempted.
        random.seed(global_seed + rank + epoch * world_size)
        np.random.seed(global_seed + rank + epoch * world_size)
        torch.manual_seed(global_seed + rank + epoch * world_size)

        # Initialize aggregate trackers for this epoch
        if log_timings:
            ep_etime_fwd, ep_etime_bwd = 0.0, 0.0
        else:
            ep_etime_fwd, ep_etime_bwd = None, None
        ep_etime_data = 0.0
        ep_loss = 0.0

        # Initialize batch timer
        t_end_batch = time.time()

        for itr, (x, y) in enumerate(dataloader):

            if itr == 0:
                logger.info(f"x.shape....... {x.shape}")
                logger.info(f"y.shape....... {y.shape}")

            # Measure time taken to load the batch
            etime_data = time.time() - t_end_batch
            ep_etime_data += etime_data
            etime_fwd, etime_bwd = None, None

            scheduler.step()
            optimizer.zero_grad()

            if log_timings:
                event_start = torch.cuda.Event(enable_timing=True)
                event_fwd = torch.cuda.Event(enable_timing=True)
                event_end = torch.cuda.Event(enable_timing=True)
                event_start.record()

            # Step 1. Forward
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bfloat16):
                pred = model(x)
                loss = loss_fn(pred, y)

            if itr == 0:
                logger.info(f"pred.shape.... {pred.shape}")

            if log_timings:
                event_fwd.record()
                torch.cuda.synchronize()
                etime_fwd = event_start.elapsed_time(event_fwd)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            if log_timings:
                event_end.record()
                torch.cuda.synchronize()
                etime_bwd = event_fwd.elapsed_time(event_end)
                # Record total time across the epoch
                ep_etime_fwd += etime_fwd
                ep_etime_bwd += etime_bwd

            loss = float(loss)
            ep_loss += loss

            # Log batch stats
            if (itr % log_freq == 0) or (itr == len(dataloader) - 1) or np.isnan(loss) or np.isinf(loss):
                # .. Tracking timings
                if log_timings:
                    etime_fwd /= 1000.0  # convert to seconds
                    etime_bwd /= 1000.0  # convert to seconds
                # .. Tracking progress
                epoch_progress = epoch + itr / ipe
                batch_size_all = len(x) * world_size
                throughput = batch_size_all / (time.time() - t_end_batch)
                total_batches = epoch * ipe + itr + 1
                n_samples_seen = total_batches * batch_size_all
                if use_wandb:
                    # Use wandb to track your stats
                    log_dict = {
                        "Training/stepwise/epoch": epoch,
                        "Training/stepwise/epoch_progress": epoch_progress,
                        "Training/stepwise/n_samples_seen": n_samples_seen,
                        "Training/stepwise/throughput": throughput,
                        "Training/stepwise/lr": optimizer.param_groups[0]["lr"],
                        "Training/stepwise/loss": loss,
                        "Training/stepwise/duration/dataloader": etime_data,  # seconds to load the data
                        "Training/stepwise/duration/forward": etime_fwd,  # seconds for forward pass
                        "Training/stepwise/duration/backward": etime_bwd,  # seconds for backward pass/optimizer
                        "Training/stepwise/duration/overall": time.time() - t_end_batch,
                    }
                    # If we lost progress due to preemption, we will get a warning
                    # instead of "rewinding time" because we used the step argument
                    wandb.log(log_dict, step=total_batches)
                pass

            # Check the run has not died
            assert not np.isnan(loss), "loss is nan"

            # Record the time when we finished this batch
            t_end_batch = time.time()

        # Save checkpoint after every epoch
        save_checkpoint(epoch + 1)

        # Log epoch stats
        if use_wandb:
            # .. Tracking timings
            time_epoch = time.time() - t_start_epoch  # total seconds for the epoch
            if log_timings:
                ep_etime_fwd /= 1000.0  # total seconds for forward pass
                ep_etime_bwd /= 1000.0  # total seconds for backward pass and optimizer step
            # .. Tracking progress
            batch_size_all = len(x) * world_size
            throughput = batch_size_all * ipe / (time.time() - t_start_epoch)
            total_batches = epoch * ipe + itr + 1
            n_samples_seen = total_batches * batch_size_all
            # Record the stats
            log_dict = {
                "Training/stepwise/epoch": epoch,
                "Training/stepwise/n_samples_seen": n_samples_seen,
                "Training/epochwise/epoch": epoch,
                "Training/epochwise/n_samples_seen": n_samples_seen,
                "Training/epochwise/throughput": throughput,
                "Training/epochwise/loss": ep_loss / ipe,
                "Training/epochwise/duration/dataloader": ep_etime_data,
                "Training/epochwise/duration/forward": ep_etime_fwd,
                "Training/epochwise/duration/backward": ep_etime_bwd,
                "Training/epochwise/duration/overall": time_epoch,
            }
            # Send to wandb
            wandb.log(log_dict, step=total_batches)

        # Check to see if we have enough time to do another epoch
        time_remaining = get_slurm_remaining_seconds()
        if epoch + 1 < num_epochs and time_remaining is not None:
            logger.info("Checking whether there is enough time for another epoch...")
            # If this isn't the last epoch, check to see if we have time to do another epoch
            # Time elapsed since the start of the epoch
            time_epoch = time.time() - t_start_epoch
            # If we can't fit in another epoch, requeue the job
            if time_epoch * 1.05 > time_remaining:
                logger.info(
                    f"Only {time_remaining / 60:.1f} minutes remaining for the job,"
                    f" but an epoch takes {time_epoch / 60:.1f} minutes."
                )
                if rank != 0:
                    pass
                elif "SLURM_JOB_ID" not in os.environ:
                    logger.info("Not running on SLURM, so can not requeue.")
                else:
                    # Main worker requeues the job
                    SLURM_JOB_ID = os.environ["SLURM_JOB_ID"]
                    logger.info(f"Requeuing job {SLURM_JOB_ID}...")
                    subprocess.run(["scontrol", "requeue", SLURM_JOB_ID], check=True)
                    logger.info("Waiting for job to be requeued.")
                # Wait for the job to be requeued without starting a new epoch
                time.sleep(120)


if __name__ == "__main__":
    main()
