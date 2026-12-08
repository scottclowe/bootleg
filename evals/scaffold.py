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

import importlib
import logging
import math
import os
import subprocess
import sys
import time

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()

_GLOBAL_T0 = time.time()


# Per-model-size process-per-GPU defaults for TTT. With ttt_batch_size=128
# (TTT-MAE recipe), a single process saturates the GPU at every model size,
# so replicas are pinned to 1.
_TTT_REPLICAS_PER_GPU_BY_SIZE = {
    "vits": 1,
    "vitb": 1,
    "vitl": 1,
    "vith": 1,
    "vitg": 1,
}


def derive_default_replicas_per_gpu(pretrained_checkpoint, eval_name):
    """Pick a replicas-per-GPU default from the model size in the checkpoint path.

    Only TTT gets >1; other evals run one process per GPU. Returns 1 when the
    model size can't be inferred (e.g. third-party with non-standard naming).
    Pattern matches both the in-house ``checkpoints_vit{s,b,l,h}-*`` layout and
    common third-party names (``vit_small``, ``vits16``, etc.).
    """
    if eval_name != "ttt" or not pretrained_checkpoint:
        return 1
    s = pretrained_checkpoint.lower()
    patterns = [
        (("vits16", "vit_small", "checkpoints_vits"), _TTT_REPLICAS_PER_GPU_BY_SIZE["vits"]),
        (("vitb16", "vit_base", "checkpoints_vitb"), _TTT_REPLICAS_PER_GPU_BY_SIZE["vitb"]),
        (("vitl16", "vit_large", "checkpoints_vitl"), _TTT_REPLICAS_PER_GPU_BY_SIZE["vitl"]),
        (("vith16", "vit_huge", "checkpoints_vith"), _TTT_REPLICAS_PER_GPU_BY_SIZE["vith"]),
        (("vitg", "vit_giant"), _TTT_REPLICAS_PER_GPU_BY_SIZE["vitg"]),
    ]
    for keys, n in patterns:
        if any(k in s for k in keys):
            return n
    return 1


def check_time_and_requeue(
    timeout,
    time_step,
    use_wandb,
    rank,
    logger,
    t0=None,
    steps_remaining=None,
    total_steps_from_scratch=None,
    steps_completed=None,
):
    """Check remaining wall-time and requeue SLURM job if insufficient.

    Call after saving a progress checkpoint. Returns True if requeue was
    triggered (caller should exit its loop).

    Parameters
    ----------
    steps_remaining : int, optional
        Number of steps remaining after the current one (with-checkpoint path).
        If provided, the requeued job's time limit is reduced to
        ``min(timeout, ceil(time_step * (steps_remaining + 2) * 1.1 / 60))``
        minutes via ``scontrol update``.
    total_steps_from_scratch : int, optional
        Total steps needed if restarting from scratch (no-checkpoint path).
        When provided alongside ``steps_completed``, the time limit is
        *increased* to accommodate a full restart. If the ``scontrol update``
        fails (e.g. exceeds partition limit), the job is cancelled.
    steps_completed : int, optional
        Steps completed so far in the current run (used with
        ``total_steps_from_scratch`` to estimate time per step).
    """
    if timeout is None:
        return False

    if t0 is None:
        t0 = _GLOBAL_T0

    logger.info("Checking whether there is enough time for another step...")
    for h in logger.handlers:
        h.flush()

    time_elapsed = time.time() - t0 + 5
    time_remaining = (timeout - 2) * 60 - time_elapsed

    if time_step * 1.05 > time_remaining:
        logger.info(
            f"Only {time_remaining / 60:.1f} minutes remaining for the job,"
            f" but a step takes {time_step / 60:.1f} minutes."
        )
        if rank != 0:
            pass
        elif "SLURM_JOB_ID" not in os.environ:
            logger.info("Not running on SLURM, so can not requeue.")
        else:
            if use_wandb:
                import wandb

                wandb.mark_preempting()
                wandb.finish(exit_code=1)
            SLURM_JOB_ID = os.environ["SLURM_JOB_ID"]
            logger.info(f"Requeuing job {SLURM_JOB_ID}...")
            import subprocess

            subprocess.run(["scontrol", "requeue", SLURM_JOB_ID], check=True)
            if total_steps_from_scratch is not None and steps_completed is not None and steps_completed > 0:
                # No checkpoint: increase time limit for full restart from scratch
                new_time_min = math.ceil(time_elapsed / steps_completed * total_steps_from_scratch * 1.15 / 60)
                if new_time_min > timeout:
                    logger.info(
                        f"Increasing time limit from {timeout} to {new_time_min} minutes"
                        f" (no checkpoint; est. {time_elapsed / steps_completed / 60:.1f} min/step"
                        f" x {total_steps_from_scratch} steps x 1.15)."
                    )
                    try:
                        subprocess.run(
                            ["scontrol", "update", f"jobid={SLURM_JOB_ID}", f"TimeLimit={new_time_min}"],
                            check=True,
                        )
                    except subprocess.CalledProcessError:
                        logger.error(
                            f"Failed to increase time limit to {new_time_min} minutes."
                            " Cancelling job to avoid infinite restart loop."
                        )
                        subprocess.run(["scancel", SLURM_JOB_ID], check=False)
                else:
                    logger.info(f"Not increasing time limit" f" (est. {new_time_min} min <= current {timeout} min).")
            elif steps_remaining is not None:
                # Has checkpoint: optionally reduce time limit
                new_time_min = math.ceil(time_step * (steps_remaining + 2) * 1.1 / 60)
                if new_time_min < timeout:
                    logger.info(
                        f"Updating job time limit from {timeout} to {new_time_min} minutes"
                        f" (est. {time_step / 60:.1f} min/step x {steps_remaining + 2} steps x 1.1)."
                    )
                    subprocess.run(
                        ["scontrol", "update", f"jobid={SLURM_JOB_ID}", f"TimeLimit={new_time_min}"],
                        check=True,
                    )
                else:
                    logger.info(f"Not reducing job time limit (est. {new_time_min} min >= current {timeout} min).")
            logger.info("Waiting for job to be requeued.")
        for h in logger.handlers:
            h.flush()
        time.sleep(120)
        return True

    return False


def verify_checkpoint_complete(ckpt, pretrained_checkpoint, logger):
    """Verify that a probe/fine-tune checkpoint completed all training epochs.

    Compares ckpt["epoch"] against the num_epochs in the checkpoint's saved
    config.  Raises RuntimeError on mismatch so that downstream evals don't
    silently run on an incomplete probe.

    Parameters
    ----------
    ckpt : dict
        Loaded checkpoint dictionary.
    pretrained_checkpoint : str
        Path to the checkpoint file (for error messages).
    logger : logging.Logger
        Logger instance.
    """
    ckpt_epoch = ckpt.get("epoch", None)
    target_epochs = ckpt.get("config", {}).get("optimization", {}).get("num_epochs", None)

    if ckpt_epoch is None or target_epochs is None:
        logger.warning("Cannot verify checkpoint completeness (epoch or num_epochs not in checkpoint). Skipping check.")
        return

    if ckpt_epoch < target_epochs:
        raise RuntimeError(
            f"Checkpoint is incomplete: {pretrained_checkpoint} "
            f"trained for {ckpt_epoch}/{target_epochs} epochs. "
            f"Set verify_checkpoint_complete=false in the eval config to skip this check."
        )
    logger.info(f"Checkpoint verified: {ckpt_epoch}/{target_epochs} epochs completed")


def resolve_third_party_checkpoint(third_party_checkpoint, pretrained_checkpoint):
    """
    Resolve third_party_checkpoint value, inferring model type if needed.

    When third_party_checkpoint is True or "true"/"True", infer the model type
    from the pretrained_checkpoint name prefix.

    Parameters
    ----------
    third_party_checkpoint : str, bool, or None
        The third-party checkpoint type, or True to auto-infer.
    pretrained_checkpoint : str or None
        The checkpoint name to infer model type from.

    Returns
    -------
    str or None
        The resolved model type, or None if not a third-party checkpoint.
    """
    if third_party_checkpoint is None:
        return None

    # Handle True or string "true"/"True" - infer model type from checkpoint name
    if third_party_checkpoint is True or (
        isinstance(third_party_checkpoint, str) and third_party_checkpoint.lower() == "true"
    ):
        if pretrained_checkpoint is None:
            raise ValueError(
                "Cannot infer third-party model type: --pretrained-checkpoint is required "
                "when --third-party-checkpoint is True"
            )
        from evals._common.third_party import infer_model_type

        model_type = infer_model_type(pretrained_checkpoint)
        if model_type is None:
            raise ValueError(
                f"Cannot infer third-party model type from checkpoint name: '{pretrained_checkpoint}'. "
                "Please specify the model type explicitly (e.g., --third-party-checkpoint dinov2)"
            )
        logger.info(f"Inferred third-party model type '{model_type}' from checkpoint '{pretrained_checkpoint}'")
        return model_type

    # Otherwise return as-is (explicit model type like "dinov2", "mae", etc.)
    return third_party_checkpoint


def _redirect_tmpdir():
    """Point TMPDIR at SLURM_TMPDIR so tempfile avoids small /tmp on shared nodes."""
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR")
    if slurm_tmpdir and os.path.isdir(slurm_tmpdir):
        os.environ["TMPDIR"] = slurm_tmpdir
        logger.info(f"Set TMPDIR={slurm_tmpdir} (from SLURM_TMPDIR)")


def _report_node_config():
    """Run the node configuration report script, if it exists."""
    script = os.path.join(os.path.dirname(__file__), os.pardir, "src", "utils", "report_node_config.sh")
    script = os.path.normpath(script)
    if os.path.isfile(script):
        subprocess.run(["bash", script], check=False)


def main(
    eval_name,
    args_eval,
    resume_preempt=False,
    third_party_checkpoint=None,
    pretrained_checkpoint=None,
    **kwargs,
):
    _redirect_tmpdir()
    _report_node_config()
    logger.info(f"Running evaluation: {eval_name}")

    from src.utils.logging import log_git_info

    log_git_info()

    # Resolve third_party_checkpoint (infer model type if True)
    third_party_checkpoint = resolve_third_party_checkpoint(third_party_checkpoint, pretrained_checkpoint)

    # Pop vtab_dataset from kwargs so it's passed explicitly (not all eval modules accept it)
    vtab_dataset = kwargs.pop("vtab_dataset", None)

    eval_kwargs = dict(
        args_eval=args_eval,
        resume_preempt=resume_preempt,
        third_party_checkpoint=third_party_checkpoint,
        pretrained_checkpoint=pretrained_checkpoint,
        **kwargs,
    )
    if vtab_dataset is not None:
        eval_kwargs["vtab_dataset"] = vtab_dataset

    return importlib.import_module(f"evals.{eval_name}.eval").main(**eval_kwargs)
