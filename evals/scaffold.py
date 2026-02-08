# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import importlib
import logging
import sys

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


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


def main(
    eval_name,
    args_eval,
    resume_preempt=False,
    third_party_checkpoint=None,
    pretrained_checkpoint=None,
    probe_checkpoint=None,
    **kwargs,
):
    logger.info(f"Running evaluation: {eval_name}")

    # Resolve third_party_checkpoint (infer model type if True)
    third_party_checkpoint = resolve_third_party_checkpoint(third_party_checkpoint, pretrained_checkpoint)

    return importlib.import_module(f"evals.{eval_name}.eval").main(
        args_eval=args_eval,
        resume_preempt=resume_preempt,
        third_party_checkpoint=third_party_checkpoint,
        pretrained_checkpoint=pretrained_checkpoint,
        probe_checkpoint=probe_checkpoint,
        **kwargs,
    )
