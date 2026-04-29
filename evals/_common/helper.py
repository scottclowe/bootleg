import logging
import warnings

import torch

from src.helper import load_pretrained

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)


_ABS_PREFIXES_TO_RELATIVIZE = (
    "/project/aip-gwtaylor/slowe/git/scottclowe/bootleg/",
    "/project/aip-gwtaylor/slowe/git/scottclowe/ijepa/",
)


def relativize_pretrain_folder(folder):
    """Strip cluster-specific absolute prefixes so the path resolves under CWD."""
    if not folder:
        return folder
    for prefix in _ABS_PREFIXES_TO_RELATIVIZE:
        if folder.startswith(prefix):
            return "./" + folder[len(prefix) :]
    return folder


def load_checkpoint(
    encoder, classifiers, opt, scalers, val_only=False, frozen_encoder=None, r_path=None, checkpoint=None
):
    if frozen_encoder is None:
        frozen_encoder = encoder is None

    if r_path is None and checkpoint is None:
        raise ValueError("Either r_path or checkpoint must be provided to load a checkpoint.")
    if r_path is not None and checkpoint is not None:
        raise ValueError("Only one of r_path or checkpoint should be provided to load a checkpoint.")
    if checkpoint is None:
        logger.info(f"Loading checkpoint from {r_path}")
        checkpoint = torch.load(r_path, map_location=torch.device("cpu"))

    epoch = checkpoint["epoch"]

    # -- loading encoder
    if "encoder" in checkpoint:
        if frozen_encoder:
            warnings.warn(
                "Loading checkpointed encoder weights into a frozen encoder.",
                UserWarning,
                stacklevel=2,
            )
        msg = encoder.load_state_dict(checkpoint["encoder"])
        logger.info(f"loaded pretrained encoder from epoch {epoch} with msg: {msg}")
    elif not frozen_encoder:
        raise ValueError("No encoder weights found in checkpoint, but encoder is being fine-tuned.")

    # -- loading classifier(s)
    msg = [c.load_state_dict(pd, strict=True) for c, pd in zip(classifiers, checkpoint["classifiers"])]

    if val_only:
        logger.info(f"loaded pretrained classifier from epoch {epoch} with msg: {msg}")
        return encoder, classifiers, opt, scalers, 0

    run_id = checkpoint.get("run_id", None)
    logger.info(f"loaded pretrained classifier from epoch {epoch} with msg: {msg}")

    # -- loading optimizers
    [o.load_state_dict(c) for o, c in zip(opt, checkpoint["opt"])]

    if scalers is not None:
        [s.load_state_dict(c) for s, c in zip(scalers, checkpoint["scaler"])]
    logger.info(f"loaded optimizers from epoch {epoch}")

    return encoder, classifiers, opt, scalers, epoch, run_id


def init_model(
    device,
    pretrained,
    model_name=None,
    patch_size=None,
    crop_size=None,
    cls_tokens=None,
    reg_tokens=None,
    drop_path_rate=0.0,
    remove_final_norm=False,
    use_sdpa=True,
    checkpoint_key="target_encoder",
    in_chans=None,
    adapt_patch_embed=None,
):
    encoder_args = {
        "model_name": model_name,
        "img_size": crop_size,
        "patch_size": patch_size,
        "cls_tokens": cls_tokens,
        "reg_tokens": reg_tokens,
        "use_sdpa": use_sdpa,
        "drop_path_rate": drop_path_rate,
        "in_chans": in_chans,
    }
    encoder, pretraining_info = load_pretrained(
        pretrained=pretrained,
        encoder_args=encoder_args,
        checkpoint_key=checkpoint_key,
        adapt_patch_embed=adapt_patch_embed,
    )
    if remove_final_norm:
        encoder.norm = torch.nn.Identity()

    encoder.to(device)
    return encoder, pretraining_info
