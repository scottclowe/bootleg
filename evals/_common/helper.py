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


# -- Final-norm removal ------------------------------------------------------------------------------------------------
#
# ``remove_final_norm`` replaces ``encoder.norm`` with an Identity. Until 2026-12-05 the third-party wrappers below
# ignored that assignment (their forward applied the wrapped model's own norm), so every probe / fine-tune trained on
# them with ``remove_final_norm: true`` actually saw *normalised* features. Checkpoints written since carry
# ``FINAL_NORM_MARKER``; a checkpoint without it, loaded for one of these wrappers, gets its norm put back so the
# features match what it was trained on.
FINAL_NORM_MARKER = "final_norm_removal_honoured"
_WRAPPERS_THAT_IGNORED_NORM_REMOVAL = frozenset(
    {
        "TimmViTWrapper",
        "SupervisedViTWrapper",
        "TorchvisionViTWrapper",
        "DINOv2Wrapper",
        "FrancaWrapper",
        "CAPIEncoderWrapper",
    }
)


def _unwrap(module):
    while hasattr(module, "module") and isinstance(module.module, torch.nn.Module):
        module = module.module
    return module


def remove_final_norm(encoder):
    """Remove ``encoder``'s final norm (``encoder.norm = Identity``). Returns True if it was removed.

    POST-norm encoders (data2vec2) are left alone: their ``norm`` is the *initial* norm, applied before the blocks.
    The original module is remembered so that :func:`restore_final_norm` can put it back exactly.
    """
    enc = _unwrap(encoder)
    if getattr(enc, "layer_norm_first", True) is False:
        logger.warning(
            "Skipping remove_final_norm for POST-norm model: self.norm is the initial norm, not a final norm."
        )
        return False
    registered = "norm" in enc._modules
    original = enc._modules["norm"] if registered else enc.__dict__.get("norm")
    if isinstance(original, torch.nn.Identity):
        return True
    object.__setattr__(enc, "_final_norm_backup", (original, registered))
    enc.norm = torch.nn.Identity()
    return True


remove_final_norm_ = remove_final_norm  # alias for scopes where a ``remove_final_norm`` flag shadows it


def restore_final_norm(encoder):
    """Undo :func:`remove_final_norm`, restoring the original module (and the state-dict layout). True if restored."""
    enc = _unwrap(encoder)
    backup = enc.__dict__.pop("_final_norm_backup", None)
    if backup is None:
        return False
    original, registered = backup
    if registered:
        enc.norm = original
    else:  # an unregistered alias (DINOv2 / Franca / CAPI wrappers): keep it out of the state dict
        enc._modules.pop("norm", None)
        object.__setattr__(enc, "norm", original)
    return True


def checkpoint_honours_final_norm(checkpoint):
    """Whether a trained probe / fine-tune checkpoint (a dict, or a path to one) was written after the fix."""
    if isinstance(checkpoint, str):
        checkpoint = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=False)
    return bool(checkpoint.get(FINAL_NORM_MARKER, False))


def keep_final_norm_for_legacy_checkpoint(encoder, checkpoint):
    """Put the final norm back if ``checkpoint`` was trained while this encoder's wrapper ignored its removal.

    Call after the encoder is fully built (and any fine-tuned weights are loaded), with the trained probe / fine-tune
    checkpoint (dict or path) whose heads or weights will be used. Returns True if the norm was restored.
    """
    enc = _unwrap(encoder)
    if checkpoint is None or type(enc).__name__ not in _WRAPPERS_THAT_IGNORED_NORM_REMOVAL:
        return False
    if checkpoint_honours_final_norm(checkpoint):
        return False
    if restore_final_norm(enc):
        logger.warning(
            f"Restored the final norm of {type(enc).__name__}: this checkpoint predates the 2026-12-05 fix, so it was"
            " trained on normalised features even though remove_final_norm was set."
        )
        return True
    return False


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
        remove_final_norm_(encoder)

    encoder.to(device)
    return encoder, pretraining_info
