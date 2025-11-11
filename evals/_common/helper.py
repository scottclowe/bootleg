import logging
import warnings

import torch

from src.helper import load_pretrained

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)


def load_checkpoint(r_path, encoder, classifiers, opt, scalers, val_only=False, frozen_encoder=None):
    if frozen_encoder is None:
        frozen_encoder = encoder is None

    checkpoint = torch.load(r_path, map_location=torch.device("cpu"))
    logger.info(f"read-path: {r_path}")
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
    model_name,
    patch_size=16,
    crop_size=224,
    cls_tokens=0,
    reg_tokens=0,
    drop_path_rate=0.0,
    remove_final_norm=False,
    # Video specific parameters
    frames_per_clip=1,
    tubelet_size=2,
    use_sdpa=True,
    use_SiLU=False,
    tight_SiLU=True,
    uniform_power=False,
    checkpoint_key="target_encoder",
):
    encoder_args = {
        "model_name": model_name,
        "img_size": crop_size,
        "patch_size": patch_size,
        "cls_tokens": cls_tokens,
        "reg_tokens": reg_tokens,
        "use_sdpa": use_sdpa,
        "drop_path_rate": drop_path_rate,
        # "num_frames": frames_per_clip,
        # "tubelet_size": tubelet_size,
        # "uniform_power": uniform_power,
        # "use_SiLU": use_SiLU,
        # "tight_SiLU": tight_SiLU,
    }
    encoder, pretraining_info = load_pretrained(
        pretrained=pretrained, encoder_args=encoder_args, checkpoint_key=checkpoint_key
    )
    if remove_final_norm:
        encoder.norm = torch.nn.Identity()

    if frames_per_clip > 1:

        def forward_prehook(module, input):
            input = input[0]  # [B, C, H, W]
            input = input.unsqueeze(2).repeat(1, 1, frames_per_clip, 1, 1)
            return input

        encoder.register_forward_pre_hook(forward_prehook)

    encoder.to(device)
    return encoder, pretraining_info
