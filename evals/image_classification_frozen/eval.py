# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os
import time
from contextlib import nullcontext

_GLOBAL_T0 = time.time()

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    # -- WARNING: IF DOING DISTRIBUTED TRAINING ON A NON-SLURM CLUSTER, MAKE
    # --          SURE TO UPDATE THIS TO GET LOCAL-RANK ON NODE, OR ENSURE
    # --          THAT YOUR JOBS ARE LAUNCHED WITH ONLY 1 DEVICE VISIBLE
    # --          TO EACH PROCESS
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["SLURM_LOCALID"]
except Exception:
    pass

import logging
import math
import pprint

import numpy as np
import torch
import torch.multiprocessing as mp
import torchvision.transforms as transforms
from timm.data import create_transform as timm_make_transforms
from torch.nn.parallel import DistributedDataParallel

import src.models.vision_transformer as vit
from src.datasets.imagenet1k import make_imagenet1k
from src.models.attentive_pooler import AttentiveClassifier
from src.utils.distributed import AllReduce, init_distributed
from src.utils.logging import AverageMeter, CSVLogger

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

pp = pprint.PrettyPrinter(indent=4)

DEFAULT_NORMALIZATION = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def main(args_eval, resume_preempt=False, timeout=None, pretrained_checkpoint=None):

    if pretrained_checkpoint is not None:
        logger.info(f"Using pretrained checkpoint override: {pretrained_checkpoint}")
        pretrain_folder, ckp_fname = os.path.split(pretrained_checkpoint)
        args_eval["pretrain"]["folder"] = pretrain_folder
        args_eval["pretrain"]["checkpoint"] = ckp_fname

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- PRETRAIN
    args_pretrain = args_eval["pretrain"]
    checkpoint_key = args_pretrain["checkpoint_key"] = args_pretrain.get("checkpoint_key", "target_encoder")
    model_name = args_pretrain.get("model_name", None)
    patch_size = args_pretrain.get("patch_size", None)
    cls_tokens = args_pretrain.get("cls_tokens", None)
    reg_tokens = args_pretrain.get("reg_tokens", None)
    pretrain_folder = args_pretrain["folder"]
    ckp_fname = args_pretrain["checkpoint"]
    use_sdpa = args_pretrain["use_sdpa"] = args_pretrain.get("use_sdpa", True)
    # use_SiLU = args_pretrain.get('use_silu', False)
    # tight_SiLU = args_pretrain.get('tight_silu', True)
    # uniform_power = args_pretrain.get('uniform_power', False)
    pretrained_path = os.path.join(pretrain_folder, ckp_fname)
    # Optional [for Video model]:
    # tubelet_size = args_pretrain.get('tubelet_size', 2)
    # frames_per_clip = args_pretrain.get('frames_per_clip', 1)

    # -- DATA
    args_data = args_eval["data"]
    num_workers = args_data["num_workers"]
    dataset_name = args_data["dataset_name"]
    num_classes = args_data["num_classes"]
    root_path = args_data["root_path"]
    image_folder = args_data.get("image_folder", None)
    resolution = args_data["resolution"] = args_data.get("resolution", args_data.get("crop_size", 224))
    crop_scale = args_data["crop_scale"] = args_data.get("crop_scale", (0.08, 1.0))
    auto_augment = args_data["auto_augment"] = args_data.get("auto_augment", False)
    interpolation = args_data["interpolation"] = args_data.get("interpolation", "bilinear")
    re_prob = args_data["re_prob"] = args_data.get("re_prob", 0.0)
    normalization = args_data["normalization"] = args_data.get("normalization", None)
    use_multi_epochs_loader = args_data["use_multi_epochs_loader"] = args_data.get("use_multi_epochs_loader", True)

    # -- OPTIMIZATION
    args_opt = args_eval["optimization"]
    total_batch_size = args_opt["batch_size"]
    num_epochs = args_opt["num_epochs"]
    use_bfloat16 = args_opt["use_bfloat16"]
    classifiers_kwargs = args_eval["classifiers"] = args_eval.get("classifiers", args_opt.get("multihead_kwargs"))
    global_seed = args_eval.get("seed", 0)

    # seed each GPU worker with the same seed, so we generate the same initial parameters (reseeded later)
    np.random.seed(global_seed)
    torch.manual_seed(global_seed)
    torch.backends.cudnn.benchmark = True

    # -- EXPERIMENT-ID/TAG (optional)
    resume_checkpoint = args_eval.get("resume_checkpoint", False) or resume_preempt
    r_file = args_eval.get("read_checkpoint", None)

    # -- LOGGING
    args_logging = args_eval["logging"]
    eval_tag = args_logging["tag"] = args_logging.get("tag", args_eval.get("tag", None))
    write_tag = "probe"
    use_wandb = args_logging["wandb"] = args_logging.get("use_wandb", False)

    if eval_tag is not None:
        pass
    elif args_eval.get("config_file") is not None:
        config_filename = os.path.splitext(os.path.basename(args_eval["config_file"]))[0]
        eval_tag = args_logging["tag"] = config_filename

    # ----------------------------------------------------------------------- #

    try:
        mp.set_start_method("spawn")
    except Exception:
        pass

    if not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)

    world_size, rank = init_distributed()
    if total_batch_size % world_size != 0:
        raise ValueError(f"Total batch size {total_batch_size} must be divisible by world size {world_size}")
    batch_size = total_batch_size // world_size
    args_eval["data"]["world_size"] = world_size
    logger.info(f"Initialized (rank/world-size) {rank}/{world_size}")
    if rank > 0:
        logger.setLevel(logging.ERROR)
        use_wandb = False

    # Initialize model

    # -- pretrained encoder (frozen)
    encoder, pretraining_info = init_model(
        crop_size=resolution,
        device=device,
        pretrained=pretrained_path,
        model_name=model_name,
        patch_size=patch_size,
        cls_tokens=cls_tokens,
        reg_tokens=reg_tokens,
        # frames_per_clip=frames_per_clip,
        # tubelet_size=tubelet_size,
        # uniform_power=uniform_power,
        checkpoint_key=checkpoint_key,
        # use_SiLU=use_SiLU,
        # tight_SiLU=tight_SiLU,
        use_sdpa=use_sdpa,
    )
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False

    if model_name is None:
        model_name = args_eval["pretrain"]["model_name"] = pretraining_info["config"]["meta"]["model_name"]
    if patch_size is None:
        patch_size = args_eval["pretrain"]["patch_size"] = pretraining_info["config"]["mask"]["patch_size"]
    if cls_tokens is None:
        cls_tokens = args_eval["pretrain"]["cls_tokens"] = pretraining_info["config"]["meta"].get("cls_tokens", 0)
    if reg_tokens is None:
        reg_tokens = args_eval["pretrain"]["reg_tokens"] = pretraining_info["config"]["meta"].get("reg_tokens", 0)
    args_eval["pretrain"]["use_rope"] = pretraining_info["config"]["meta"].get("use_rope", False)
    args_eval["pretrain"]["use_layer_scale"] = pretraining_info["config"]["meta"].get("use_layer_scale", False)
    args_eval["pretrain"]["epoch"] = pretraining_info["epoch"]
    if pretraining_info["config"] is None:
        pass
    elif "dataset_name" in pretraining_info["config"]["data"]:
        args_eval["pretrain"]["dataset_name"] = pretraining_info["config"]["data"]["dataset_name"]
    elif pretraining_info["config"]["data"]["image_folder"] == "imagenet/":
        args_eval["pretrain"]["dataset_name"] = "ImageNet-1k"

    # -- init classifier
    classifiers = []
    classifier_type = None
    classifier_type_sh = None
    classifiers_kwargs_use = []
    for ckwargs in classifiers_kwargs:
        if ckwargs["classifier_type"] in {"attentive", "attpool", "attprobe", "attblock"}:
            num_heads = ckwargs["num_heads"] or encoder.num_heads
            complete_block = ckwargs.get("complete_block", ckwargs["classifier_type"] != "attpool")
            if not complete_block:
                ckwargs["classifier_type"] = "attpool"
            elif ckwargs["classifier_type"] == "attpool":
                raise ValueError("attpool classifier must not use a complete cross-attention block")
            use_proj = ckwargs.get("use_proj", False)
            use_residual = ckwargs.get("use_residual", complete_block)
            classifier = AttentiveClassifier(
                embed_dim=encoder.embed_dim,
                num_heads=num_heads,
                depth=ckwargs["num_probe_blocks"],
                num_classes=num_classes,
                complete_block=complete_block,
                use_proj=use_proj,
                use_residual=use_residual,
            )
            ckwargs["classifier_type_sh"] = "Att"
            ckwargs["classifier_type_sh"] += "B" if complete_block else "P"
            extra = ""
            if use_proj is not None:
                extra += ","
                extra += "proj" if use_proj else "noproj"
            if complete_block:
                extra += ","
                extra += "res" if use_residual else "nores"
            classifier_code = f"{ckwargs['classifier_type_sh']}(h{num_heads},b{ckwargs['num_probe_blocks']}{extra})"

        elif ckwargs["classifier_type"] == "linear":

            class AvgPoolDim1(torch.nn.Module):
                def __init__(self, prefix_tokens=0):
                    super().__init__()
                    self.prefix_tokens = prefix_tokens

                def forward(self, x):
                    x = x[:, self.prefix_tokens :]  # Skip CLS and reg tokens, if any
                    return x.mean(dim=1)

            class TransformerBatchNorm(torch.nn.Module):
                def __init__(self, emb_dim):
                    super().__init__()
                    self.bn = torch.nn.BatchNorm1d(emb_dim)

                def forward(self, x):
                    # x shape: (batch, seq_len, emb)
                    x = x.transpose(1, 2)  # -> (batch, emb, seq_len)
                    x = self.bn(x)  # -> (batch, emb, seq_len)
                    x = x.transpose(1, 2)  # -> (batch, seq_len, emb)
                    return x

            layers = [AvgPoolDim1(cls_tokens + reg_tokens), torch.nn.Linear(encoder.embed_dim, num_classes)]
            ckwargs["classifier_type_sh"] = "ALinP"
            if ckwargs["batchnorm_after_average"]:
                layers.insert(1, torch.nn.BatchNorm1d(encoder.embed_dim, affine=False))
                ckwargs["classifier_type_sh"] = "ABLinP"
            if ckwargs["batchnorm_before_average"]:
                layers.insert(0, TransformerBatchNorm(encoder.embed_dim, affine=False))
                ckwargs["classifier_type_sh"] = "B" + ckwargs["classifier_type_sh"]
            classifier = torch.nn.Sequential(*layers)
            classifier = torch.nn.SyncBatchNorm.convert_sync_batchnorm(classifier)
            classifier_code = ckwargs["classifier_type_sh"]

        elif ckwargs["classifier_type"] in {"cls", "cls+reg"}:
            if (ckwargs["classifier_type"] == "cls+reg") or ckwargs.get("include_reg_tokens", False):
                if (ckwargs["classifier_type"] == "cls+reg") and (reg_tokens < 1):
                    logging.warning(f"Invalid number of reg tokens: {reg_tokens}. Skipping CLS+Reg classifier.")
                    continue
                prefix_tokens_use = cls_tokens + reg_tokens
                classifier_code = ckwargs["classifier_type_sh"] = "CLS+Reg"
                ckwargs["classifier_type"] = "cls+reg"
            else:
                prefix_tokens_use = cls_tokens
                classifier_code = ckwargs["classifier_type_sh"] = "CLS"

            if prefix_tokens_use < 1:
                logging.warning(f"Invalid number of CLS tokens: {prefix_tokens_use}. Skipping CLS classifier.")
                continue

            class CLSClassifier(torch.nn.Module):
                def __init__(self, embed_dim, num_classes, cls_tokens=1):
                    super().__init__()
                    self.cls_tokens = cls_tokens
                    self.fc = torch.nn.Linear(embed_dim * cls_tokens, num_classes)

                def forward(self, x):
                    x = x[:, : self.cls_tokens]
                    x = x.flatten(1)
                    return self.fc(x)

            classifier = CLSClassifier(encoder.embed_dim, num_classes, cls_tokens=prefix_tokens_use)

        else:
            raise ValueError(f"Unknown classifier type: {ckwargs['classifier_type']}")

        classifier = classifier.to(device)
        classifier = DistributedDataParallel(classifier, static_graph=True)
        classifiers.append(classifier)

        lr_code = f"{ckwargs['lr_ref']}"
        if ckwargs.get("lr_start") is not None and ckwargs["lr_start"] != ckwargs["lr_ref"]:
            lr_code = f"{ckwargs['lr_start']},{lr_code}"
        if ckwargs.get("lr_final") is not None and ckwargs["lr_final"] != ckwargs["lr_ref"]:
            lr_code = f"{lr_code},{ckwargs['lr_final']}"
        wd_code = f"{ckwargs['wd_ref']}"
        if ckwargs.get("start_wd") is not None and ckwargs["start_wd"] != ckwargs["wd_ref"]:
            wd_code = f"{ckwargs['start_wd']},{wd_code}"
        if ckwargs.get("wd_final") is not None and ckwargs["wd_final"] != ckwargs["wd_ref"]:
            wd_code = f"{wd_code},{ckwargs['wd_final']}"
        classifier_code = f"{classifier_code}_lr{lr_code}_wd{wd_code}_wu{ckwargs['warmup']}"

        ckwargs["classifier_code"] = classifier_code

        if classifier_type is None:
            classifier_type = ckwargs["classifier_type"]
        elif classifier_type != ckwargs["classifier_type"]:
            classifier_type = "_inconsistent"

        if classifier_type_sh is None:
            classifier_type_sh = ckwargs["classifier_type_sh"]
        elif classifier_type_sh != ckwargs["classifier_type_sh"]:
            classifier_type_sh = "_inconsistent"

        classifiers_kwargs_use.append(ckwargs)

    classifiers_kwargs = classifiers_kwargs_use

    print(f"Using {len(classifiers)} classifiers with the following types:")
    print(classifiers)

    # -- seed each GPU worker with a different seed, to remove correlated randomness
    np.random.seed(global_seed + rank)
    torch.manual_seed(global_seed + rank)

    # -- init data-loaders/samplers
    train_loader = make_dataloader(
        dataset_name=dataset_name,
        root_path=root_path,
        resolution=resolution,
        crop_scale=crop_scale,
        auto_augment=auto_augment,
        interpolation=interpolation,
        re_prob=re_prob,
        image_folder=image_folder,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        training=True,
        normalization=normalization,
        use_multi_epochs_loader=use_multi_epochs_loader,
    )
    val_loader = make_dataloader(
        dataset_name=dataset_name,
        root_path=root_path,
        resolution=resolution,
        image_folder=image_folder,
        batch_size=batch_size,
        world_size=world_size,
        rank=rank,
        num_workers=num_workers,
        training=False,
        normalization=normalization,
        use_multi_epochs_loader=use_multi_epochs_loader,
    )
    ipe = len(train_loader)
    logger.info(f"Dataloader created... iterations per epoch: {ipe}")

    # -- optimizers and schedulers
    optimizers, scalers, schedulers, wd_schedulers = init_opt(
        classifiers=classifiers,
        opt_kwargs=classifiers_kwargs,
        iterations_per_epoch=ipe,
        num_epochs=num_epochs,
        use_bfloat16=use_bfloat16,
    )

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, "image_classification_frozen/")
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
    log_file = os.path.join(folder, f"{write_tag}_r{rank}.csv")
    latest_path = os.path.join(folder, f"{write_tag}-latest.pth.tar")
    load_path = None
    if resume_checkpoint:
        load_path = os.path.join(folder, r_file) if r_file is not None else latest_path
        if os.path.exists(load_path):
            if r_file is not None:
                logger.info(f"Will load checkpoint from {load_path}")
            else:
                logger.info(f"Will load latest checkpoint from {load_path}")
            pass
        elif os.path.exists(resume_checkpoint) and str(resume_checkpoint) != "True":
            load_path = resume_checkpoint
            logger.info(f"Loading initial checkpoint from {load_path}")
        else:
            logger.info(f"Checkpoint not found at {load_path}")
            resume_checkpoint = False

    # -- make csv_logger
    if rank == 0:
        csv_logger = CSVLogger(log_file, ("%d", "epoch"), ("%.5f", "loss"), ("%.5f", "acc"))

    # -- load training checkpoint
    start_epoch = 0
    wandb_run_id = None
    if resume_checkpoint:
        classifiers, optimizers, scalers, start_epoch, wandb_run_id = load_checkpoint(
            device=device,
            r_path=latest_path,
            classifiers=classifiers,
            opt=optimizers,
            scalers=scalers,
        )
        for _ in range(start_epoch * ipe):
            [s.step() for s in schedulers]
            [wds.step() for wds in wd_schedulers]

    # -- make wandb logger
    if use_wandb:
        import wandb

        wandb_run_name = f"{eval_tag}__" + os.path.basename(pretrain_folder.strip("/"))
        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        tags = ["eval", "image_classification_frozen", "probe", f"{len(classifiers)}probe", eval_tag]
        if classifier_type != "_inconsistent":
            tags.append(f"{classifier_type}_probe")
        if classifier_type_sh != "_inconsistent":
            tags.append(f"{classifier_type_sh}_probe")
        wandb_args = {
            "project": "xjepa",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, pretrain_id=pretraining_info["run_id"], pretrain_epoch=pretraining_info["epoch"]),
            "dir": folder,
            "job_type": "probe",
            "tags": tags,
        }
        if start_epoch == 0:
            wandb_args["resume"] = "never"
        elif wandb_run_id is not None:
            total_batches = start_epoch * ipe
            # wandb_args["resume_from"] = f"{wandb_run_id}?_step={total_batches}"
            wandb_args["resume"] = "must"
        try:
            wandb.init(**wandb_args)
        except Exception as e:
            logger.info(f"Failed to initialize wandb: {e}\nWhile using arguments: {wandb_args}")
            if "resume_from" in wandb_args:
                logger.info("Falling back to allow resuming from the latest run, instead of using resume_from.")
                wandb_args.pop("resume_from")
                wandb_args["resume"] = "allow"
                logger.info(f"Reinitializing wandb using arguments: {wandb_args}")
            wandb.init(**wandb_args)

    def save_checkpoint(epoch):
        all_classifier_dicts = [c.state_dict() for c in classifiers]
        all_opt_dicts = [o.state_dict() for o in optimizers]

        save_dict = {
            "classifiers": all_classifier_dicts,
            "opt": all_opt_dicts,
            "scaler": None if scalers is None else [s.state_dict() for s in scalers],
            "epoch": epoch,
            "batch_size": batch_size,
            "world_size": world_size,
            "config": args_eval,
            "run_id": wandb_run_id,
        }
        if rank == 0:
            torch.save(save_dict, latest_path)

    # TRAIN LOOP
    for epoch in range(start_epoch, num_epochs):
        # Initialize epoch timer
        t_start_epoch = time.time()

        logger.info("Epoch %d" % (epoch + 1))
        # -- update distributed-data-loader epoch
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        # -- seed each GPU worker's RNG with a seed based on the epoch number
        #    to ensure stability in augmentations even in the event of preemption
        np.random.seed(global_seed + rank + epoch * world_size)
        torch.manual_seed(global_seed + rank + epoch * world_size)

        train_acc, total_batches = run_one_epoch(
            device=device,
            training=True,
            encoder=encoder,
            classifiers=classifiers,
            scalers=scalers,
            optimizers=optimizers,
            schedulers=schedulers,
            wd_schedulers=wd_schedulers,
            data_loader=train_loader,
            use_bfloat16=use_bfloat16,
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            classifiers_kwargs=classifiers_kwargs,
        )

        val_acc, _ = run_one_epoch(
            device=device,
            training=False,
            encoder=encoder,
            classifiers=classifiers,
            scalers=scalers,
            optimizers=optimizers,
            schedulers=schedulers,
            wd_schedulers=wd_schedulers,
            data_loader=val_loader,
            use_bfloat16=use_bfloat16,
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            total_batches=total_batches,
            classifiers_kwargs=classifiers_kwargs,
        )

        logger.info("[%5d] train: %.3f%% test: %.3f%%" % (epoch + 1, train_acc, val_acc))
        if rank == 0:
            csv_logger.log(epoch + 1, train_acc, val_acc)
        save_checkpoint(epoch + 1)

        if epoch + 1 < num_epochs and timeout is not None:
            logger.info("Checking whether there is enough time for another epoch...")
            # If this isn't the last epoch, check to see if we have time to do another epoch
            # Time elapsed since the start of the epoch
            time_epoch = time.time() - t_start_epoch
            # Time elapsed since the job was launched
            time_elapsed = time.time() - _GLOBAL_T0 + 5
            # timeout is in minutes, so we have to convert it to seconds
            time_remaining = (timeout - 2) * 60 - time_elapsed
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
                    SLURM_JOB_ID = os.environ["SLURM_JOB_ID"]
                    logger.info(f"Requeuing job {SLURM_JOB_ID}...")
                    import subprocess

                    subprocess.run(["scontrol", "requeue", SLURM_JOB_ID], check=True)
                    logger.info("Waiting for job to be requeued.")
                time.sleep(120)  # wait for the job to be requeued


def run_one_epoch(
    device,
    training,
    encoder,
    classifiers,
    scalers,
    optimizers,
    schedulers,
    wd_schedulers,
    data_loader,
    use_bfloat16,
    epoch=None,
    num_epochs=None,
    use_wandb=False,
    total_batches=None,
    wandb_prefix="Probe",
    classifiers_kwargs=None,
):
    if use_wandb:
        if epoch is None:
            raise ValueError("Epoch must be provided when logging with wandb.")
        if classifiers_kwargs is None:
            raise ValueError("classifiers_kwargs must be provided when logging with wandb.")

        import wandb

        ipe = len(data_loader)

    for c in classifiers:
        c.train(mode=training)

    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    log_freq = 20
    partition = "train" if training else "val"
    criterion = torch.nn.CrossEntropyLoss()
    top1_meters = [AverageMeter() for _ in classifiers]
    loss_meters = [AverageMeter() for _ in classifiers]
    time_meter = AverageMeter()
    time_data = AverageMeter()
    time_enc_meter = AverageMeter()
    time_clf_meter = AverageMeter()
    time_backward_meter = AverageMeter()
    epoch_samples_seen = 0

    # Initialize batch timer
    t_start_epoch = t_end_batch = time.time()

    for itr, data in enumerate(data_loader):

        if itr == 0:
            logger.info(f"imgs input shape...........: {data[0].shape}")
            logger.info(f"targets shape..............: {data[1].shape}")

        # Measure time taken to load the batch
        etime_data = time.time() - t_end_batch
        time_data.update(etime_data)

        if training:
            [s.step() for s in schedulers]
            [wds.step() for wds in wd_schedulers]

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_bfloat16):
            imgs, labels = data[0].to(device), data[1].to(device)
            with torch.no_grad():
                start = torch.cuda.Event(enable_timing=True)
                encoder_end = torch.cuda.Event(enable_timing=True)
                classifier_end = torch.cuda.Event(enable_timing=True)
                start.record()
                outputs = encoder(imgs, remove_reg_tokens=False)
                encoder_end.record()
                torch.cuda.synchronize()
                if itr == 0:
                    logger.info(f"encoder output shape.......: {outputs.shape}")
            with nullcontext() if training else torch.no_grad():
                outputs = [c(outputs) for c in classifiers]
                if itr == 0:
                    logger.info(f"classifiers[0] output shape.: {outputs[0].shape}")

        losses = [criterion(o, labels) for o in outputs]
        top1_accs = [100.0 * o.max(dim=1).indices.eq(labels).sum() / len(imgs) for o in outputs]
        top1_accs = [float(AllReduce.apply(t)) for t in top1_accs]
        for t1m, t1a in zip(top1_meters, top1_accs):
            t1m.update(t1a)
        for lm, lv in zip(loss_meters, losses):
            lm.update(float(lv))

        classifier_end.record()
        torch.cuda.synchronize()
        etime_enc = start.elapsed_time(encoder_end)
        etime_clf = encoder_end.elapsed_time(classifier_end)

        if training:
            backward_end = torch.cuda.Event(enable_timing=True)
            if use_bfloat16:
                [s.scale(l).backward() for s, l in zip(scalers, losses)]
                [s.step(o) for s, o in zip(scalers, optimizers)]
                [s.update() for s in scalers]
            else:
                [loss.backward() for loss in losses]
                [o.step() for o in optimizers]
            [o.zero_grad() for o in optimizers]
            backward_end.record()
            torch.cuda.synchronize()
            time_backward_meter.update(encoder_end.elapsed_time(backward_end))
            etime = start.elapsed_time(backward_end)
        else:
            etime = start.elapsed_time(classifier_end)

        time_meter.update(etime)
        time_enc_meter.update(etime_enc)
        time_clf_meter.update(etime_clf)
        epoch_samples_seen += len(imgs) * world_size

        # -- Logging
        if (itr % log_freq == 0) or itr == len(data_loader) - 1:
            _agg_top1 = np.array([t1m.avg for t1m in top1_meters])
            _agg_loss = np.array([lm.avg for lm in loss_meters])
            logger.info(
                "["
                + (f"{epoch + 1}/{num_epochs}, " if epoch is not None else "")
                + f"{itr + 1:5d}/{len(data_loader):5d}]"
                + f" top1: {_agg_top1.max():7.3f} [{_agg_top1.mean():7.3f}, {_agg_top1.min():7.3f}]"
                + f" loss: {_agg_loss.min():.3f} [{_agg_loss.mean():.3f}, {_agg_loss.max():.3f}]"
                + f" [mem: {torch.cuda.max_memory_allocated() / 1024.**2:.2e} MB]"
                + f" [lr[0][0]: {optimizers[0].param_groups[0]['lr']:.2e}]"
                + f" [wd[0][0]: {optimizers[0].param_groups[0]['weight_decay']:.2e}]"
            )
            if use_wandb and training:
                # Epoch progress interpolates smoothly between epochs
                epoch_progress = epoch + (itr + 1) / ipe
                # Throughput is the number of samples processed per second
                batch_size_all = len(imgs) * world_size
                throughput = batch_size_all / (time.time() - t_end_batch)
                total_batches = epoch * ipe + itr + 1
                n_samples_seen = epoch * ipe * batch_size_all + epoch_samples_seen
                # Record the stats
                log_dict = {
                    f"{wandb_prefix}/stepwise/{partition}/epoch": epoch,
                    f"{wandb_prefix}/stepwise/{partition}/epoch_progress": epoch_progress,
                    f"{wandb_prefix}/stepwise/{partition}/n_samples_seen": n_samples_seen,
                    f"{wandb_prefix}/stepwise/{partition}/throughput": throughput,
                    f"{wandb_prefix}/stepwise/{partition}/duration/dataloader": etime_data,
                    f"{wandb_prefix}/stepwise/{partition}/duration/model": etime / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/encoder": etime_enc / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/classifier": etime_clf / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/backward": time_backward_meter.val / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/overall": time.time() - t_end_batch,
                }
                for ckwargs, t1m, lm, opt in zip(classifiers_kwargs, top1_meters, loss_meters, optimizers):
                    lr = opt.param_groups[0]["lr"]
                    wd = opt.param_groups[0]["weight_decay"]
                    log_dict[f"{wandb_prefix}/stepwise/{partition}/{ckwargs['classifier_code']}/lr"] = lr
                    log_dict[f"{wandb_prefix}/stepwise/{partition}/{ckwargs['classifier_code']}/wd"] = wd
                    log_dict[f"{wandb_prefix}/stepwise/{partition}/{ckwargs['classifier_code']}/loss"] = lm.val
                    log_dict[f"{wandb_prefix}/stepwise/{partition}/{ckwargs['classifier_code']}/top1"] = t1m.val
                # Send to wandb
                wandb.log(log_dict, step=total_batches)

        # Record the time when we finished this batch
        t_end_batch = time.time()

    if use_wandb:
        # Throughput is the number of samples processed per second
        batch_size_all = len(imgs) * world_size
        throughput = epoch_samples_seen / (time.time() - t_start_epoch)
        if training:
            total_batches = epoch * ipe + itr + 1
            n_samples_seen = epoch * ipe * batch_size_all + epoch_samples_seen
        # Record the stats
        log_dict = {
            f"{wandb_prefix}/epochwise/epoch": epoch,
            f"{wandb_prefix}/epochwise/{partition}/throughput": throughput,
            f"{wandb_prefix}/epochwise/{partition}/duration/dataloader": time_data.sum,
            f"{wandb_prefix}/epochwise/{partition}/duration/model": time_meter.sum / 1000,
            f"{wandb_prefix}/epochwise/{partition}/duration/encoder": time_enc_meter.sum / 1000,
            f"{wandb_prefix}/epochwise/{partition}/duration/classifier": time_clf_meter.sum / 1000,
            f"{wandb_prefix}/epochwise/{partition}/duration/overall": time.time() - t_start_epoch,
        }
        top1_by_type = {}
        name_top1_by_type = {}
        loss_by_type = {}
        name_loss_by_type = {}
        for ckwargs, t1m, lm in zip(classifiers_kwargs, top1_meters, loss_meters):
            log_dict[f"{wandb_prefix}/epochwise/{partition}/{ckwargs['classifier_code']}/top1"] = t1m.avg
            log_dict[f"{wandb_prefix}/epochwise/{partition}/{ckwargs['classifier_code']}/loss"] = lm.avg
            clf_type = ckwargs["classifier_type"]
            if clf_type not in top1_by_type:
                top1_by_type[clf_type] = t1m.avg
                name_top1_by_type[clf_type] = ckwargs["classifier_code"]
                loss_by_type[clf_type] = lm.avg
                name_loss_by_type[clf_type] = ckwargs["classifier_code"]
            else:
                if t1m.avg > top1_by_type[clf_type]:
                    top1_by_type[clf_type] = t1m.avg
                    name_top1_by_type[clf_type] = ckwargs["classifier_code"]
                if lm.avg < loss_by_type[clf_type]:
                    loss_by_type[clf_type] = lm.avg
                    name_loss_by_type[clf_type] = ckwargs["classifier_code"]
        for clf_type, top1 in top1_by_type.items():
            log_dict[f"{wandb_prefix}/epochwise/{partition}/best_{clf_type}/top1"] = top1
            log_dict[f"{wandb_prefix}/epochwise/{partition}/best_{clf_type}/top1_name"] = name_top1_by_type[clf_type]
        for clf_type, loss in loss_by_type.items():
            log_dict[f"{wandb_prefix}/epochwise/{partition}/best_{clf_type}/loss"] = loss
            log_dict[f"{wandb_prefix}/epochwise/{partition}/best_{clf_type}/loss_name"] = name_loss_by_type[clf_type]
        if training:
            log_dict[f"{wandb_prefix}/stepwise/{partition}/epoch"] = epoch
            log_dict[f"{wandb_prefix}/stepwise/{partition}/epoch_progress"] = epoch + 1
            log_dict[f"{wandb_prefix}/stepwise/{partition}/n_samples_seen"] = n_samples_seen
            log_dict[f"{wandb_prefix}/epochwise/{partition}/n_samples_seen"] = n_samples_seen
            log_dict[f"{wandb_prefix}/epochwise/{partition}/duration/backward"] = time_backward_meter.sum / 1000
        # Send to wandb
        wandb.log(log_dict, step=total_batches)

    _agg_top1 = np.array([t1m.avg for t1m in top1_meters])
    return _agg_top1.max(), total_batches


def load_checkpoint(device, r_path, classifiers, opt, scalers, val_only=False):
    checkpoint = torch.load(r_path, map_location=torch.device("cpu"))
    logger.info(f"read-path: {r_path}")

    # -- loading encoder
    msg = [c.load_state_dict(pd, strict=True) for c, pd in zip(classifiers, checkpoint["classifiers"])]

    if val_only:
        logger.info(f"loaded pretrained classifier from epoch with msg: {msg}")
        return classifiers, opt, scalers, 0

    epoch = checkpoint["epoch"]
    run_id = checkpoint.get("run_id", None)
    logger.info(f"loaded pretrained classifier from epoch {epoch} with msg: {msg}")

    # -- loading optimizers
    [o.load_state_dict(c) for o, c in zip(opt, checkpoint["opt"])]

    if scalers is not None:
        [s.load_state_dict(c) for s, c in zip(scalers, checkpoint["scaler"])]
    logger.info(f"loaded optimizers from epoch {epoch}")

    return classifiers, opt, scalers, epoch, run_id


def load_pretrained(pretrained, encoder=None, encoder_args=None, checkpoint_key="target_encoder"):
    logger.info(f"Loading pretrained model from {pretrained}")
    checkpoint = torch.load(pretrained, map_location="cpu")
    pretrained_dict = checkpoint[checkpoint_key]

    if encoder is None:
        if encoder_args is None and "config" not in checkpoint:
            raise ValueError("Encoder arguments must be provided if 'config' is not in the pretrained dictionary.")
        if encoder_args is None:
            encoder_args = {}
        auto_encoder_args = {}
        if "config" in checkpoint:
            auto_encoder_args["model_name"] = checkpoint["config"]["meta"]["model_name"]
            auto_encoder_args["img_size"] = checkpoint["config"]["data"]["crop_size"]
            auto_encoder_args["patch_size"] = checkpoint["config"]["mask"]["patch_size"]
            auto_encoder_args["cls_tokens"] = checkpoint["config"]["meta"].get("cls_tokens", 0)
            auto_encoder_args["reg_tokens"] = checkpoint["config"]["meta"].get("reg_tokens", 0)
            auto_encoder_args["use_rope"] = checkpoint["config"]["meta"].get("use_rope", False)
            auto_encoder_args["use_layer_scale"] = checkpoint["config"]["meta"].get("use_layer_scale", False)
            auto_encoder_args["use_sdpa"] = checkpoint["config"]["meta"].get("use_sdpa", True)
            for k in auto_encoder_args:
                if k not in encoder_args or encoder_args[k] is None:
                    encoder_args[k] = auto_encoder_args[k]
                elif k not in {"img_size", "use_sdpa"}:
                    if encoder_args[k] != auto_encoder_args[k]:
                        raise ValueError(
                            f"Conflicting encoder architecture key found: '{k}'"
                            f" {encoder_args[k]} (ours) vs {auto_encoder_args[k]} (checkpoint)"
                        )
        model_name = encoder_args.pop("model_name")
        encoder = vit.__dict__[model_name](**encoder_args)

    pretrained_dict = {k.replace("module.", ""): v for k, v in pretrained_dict.items()}
    pretrained_dict = {k.replace("backbone.", ""): v for k, v in pretrained_dict.items()}
    for k, v in encoder.state_dict().items():
        if k not in pretrained_dict:
            logger.info(f'key "{k}" could not be found in loaded state dict')
        elif pretrained_dict[k].shape != v.shape:
            logger.info(f'key "{k}" is of different shape in model and loaded state dict')
            pretrained_dict[k] = v
    msg = encoder.load_state_dict(pretrained_dict, strict=True)
    print(encoder)
    logger.info(f"loaded pretrained model with msg: {msg}")
    logger.info(f'loaded pretrained encoder from epoch: {checkpoint["epoch"]}\n path: {pretrained}')
    pretraining_info = {
        "epoch": checkpoint["epoch"],
        "config": checkpoint.get("config", None),
        "run_id": checkpoint.get("run_id", None),
    }
    del checkpoint
    return encoder, pretraining_info


def make_dataloader(
    dataset_name,
    root_path,
    image_folder,
    batch_size,
    world_size,
    rank,
    num_workers=8,
    resolution=224,
    crop_scale=(0.08, 1.0),
    auto_augment="original",
    interpolation="bicubic",
    re_prob=0.25,
    training=False,
    subset_file=None,
    normalization=None,
    use_multi_epochs_loader=False,
):
    if normalization is None:
        normalization = DEFAULT_NORMALIZATION

    if training:
        logger.info("implementing auto-augment strategy")
        transform = timm_make_transforms(
            input_size=resolution,
            is_training=training,
            scale=crop_scale,
            auto_augment=auto_augment,
            interpolation=interpolation,
            re_prob=re_prob,
            re_mode="pixel",
            re_count=1,
            mean=normalization[0],
            std=normalization[1],
        )
    else:
        transform = transforms.Compose(
            [
                transforms.Resize(size=int(np.round(resolution * 256 / 224))),
                transforms.CenterCrop(size=resolution),
                transforms.ToTensor(),
                transforms.Normalize(normalization[0], normalization[1]),
            ]
        )

    _, data_loader, sampler = make_imagenet1k(
        transform=transform,
        batch_size=batch_size,
        num_workers=num_workers,
        world_size=world_size,
        rank=rank,
        root_path=root_path,
        image_folder=image_folder,
        training=training,
        copy_data=False,
        drop_last=None,
        subset_file=subset_file,
        use_multi_epochs_loader=use_multi_epochs_loader,
    )
    return data_loader


def init_model(
    device,
    pretrained,
    model_name,
    patch_size=16,
    crop_size=224,
    cls_tokens=0,
    reg_tokens=0,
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
        # "num_frames": frames_per_clip,
        # "tubelet_size": tubelet_size,
        # "uniform_power": uniform_power,
        # "use_SiLU": use_SiLU,
        # "tight_SiLU": tight_SiLU,
    }
    encoder, pretraining_info = load_pretrained(
        pretrained=pretrained, encoder_args=encoder_args, checkpoint_key=checkpoint_key
    )

    if frames_per_clip > 1:

        def forward_prehook(module, input):
            input = input[0]  # [B, C, H, W]
            input = input.unsqueeze(2).repeat(1, 1, frames_per_clip, 1, 1)
            return input

        encoder.register_forward_pre_hook(forward_prehook)

    encoder.to(device)
    return encoder, pretraining_info


def init_opt(classifiers, iterations_per_epoch, opt_kwargs, num_epochs, use_bfloat16=False):
    optimizers, schedulers, wd_schedulers, scalers = [], [], [], []
    for c, kwargs in zip(classifiers, opt_kwargs):
        param_groups = [
            {
                "params": (p for n, p in c.named_parameters()),
                "mc_warmup_steps": int(kwargs.get("warmup") * iterations_per_epoch),
                "mc_lr_start": kwargs.get("lr_start"),
                "mc_lr_ref": kwargs.get("lr_ref"),
                "mc_lr_final": kwargs.get("lr_final"),
                "mc_wd_ref": kwargs.get("wd_ref"),
                "mc_wd_final": kwargs.get("wd_final"),
            }
        ]
        ipe_scale = kwargs.get("ipe_scale", 1.0)
        logger.info("Using AdamW")
        optimizers.append(torch.optim.AdamW(param_groups))
        schedulers.append(
            WarmupCosineLRSchedule(optimizers[-1], T_max=int(ipe_scale * num_epochs * iterations_per_epoch))
        )
        wd_schedulers.append(CosineWDSchedule(optimizers[-1], T_max=int(ipe_scale * num_epochs * iterations_per_epoch)))
        scalers.append(torch.amp.GradScaler("cuda") if use_bfloat16 else None)
    return optimizers, scalers, schedulers, wd_schedulers


class WarmupCosineLRSchedule(object):

    def __init__(self, optimizer, T_max, last_epoch=-1):
        self.optimizer = optimizer
        self.T_max = T_max
        self._step = 0.0

    def step(self):
        self._step += 1
        for group in self.optimizer.param_groups:
            lr_ref = group.get("mc_lr_ref")
            lr_final = group.get("mc_lr_final")
            lr_start = group.get("mc_lr_start")
            warmup_steps = group.get("mc_warmup_steps")
            T_max = self.T_max - warmup_steps
            if self._step < warmup_steps:
                progress = float(self._step) / float(max(1, warmup_steps))
                new_lr = lr_start + progress * (lr_ref - lr_start)
            else:
                # -- progress after warmup
                progress = float(self._step - warmup_steps) / float(max(1, T_max))
                new_lr = max(
                    lr_final,
                    lr_final + (lr_ref - lr_final) * 0.5 * (1.0 + math.cos(math.pi * progress)),
                )
            group["lr"] = new_lr


class CosineWDSchedule(object):

    def __init__(self, optimizer, T_max):
        self.optimizer = optimizer
        self.T_max = T_max
        self._step = 0.0

    def step(self):
        self._step += 1
        progress = self._step / self.T_max

        for group in self.optimizer.param_groups:
            wd_ref = group.get("mc_wd_ref")
            wd_final = group.get("mc_wd_final")
            new_wd = wd_final + (wd_ref - wd_final) * 0.5 * (1.0 + math.cos(math.pi * progress))
            if wd_final <= wd_ref:
                new_wd = max(wd_final, new_wd)
            else:
                new_wd = min(wd_final, new_wd)
            group["weight_decay"] = new_wd
