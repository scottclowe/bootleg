# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import os
import time

_GLOBAL_T0 = time.time()

# -- FOR DISTRIBUTED TRAINING ENSURE ONLY 1 DEVICE VISIBLE PER PROCESS
try:
    # -- WARNING: IF DOING DISTRIBUTED TRAINING ON A NON-SLURM CLUSTER, MAKE
    # --          SURE TO UPDATE THIS TO GET LOCAL-RANK ON NODE, OR ENSURE
    # --          THAT YOUR JOBS ARE LAUNCHED WITH ONLY 1 DEVICE VISIBLE
    # --          TO EACH PROCESS
    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['SLURM_LOCALID']
except Exception:
    pass

import logging
import pprint

import numpy as np

import torch
import torch.multiprocessing as mp
import torchvision.transforms as transforms

from torch.nn.parallel import DistributedDataParallel

from timm.data import create_transform as timm_make_transforms

import src.models.vision_transformer as vit
from src.datasets.imagenet1k import make_imagenet1k
from src.models.attentive_pooler import AttentiveClassifier
from src.utils.distributed import (
    init_distributed,
    AllReduce
)
from src.utils.schedulers import (
    WarmupCosineSchedule,
    CosineWDSchedule,
)
from src.utils.logging import (
    AverageMeter,
    CSVLogger
)

logging.basicConfig()
logger = logging.getLogger()
logger.setLevel(logging.INFO)

_GLOBAL_SEED = 0
np.random.seed(_GLOBAL_SEED)
torch.manual_seed(_GLOBAL_SEED)
torch.backends.cudnn.benchmark = True

pp = pprint.PrettyPrinter(indent=4)


def main(args_eval, resume_preempt=False, timeout=None, pretrained_checkpoint=None):

    if pretrained_checkpoint is not None:
        logger.info(f'Using pretrained checkpoint override: {pretrained_checkpoint}')
        pretrain_folder, ckp_fname = os.path.split(pretrained_checkpoint)
        args_eval['pretrain']['folder'] = pretrain_folder
        args_eval['pretrain']['checkpoint'] = ckp_fname

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- PRETRAIN
    args_pretrain = args_eval.get('pretrain')
    checkpoint_key = args_pretrain.get('checkpoint_key', 'target_encoder')
    model_name = args_pretrain.get('model_name', None)
    patch_size = args_pretrain.get('patch_size', None)
    num_register_tokens = args_pretrain.get('num_register_tokens', 0)
    pretrain_folder = args_pretrain.get('folder', None)
    ckp_fname = args_pretrain.get('checkpoint', None)
    tag = args_pretrain.get('write_tag', None)
    use_sdpa = args_pretrain.get('use_sdpa', True)
    # use_SiLU = args_pretrain.get('use_silu', False)
    # tight_SiLU = args_pretrain.get('tight_silu', True)
    # uniform_power = args_pretrain.get('uniform_power', False)
    pretrained_path = os.path.join(pretrain_folder, ckp_fname)
    # Optional [for Video model]:
    # tubelet_size = args_pretrain.get('tubelet_size', 2)
    # frames_per_clip = args_pretrain.get('frames_per_clip', 1)

    # -- DATA
    args_data = args_eval.get('data')
    num_workers = args_data.get('num_workers')
    dataset_name = args_data.get('dataset_name')
    num_classes = args_data.get('num_classes')
    root_path = args_data.get('root_path', None)
    image_folder = args_data.get('image_folder', None)
    crop_size = resolution = args_data.get('resolution', args_data.get('crop_size', 224))
    crop_scale = args_data.get('crop_scale', (0.08, 1.0))
    auto_augment = args_data.get('autoaugment', False)
    interpolation = args_data.get('interpolation', 'bilinear')
    re_prob = args_data.get('re_prob', 0.0)

    # -- OPTIMIZATION
    args_opt = args_eval.get('optimization')
    classifier_type = args_opt.get('classifier_type', 'attentive')
    batch_size = args_opt.get('batch_size')
    num_epochs = args_opt.get('num_epochs')
    ipe_scale = args_opt.get('ipe_scale')  # scheduler scale factor (def: 1.0)
    wd = args_opt.get('weight_decay')
    final_wd = args_opt.get('final_weight_decay', wd)
    start_lr = args_opt.get('start_lr')
    lr = args_opt.get('lr')
    final_lr = args_opt.get('final_lr')
    warmup = args_opt.get('warmup')
    use_bfloat16 = args_opt.get('use_bfloat16')

    # -- EXPERIMENT-ID/TAG (optional)
    load_model = resume_checkpoint = args_eval.get('resume_checkpoint', False) or resume_preempt
    r_file = args_eval.get('read_checkpoint', None)

    # -- LOGGING
    args_logging = args_eval.get('logging')
    eval_tag = args_logging.get('tag', args_eval.get('tag', None))
    use_wandb = args_logging.get('use_wandb', False)

    # ----------------------------------------------------------------------- #

    try:
        mp.set_start_method('spawn')
    except Exception:
        pass

    if not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)

    world_size, rank = init_distributed()
    logger.info(f'Initialized (rank/world-size) {rank}/{world_size}')
    if rank > 0:
        logger.setLevel(logging.ERROR)
        use_wandb = False

    # -- log/checkpointing paths
    folder = os.path.join(pretrain_folder, 'image_classification_frozen/')
    if eval_tag is not None:
        folder = os.path.join(folder, eval_tag)
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)
    log_file = os.path.join(folder, f'{tag}_r{rank}.csv')
    latest_path = os.path.join(folder, f'{tag}-latest.pth.tar')
    load_path = None
    if resume_checkpoint:
        load_path = os.path.join(folder, r_file) if r_file is not None else latest_path
        if os.path.exists(load_path):
            if r_file is not None:
                logger.info(f'Will load checkpoint from {load_path}')
            else:
                logger.info(f'Will load latest checkpoint from {load_path}')
            pass
        elif os.path.exists(resume_checkpoint) and str(resume_checkpoint) != "True":
            load_path = resume_checkpoint
            logger.info(f'Loading initial checkpoint from {load_path}')
        else:
            logger.info(f'Checkpoint not found at {load_path}')
            resume_checkpoint = False

    # -- make csv_logger
    if rank == 0:
        csv_logger = CSVLogger(log_file,
                               ('%d', 'epoch'),
                               ('%.5f', 'loss'),
                               ('%.5f', 'acc'))

    # Initialize model

    # -- pretrained encoder (frozen)
    encoder, pretraining_info = init_model(
        crop_size=resolution,
        device=device,
        pretrained=pretrained_path,
        model_name=model_name,
        patch_size=patch_size,
        num_register_tokens=num_register_tokens,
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

    # -- init classifier
    if classifier_type == "attentive":
        classifier = AttentiveClassifier(
            embed_dim=encoder.embed_dim,
            num_heads=encoder.num_heads,
            depth=1,
            num_classes=num_classes
        )
        classifier_type_sh = "AP"
    elif classifier_type == "linear":
        class AvgPoolDim1(torch.nn.Module):
            def forward(self, x):
                return x.mean(dim=1)

        classifier = torch.nn.Sequential(
            AvgPoolDim1(),
            torch.nn.Linear(encoder.embed_dim, num_classes),
        )
        classifier_type_sh = "LP"
    else:
        raise ValueError(f'Unknown classifier type: {classifier_type}')
    classifier = classifier.to(device)

    # -- seed each GPU worker with a different seed, to remove correlated randomness
    np.random.seed(_GLOBAL_SEED + rank)
    torch.manual_seed(_GLOBAL_SEED + rank)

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
    )
    ipe = len(train_loader)
    logger.info(f'Dataloader created... iterations per epoch: {ipe}')

    # -- optimizer and scheduler
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        classifier=classifier,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        final_lr=final_lr,
        iterations_per_epoch=ipe,
        warmup=warmup,
        num_epochs=num_epochs,
        use_bfloat16=use_bfloat16,
        ipe_scale=ipe_scale,
    )
    classifier = DistributedDataParallel(classifier, static_graph=True)

    # -- load training checkpoint
    start_epoch = 0
    wandb_run_id = None
    if resume_checkpoint:
        classifier, optimizer, scaler, start_epoch, wandb_run_id = load_checkpoint(
            device=device,
            r_path=load_path,
            classifier=classifier,
            opt=optimizer,
            scaler=scaler)
        for _ in range(start_epoch*ipe):
            scheduler.step()
            wd_scheduler.step()

    # -- make wandb logger
    if use_wandb:
        import wandb

        wandb_run_name = f"{classifier_type_sh}__" + os.path.basename(pretrain_folder.strip("/"))
        if wandb_run_id is None:
            wandb_run_id = os.environ.get("SLURM_JOB_ID", None)
            if wandb_run_id is not None and os.environ.get("SLURM_CLUSTER_NAME", "") != "":
                wandb_run_id = os.environ["SLURM_CLUSTER_NAME"] + "." + wandb_run_id
        wandb_args = {
            "project": "xjepa",
            "name": wandb_run_name,
            "id": wandb_run_id,
            "config": dict(args_eval, pretrain_id=pretraining_info["run_id"], pretrain_epoch=pretraining_info["epoch"]),
            "dir": folder,
            "job_type": f"{classifier_type}_probe",
            "tags": ["eval", "image_classification_frozen", f"{classifier_type}_probe"],
        }
        if start_epoch == 0:
            wandb_args["resume"] = "never"
        else:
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
        save_dict = {
            'classifier': classifier.state_dict(),
            'opt': optimizer.state_dict(),
            'scaler': None if scaler is None else scaler.state_dict(),
            'epoch': epoch,
            'batch_size': batch_size,
            'world_size': world_size,
            'lr': lr,
            'config': args_eval,
            'run_id': wandb_run_id,
        }
        if rank == 0:
            torch.save(save_dict, latest_path)

    # TRAIN LOOP
    for epoch in range(start_epoch, num_epochs):
        # Initialize epoch timer
        t_start_epoch = time.time()

        logger.info('Epoch %d' % (epoch + 1))
        # -- update distributed-data-loader epoch
        if hasattr(train_loader.sampler, "set_epoch"):
            train_loader.sampler.set_epoch(epoch)
        # -- seed each GPU worker's RNG with a seed based on the epoch number
        #    to ensure stability in augmentations even in the event of preemption
        np.random.seed(_GLOBAL_SEED + rank + epoch * world_size)
        torch.manual_seed(_GLOBAL_SEED + rank + epoch * world_size)

        train_acc, total_batches = run_one_epoch(
            device=device,
            training=True,
            encoder=encoder,
            classifier=classifier,
            scaler=scaler,
            optimizer=optimizer,
            scheduler=scheduler,
            wd_scheduler=wd_scheduler,
            data_loader=train_loader,
            use_bfloat16=use_bfloat16,
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            wandb_prefix=f"{classifier_type.title()}Probe",
        )

        val_acc, _ = run_one_epoch(
            device=device,
            training=False,
            encoder=encoder,
            classifier=classifier,
            scaler=scaler,
            optimizer=optimizer,
            scheduler=scheduler,
            wd_scheduler=wd_scheduler,
            data_loader=val_loader,
            use_bfloat16=use_bfloat16,
            epoch=epoch,
            num_epochs=num_epochs,
            use_wandb=use_wandb,
            total_batches=total_batches,
            wandb_prefix=f"{classifier_type.title()}Probe",
        )

        logger.info('[%5d] train: %.3f%% test: %.3f%%' % (epoch + 1, train_acc, val_acc))
        if rank == 0:
            csv_logger.log(epoch + 1, train_acc, val_acc)
        save_checkpoint(epoch + 1)

        if epoch + 1 < num_epochs and timeout is not None:
            logger.info("Checking whether there is enough time for another epoch...")
            # If this isn't the last epoch, check to see if we have time to do another epoch
            # Time elapsed since the start of the epoch
            time_epoch = time.time() - t_start_epoch
            # Time elapsed since the job was launched
            time_elapsed = time.time() -_GLOBAL_T0 + 5
            # timeout is in minutes, so we have to convert it to seconds
            time_remaining = timeout * 60 - time_elapsed
            if time_epoch * 1.02 > time_remaining:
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
                    logger.info(f"Waiting for job to be requeued.")
                time.sleep(120)  # wait for the job to be requeued

def run_one_epoch(
    device,
    training,
    encoder,
    classifier,
    scaler,
    optimizer,
    scheduler,
    wd_scheduler,
    data_loader,
    use_bfloat16,
    epoch=None,
    num_epochs=None,
    use_wandb=False,
    total_batches=None,
    wandb_prefix="Eval",
):
    if use_wandb:
        if epoch is None:
            raise ValueError("Epoch must be provided when logging with wandb.")

        import wandb
        ipe = len(data_loader)

    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    log_freq = 20
    partition = "train" if training else "val"
    classifier.train(mode=training)
    criterion = torch.nn.CrossEntropyLoss()
    top1_meter = AverageMeter()
    loss_meter = AverageMeter()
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
            _new_lr = scheduler.step()
            _new_wd = wd_scheduler.step()

        with torch.cuda.amp.autocast(dtype=torch.bfloat16, enabled=use_bfloat16):

            imgs, labels = data[0].to(device), data[1].to(device)
            with torch.no_grad():
                start = torch.cuda.Event(enable_timing=True)
                encoder_end = torch.cuda.Event(enable_timing=True)
                classifier_end = torch.cuda.Event(enable_timing=True)
                start.record()
                outputs = encoder(imgs)
                encoder_end.record()
                torch.cuda.synchronize()
                if itr == 0:
                    logger.info(f"encoder output shape.......: {outputs.shape}")
                if not training:
                    outputs = classifier(outputs)
                    if itr == 0:
                        logger.info(f"classifier output shape....: {outputs.shape}")
            if training:
                outputs = classifier(outputs)
                if itr == 0:
                    logger.info(f"classifier output shape....: {outputs.shape}")

        loss = criterion(outputs, labels)
        top1_acc = 100. * outputs.max(dim=1).indices.eq(labels).sum() / len(imgs)
        top1_acc = float(AllReduce.apply(top1_acc))
        top1_meter.update(top1_acc)

        classifier_end.record()
        torch.cuda.synchronize()
        etime_enc = start.elapsed_time(encoder_end)
        etime_clf = encoder_end.elapsed_time(classifier_end)

        if training:
            backward_end = torch.cuda.Event(enable_timing=True)
            if use_bfloat16:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(classifier.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad()
            backward_end.record()
            torch.cuda.synchronize()
            time_backward_meter.update(start.elapsed_time(backward_end))
            etime = start.elapsed_time(backward_end)
        else:
            etime = start.elapsed_time(classifier_end)

        loss = float(loss)
        loss_meter.update(loss)
        time_meter.update(etime)
        time_enc_meter.update(etime_enc)
        time_clf_meter.update(etime_clf)
        epoch_samples_seen += len(imgs) * world_size

        # -- Logging
        if (itr % log_freq == 0) or np.isnan(loss) or np.isinf(loss) or itr == len(data_loader) - 1:
            logger.info(
                "["
                + (f"{epoch + 1}/{num_epochs}, " if epoch is not None else "")
                + f"{itr + 1:5d}/{len(data_loader):5d}]"
                + f" top1: {top1_meter.avg:7.3f}"
                + f" loss: {loss:.3f}"
                + f" [mem: {torch.cuda.max_memory_allocated() / 1024.**2:.2e} MB]"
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
                    f"{wandb_prefix}/stepwise/{partition}/lr": _new_lr,
                    f"{wandb_prefix}/stepwise/{partition}/wd": _new_wd,
                    f"{wandb_prefix}/stepwise/{partition}/loss": loss,
                    f"{wandb_prefix}/stepwise/{partition}/top1": top1_acc,
                    f"{wandb_prefix}/stepwise/{partition}/duration/dataloader": etime_data,
                    f"{wandb_prefix}/stepwise/{partition}/duration/model": etime / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/encoder": etime_enc / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/classifier": etime_clf / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/backward": time_backward_meter.val / 1000,
                    f"{wandb_prefix}/stepwise/{partition}/duration/overall": time.time() - t_end_batch,
                }
                # Send to wandb
                wandb.log(log_dict, step=total_batches)

        assert not np.isnan(loss), 'loss is nan'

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
            f"{wandb_prefix}/epochwise/{partition}/loss": loss_meter.avg,
            f"{wandb_prefix}/epochwise/{partition}/top1": top1_meter.avg,
            f"{wandb_prefix}/epochwise/{partition}/duration/dataloader": time_data.sum,
            f"{wandb_prefix}/epochwise/{partition}/duration/model": time_meter.sum / 1000,
            f"{wandb_prefix}/epochwise/{partition}/duration/encoder": time_enc_meter.sum / 1000,
            f"{wandb_prefix}/epochwise/{partition}/duration/classifier": time_clf_meter.sum / 1000,
            f"{wandb_prefix}/epochwise/{partition}/duration/overall": time.time() - t_start_epoch,
        }
        if training:
            log_dict[f"{wandb_prefix}/stepwise/{partition}/epoch"] = epoch
            log_dict[f"{wandb_prefix}/stepwise/{partition}/epoch_progress"] = epoch + 1
            log_dict[f"{wandb_prefix}/stepwise/{partition}/n_samples_seen"] = n_samples_seen
            log_dict[f"{wandb_prefix}/epochwise/{partition}/n_samples_seen"] = n_samples_seen
            log_dict[f"{wandb_prefix}/epochwise/{partition}/duration/backward"] = time_backward_meter.sum / 1000
        # Send to wandb
        wandb.log(log_dict, step=total_batches)

    return top1_meter.avg, total_batches


def load_checkpoint(
    device,
    r_path,
    classifier,
    opt,
    scaler
):
    try:
        checkpoint = torch.load(r_path, map_location=torch.device('cpu'))
        epoch = checkpoint['epoch']
        run_id = checkpoint.get('run_id', None)

        # -- loading encoder
        pretrained_dict = checkpoint['classifier']
        msg = classifier.load_state_dict(pretrained_dict, strict=True)
        logger.info(f'loaded pretrained classifier from epoch {epoch} with msg: {msg}')

        # -- loading optimizer
        opt.load_state_dict(checkpoint['opt'])
        if scaler is not None:
            scaler.load_state_dict(checkpoint['scaler'])
        logger.info(f'loaded optimizers from epoch {epoch}')
        logger.info(f'read-path: {r_path}')
        del checkpoint

    except Exception as e:
        logger.info(f'Encountered exception when loading checkpoint {e}')
        epoch = 0

    return classifier, opt, scaler, epoch, run_id


def load_pretrained(
    encoder,
    pretrained,
    checkpoint_key='target_encoder'
):
    logger.info(f'Loading pretrained model from {pretrained}')
    checkpoint = torch.load(pretrained, map_location='cpu')
    try:
        pretrained_dict = checkpoint[checkpoint_key]
    except Exception:
        pretrained_dict = checkpoint['encoder']

    pretrained_dict = {k.replace('module.', ''): v for k, v in pretrained_dict.items()}
    pretrained_dict = {k.replace('backbone.', ''): v for k, v in pretrained_dict.items()}
    for k, v in encoder.state_dict().items():
        if k not in pretrained_dict:
            logger.info(f'key "{k}" could not be found in loaded state dict')
        elif pretrained_dict[k].shape != v.shape:
            logger.info(f'key "{k}" is of different shape in model and loaded state dict')
            pretrained_dict[k] = v
    msg = encoder.load_state_dict(pretrained_dict, strict=True)
    print(encoder)
    logger.info(f'loaded pretrained model with msg: {msg}')
    logger.info(f'loaded pretrained encoder from epoch: {checkpoint["epoch"]}\n path: {pretrained}')
    pretraining_info = {
        'epoch': checkpoint['epoch'],
        'config': checkpoint.get('config', None),
        'run_id': checkpoint.get('run_id', None),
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
    auto_augment='original',
    interpolation='bicubic',
    re_prob=0.25,
    training=False,
    subset_file=None,
):
    normalization = ((0.485, 0.456, 0.406),
                     (0.229, 0.224, 0.225))
    if training:
        logger.info('implementing auto-augment strategy')
        transform = timm_make_transforms(
            input_size=resolution,
            is_training=training,
            scale=crop_scale,
            auto_augment=auto_augment,
            interpolation=interpolation,
            re_prob=re_prob,
            re_mode='pixel',
            re_count=1,
            mean=normalization[0],
            std=normalization[1])
    else:
        transform = transforms.Compose([
            transforms.Resize(size=int(np.round(resolution * 256/224))),
            transforms.CenterCrop(size=resolution),
            transforms.ToTensor(),
            transforms.Normalize(normalization[0], normalization[1])])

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
    )
    return data_loader


def init_model(
    device,
    pretrained,
    model_name,
    patch_size=16,
    crop_size=224,
    num_register_tokens=0,
    # Video specific parameters
    frames_per_clip=1,
    tubelet_size=2,
    use_sdpa=False,
    use_SiLU=False,
    tight_SiLU=True,
    uniform_power=False,
    checkpoint_key='target_encoder'
):
    encoder = vit.__dict__[model_name](
        img_size=[crop_size],
        patch_size=patch_size,
        num_register_tokens=num_register_tokens,
        # num_frames=frames_per_clip,
        # tubelet_size=tubelet_size,
        # uniform_power=uniform_power,
        use_sdpa=use_sdpa,
        # use_SiLU=use_SiLU,
        # tight_SiLU=tight_SiLU,
    )
    if frames_per_clip > 1:
        def forward_prehook(module, input):
            input = input[0]  # [B, C, H, W]
            input = input.unsqueeze(2).repeat(1, 1, frames_per_clip, 1, 1)
            return (input)

        encoder.register_forward_pre_hook(forward_prehook)

    encoder.to(device)
    encoder, pretraining_info = load_pretrained(encoder=encoder, pretrained=pretrained, checkpoint_key=checkpoint_key)
    return encoder, pretraining_info


def init_opt(
    classifier,
    iterations_per_epoch,
    start_lr,
    ref_lr,
    warmup,
    num_epochs,
    wd=1e-6,
    final_wd=1e-6,
    final_lr=0.0,
    use_bfloat16=False,
    ipe_scale=1.0,
):
    param_groups = [
        {
            'params': (p for n, p in classifier.named_parameters()
                       if ('bias' not in n) and (len(p.shape) != 1))
        }, {
            'params': (p for n, p in classifier.named_parameters()
                       if ('bias' in n) or (len(p.shape) == 1)),
            'WD_exclude': True,
            'weight_decay': 0
        }
    ]

    logger.info('Using AdamW')
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = WarmupCosineSchedule(
        optimizer,
        warmup_steps=int(warmup*iterations_per_epoch),
        start_lr=start_lr,
        ref_lr=ref_lr,
        final_lr=final_lr,
        T_max=int(ipe_scale*num_epochs*iterations_per_epoch))
    wd_scheduler = CosineWDSchedule(
        optimizer,
        ref_wd=wd,
        final_wd=final_wd,
        T_max=int(ipe_scale*num_epochs*iterations_per_epoch))
    scaler = torch.cuda.amp.GradScaler() if use_bfloat16 else None
    return optimizer, scaler, scheduler, wd_scheduler
