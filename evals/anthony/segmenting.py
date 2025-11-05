import torch
from torch.nn import CrossEntropyLoss
import math
import os
import timm.optim
import torch.nn.functional as F
from einops import rearrange
import numpy as np

# custom
from model_loading import get_encoder
from segmenter import Segmenter


class IoUMetric:
    def __init__(self,num_class):
        self.num_class = num_class
        self.total_correct = 0
        self.total_label = 0
        self.total_inter = 0
        self.total_union = 0
    
    def batch_pix_accuracy(self, predict, target, labeled):
        pixel_labeled = labeled.sum()
        pixel_correct = ((predict == target) * labeled).sum()
        assert pixel_correct <= pixel_labeled, "Correct area should be smaller than Labeled"
        return pixel_correct, pixel_labeled

    def batch_intersection_union(self, predict, target, num_class, labeled):
        predict = predict * labeled
        intersection = predict * (predict == target)

        area_inter = torch.histc(intersection.float(), bins=num_class, max=num_class, min=1)
        area_pred = torch.histc(predict.float(), bins=num_class, max=num_class, min=1)
        area_lab = torch.histc(target.float(), bins=num_class, max=num_class, min=1)
        area_union = area_pred + area_lab - area_inter
        assert (area_inter <= area_union).all(), "Intersection area should be smaller than Union area"
        return area_inter, area_union

    def process(self, predict, target):
        labeled = (target > 0) * (target <= self.num_class)
        correct, num_labeled = self.batch_pix_accuracy(predict, target, labeled)
        inter, union = self.batch_intersection_union(predict, target, self.num_class, labeled)
        self.total_correct += correct
        self.total_label += num_labeled
        self.total_inter += inter
        self.total_union += union

    def get_seg_metrics(self):
        pixAcc = 1.0 * self.total_correct / (np.spacing(1) + self.total_label)
        IoU = 1.0 * self.total_inter / (np.spacing(1) + self.total_union)
        mIoU = IoU.mean()
        return {
            "Pixel_Accuracy": pixAcc,
            "Mean_IoU": mIoU,
            "Class_IoU": dict(zip(range(self.num_class), IoU))
            }
   

def train_model(data_queue, gpu_id, gpu_config, total_epochs, lr):
    model_name = gpu_config["model_name"]
    encoder, num_prefix = get_encoder(model_name)
    model = Segmenter(encoder=encoder).to(gpu_id)
    optimizer = timm.optim.AdamW(model.parameters(), weight_decay=0.01)

    # lr
    total_steps = gpu_config["total_steps"]
    warmup_steps = math.ceil(total_steps * 0.1)
    sched_config = {
        "max_lr": lr,
        "min_lr": 5.0e-6,
        "total_steps": total_steps,
        "warmup_steps": warmup_steps,
    }

    print(f"Total steps: {total_steps}, Warmup steps: {warmup_steps}")
    print(f'GPU: {gpu_id}')

    # initialize
    train_logging = {"losses": []}
    val_logging = {"predictions": [], "labels": [], "losses": []}
    iou_metric = IoUMetric(150)
    step_counter = 0
    best_accuracy = 0
    ce_loss = CrossEntropyLoss(ignore_index=-1)
    mini_batch_size = 8

    while True:
        batch, split, epoch = data_queue.get(timeout=5 * 60)

        if (batch is None) and (split is None):
            break

        elif (split == "train") and (not (batch is None)):  # training batch
            batch_images, batch_labels = batch

            batch_images = batch_images.to(gpu_id)
            batch_labels = batch_labels.to(gpu_id)
            gradient_accumulation = int(batch_images.shape[0] / mini_batch_size)

            ### LOOP OVER ALL MINI BATCHES IN BATCH
            for mini_batch_idx in range(gradient_accumulation):
                start_idx = int(mini_batch_idx * mini_batch_size)
                end_idx = int(mini_batch_idx * mini_batch_size + mini_batch_size)
                mini_batch_images = batch_images[start_idx:end_idx]
                mini_batch_labels = batch_labels[start_idx:end_idx]

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(im=mini_batch_images, num_prefix=num_prefix)
                    loss = ce_loss(logits, mini_batch_labels)

                (loss / gradient_accumulation).backward()
                train_logging["losses"].append(loss.detach().cpu().item())

            new_lr = adjust_learning_rate(step_counter, sched_config)
            for param_group in optimizer.param_groups:
                param_group["lr"] = new_lr

            current_lr = list(get_learning_rates(optimizer=optimizer).values())[0]

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()
            step_counter += 1

        elif (split == "train") and (batch is None):  # training epoch is finished
            train_loss = torch.Tensor(train_logging["losses"]).mean().item()
            train_metrics = {
                "train/train_loss": train_loss,
                "train/lr": current_lr,
                "train/epoch": epoch,
            }

            with open(f"{model_name}_{lr}.txt", "a") as f:
                f.write(f"{train_metrics}\n")

            for k in train_logging.keys():
                train_logging[k] = []

        elif (split == "val") and (not (batch is None)):
            model.eval()
            with torch.no_grad():
                batch_images, batch_labels = batch
                batch_images = batch_images.to(gpu_id)
                batch_labels = batch_labels.to(gpu_id)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(im=batch_images, num_prefix=num_prefix)
                    loss = ce_loss(logits, batch_labels)  # (1)

                val_logging["losses"].append(loss)
                preds = logits.argmax(dim=1).cpu()  # (batch_size, 518, 518)
                val_logging["predictions"].append(preds)
                val_logging["labels"].append(batch_labels.cpu())

        elif (split == "val") and (batch is None):
            predict = torch.cat(val_logging["predictions"], dim=0) + 1
            target = torch.cat(val_logging["labels"], dim=0) + 1
            iou_metric.process(predict, target)
            accuracy = iou_metric.get_seg_metrics()["Mean_IoU"]

            val_loss = torch.Tensor(val_logging["losses"]).mean().item()
            val_metrics = {
                "val/val_loss": val_loss,
                "val/val_accuracy": accuracy,
                "val/epoch": epoch,
            }

            with open(f"{model_name}_{lr}.txt", "a") as f:
                f.write(f"{val_metrics}\n")

            # after calculating, reset logging
            for k in val_logging.keys():
                val_logging[k] = []


def adjust_learning_rate(step, sched_config):
    """Decay the learning rate with half-cycle cosine after warmup"""
    if step < sched_config["warmup_steps"]:
        lr = sched_config["max_lr"] * step / sched_config["warmup_steps"]
    else:
        lr = sched_config["min_lr"] + (
            sched_config["max_lr"] - sched_config["min_lr"]
        ) * 0.5 * (
            1.0
            + math.cos(
                math.pi
                * (step - sched_config["warmup_steps"])
                / (sched_config["total_steps"] - sched_config["warmup_steps"])
            )
        )
    return lr


def get_learning_rates(optimizer):
    lr_dict = {}
    for param_group in optimizer.param_groups:
        group_name = param_group.get("name", "default")
        lr_dict[group_name] = param_group["lr"]
    return lr_dict