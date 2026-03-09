"""
VTAB dataset definitions and loading utilities.

Each VTAB task is loaded from HuggingFace datasets, subsetted to 1000
training examples, and split into 800 train / 200 val.
"""

import logging
import time

import numpy as np
from torch.utils.data import Dataset, Subset

logger = logging.getLogger(__name__)


# VTAB task definitions: (hf_dataset, hf_config, split_key, label_key, image_key, num_classes)
# We group tasks into Natural, Specialized, Structured categories.

VTAB_TASKS = {
    # Natural
    "cifar100": {
        "hf_dataset": "cifar100",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "fine_label",
        "image_key": "img",
        "num_classes": 100,
        "group": "natural",
    },
    "caltech101": {
        "hf_dataset": "dpdl-benchmark/caltech101",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 102,
        "group": "natural",
    },
    "dtd": {
        "hf_dataset": "dtd",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 47,
        "group": "natural",
    },
    "flowers102": {
        "hf_dataset": "nelorth/oxford-flowers",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 102,
        "group": "natural",
    },
    "pets": {
        "hf_dataset": "timm/oxford-iiit-pet",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 37,
        "group": "natural",
    },
    "sun397": {
        "hf_dataset": "tanganke/sun397",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 397,
        "group": "natural",
    },
    "svhn": {
        "hf_dataset": "ufldl-stanford/svhn",
        "hf_config": "cropped_digits",
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 10,
        "group": "natural",
    },
    # Specialized
    "camelyon": {
        "hf_dataset": "1aurent/PatchCamelyon",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 2,
        "group": "specialized",
    },
    "eurosat": {
        "hf_dataset": "timm/eurosat-rgb",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 10,
        "group": "specialized",
    },
    "resisc45": {
        "hf_dataset": "timm/resisc45",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 45,
        "group": "specialized",
    },
    "retinopathy": {
        "hf_dataset": "clip-benchmark/wds_vtab-diabetic_retinopathy",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "cls",
        "image_key": "webp",
        "num_classes": 5,
        "group": "specialized",
    },
    # Structured
    "clevr_count": {
        "hf_dataset": "dpdl-benchmark/clevr",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label_count",
        "image_key": "image",
        "num_classes": 8,
        "group": "structured",
    },
    "clevr_distance": {
        "hf_dataset": "dpdl-benchmark/clevr",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label_distance",
        "image_key": "image",
        "num_classes": 6,
        "group": "structured",
    },
    "dsprites_location": {
        "hf_dataset": "dpdl-benchmark/dsprites",
        "hf_config": None,
        "train_split": "train",
        "test_split": None,
        "label_key": "label_x_position_16",
        "image_key": "image",
        "num_classes": 16,
        "group": "structured",
    },
    "dsprites_orientation": {
        "hf_dataset": "dpdl-benchmark/dsprites",
        "hf_config": None,
        "train_split": "train",
        "test_split": None,
        "label_key": "label_orientation_16",
        "image_key": "image",
        "num_classes": 16,
        "group": "structured",
    },
    "smallnorb_azimuth": {
        "hf_dataset": "clip-benchmark/wds_vtab-smallnorb_label_azimuth",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "cls",
        "image_key": "webp",
        "num_classes": 18,
        "group": "structured",
    },
    "smallnorb_elevation": {
        "hf_dataset": "clip-benchmark/wds_vtab-smallnorb_label_elevation",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "cls",
        "image_key": "webp",
        "num_classes": 9,
        "group": "structured",
    },
    "dmlab": {
        "hf_dataset": "dpdl-benchmark/dmlab",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 6,
        "group": "structured",
    },
    "kitti_distance": {
        "hf_dataset": "dpdl-benchmark/kitti",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label_distance",
        "image_key": "image",
        "num_classes": 4,
        "group": "structured",
    },
}


class VTABDataset(Dataset):
    """Wraps a HuggingFace dataset for VTAB evaluation."""

    def __init__(self, hf_dataset, image_key, label_key, transform=None):
        self.dataset = hf_dataset
        self.image_key = image_key
        self.label_key = label_key
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        item = self.dataset[index]
        image = item[self.image_key].convert("RGB")
        label = int(item[self.label_key])

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def load_vtab_task(task_name, transform, num_train=800, num_val=200, seed=42):
    """
    Load a VTAB task, returning train, val, and test datasets.

    The training split is subsetted to num_train + num_val samples,
    then split into train (first num_train) and val (next num_val).

    Args:
        task_name: Name of the VTAB task (key in VTAB_TASKS)
        transform: Image transform to apply
        num_train: Number of training samples (default 800)
        num_val: Number of validation samples (default 200)
        seed: Random seed for subset selection

    Returns:
        (train_dataset, val_dataset, test_dataset, num_classes)
    """
    from datasets import load_dataset

    task = VTAB_TASKS[task_name]
    logger.info(f"Loading VTAB task: {task_name} ({task['hf_dataset']})")

    t0 = time.time()
    kwargs = {}
    if task["hf_config"] is not None:
        kwargs["name"] = task["hf_config"]

    try:
        ds = load_dataset(task["hf_dataset"], split=task["train_split"], trust_remote_code=True, **kwargs)
    except Exception as e:
        logger.error(f"Failed to load {task_name}: {e}")
        raise

    elapsed = time.time() - t0
    logger.info(f"  Loaded train split ({len(ds)} samples) in {elapsed:.1f}s")

    # Subset to num_train + num_val with fixed seed for reproducibility
    total_needed = num_train + num_val
    rng = np.random.RandomState(seed)
    if len(ds) > total_needed:
        indices = rng.choice(len(ds), total_needed, replace=False)
        indices = sorted(indices)
    else:
        indices = list(range(len(ds)))
        if len(ds) < total_needed:
            logger.warning(f"  {task_name} has only {len(ds)} train samples, " f"using all (requested {total_needed})")
    ds_subset = ds.select(indices)

    # Split into train/val
    actual_train = min(num_train, len(ds_subset))
    actual_val = len(ds_subset) - actual_train

    full_dataset = VTABDataset(ds_subset, task["image_key"], task["label_key"], transform)
    train_dataset = Subset(full_dataset, list(range(actual_train)))
    val_dataset = Subset(full_dataset, list(range(actual_train, actual_train + actual_val)))

    # Load test split
    if task["test_split"] is None:
        # No separate test split — hold out a portion of the remaining train data
        remaining_indices = [i for i in range(len(ds)) if i not in set(indices)]
        rng2 = np.random.RandomState(seed + 1)
        if len(remaining_indices) > 10000:
            remaining_indices = sorted(rng2.choice(remaining_indices, 10000, replace=False).tolist())
        ds_test_subset = ds.select(remaining_indices)
        test_dataset = VTABDataset(ds_test_subset, task["image_key"], task["label_key"], transform)
        logger.info(f"  Test split (held-out from train): {len(test_dataset)} samples")
    else:
        try:
            ds_test = load_dataset(task["hf_dataset"], split=task["test_split"], trust_remote_code=True, **kwargs)
            test_dataset = VTABDataset(ds_test, task["image_key"], task["label_key"], transform)
            logger.info(f"  Test split: {len(ds_test)} samples")
        except Exception as e:
            logger.warning(f"  No test split for {task_name}: {e}. Using val as test.")
            test_dataset = val_dataset

    logger.info(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    return train_dataset, val_dataset, test_dataset, task["num_classes"]
