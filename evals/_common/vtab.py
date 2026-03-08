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
        "hflip": True,
    },
    "caltech101": {
        "hf_dataset": "HuggingFaceM4/Caltech-101",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 102,
        "group": "natural",
        "hflip": True,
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
        "hflip": True,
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
        "hflip": True,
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
        "hflip": True,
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
        "hflip": True,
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
        "hflip": True,
    },
    # Specialized
    "camelyon": {
        "hf_dataset": "jxie/pcam",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 2,
        "group": "specialized",
        "hflip": True,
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
        "hflip": True,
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
        "hflip": True,
    },
    "retinopathy": {
        "hf_dataset": "marmal88/skin_cancer",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "dx",
        "image_key": "image",
        "num_classes": 5,
        "group": "specialized",
        "hflip": True,
    },
    # Structured — hflip disabled because labels depend on spatial layout
    "clevr_count": {
        "hf_dataset": "leonardodalinky/clevr-count",
        "hf_config": None,
        "train_split": "train",
        "test_split": "validation",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 8,
        "group": "structured",
        "hflip": False,
    },
    "clevr_distance": {
        "hf_dataset": "leonardodalinky/clevr-distance",
        "hf_config": None,
        "train_split": "train",
        "test_split": "validation",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 6,
        "group": "structured",
        "hflip": False,
    },
    "dsprites_location": {
        "hf_dataset": "leonardodalinky/dsprites-location",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 16,
        "group": "structured",
        "hflip": False,
    },
    "dsprites_orientation": {
        "hf_dataset": "leonardodalinky/dsprites-orientation",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 16,
        "group": "structured",
        "hflip": False,
    },
    "smallnorb_azimuth": {
        "hf_dataset": "leonardodalinky/smallnorb-azimuth",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 18,
        "group": "structured",
        "hflip": False,
    },
    "smallnorb_elevation": {
        "hf_dataset": "leonardodalinky/smallnorb-elevation",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 9,
        "group": "structured",
        "hflip": False,
    },
    "dmlab": {
        "hf_dataset": "leonardodalinky/dmlab",
        "hf_config": None,
        "train_split": "train",
        "test_split": "validation",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 6,
        "group": "structured",
        "hflip": False,
    },
    "kitti_distance": {
        "hf_dataset": "leonardodalinky/kitti-distance",
        "hf_config": None,
        "train_split": "train",
        "test_split": "test",
        "label_key": "label",
        "image_key": "image",
        "num_classes": 4,
        "group": "structured",
        "hflip": False,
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
        label = item[self.label_key]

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
    try:
        ds_test = load_dataset(task["hf_dataset"], split=task["test_split"], trust_remote_code=True, **kwargs)
        test_dataset = VTABDataset(ds_test, task["image_key"], task["label_key"], transform)
        logger.info(f"  Test split: {len(ds_test)} samples")
    except Exception as e:
        logger.warning(f"  No test split for {task_name}: {e}. Using val as test.")
        test_dataset = val_dataset

    logger.info(f"  Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    return train_dataset, val_dataset, test_dataset, task["num_classes"]
