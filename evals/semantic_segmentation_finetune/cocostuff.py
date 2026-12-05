"""
COCO-Stuff 164k dataset loading for semantic segmentation.

Uses local files; auto-downloads from official sources if not found.
171 classes (80 things + 91 stuff): stuffthingmaps pixel values 0-181 minus the 11 unannotated COCO
thing categories; 255 (unlabeled) is ignored.
Follows the same pattern as cityscapes.py.

Supports copying data to node-local scratch (SLURM_TMPDIR) via per-split tar.gz
archives for reliable I/O on cluster filesystems. The archives are created
automatically after download, or can be created manually with
``scripts/create_cocostuff_tar.py``.
"""

import logging
import os
import shutil
import subprocess
import time
import zipfile

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from timm.data.loader import MultiEpochsDataLoader
from torch.utils.data import Dataset

from evals.semantic_segmentation_finetune import mmseg_protocol
from src.datasets.image_dataset import worker_seed_fn
from src.utils.samplers import MultiEpochsDataLoaderDDP

logger = logging.getLogger(__name__)

IGNORE_CLASS_INDEX = 255

# Standard ImageNet mean and stdev (RGB)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_NORMALIZATION = (IMAGENET_MEAN, IMAGENET_STD)

# The 182 COCO-Stuff label names in official order (labels.txt ids 1..182; id 0 is 'unlabeled'):
# 91 COCO thing ids (1-91) followed by 91 stuff ids (92-182).
# Source: https://github.com/nightrome/cocostuff/blob/master/labels.txt
COCOSTUFF_LABEL_NAMES = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "street sign",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "hat",
    "backpack",
    "umbrella",
    "shoe",
    "eye glasses",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "plate",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "mirror",
    "dining table",
    "window",
    "desk",
    "toilet",
    "door",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "blender",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
    "hair brush",
    "banner",
    "blanket",
    "branch",
    "bridge",
    "building-other",
    "bush",
    "cabinet",
    "cage",
    "cardboard",
    "carpet",
    "ceiling-other",
    "ceiling-tile",
    "cloth",
    "clothes",
    "clouds",
    "counter",
    "cupboard",
    "curtain",
    "desk-stuff",
    "dirt",
    "door-stuff",
    "fence",
    "floor-marble",
    "floor-other",
    "floor-stone",
    "floor-tile",
    "floor-wood",
    "flower",
    "fog",
    "food-other",
    "fruit",
    "furniture-other",
    "grass",
    "gravel",
    "ground-other",
    "hill",
    "house",
    "leaves",
    "light",
    "mat",
    "metal",
    "mirror-stuff",
    "moss",
    "mountain",
    "mud",
    "napkin",
    "net",
    "paper",
    "pavement",
    "pillow",
    "plant-other",
    "plastic",
    "platform",
    "playingfield",
    "railing",
    "railroad",
    "river",
    "road",
    "rock",
    "roof",
    "rug",
    "salad",
    "sand",
    "sea",
    "shelf",
    "sky-other",
    "skyscraper",
    "snow",
    "solid-other",
    "stairs",
    "stone",
    "straw",
    "structural-other",
    "table",
    "tent",
    "textile-other",
    "towel",
    "tree",
    "vegetable",
    "wall-brick",
    "wall-concrete",
    "wall-other",
    "wall-panel",
    "wall-stone",
    "wall-tile",
    "wall-wood",
    "water-other",
    "waterdrops",
    "window-blind",
    "window-other",
    "wood",
)
assert len(COCOSTUFF_LABEL_NAMES) == 182

# 11 COCO thing categories that were never annotated with segmentation masks. They keep their slot in the id space
# but never occur, so they are not classes. (README, "Label Names & Indices".)
_UNANNOTATED_THINGS = frozenset(
    {"street sign", "hat", "shoe", "eye glasses", "plate", "mirror", "window", "desk", "door", "blender", "hair brush"}
)

# The stuffthingmaps PNGs we read are the "caffe-compatible" release: per the official README, "the pixel value in
# the stuffthingmaps equals the label id in labels.txt minus 1, except for the 'unlabeled' class, which has id 0 in
# labels.txt but pixel value 255". So pixel value p in 0..181 is COCOSTUFF_LABEL_NAMES[p], and 255 is unlabeled.
# Dropping the unannotated pixel values {11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90} and packing the rest in order
# gives the standard 171 train ids, identical to mmsegmentation's tools/dataset_converters/coco_stuff164k.py.
# (Before 2026-12-05 this table was built in labels.txt's 1-based numbering, which ignored 'person' plus ten other
# real classes and kept ten never-occurring slots.)
COCOSTUFF_PIXEL_TO_TRAIN = {}
COCOSTUFF_CLASSES = []
for _pixel, _name in enumerate(COCOSTUFF_LABEL_NAMES):
    if _name in _UNANNOTATED_THINGS:
        continue
    COCOSTUFF_PIXEL_TO_TRAIN[_pixel] = len(COCOSTUFF_CLASSES)
    COCOSTUFF_CLASSES.append(_name)
COCOSTUFF_CLASSES = tuple(COCOSTUFF_CLASSES)
assert len(_UNANNOTATED_THINGS & set(COCOSTUFF_LABEL_NAMES)) == 11
assert len(COCOSTUFF_CLASSES) == 171, f"Expected 171 valid classes, got {len(COCOSTUFF_CLASSES)}"

# Build vectorized lookup table for fast remapping
_REMAP_LUT = np.full(256, IGNORE_CLASS_INDEX, dtype=np.uint8)
for _src, _dst in COCOSTUFF_PIXEL_TO_TRAIN.items():
    _REMAP_LUT[_src] = _dst


def _find_local_scratch():
    """Find a node-local scratch directory for the current job."""
    slurm_tmpdir = os.environ.get("SLURM_TMPDIR")
    if slurm_tmpdir and os.path.isdir(slurm_tmpdir):
        return slurm_tmpdir
    tmpdir = os.environ.get("TMPDIR")
    if tmpdir and tmpdir != "/tmp" and os.path.isdir(tmpdir):
        return tmpdir
    return None


def _get_local_rank():
    """Return the local rank within this node, or None if unavailable."""
    for var in ("SLURM_LOCALID", "LOCAL_RANK"):
        val = os.environ.get(var)
        if val is not None:
            return int(val)
    return None


_COCO_IMAGES_URLS = {
    "train2017": "http://images.cocodataset.org/zips/train2017.zip",
    "val2017": "http://images.cocodataset.org/zips/val2017.zip",
}
_COCOSTUFF_ANNOTATIONS_URL = (
    "http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip"
)


def _download_file(url, dest_path):
    """Download a file using wget subprocess."""
    logger.info(f"Downloading {url} ...")
    subprocess.run(["wget", "-q", "--show-progress", "-O", dest_path, url], check=True)
    logger.info(f"Downloaded to {dest_path}")


def _download_cocostuff(root_path):
    """Download COCO-Stuff 164k dataset (images + annotations) to root_path."""
    os.makedirs(root_path, exist_ok=True)
    images_dir = os.path.join(root_path, "images")
    annotations_dir = os.path.join(root_path, "annotations")

    # Download COCO 2017 images (train + val)
    for split_name, url in _COCO_IMAGES_URLS.items():
        split_dir = os.path.join(images_dir, split_name)
        if os.path.isdir(split_dir):
            logger.info(f"COCO images {split_name} already exists, skipping.")
            continue
        zip_path = os.path.join(root_path, f"{split_name}.zip")
        _download_file(url, zip_path)
        os.makedirs(images_dir, exist_ok=True)
        logger.info(f"Extracting {zip_path} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(images_dir)
        os.remove(zip_path)

    # Download stuffthingmaps annotations
    if not os.path.isdir(os.path.join(annotations_dir, "train2017")) or not os.path.isdir(
        os.path.join(annotations_dir, "val2017")
    ):
        zip_path = os.path.join(root_path, "stuffthingmaps_trainval2017.zip")
        _download_file(_COCOSTUFF_ANNOTATIONS_URL, zip_path)
        logger.info(f"Extracting {zip_path} ...")
        # The zip may extract as either:
        #   {root}/stuffthingmaps_trainval2017/{train2017,val2017}/  (wrapped)
        #   {root}/{train2017,val2017}/  (flat)
        # Extract to a temp location to detect which layout we get.
        import tempfile

        with tempfile.TemporaryDirectory(dir=root_path) as tmp:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmp)
            os.makedirs(annotations_dir, exist_ok=True)
            # Check for wrapped layout first
            wrapped = os.path.join(tmp, "stuffthingmaps_trainval2017")
            extract_root = wrapped if os.path.isdir(wrapped) else tmp
            for split_name in ("train2017", "val2017"):
                src = os.path.join(extract_root, split_name)
                dst = os.path.join(annotations_dir, split_name)
                if os.path.isdir(src) and not os.path.isdir(dst):
                    shutil.move(src, dst)
        os.remove(zip_path)

    logger.info(f"COCO-Stuff 164k download complete at {root_path}")

    # Create per-split tar.gz archives for scratch-copy pipeline
    _create_cocostuff_tars(root_path)


def _create_cocostuff_tars(root_path):
    """Create per-split tar.gz archives for efficient copy to node-local scratch.

    Creates ``{root_path}/{split}.tar.gz`` containing both ``images/{split}/``
    and ``annotations/{split}/`` for each split. Skips if archive already exists.
    """
    import tarfile

    for split_name in ("train2017", "val2017"):
        tgz_path = os.path.join(root_path, f"{split_name}.tar.gz")
        if os.path.exists(tgz_path):
            logger.info(f"COCOStuff tar.gz for {split_name} already exists, skipping.")
            continue
        img_dir = os.path.join(root_path, "images", split_name)
        ann_dir = os.path.join(root_path, "annotations", split_name)
        if not os.path.isdir(img_dir) or not os.path.isdir(ann_dir):
            logger.warning(f"Cannot create tar.gz for {split_name}: directories not found")
            continue
        logger.info(f"Creating {tgz_path} ...")
        t0 = time.time()
        with tarfile.open(tgz_path, "w:gz") as tar:
            tar.add(img_dir, arcname=os.path.join("images", split_name))
            tar.add(ann_dir, arcname=os.path.join("annotations", split_name))
        logger.info(f"Created {tgz_path} in {time.time() - t0:.1f}s")


def _copy_cocostuff_to_scratch(root_path, split_name):
    """Copy a single COCO-Stuff split to node-local scratch from a tar.gz.

    Looks for ``{root_path}/{split_name}.tar.gz``. Falls back to rsync if
    no tar.gz is available.

    Returns:
        Local scratch root path (containing images/ and annotations/),
        or ``None`` if copy is not possible.
    """
    local_scratch = _find_local_scratch()
    if local_scratch is None:
        return None

    scratch_root = os.path.join(local_scratch, "cocostuff")
    signal_path = os.path.join(scratch_root, f"{split_name}.done")
    local_rank = _get_local_rank()

    if os.path.exists(signal_path):
        logger.info(f"COCOStuff {split_name} already on local scratch: {scratch_root}")
        return scratch_root

    tar_path = os.path.join(root_path, f"{split_name}.tar.gz")
    use_tar = os.path.isfile(tar_path)

    if local_rank == 0 or local_rank is None:
        if use_tar:
            # Check disk space before extracting
            compressed_size = os.path.getsize(tar_path)
            # JPEGs barely compress; PNGs compress ~2x. Use 2x as safe estimate.
            needed = compressed_size * 2
            free = shutil.disk_usage(local_scratch).free
            if free < needed:
                logger.warning(
                    f"Not enough space on {local_scratch} to extract COCOStuff {split_name} "
                    f"({free / 1e9:.1f} GB free, {needed / 1e9:.1f} GB estimated needed)"
                )
                return None

        t0 = time.time()
        os.makedirs(scratch_root, exist_ok=True)

        if use_tar:
            logger.info(f"Extracting {tar_path} to {scratch_root} ...")
            subprocess.run(["tar", "xzf", tar_path, "-C", scratch_root], check=True)
        else:
            logger.info(f"No tar.gz found, rsyncing COCOStuff {split_name} to scratch ...")
            for subdir in (f"images/{split_name}", f"annotations/{split_name}"):
                src = os.path.join(root_path, subdir)
                dst = os.path.join(scratch_root, subdir)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                subprocess.run(["rsync", "-a", src + "/", dst + "/"], check=True)

        with open(signal_path, "w") as f:
            f.write("done\n")
        method = "tar.gz extraction" if use_tar else "rsync"
        logger.info(f"COCOStuff {split_name}: copied to scratch via {method} in {time.time() - t0:.1f}s")
    else:
        logger.info(f"Rank {local_rank}: waiting for rank 0 to copy COCOStuff {split_name} ...")
        while not os.path.exists(signal_path):
            time.sleep(1)
        logger.info(f"Rank {local_rank}: COCOStuff {split_name} ready on scratch")

    return scratch_root


class COCOStuff(Dataset):
    """COCO-Stuff 164k semantic segmentation dataset loaded from local files."""

    def __init__(
        self,
        split,
        root_path=None,
        img_size=512,
        scale_limit=(0.5, 2.0),
        brightness_shift=0.125,
        contrast_shift=0.5,
        saturation_shift=0.5,
        hue_shift=0.07,
        color_jitter_prob=0.0,
        hflip_prob=0.5,
        grid_distort_prob=0.0,
        cutout_holes=(1, 1),
        cutout_prob=0.0,
        copy_data=None,
        protocol_args=None,
    ):
        if root_path is None:
            root_path = os.path.join(os.path.expanduser("~"), "datasets", "cocostuff")
        root_path = os.path.expanduser(root_path)

        hf_split = "train2017" if split == "train" else "val2017"

        # Ensure dataset exists on the network path before attempting scratch copy.
        # The scratch-copy pipeline only needs {split}.tar.gz, so accept those as
        # sufficient evidence of availability even when the extracted dirs are absent.
        img_dir_net = os.path.join(root_path, "images", hf_split)
        ann_dir_net = os.path.join(root_path, "annotations", hf_split)
        tar_path_net = os.path.join(root_path, f"{hf_split}.tar.gz")
        have_extracted = os.path.isdir(img_dir_net) and os.path.isdir(ann_dir_net)
        have_tar = os.path.isfile(tar_path_net)
        if not have_extracted and not have_tar:
            _download_cocostuff(root_path)

        if copy_data is None:
            copy_data = os.environ.get("SLURM_TMPDIR") is not None

        if copy_data:
            scratch_root = _copy_cocostuff_to_scratch(root_path, hf_split)
            data_root = scratch_root if scratch_root is not None else root_path
        else:
            data_root = root_path

        img_dir = os.path.join(data_root, "images", hf_split)
        ann_dir = os.path.join(data_root, "annotations", hf_split)

        # Build file list from annotation PNGs
        ann_files = sorted(f for f in os.listdir(ann_dir) if f.endswith(".png"))
        self.samples = []
        for ann_name in ann_files:
            img_name = ann_name.replace(".png", ".jpg")
            img_path = os.path.join(img_dir, img_name)
            ann_path = os.path.join(ann_dir, ann_name)
            if os.path.exists(img_path):
                self.samples.append((img_path, ann_path))

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid image-annotation pairs found in {data_root}")

        logger.info(f"COCOStuff {hf_split}: {len(self.samples)} samples")

        self.split = split
        self.ignore_index = IGNORE_CLASS_INDEX

        # Build augmentation pipeline (same structure as ADE20k/Cityscapes)
        transforms = []

        if split == "train":
            if scale_limit[0] != 1.0 or scale_limit[1] != 1.0:
                transforms.append(
                    A.RandomScale(
                        scale_limit=(scale_limit[0] - 1.0, scale_limit[1] - 1.0),
                        interpolation=cv2.INTER_CUBIC,
                        p=1.0,
                    )
                )

            transforms.append(
                A.PadIfNeeded(
                    min_height=img_size,
                    min_width=img_size,
                    border_mode=0,
                    fill=[x * 255.0 for x in IMAGENET_MEAN],
                    fill_mask=self.ignore_index,
                )
            )
            transforms.append(A.RandomCrop(height=img_size, width=img_size))

            if hflip_prob > 0:
                transforms.append(A.HorizontalFlip(p=hflip_prob))

            if color_jitter_prob > 0:
                transforms.append(
                    A.ColorJitter(
                        brightness=brightness_shift,
                        contrast=contrast_shift,
                        saturation=saturation_shift,
                        hue=hue_shift,
                        p=color_jitter_prob,
                    )
                )

            if grid_distort_prob > 0:
                transforms.append(A.GridDistortion(num_steps=5, interpolation=cv2.INTER_CUBIC, p=grid_distort_prob))

            if cutout_prob > 0:
                transforms.append(
                    A.CoarseDropout(
                        num_holes_range=cutout_holes,
                        hole_height_range=(0.1, 0.2),
                        hole_width_range=(0.1, 0.2),
                        fill=[x * 255.0 for x in IMAGENET_MEAN],
                        fill_mask=self.ignore_index,
                        p=cutout_prob,
                    )
                )
        else:
            transforms.extend(
                [
                    A.SmallestMaxSize(max_size=img_size, interpolation=cv2.INTER_CUBIC),
                    A.CenterCrop(height=img_size, width=img_size),
                ]
            )

        transforms.extend(
            [
                A.Normalize(mean=DEFAULT_NORMALIZATION[0], std=DEFAULT_NORMALIZATION[1]),
                ToTensorV2(),
            ]
        )
        self.transform = A.Compose(transforms)
        # data.protocol == "mmseg": mmsegmentation-style resize / crop / sliding-window eval (see mmseg_protocol.py)
        self.protocol = (protocol_args or {}).get("protocol", "legacy")
        if self.protocol == "mmseg":
            self.transform = mmseg_protocol.build_transform(
                split,
                img_size,
                protocol_args,
                {
                    "hflip_prob": hflip_prob,
                    "brightness_shift": brightness_shift,
                    "contrast_shift": contrast_shift,
                    "saturation_shift": saturation_shift,
                    "hue_shift": hue_shift,
                    "color_jitter_prob": color_jitter_prob,
                    "grid_distort_prob": grid_distort_prob,
                    "cutout_holes": cutout_holes,
                    "cutout_prob": cutout_prob,
                },
                ignore_index=self.ignore_index,
            )
        elif self.protocol != "legacy":
            raise ValueError(f"Unknown data.protocol {self.protocol!r} (expected 'legacy' or 'mmseg')")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        img_path, ann_path = self.samples[index]

        # Read image as RGB
        image_np = cv2.imread(img_path, cv2.IMREAD_COLOR)
        image_np = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)

        # Read mask as grayscale
        mask_np = cv2.imread(ann_path, cv2.IMREAD_GRAYSCALE)

        # Remap stuffthingmap pixel values (0-181, 255 = unlabeled) to contiguous 0-170 train IDs
        mask_np = _REMAP_LUT[mask_np]

        augmented = self.transform(image=image_np, mask=mask_np)
        return augmented["image"], augmented["mask"].long()


def get_cocostuff(
    is_train=True,
    batch_size=32,
    num_workers=8,
    img_size=512,
    augmentation_args=None,
    world_size=1,
    rank=0,
    pin_mem=True,
    drop_last=None,
    persistent_workers=True,
    use_multi_epochs_loader=False,
    epoch=None,
    seed=0,
    copy_data=None,
    protocol_args=None,
):
    if drop_last is None:
        drop_last = is_train

    split = "train" if is_train else "validation"

    if augmentation_args is None:
        augmentation_args = {}
    dataset = COCOStuff(split, img_size=img_size, copy_data=copy_data, protocol_args=protocol_args, **augmentation_args)

    dist_sampler = torch.utils.data.distributed.DistributedSampler(
        dataset=dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=bool(is_train),
        seed=seed,
        drop_last=drop_last,
    )
    if epoch is not None:
        dist_sampler.set_epoch(epoch)

    loader_kwargs = {}
    if not use_multi_epochs_loader:
        loader_class = torch.utils.data.DataLoader
    elif use_multi_epochs_loader == "ddp":
        loader_class = MultiEpochsDataLoaderDDP
        loader_kwargs.update(
            seed=seed,
            epoch=epoch if epoch is not None else 0,
        )
    else:
        loader_class = MultiEpochsDataLoader
    return loader_class(
        dataset,
        sampler=dist_sampler,
        batch_size=batch_size,
        drop_last=drop_last,
        pin_memory=pin_mem,
        num_workers=num_workers,
        persistent_workers=persistent_workers,
        worker_init_fn=worker_seed_fn,
        **loader_kwargs,
    )
