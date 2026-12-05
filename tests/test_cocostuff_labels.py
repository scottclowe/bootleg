"""COCO-Stuff 164k label mapping: stuffthingmaps pixel values -> 171 contiguous train ids.

The unit tests pin the mapping against mmsegmentation's converter. The data tests check it against the real label
files, and are skipped unless the files are available:

* ``COCOSTUFF_ROOT`` (default ``~/datasets/cocostuff``) holding ``annotations/val2017/*.png``: every pixel value the
  mapping keeps must occur, every value it drops must not, and all 171 train ids must appear after remapping.
* ``COCO_INSTANCES_VAL_JSON`` pointing at COCO's ``instances_val2017.json``: an independent cross-check that the thing
  classes decoded from each PNG are the ones COCO's instance annotations name for that image. On the 5000 val images
  the fixed mapping scores precision 1.000 / recall 0.975 (overlapping instances hide some); the pre-2026-12-05
  1-based reading scored 0.128 / 0.088.
"""

import collections
import glob
import json
import os

import numpy as np
import pytest

from evals.semantic_segmentation_finetune import cocostuff as cs

# mmsegmentation tools/dataset_converters/coco_stuff164k.py @ 50546da85c96c6bb2cf386f179215ab54f82a3e3: 0-indexed
# stuffthingmaps pixel values that are kept, in order. The converter maps them to 0..170 and 255 to 255; every other
# value (the 11 unannotated COCO things) becomes 255.
_MMSEG_KEPT_PIXELS = [p for p in range(182) if p not in {11, 25, 28, 29, 44, 65, 67, 68, 70, 82, 90}]

COCOSTUFF_ROOT = os.path.expanduser(os.environ.get("COCOSTUFF_ROOT", "~/datasets/cocostuff"))
VAL_ANN_DIR = os.path.join(COCOSTUFF_ROOT, "annotations", "val2017")
COCO_INSTANCES_VAL_JSON = os.environ.get("COCO_INSTANCES_VAL_JSON", "")

needs_val_labels = pytest.mark.skipif(
    not os.path.isdir(VAL_ANN_DIR), reason=f"COCO-Stuff val labels not found at {VAL_ANN_DIR}"
)
needs_instances = pytest.mark.skipif(
    not (os.path.isfile(COCO_INSTANCES_VAL_JSON) and os.path.isdir(VAL_ANN_DIR)),
    reason="set COCO_INSTANCES_VAL_JSON (and COCOSTUFF_ROOT) to cross-check against COCO instance annotations",
)


def _read_png(path):
    from PIL import Image

    return np.asarray(Image.open(path))


# ---------------------------------------------------------------------------------------------------------------------
# Unit tests (no data needed)
# ---------------------------------------------------------------------------------------------------------------------


def test_lut_matches_mmseg_converter():
    expected = np.full(256, 255, dtype=np.uint8)
    for train_id, pixel in enumerate(_MMSEG_KEPT_PIXELS):
        expected[pixel] = train_id
    np.testing.assert_array_equal(cs._REMAP_LUT, expected)


def test_class_count_and_names():
    assert len(cs.COCOSTUFF_CLASSES) == 171
    assert cs.COCOSTUFF_CLASSES[0] == "person"  # pixel 0
    assert cs.COCOSTUFF_CLASSES[-1] == "wood"  # pixel 181
    assert not set(cs.COCOSTUFF_CLASSES) & cs._UNANNOTATED_THINGS
    # 80 things then 91 stuff
    assert cs.COCOSTUFF_CLASSES[79] == "toothbrush" and cs.COCOSTUFF_CLASSES[80] == "banner"


def test_unlabeled_and_unannotated_are_ignored():
    assert cs._REMAP_LUT[255] == cs.IGNORE_CLASS_INDEX
    for name in cs._UNANNOTATED_THINGS:
        assert cs._REMAP_LUT[cs.COCOSTUFF_LABEL_NAMES.index(name)] == cs.IGNORE_CLASS_INDEX
    # pixel values the release never uses are ignored too
    assert (cs._REMAP_LUT[182:255] == cs.IGNORE_CLASS_INDEX).all()


# ---------------------------------------------------------------------------------------------------------------------
# Data tests (real label files)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def val_pixel_counts():
    files = sorted(glob.glob(os.path.join(VAL_ANN_DIR, "*.png")))
    assert len(files) == 5000, f"expected 5000 val label maps, found {len(files)}"
    counts = np.zeros(256, dtype=np.int64)
    for f in files:
        counts += np.bincount(_read_png(f).ravel(), minlength=256)
    return counts


@needs_val_labels
def test_val_pixel_values_occupy_exactly_the_kept_classes(val_pixel_counts):
    occupied = set(np.nonzero(val_pixel_counts)[0].tolist())
    kept = set(cs.COCOSTUFF_PIXEL_TO_TRAIN)
    assert (
        occupied - {255} == kept
    ), f"occupied but dropped: {sorted(occupied - kept - {255})}; kept but never occur: {sorted(kept - occupied)}"
    assert 255 in occupied  # 'unlabeled' is stored as 255, not 0


@needs_val_labels
def test_val_all_train_ids_appear(val_pixel_counts):
    remapped = np.bincount(cs._REMAP_LUT[np.arange(256)], weights=val_pixel_counts, minlength=256)
    assert (remapped[:171] > 0).all()
    assert remapped[171:255].sum() == 0


@needs_instances
def test_things_agree_with_coco_instance_annotations():
    """Per image, the thing names decoded from the PNG must match COCO's instance annotations for that image."""
    with open(COCO_INSTANCES_VAL_JSON) as f:
        coco = json.load(f)
    cat_name = {c["id"]: c["name"] for c in coco["categories"]}
    assert len(cat_name) == 80 and not set(cat_name.values()) & cs._UNANNOTATED_THINGS
    inst = collections.defaultdict(set)
    for a in coco["annotations"]:
        if a["area"] >= 100:  # tiny instances can vanish entirely under larger overlapping ones in the label map
            inst[a["image_id"]].add(cat_name[a["category_id"]])
    thing_names = set(cat_name.values())
    tp = fp = fn = 0
    for img in coco["images"]:
        m = _read_png(os.path.join(VAL_ANN_DIR, img["file_name"].replace(".jpg", ".png")))
        decoded = {cs.COCOSTUFF_CLASSES[t] for t in np.unique(cs._REMAP_LUT[m]).tolist() if t != 255}
        decoded &= thing_names
        tp += len(decoded & inst[img["id"]])
        fp += len(decoded - inst[img["id"]] - _all_annotated(coco, img["id"], cat_name))
        fn += len(inst[img["id"]] - decoded)
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    assert precision > 0.98 and recall > 0.95, f"precision {precision:.4f}, recall {recall:.4f}"


_annot_cache = {}


def _all_annotated(coco, image_id, cat_name):
    """Every thing name annotated in this image, including instances below the area cut (excused as false positives)."""
    if not _annot_cache:
        for a in coco["annotations"]:
            _annot_cache.setdefault(a["image_id"], set()).add(cat_name[a["category_id"]])
    return _annot_cache.get(image_id, set())
