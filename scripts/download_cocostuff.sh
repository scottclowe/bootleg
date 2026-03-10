#!/bin/bash
# Download COCO-Stuff 164k dataset for semantic segmentation evaluation.
#
# Usage: ./scripts/download_cocostuff.sh [DATASET_ROOT]
#
# Default DATASET_ROOT is ~/datasets
#
# Downloads COCO 2017 images and COCO-Stuff stuffthingmaps annotations.
# Source: https://github.com/nightrome/cocostuff

set -e

DATASET_ROOT="${1:-$HOME/datasets}"
TARGET_DIR="$DATASET_ROOT/cocostuff"
mkdir -p "$TARGET_DIR"

echo "Downloading COCO-Stuff 164k to: $TARGET_DIR"
echo ""

# ============================================================================
# COCO 2017 images
# ============================================================================

echo "=== COCO 2017 Images ==="

# Train images (~18GB, 118K images)
if [ ! -d "$TARGET_DIR/images/train2017" ]; then
    echo "Downloading COCO 2017 train images..."
    wget -q --show-progress -O "$TARGET_DIR/train2017.zip" \
        http://images.cocodataset.org/zips/train2017.zip
    mkdir -p "$TARGET_DIR/images"
    unzip -q "$TARGET_DIR/train2017.zip" -d "$TARGET_DIR/images"
    rm "$TARGET_DIR/train2017.zip"
    echo "Train images downloaded."
else
    echo "Train images already exist, skipping."
fi

# Val images (~1GB, 5K images)
if [ ! -d "$TARGET_DIR/images/val2017" ]; then
    echo "Downloading COCO 2017 val images..."
    wget -q --show-progress -O "$TARGET_DIR/val2017.zip" \
        http://images.cocodataset.org/zips/val2017.zip
    mkdir -p "$TARGET_DIR/images"
    unzip -q "$TARGET_DIR/val2017.zip" -d "$TARGET_DIR/images"
    rm "$TARGET_DIR/val2017.zip"
    echo "Val images downloaded."
else
    echo "Val images already exist, skipping."
fi

# ============================================================================
# COCO-Stuff annotations (stuffthingmaps)
# ============================================================================

echo ""
echo "=== COCO-Stuff Annotations ==="

if [ ! -d "$TARGET_DIR/annotations/train2017" ] || [ ! -d "$TARGET_DIR/annotations/val2017" ]; then
    echo "Downloading stuffthingmaps..."
    wget -q --show-progress -O "$TARGET_DIR/stuffthingmaps_trainval2017.zip" \
        http://calvin.inf.ed.ac.uk/wp-content/uploads/data/cocostuffdataset/stuffthingmaps_trainval2017.zip
    mkdir -p "$TARGET_DIR/annotations"
    # Extract to a temp dir to handle both zip layouts:
    #   wrapped: stuffthingmaps_trainval2017/{train2017,val2017}/
    #   flat: {train2017,val2017}/
    TMP_EXTRACT=$(mktemp -d "$TARGET_DIR/extract_XXXXXX")
    unzip -q "$TARGET_DIR/stuffthingmaps_trainval2017.zip" -d "$TMP_EXTRACT"
    if [ -d "$TMP_EXTRACT/stuffthingmaps_trainval2017" ]; then
        EXTRACT_ROOT="$TMP_EXTRACT/stuffthingmaps_trainval2017"
    else
        EXTRACT_ROOT="$TMP_EXTRACT"
    fi
    mv -n "$EXTRACT_ROOT/train2017" "$TARGET_DIR/annotations/train2017"
    mv -n "$EXTRACT_ROOT/val2017" "$TARGET_DIR/annotations/val2017"
    rm -rf "$TMP_EXTRACT"
    rm "$TARGET_DIR/stuffthingmaps_trainval2017.zip"
    echo "Annotations downloaded."
else
    echo "Annotations already exist, skipping."
fi

echo ""
echo "=== Download Complete ==="
echo ""
echo "Dataset layout:"
echo "  $TARGET_DIR/"
echo "    images/"
echo "      train2017/   (118K JPEGs)"
echo "      val2017/     (5K JPEGs)"
echo "    annotations/"
echo "      train2017/   (118K PNGs — stuffthingmaps)"
echo "      val2017/     (5K PNGs — stuffthingmaps)"
