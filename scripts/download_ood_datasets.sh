#!/bin/bash
# Download OOD detection benchmark datasets
#
# Usage: ./scripts/download_ood_datasets.sh [DATASET_ROOT]
#
# Default DATASET_ROOT is ~/datasets
#
# Datasets are downloaded from OpenOOD: https://github.com/Jingkang50/OpenOOD
# and other official sources.

set -e

DATASET_ROOT="${1:-$HOME/datasets}"
mkdir -p "$DATASET_ROOT"
cd "$DATASET_ROOT"

echo "Downloading OOD datasets to: $DATASET_ROOT"
echo ""

# ============================================================================
# Near-OOD datasets
# ============================================================================

echo "=== Near-OOD Datasets ==="

# SSB-hard (Semantic Shift Benchmark - hard split)
# From OpenOOD benchmark
if [ ! -d "ssb_hard" ]; then
    echo "Downloading SSB-hard..."
    wget -q --show-progress https://zenodo.org/records/10411507/files/ssb_hard.zip
    unzip -q ssb_hard.zip
    rm ssb_hard.zip
    echo "SSB-hard downloaded."
else
    echo "SSB-hard already exists, skipping."
fi

# NINCO (No ImageNet Class Objects)
# From: https://github.com/j-cb/NINCO
# Extracts to NINCO/ (matching OpenOOD structure)
if [ ! -d "NINCO" ]; then
    echo "Downloading NINCO..."
    wget -q --show-progress https://zenodo.org/records/8013288/files/NINCO_all.tar.gz
    tar -xzf NINCO_all.tar.gz
    rm NINCO_all.tar.gz
    echo "NINCO downloaded."
else
    echo "NINCO already exists, skipping."
fi

# ============================================================================
# Far-OOD datasets
# ============================================================================

echo ""
echo "=== Far-OOD Datasets ==="

# iNaturalist OOD subset (10k plant species)
# Different from full iNaturalist-2021 classification dataset
# Extracts to iNaturalistOOD/ (matching OpenOOD structure)
if [ ! -d "iNaturalistOOD" ]; then
    echo "Downloading iNaturalist OOD..."
    wget -q --show-progress https://zenodo.org/records/10411507/files/iNaturalist.zip
    unzip -q iNaturalist.zip
    mv iNaturalist iNaturalistOOD
    rm iNaturalist.zip
    echo "iNaturalist OOD downloaded."
else
    echo "iNaturalist OOD already exists, skipping."
fi

# DTD (Describable Textures Dataset)
# From: https://www.robots.ox.ac.uk/~vgg/data/dtd/
if [ ! -d "dtd" ]; then
    echo "Downloading DTD..."
    wget -q --show-progress https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz
    tar -xzf dtd-r1.0.1.tar.gz
    rm dtd-r1.0.1.tar.gz
    echo "DTD downloaded."
else
    echo "DTD already exists, skipping."
fi

# OpenImage-O
# From OpenOOD benchmark
# Extracts to OpenImagesO/images/ (matching OpenOOD structure)
if [ ! -d "OpenImagesO" ]; then
    echo "Downloading OpenImage-O..."
    wget -q --show-progress https://zenodo.org/records/10411507/files/openimage_o.zip
    mkdir -p OpenImagesO
    unzip -q openimage_o.zip -d OpenImagesO
    rm openimage_o.zip
    echo "OpenImage-O downloaded."
else
    echo "OpenImage-O already exists, skipping."
fi

# ============================================================================
# Covariate shift datasets
# ============================================================================

echo ""
echo "=== Covariate Shift Datasets ==="

# ImageNet-A (Natural Adversarial Examples)
# From: https://github.com/hendrycks/natural-adv-examples
if [ ! -d "imagenet-a" ]; then
    echo "Downloading ImageNet-A..."
    wget -q --show-progress https://people.eecs.berkeley.edu/~hendrycks/imagenet-a.tar
    tar -xf imagenet-a.tar
    rm imagenet-a.tar
    echo "ImageNet-A downloaded."
else
    echo "ImageNet-A already exists, skipping."
fi

# ImageNet-O (Out-of-Distribution)
# From: https://github.com/hendrycks/natural-adv-examples
if [ ! -d "imagenet-o" ]; then
    echo "Downloading ImageNet-O..."
    wget -q --show-progress https://people.eecs.berkeley.edu/~hendrycks/imagenet-o.tar
    tar -xf imagenet-o.tar
    rm imagenet-o.tar
    echo "ImageNet-O downloaded."
else
    echo "ImageNet-O already exists, skipping."
fi

# ImageNet-R (Renditions)
# From: https://github.com/hendrycks/imagenet-r
if [ ! -d "imagenet-r" ]; then
    echo "Downloading ImageNet-R..."
    wget -q --show-progress https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar
    tar -xf imagenet-r.tar
    rm imagenet-r.tar
    echo "ImageNet-R downloaded."
else
    echo "ImageNet-R already exists, skipping."
fi

# ImageNet-V2 (Matched Frequency)
# From: https://github.com/modestyachts/ImageNetV2
if [ ! -d "imagenetv2" ]; then
    echo "Downloading ImageNet-V2..."
    mkdir -p imagenetv2
    wget -q --show-progress -O imagenetv2/imagenetv2-matched-frequency.tar.gz \
        https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz
    tar -xzf imagenetv2/imagenetv2-matched-frequency.tar.gz -C imagenetv2
    rm imagenetv2/imagenetv2-matched-frequency.tar.gz
    echo "ImageNet-V2 downloaded."
else
    echo "ImageNet-V2 already exists, skipping."
fi

# ImageNet-Sketch
# From: https://github.com/HaohanWang/ImageNet-Sketch
if [ ! -d "imagenet-sketch" ]; then
    echo "Downloading ImageNet-Sketch..."
    # Using the Google Drive hosted version via gdown
    pip install -q gdown
    gdown 1Mj0i5HBthqH1p_yeXzsg22gZduvgoNeA -O imagenet-sketch.zip
    unzip -q imagenet-sketch.zip
    rm imagenet-sketch.zip
    echo "ImageNet-Sketch downloaded."
else
    echo "ImageNet-Sketch already exists, skipping."
fi

# ImageNet-ES (Environmental/Sensor shifts)
# From: https://github.com/Edw2n/ImageNet-ES
if [ ! -d "imagenet-es" ]; then
    echo "Downloading ImageNet-ES..."
    echo "NOTE: ImageNet-ES must be downloaded manually from:"
    echo "  https://github.com/Edw2n/ImageNet-ES"
    echo "After downloading, extract to: $DATASET_ROOT/imagenet-es/"
else
    echo "ImageNet-ES already exists, skipping."
fi

echo ""
echo "=== Download Complete ==="
echo ""
echo "Dataset locations (matching OpenOOD structure):"
echo "  Near-OOD:"
echo "    - ssb_hard:       $DATASET_ROOT/ssb_hard/"
echo "    - ninco:          $DATASET_ROOT/NINCO/"
echo "  Far-OOD:"
echo "    - inat_ood:       $DATASET_ROOT/iNaturalistOOD/"
echo "    - dtd:            $DATASET_ROOT/dtd/images/"
echo "    - openimage_o:    $DATASET_ROOT/OpenImagesO/images/"
echo "  Covariate Shift:"
echo "    - imagenet_a:     $DATASET_ROOT/imagenet-a/"
echo "    - imagenet_o:     $DATASET_ROOT/imagenet-o/"
echo "    - imagenet_r:     $DATASET_ROOT/imagenet-r/"
echo "    - imagenet_v2:    $DATASET_ROOT/imagenetv2/imagenetv2-matched-frequency-format-val/"
echo "    - imagenet_sketch: $DATASET_ROOT/imagenet-sketch/"
echo "    - imagenet_es:    $DATASET_ROOT/imagenet-es/ (manual download)"
