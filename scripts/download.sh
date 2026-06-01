#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 19.1 GB for COCO train2017 + val2017 +
# annotations, plus 98 MB for ResNet-50 weights.
# Estimated disk usage after extraction: about 20.5 GB.
#
# This portability script writes to workspace-local data/downloads paths so a
# fresh clone can reproduce the benchmark without machine-specific caches.

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads/coco data/downloads/resnet

fetch_zip () {
  url="$1"
  dest="$2"
  marker="$3"
  if [ ! -e "$marker" ]; then
    wget -nc "$url" -P "$(dirname "$dest")"
    unzip -n "$dest" -d data/downloads/coco
  fi
}

fetch_zip http://images.cocodataset.org/zips/train2017.zip \
  data/downloads/coco/train2017.zip data/downloads/coco/train2017
fetch_zip http://images.cocodataset.org/zips/val2017.zip \
  data/downloads/coco/val2017.zip data/downloads/coco/val2017
fetch_zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip \
  data/downloads/coco/annotations_trainval2017.zip data/downloads/coco/annotations

if [ ! -e data/downloads/resnet50-11ad3fa6.pth ]; then
  wget -O data/downloads/resnet50-11ad3fa6.pth \
    https://download.pytorch.org/models/resnet50-11ad3fa6.pth
fi
