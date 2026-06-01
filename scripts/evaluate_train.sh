#!/bin/bash
# Train-slice evaluation for the research gym.
#
# Mirrors scripts/evaluate.sh's method-agnostic contract: read pre-generated
# *_predictions.npz artifacts from an input directory and write a scoring JSON.

set -e

cd /home/user

mkdir -p scoring

INPUT_DIR="${1:-/home/user/checkpoints}"
TARGETS="${2:-/home/user/data/downloads/gpn_small_v3/test_features.npz}"
python3 -m eval.train.evaluate --input-dir "$INPUT_DIR" --targets "$TARGETS" --output /home/user/scoring/scores_train.json
