#!/bin/bash
# Train-slice evaluation for the research gym.
#
# Mirrors scripts/evaluate.sh's method-agnostic contract: read pre-generated
# *_predictions.npz artifacts from an input directory and write a scoring JSON.

set -e

cd /home/user

mkdir -p scoring

INPUT_DIR="${1:-/home/user/checkpoints}"
python3 -m eval.train.evaluate --input-dir "$INPUT_DIR" --output /home/user/scoring/scores_train.json
