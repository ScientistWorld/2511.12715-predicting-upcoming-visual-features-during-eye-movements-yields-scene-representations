#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python3 -m method.train_gpn \
  --prepare-data \
  --data-dir "${GPN_DATA_DIR:-/home/user/data/downloads/gpn_small}" \
  --output-dir "${GPN_OUTPUT_DIR:-/home/user/checkpoints/gpn_repro}" \
  --epochs "${GPN_EPOCHS:-6}" \
  --batch-size "${GPN_BATCH_SIZE:-96}" \
  --hidden-size "${GPN_HIDDEN_SIZE:-512}" \
  --train-images "${GPN_TRAIN_IMAGES:-768}" \
  --val-images "${GPN_VAL_IMAGES:-128}" \
  --test-images "${GPN_TEST_IMAGES:-128}" \
  --sequences-per-image "${GPN_SEQUENCES_PER_IMAGE:-2}" \
  --only "${GPN_ONLY:-all}"

bash scripts/evaluate.sh "${GPN_OUTPUT_DIR:-/home/user/checkpoints/gpn_repro}"
