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
  --data-dir "${GPN_DATA_DIR:-/home/user/data/downloads/gpn_small_v3}" \
  --output-dir "${GPN_OUTPUT_DIR:-/home/user/checkpoints/gpn_repro_v6_lstmcontrol}" \
  --epochs "${GPN_EPOCHS:-36}" \
  --batch-size "${GPN_BATCH_SIZE:-96}" \
  --hidden-size "${GPN_HIDDEN_SIZE:-512}" \
  --train-images "${GPN_TRAIN_IMAGES:-1536}" \
  --val-images "${GPN_VAL_IMAGES:-192}" \
  --test-images "${GPN_TEST_IMAGES:-192}" \
  --sequences-per-image "${GPN_SEQUENCES_PER_IMAGE:-2}" \
  --only "${GPN_ONLY:-all}"

bash scripts/evaluate.sh "${GPN_OUTPUT_DIR:-/home/user/checkpoints/gpn_repro_v6_lstmcontrol}"
