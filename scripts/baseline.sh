#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

BASELINE_OUTPUT_DIR="${GPN_BASELINE_OUTPUT_DIR:-/home/user/checkpoints/gpn_baseline_v4}"

if [ ! -e "${BASELINE_OUTPUT_DIR}/gpn_b_predictions.npz" ]; then
  GPN_ONLY=gpn_b \
  GPN_DATA_DIR="${GPN_DATA_DIR:-/home/user/data/downloads/gpn_small_v3}" \
  GPN_OUTPUT_DIR="${BASELINE_OUTPUT_DIR}" \
  GPN_EPOCHS="${GPN_EPOCHS:-36}" \
  GPN_BATCH_SIZE="${GPN_BATCH_SIZE:-96}" \
  GPN_HIDDEN_SIZE="${GPN_HIDDEN_SIZE:-512}" \
  GPN_TRAIN_IMAGES="${GPN_TRAIN_IMAGES:-1536}" \
  GPN_VAL_IMAGES="${GPN_VAL_IMAGES:-192}" \
  GPN_TEST_IMAGES="${GPN_TEST_IMAGES:-192}" \
  GPN_SEQUENCES_PER_IMAGE="${GPN_SEQUENCES_PER_IMAGE:-2}" \
  bash scripts/method.sh
else
  bash scripts/evaluate.sh "${BASELINE_OUTPUT_DIR}"
fi
