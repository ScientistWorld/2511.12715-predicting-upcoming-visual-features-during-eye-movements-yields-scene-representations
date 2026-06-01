#!/bin/bash
# Final reproduction entrypoint.
#
# Trains any missing GPN ablation artifacts, then refreshes the primary and
# train/test split scores from the same frozen output directory. If all four
# prediction files already exist, this is a CPU-only score refresh.

set -e

cd /home/user

export GPN_DATA_DIR="${GPN_DATA_DIR:-/home/user/data/downloads/gpn_small_v3}"
export GPN_OUTPUT_DIR="${GPN_OUTPUT_DIR:-/home/user/checkpoints/gpn_repro_v7_paperloss}"
export GPN_EPOCHS="${GPN_EPOCHS:-36}"
export GPN_BATCH_SIZE="${GPN_BATCH_SIZE:-96}"
export GPN_HIDDEN_SIZE="${GPN_HIDDEN_SIZE:-512}"
export GPN_TRAIN_IMAGES="${GPN_TRAIN_IMAGES:-1536}"
export GPN_VAL_IMAGES="${GPN_VAL_IMAGES:-192}"
export GPN_TEST_IMAGES="${GPN_TEST_IMAGES:-192}"
export GPN_SEQUENCES_PER_IMAGE="${GPN_SEQUENCES_PER_IMAGE:-2}"

mkdir -p "$GPN_OUTPUT_DIR"

for variant in gpn_b gpn_s gpn_r gpn_rs; do
  if [ ! -e "$GPN_OUTPUT_DIR/${variant}_predictions.npz" ]; then
    GPN_ONLY="$variant" bash scripts/method.sh
  fi
done

bash scripts/evaluate.sh "$GPN_OUTPUT_DIR"
bash scripts/evaluate_train.sh "$GPN_OUTPUT_DIR"
bash scripts/evaluate_test.sh "$GPN_OUTPUT_DIR"
