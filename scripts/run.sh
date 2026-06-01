#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export GPN_DATA_DIR="${GPN_DATA_DIR:-/home/user/data/downloads/gpn_small_v3}"
export GPN_OUTPUT_DIR="${GPN_OUTPUT_DIR:-/home/user/checkpoints/gpn_repro_v5_ablation}"
export GPN_EPOCHS="${GPN_EPOCHS:-36}"
export GPN_BATCH_SIZE="${GPN_BATCH_SIZE:-96}"
export GPN_HIDDEN_SIZE="${GPN_HIDDEN_SIZE:-512}"
export GPN_TRAIN_IMAGES="${GPN_TRAIN_IMAGES:-1536}"
export GPN_VAL_IMAGES="${GPN_VAL_IMAGES:-192}"
export GPN_TEST_IMAGES="${GPN_TEST_IMAGES:-192}"
export GPN_SEQUENCES_PER_IMAGE="${GPN_SEQUENCES_PER_IMAGE:-2}"

mkdir -p "$GPN_OUTPUT_DIR"
if [ -d /home/user/checkpoints/gpn_repro_v4 ]; then
  cp -n /home/user/checkpoints/gpn_repro_v4/gpn_rs.pt "$GPN_OUTPUT_DIR/" 2>/dev/null || true
  cp -n /home/user/checkpoints/gpn_repro_v4/gpn_rs_predictions.npz "$GPN_OUTPUT_DIR/" 2>/dev/null || true
  cp -n /home/user/checkpoints/gpn_repro_v4/gpn_b.pt "$GPN_OUTPUT_DIR/" 2>/dev/null || true
  cp -n /home/user/checkpoints/gpn_repro_v4/gpn_b_predictions.npz "$GPN_OUTPUT_DIR/" 2>/dev/null || true
fi

for variant in gpn_b gpn_s gpn_r gpn_rs; do
  if [ ! -e "$GPN_OUTPUT_DIR/${variant}_predictions.npz" ]; then
    GPN_ONLY="$variant" bash scripts/method.sh
  fi
done
bash scripts/evaluate.sh "$GPN_OUTPUT_DIR"
