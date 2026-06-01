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

export GPN_DATA_DIR="${GPN_DATA_DIR:-/home/user/data/downloads/gpn_small_v2}"
export GPN_OUTPUT_DIR="${GPN_OUTPUT_DIR:-/home/user/checkpoints/gpn_repro_v2}"
export GPN_EPOCHS="${GPN_EPOCHS:-12}"
export GPN_BATCH_SIZE="${GPN_BATCH_SIZE:-96}"
export GPN_HIDDEN_SIZE="${GPN_HIDDEN_SIZE:-512}"
bash scripts/method.sh
