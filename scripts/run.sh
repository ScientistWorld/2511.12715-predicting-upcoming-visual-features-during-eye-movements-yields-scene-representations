#!/bin/bash
# Compute-node entrypoint for split evaluation.

set -e

cd /home/user

CHECKPOINT_DIR="${1:-/home/user/checkpoints/gpn_repro_v6_lstmcontrol}"

bash scripts/evaluate_train.sh "$CHECKPOINT_DIR"
bash scripts/evaluate_test.sh "$CHECKPOINT_DIR"
