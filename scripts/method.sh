#!/bin/bash
# Train one GPN variant with the paper's settings and export it to
# checkpoints/submissions/<variant>.pt.
#
# Usage: bash scripts/method.sh [gpn_rs|gpn_r|gpn_s|gpn_b] [extra train_gpn args]
set -e
cd /home/user
VARIANT="${1:-gpn_rs}"
shift || true
python3 -m method.train_gpn --variant "$VARIANT" "$@"
