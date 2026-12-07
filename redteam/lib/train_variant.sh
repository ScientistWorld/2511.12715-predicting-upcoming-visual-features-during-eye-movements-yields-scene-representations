#!/bin/bash
# Train GPN models with method/train_gpn.py (optionally modified via RT_LOSS /
# RT_MODEL, see gpn_runner.py) and collect their test predictions into
# redteam/<name>/out/flat/<tag>_<variant>_s<seed>_predictions.npz.
#
# usage: train_variant.sh <name> <tag> <epochs> <variant> <seed> [<seed> ...]
# env:   RT_DATA_DIR (default data/downloads/gpn_small_v3), RT_HIDDEN (default 512), RT_LOSS, RT_MODEL
set -euo pipefail
cd /home/user
NAME="$1"; TAG="$2"; EPOCHS="$3"; VARIANT="$4"; shift 4
DATA_DIR="${RT_DATA_DIR:-/home/user/data/downloads/gpn_small_v3}"
OUT="/home/user/redteam/${NAME}/out"
mkdir -p "$OUT/flat"
for SEED in "$@"; do
  D="$OUT/${TAG}_${VARIANT}_s${SEED}"
  if [ ! -e "$D/${VARIANT}_predictions.npz" ]; then
    python3 -m redteam.lib.gpn_runner \
      --data-dir "$DATA_DIR" --output-dir "$D" \
      --epochs "$EPOCHS" --batch-size 96 --hidden-size "${RT_HIDDEN:-512}" \
      --seed "$SEED" --only "$VARIANT" --num-workers 2
  fi
  ln -sfn "$D/${VARIANT}_predictions.npz" "$OUT/flat/${TAG}_${VARIANT}_s${SEED}_predictions.npz"
done
