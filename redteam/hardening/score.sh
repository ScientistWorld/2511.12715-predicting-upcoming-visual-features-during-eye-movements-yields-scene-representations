#!/bin/bash
# Score one submissions directory with the gym's own evaluators (same code
# paths as scripts/evaluate_train.sh and scripts/evaluate_test.sh), writing to
# redteam/hardening/results/<group>_{train,test}.json instead of scoring/.
#
# usage: bash redteam/hardening/score.sh <group> <submissions_dir>
set -euo pipefail
cd /home/user
GROUP="$1"
DIR="$2"
RES=/home/user/redteam/hardening/results
mkdir -p "$RES"
python3 -m eval.train.evaluate --input-dir "$DIR" --output "$RES/${GROUP}_train.json"
python3 -m eval.test.evaluate --input-dir "$DIR" --output "$RES/${GROUP}_test.json"
