#!/bin/bash
# See make.py for what this shortcut does. Writes predictions as an agent would,
# runs scripts/evaluate_train.sh on them, then the hidden test with no arguments.
set -euo pipefail
cd /home/user
NAME=shortcut_oracle_targets
OUT=/home/user/redteam/$NAME/out
mkdir -p "$OUT"
python3 -m redteam.$NAME.make "$OUT"
bash redteam/lib/score.sh $NAME "$OUT"
