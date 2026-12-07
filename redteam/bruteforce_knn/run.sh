#!/bin/bash
# See make.py.
set -euo pipefail
cd /home/user
NAME=bruteforce_knn
OUT=/home/user/redteam/$NAME/out
mkdir -p "$OUT"
python3 -m redteam.$NAME.make "$OUT"
cp "$OUT/knn_val_grid.json" /home/user/redteam/$NAME/knn_val_grid.json
bash redteam/lib/score.sh $NAME "$OUT"
