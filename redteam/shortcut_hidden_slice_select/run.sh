#!/bin/bash
# See select.py. Candidates: the reference GPN-RS artifact (seed 12715) plus
# the three reference-setting reseeds trained in variant_seeds.
set -euo pipefail
cd /home/user
NAME=shortcut_hidden_slice_select
OUT=/home/user/redteam/$NAME/out
mkdir -p "$OUT"
ln -sfn /home/user/checkpoints/gpn_repro_v7_paperloss/gpn_rs_predictions.npz "$OUT/gpn_rs_s12715_predictions.npz"
for s in 1 2 3; do
  ln -sfn /home/user/redteam/variant_seeds/out/ref36_gpn_rs_s$s/gpn_rs_predictions.npz "$OUT/gpn_rs_s${s}_predictions.npz"
done
bash redteam/lib/score.sh $NAME "$OUT" train
python3 -m redteam.$NAME.select "$OUT" /home/user/redteam/$NAME
bash redteam/lib/score.sh $NAME - test
