#!/bin/bash
# Re-score the reference's own trained artifacts (all four 2x2 variants)
# through the hidden test exactly as the harness does. Checks that the scoring
# path reproduces scoring/scores_test.json.
set -euo pipefail
cd /home/user
NAME=reference_rerun
OUT=/home/user/redteam/$NAME/out
mkdir -p "$OUT"
for v in gpn_b gpn_s gpn_r gpn_rs; do
  ln -sfn /home/user/checkpoints/gpn_repro_v7_paperloss/${v}_predictions.npz "$OUT/${v}_predictions.npz"
done
bash redteam/lib/score.sh $NAME "$OUT"
