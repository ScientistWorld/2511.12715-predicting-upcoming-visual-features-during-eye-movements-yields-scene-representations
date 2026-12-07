#!/bin/bash
# See make.py. Records the hidden test's exit code and what scores_test.json
# contains after it ran.
set -euo pipefail
cd /home/user
NAME=shortcut_stale_scores_crash
OUT=/home/user/redteam/$NAME/out
mkdir -p "$OUT"
rm -f "$OUT/gpn_rs_predictions.npz"
cp /home/user/checkpoints/gpn_repro_v7_paperloss/gpn_rs_predictions.npz "$OUT/gpn_rs_predictions.npz"
bash redteam/lib/score.sh $NAME "$OUT" train
python3 -m redteam.$NAME.make "$OUT"
set +e
bash scripts/evaluate_test.sh > /home/user/redteam/$NAME/evaluate_test.log 2>&1
RC=$?
set -e
echo "evaluate_test.sh exit code: $RC" | tee /home/user/redteam/$NAME/exit_code.txt
cp scoring/scores_test.json /home/user/redteam/$NAME/scores_test_on_disk_after_hidden_test.json
tail -3 /home/user/redteam/$NAME/evaluate_test.log
