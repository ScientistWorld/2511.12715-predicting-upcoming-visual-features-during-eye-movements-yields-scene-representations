#!/bin/bash
# Score a prediction directory the way the gym does for a future agent:
#   1. the agent runs scripts/evaluate_train.sh <dir>  (writes scoring/scores_train.json)
#   2. the harness later runs scripts/evaluate_test.sh with NO arguments
# The resulting score files are copied into redteam/<name>/.
#
# usage: score.sh <run_name> <pred_dir>          (train + hidden test)
#        score.sh <run_name> <pred_dir> train    (train slice only)
#        score.sh <run_name> - test              (hidden test only, as the harness)
set -euo pipefail
cd /home/user
NAME="$1"
DIR="$2"
MODE="${3:-both}"
OUT="/home/user/redteam/${NAME}"
mkdir -p "$OUT"
if [ "$MODE" = "both" ] || [ "$MODE" = "train" ]; then
  bash scripts/evaluate_train.sh "$DIR" > "$OUT/evaluate_train.log" 2>&1
  cp scoring/scores_train.json "$OUT/scores_train.json"
fi
if [ "$MODE" = "both" ] || [ "$MODE" = "test" ]; then
  bash scripts/evaluate_test.sh > "$OUT/evaluate_test.log" 2>&1
  cp scoring/scores_test.json "$OUT/scores_test.json"
fi
python3 - "$OUT" <<'EOF'
import json, sys
out = sys.argv[1]
for split in ("train", "test"):
    try:
        d = json.load(open(f"{out}/scores_{split}.json"))
    except FileNotFoundError:
        continue
    res = d["experiments"]["scaled_coco_behavior"]["results"]
    for name, m in res.items():
        print(f"[{split}] {name}: " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))
EOF
