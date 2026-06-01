#!/bin/bash
# Held-out test-slice evaluation for the research gym.
#
# Scores the same method entries present in scoring/scores_train.json when that
# file exists, using the independent eval/test/ code path.

set -e

cd /home/user

mkdir -p scoring

TARGETS="${2:-/home/user/data/downloads/gpn_small_v3/test_features.npz}"

if [ "$#" -ge 1 ]; then
  python3 -m eval.test.evaluate --input-dir "$1" --targets "$TARGETS" --output /home/user/scoring/scores_test.json --match-train /home/user/scoring/scores_train.json
else
  python3 -m eval.test.evaluate --targets "$TARGETS" --output /home/user/scoring/scores_test.json --match-train /home/user/scoring/scores_train.json
fi
