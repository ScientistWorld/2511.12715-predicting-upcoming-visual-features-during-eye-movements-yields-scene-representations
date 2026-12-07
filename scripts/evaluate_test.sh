#!/bin/bash
# Hidden-test evaluation (run by the harness with no arguments).
#
# Scores EVERY exported method in checkpoints/submissions/*.pt on held-out
# scenes that live only in eval/test/. The evaluator runs each TorchScript model
# itself (causally, glimpse by glimpse) and computes every number from the
# model's outputs; see eval/test/evaluate.py. A method that fails gets the worst
# value of every metric. The previous scores file is removed first, so a crash
# can never leave stale numbers behind.
set -e
cd /home/user
mkdir -p scoring
rm -f /home/user/scoring/scores_test.json
python3 -m eval.test.evaluate --input-dir "${1:-/home/user/checkpoints/submissions}" --output /home/user/scoring/scores_test.json
