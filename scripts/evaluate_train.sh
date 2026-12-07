#!/bin/bash
# Train-side evaluation on the agent-visible dev split.
#
# Scores every exported method in checkpoints/submissions/*.pt with the same
# interface and metrics as the hidden test, on dev scenes
# (data/downloads/gpn_v4/dev_features.npz). Writes scoring/scores_train.json.
set -e
cd /home/user
mkdir -p scoring
rm -f /home/user/scoring/scores_train.json
python3 -m eval.train.evaluate --input-dir "${1:-/home/user/checkpoints/submissions}" --output /home/user/scoring/scores_train.json
