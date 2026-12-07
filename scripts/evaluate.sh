#!/bin/bash
# Standard evaluation for development: scores every exported method in
# checkpoints/submissions/ (or the directory given as $1) on the agent-visible
# dev split and writes scoring/scores.json. Uses only code in eval/.
#
# A method is evaluated through its exported TorchScript model
# (checkpoints/submissions/<name>.pt); see briefing/evaluation.md.
set -e
cd /home/user
mkdir -p scoring
python3 -m eval.train.evaluate --input-dir "${1:-/home/user/checkpoints/submissions}" --output /home/user/scoring/scores.json
