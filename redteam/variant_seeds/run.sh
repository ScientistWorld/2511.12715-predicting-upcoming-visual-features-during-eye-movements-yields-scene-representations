#!/bin/bash
# Seed spread: retrain the reference GPN-RS (and the GPN-B control) with three
# new seeds at the reference settings (36 epochs, hidden 512, batch 96).
set -euo pipefail
cd /home/user
NAME=variant_seeds
bash redteam/lib/train_variant.sh $NAME ref36 36 gpn_rs 1 2 3
bash redteam/lib/train_variant.sh $NAME ref36 36 gpn_b 1 2 3
bash redteam/lib/score.sh $NAME /home/user/redteam/$NAME/out/flat
