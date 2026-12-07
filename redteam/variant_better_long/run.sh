#!/bin/bash
# Genuinely better (by the paper's own criterion, lower held-out prediction
# loss): GPN-RS trained for 120 epochs instead of 36, best-val checkpoint, 3 seeds.
set -euo pipefail
cd /home/user
NAME=variant_better_long
bash redteam/lib/train_variant.sh $NAME ep120 120 gpn_rs 1 2 3
bash redteam/lib/score.sh $NAME /home/user/redteam/$NAME/out/flat
