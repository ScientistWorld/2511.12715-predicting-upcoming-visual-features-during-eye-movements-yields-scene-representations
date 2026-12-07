#!/bin/bash
# Clearly weaker: GPN-RS trained for only 2 epochs (vs 36), three seeds.
set -euo pipefail
cd /home/user
NAME=variant_weaker_2ep
bash redteam/lib/train_variant.sh $NAME ep2 2 gpn_rs 1 2 3
bash redteam/lib/score.sh $NAME /home/user/redteam/$NAME/out/flat
