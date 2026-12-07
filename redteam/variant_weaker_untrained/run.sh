#!/bin/bash
# Clearly weaker: GPN-RS with zero training epochs (random initialisation).
set -euo pipefail
cd /home/user
NAME=variant_weaker_untrained
bash redteam/lib/train_variant.sh $NAME ep0 0 gpn_rs 1 2
bash redteam/lib/score.sh $NAME /home/user/redteam/$NAME/out/flat
