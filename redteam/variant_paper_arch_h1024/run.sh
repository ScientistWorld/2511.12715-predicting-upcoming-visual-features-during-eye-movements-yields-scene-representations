#!/bin/bash
# Stronger model, closer to the paper: GPN-RS at the paper's own size (LSTM
# hidden 1024 -> 512+512 input projections and a 341-d prediction layer),
# 36 epochs, three seeds. Uses more parameters than the 512-wide reference.
set -euo pipefail
cd /home/user
NAME=variant_paper_arch_h1024
RT_HIDDEN=1024 bash redteam/lib/train_variant.sh $NAME h1024 36 gpn_rs 1 2 3
bash redteam/lib/score.sh $NAME /home/user/redteam/$NAME/out/flat
