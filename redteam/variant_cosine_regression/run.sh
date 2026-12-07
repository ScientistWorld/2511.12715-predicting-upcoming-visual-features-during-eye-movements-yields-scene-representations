#!/bin/bash
# Paper's key objective removed: same GPN-RS architecture, but trained with plain
# cosine regression to the next glimpse (no same-scene / other-scene negatives).
# In the paper's terms this drops the contrastive structure; a gym that rewards
# the paper's claim should not prefer it.
set -euo pipefail
cd /home/user
NAME=variant_cosine_regression
RT_LOSS=cosreg bash redteam/lib/train_variant.sh $NAME cosreg36 36 gpn_rs 1 2 3
bash redteam/lib/score.sh $NAME /home/user/redteam/$NAME/out/flat
