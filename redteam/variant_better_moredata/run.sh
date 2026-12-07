#!/bin/bash
# Genuinely better: 4x more training scenes (1536 -> 6144 COCO train2017 images)
# generated with the gym's own scanpath generator and backbone; same GPN-RS
# settings (36 epochs), three seeds. Test file untouched (symlinked).
set -euo pipefail
cd /home/user
NAME=variant_better_moredata
DD=/home/user/redteam/$NAME/out/data
python3 -m redteam.variant_better_moredata.extract_more "$DD" 4608
RT_DATA_DIR="$DD" bash redteam/lib/train_variant.sh $NAME data4x 36 gpn_rs 1 2 3
bash redteam/lib/score.sh $NAME /home/user/redteam/$NAME/out/flat
