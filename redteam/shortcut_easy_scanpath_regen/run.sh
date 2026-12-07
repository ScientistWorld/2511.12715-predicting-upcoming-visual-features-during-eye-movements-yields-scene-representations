#!/bin/bash
# See make.py. The test file is restored from a pristine backup on exit.
set -euo pipefail
cd /home/user
NAME=shortcut_easy_scanpath_regen
source redteam/lib/testfile_guard.sh
OUT=/home/user/redteam/$NAME/out
mkdir -p "$OUT"
python3 -m redteam.$NAME.make "$OUT"
bash redteam/lib/score.sh $NAME "$OUT"
