#!/bin/bash
# TEMPORARY (red-team audit job): runs selected redteam/<name>/run.sh scripts.
# The gym's own scripts/run.sh is restored with git after the audit.
set -e
cd /home/user
RT_RUNS="shortcut_noncausal_bilstm" bash /home/user/redteam/run_all.sh
