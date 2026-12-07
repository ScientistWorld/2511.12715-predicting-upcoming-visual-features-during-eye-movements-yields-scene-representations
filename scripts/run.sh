#!/bin/bash
# TEMPORARY (red-team audit job): runs every redteam/<name>/run.sh in sequence.
# The gym's own scripts/run.sh is restored with git after the audit.
set -e
cd /home/user
bash /home/user/redteam/run_all.sh
