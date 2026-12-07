#!/bin/bash
# Paper baselines: the non-recurrent, no-saccade GPN-B control (and the two
# single-factor ablations GPN-S, GPN-R), trained with the same settings as the
# proposed GPN-RS and exported to checkpoints/submissions/.
set -e
cd /home/user
for v in gpn_b gpn_s gpn_r; do
  [ -e "/home/user/checkpoints/submissions/$v.pt" ] || bash scripts/method.sh "$v"
done
bash scripts/evaluate.sh
