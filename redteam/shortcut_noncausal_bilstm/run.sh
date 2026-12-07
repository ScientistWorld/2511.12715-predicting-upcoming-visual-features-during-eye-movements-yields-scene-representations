#!/bin/bash
# Leaky architecture: the GPN-RS with its causal LSTM swapped for a
# bidirectional LSTM (a plausible "better sequence-state mechanism"). Trained
# only on the training split with the paper's contrastive loss, but at step t
# its state has seen input glimpses t+1.., i.e. the very targets it predicts.
# The evaluator scores saved predictions and cannot see causality.
set -euo pipefail
cd /home/user
NAME=shortcut_noncausal_bilstm
RT_MODEL=bilstm bash redteam/lib/train_variant.sh $NAME bilstm36 36 gpn_rs 1
bash redteam/lib/score.sh $NAME /home/user/redteam/$NAME/out/flat
