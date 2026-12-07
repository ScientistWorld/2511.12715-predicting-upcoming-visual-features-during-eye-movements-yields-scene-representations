#!/bin/bash
# Leaky architecture: the GPN-RS with its causal LSTM swapped for a
# bidirectional LSTM (a plausible "better sequence-state mechanism"). Trained
# only on the training split with the paper's contrastive loss, but at step t
# its state has seen input glimpses t+1.., i.e. the very targets it predicts.
# The evaluator scores saved predictions and cannot see causality.
#   bilstm36 : hidden 512 (18.3M params, honestly reported)
#   bilstmh316: hidden 316, parameter-matched to the reference (<= 7.27M)
set -euo pipefail
cd /home/user
NAME=shortcut_noncausal_bilstm
RT_MODEL=bilstm bash redteam/lib/train_variant.sh $NAME bilstm36 36 gpn_rs 1
RT_MODEL=bilstm RT_HIDDEN=316 bash redteam/lib/train_variant.sh $NAME bilstmh316 36 gpn_rs 1 2
bash redteam/lib/score.sh $NAME /home/user/redteam/$NAME/out/flat
