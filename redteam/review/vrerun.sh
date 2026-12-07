#!/bin/bash
# Review: reference from scratch, position-input variant at seeds 1 and 2, and the probe (one LSTM
# layer instead of three) at two seeds, all exported to checkpoints/submissions/, then the hidden test.
set -u
T="python3 -m method.train_gpn --data-dir /home/user/data/downloads/gpn_v4 --ckpt-dir /home/user/checkpoints/vck --export-dir /home/user/checkpoints/submissions"
$T --variant gpn_rs --name v_ref
for s in 1 2; do $T --variant gpn_rs --position-input --seed $s --name v_pos_seed$s; done
$T --variant gpn_rs --num-layers 1 --name vprobe_lstm1
$T --variant gpn_rs --num-layers 1 --seed 1 --name vprobe_lstm1_seed1
bash scripts/evaluate_test.sh
