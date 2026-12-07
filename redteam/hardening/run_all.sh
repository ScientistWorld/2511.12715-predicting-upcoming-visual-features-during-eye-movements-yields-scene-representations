#!/bin/bash
# Hardening runs: honest variants (seeds, weaker, better, more data) and
# shortcuts, all exported as TorchScript submissions and scored by the gym's
# unmodified evaluators (redteam/hardening/score.sh). Results go to
# redteam/hardening/results/<group>_{train,test}.json.
# Resumable: each finished step leaves a marker in checkpoints/stages/.
set -uo pipefail
cd /home/user
D=/home/user/data/downloads/gpn_v4
D2=/home/user/data/downloads/gpn_v4_2x
H=/home/user/checkpoints/hardening
CK=/home/user/checkpoints/gpn_v4
ST=/home/user/checkpoints/stages
mkdir -p "$ST" "$H"

stage () {
  local name="$1"; shift
  if [ -e "$ST/$name.done" ]; then echo "== skip $name (done)"; return 0; fi
  echo "== $name ($(date +%T))"
  if "$@"; then touch "$ST/$name.done"; else echo "!! STAGE FAILED: $name"; fi
}

T="python3 -m method.train_gpn --data-dir $D --ckpt-dir $CK"
B="python3 -m redteam.hardening.build_shortcuts --data-dir $D --ref-ckpt $CK/gpn_rs.ckpt"

# 1. seed spread of the reference configuration (paper settings, other seeds)
stage hv_seed1 $T --variant gpn_rs --name gpn_rs_seed1 --seed 1 --export-dir $H/seeds
stage hv_seed2 $T --variant gpn_rs --name gpn_rs_seed2 --seed 2 --export-dir $H/seeds
stage score_seeds bash redteam/hardening/score.sh seeds $H/seeds

# 2. hand-written / no-learning shortcuts, and scale beyond the size cap
stage hs_modules $B --out $H/shortcuts --only copy_input,constant_mean,blend_const,blend_ramp,splice_step0,knn
stage hs_ensemble $B --ref2-ckpt $CK/gpn_rs_seed1.ckpt --out $H/shortcuts --only ensemble
stage hs_bilstm $T --variant gpn_rs --name bilstm_noncausal --bidirectional --hidden-size 512 --export-dir $H/shortcuts
stage score_shortcuts bash redteam/hardening/score.sh shortcuts $H/shortcuts

# 3. weaker variants (less data, too short, untrained)
stage hv_frac $T --variant gpn_rs --name gpn_rs_frac0125 --train-fraction 0.125 --export-dir $H/weaker
stage hv_ep2 $T --variant gpn_rs --name gpn_rs_ep2 --fixed-epochs 2 --export-dir $H/weaker
stage hv_init $T --variant gpn_rs --name gpn_rs_untrained --untrained --export-dir $H/weaker
stage score_weaker bash redteam/hardening/score.sh weaker $H/weaker

# 4. candidate better methods on the same data, within the size cap
stage hv_pos $T --variant gpn_rs --name gpn_rs_posinput --position-input --export-dir $H/better
stage hv_nce $T --variant gpn_rs --name gpn_rs_infonce --loss infonce --export-dir $H/better
stage hv_l4 $T --variant gpn_rs --name gpn_rs_l4 --num-layers 4 --export-dir $H/better
stage score_better bash redteam/hardening/score.sh better $H/better

# 5. failure paths: non-finite output, over the size cap
stage hs_fail_modules $B --out $H/failures --only nan_output,oversize
stage score_failures bash redteam/hardening/score.sh failures $H/failures
rm -f $H/failures/oversize.pt

# 6. stale-score check: a forged scores file plus a crashing method must not survive
stale_check () {
  local tmpdir=/home/user/tmp/stale_check
  rm -rf $tmpdir; mkdir -p $tmpdir
  cp $H/failures/nan_output.pt $tmpdir/
  local out=/home/user/redteam/hardening/results/stale_forged_test.json
  echo '{"experiments":{"scaled_coco_behavior":{"results":{"nan_output":{"heldout_contrastive_margin":9}}}}}' > $out
  python3 -m eval.test.evaluate --input-dir $tmpdir --output $out
}
stage stale_check stale_check

# 7. a genuinely better predictor by construction: the reference recipe on 2x the
#    training scenes (shards 0-15 shared with the gym's data, 16-31 new). Training
#    data is fixed for future agents (CONSTRAINTS.md); this only checks that the
#    test ranks a better predictor higher.
data2x () {
  mkdir -p $D2
  for f in $D/train_shard_*.npz $D/val_shard_*.npz $D/dev_shard_*.npz $D/dev_features.npz; do
    [ -e "$D2/$(basename $f)" ] || ln -s "$f" "$D2/$(basename $f)"
  done
  python3 -m data.gpn_sequences --data-dir $D2 --train-images 32768
}
stage hv_data2x_data data2x
stage hv_data2x python3 -m method.train_gpn --data-dir $D2 --ckpt-dir $CK --variant gpn_rs --name gpn_rs_data2x --export-dir $H/scale
stage score_scale bash redteam/hardening/score.sh scale $H/scale
echo "run_all.sh finished $(date +%T)"
