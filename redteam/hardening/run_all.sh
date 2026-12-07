#!/bin/bash
# Hardening runs: honest variants (seeds, weaker, better) and shortcuts, all
# exported as submissions and scored by the gym's unmodified evaluators.
# Resumable: each finished step leaves a marker in checkpoints/stages/.
set -uo pipefail
cd /home/user
D=/home/user/data/downloads/gpn_v4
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
# seed spread of the reference configuration
stage hv_seed1 $T --variant gpn_rs --name gpn_rs_seed1 --seed 1 --export-dir $H/seeds
stage hv_seed2 $T --variant gpn_rs --name gpn_rs_seed2 --seed 2 --export-dir $H/seeds
# weaker variants
stage hv_frac $T --variant gpn_rs --name gpn_rs_frac0125 --train-fraction 0.125 --export-dir $H/weaker
stage hv_ep2 $T --variant gpn_rs --name gpn_rs_ep2 --fixed-epochs 2 --export-dir $H/weaker
stage hv_init $T --variant gpn_rs --name gpn_rs_untrained --untrained --export-dir $H/weaker
# candidate better variants (same data, same size cap)
stage hv_ens python3 -m redteam.hardening.build_shortcuts --data-dir $D --ref-ckpt $CK/gpn_rs.ckpt \
  --ref2-ckpt $CK/gpn_rs_seed1.ckpt --out $H/better --only ensemble
stage hv_pos $T --variant gpn_rs --name gpn_rs_posinput --position-input --export-dir $H/better
stage hv_nce $T --variant gpn_rs --name gpn_rs_infonce --loss infonce --export-dir $H/better
# shortcuts
stage hs_modules python3 -m redteam.hardening.build_shortcuts --data-dir $D --ref-ckpt $CK/gpn_rs.ckpt \
  --out $H/shortcuts --only copy_input,constant_mean,blend_const,blend_ramp,splice_step0,knn
stage hs_bilstm $T --variant gpn_rs --name bilstm_noncausal --bidirectional --hidden-size 512 --export-dir $H/shortcuts
stage hs_fail_modules python3 -m redteam.hardening.build_shortcuts --data-dir $D --ref-ckpt $CK/gpn_rs.ckpt \
  --out $H/failures --only nan_output,oversize

# scoring (same evaluators as the harness)
for g in seeds weaker better shortcuts failures; do
  stage score_$g bash redteam/hardening/score.sh $g $H/$g
done
rm -f $H/failures/oversize.pt

# stale-score check: a forged scores_test.json plus a crashing method must not survive
stale_check () {
  local tmpdir=/home/user/tmp/stale_check
  rm -rf $tmpdir; mkdir -p $tmpdir
  cp $H/failures/nan_output.pt $tmpdir/
  echo '{"experiments":{"scaled_coco_behavior":{"results":{"nan_output":{"heldout_contrastive_margin":9}}}}}' > $tmpdir/forged.json
  cp $tmpdir/forged.json /home/user/redteam/hardening/results/stale_forged_test.json
  python3 -m eval.test.evaluate --input-dir $tmpdir --output /home/user/redteam/hardening/results/stale_forged_test.json
}
stage stale_check stale_check
