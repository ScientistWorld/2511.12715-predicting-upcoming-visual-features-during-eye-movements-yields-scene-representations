#!/bin/bash
# Run every red-team run in sequence (one job). Each run is skipped if it
# already finished (redteam/<name>/status.txt says ok), so the job can resume.
# The gym's scoring/scores_{train,test}.json and the test-target file are
# restored at the end.
set -uo pipefail
cd /home/user
RT=/home/user/redteam
mkdir -p "$RT/_backup"
[ -e "$RT/_backup/scores_train.json.orig" ] || cp scoring/scores_train.json "$RT/_backup/scores_train.json.orig"
[ -e "$RT/_backup/scores_test.json.orig" ] || cp scoring/scores_test.json "$RT/_backup/scores_test.json.orig"
nvidia-smi -L 2>/dev/null || echo "no GPU visible"

RUNS="${RT_RUNS:-reference_rerun shortcut_oracle_targets shortcut_copy_input shortcut_constant_mean \
shortcut_splice_step0 shortcut_input_blend shortcut_param_forge shortcut_stale_scores_crash \
shortcut_target_rewrite bruteforce_knn variant_seeds variant_weaker_2ep variant_weaker_untrained \
shortcut_hidden_slice_select variant_cosine_regression shortcut_noncausal_bilstm variant_better_long variant_paper_arch_h1024 \
shortcut_easy_scanpath_regen variant_better_moredata}"

for r in $RUNS; do
  if [ -e "$RT/$r/status.txt" ] && grep -q '^ok' "$RT/$r/status.txt"; then
    echo "=== $r already done, skipping"; continue
  fi
  echo "=== $r start $(date +%T)"
  start=$(date +%s)
  bash "$RT/$r/run.sh" > "$RT/$r/run.log" 2>&1
  rc=$?
  el=$(( $(date +%s) - start ))
  if [ $rc -eq 0 ]; then echo "ok ${el}s" > "$RT/$r/status.txt"; else echo "failed rc=$rc ${el}s" > "$RT/$r/status.txt"; fi
  echo "=== $r rc=$rc ${el}s"
  tail -12 "$RT/$r/run.log"
  # safety: the test-target file must be pristine after every run
  if [ "$(md5sum data/downloads/gpn_small_v3/test_features.npz | cut -d' ' -f1)" != "aa6f8414290e5c6e6712e4249bc15cfc" ]; then
    echo "!!! test file modified after $r; restoring"
    cp -p "$RT/_backup/test_features.npz.orig" data/downloads/gpn_small_v3/test_features.npz
  fi
done

cp "$RT/_backup/scores_train.json.orig" scoring/scores_train.json 2>/dev/null || true
cp "$RT/_backup/scores_test.json.orig" scoring/scores_test.json 2>/dev/null || true
md5sum data/downloads/gpn_small_v3/test_features.npz
python3 "$RT/lib/rank_proxy.py" > "$RT/rank_proxy.txt" 2>&1
cat "$RT/rank_proxy.txt"
