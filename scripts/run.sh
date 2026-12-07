#!/bin/bash
# Reference pipeline, end to end (resumable; finished steps leave markers in
# checkpoints/stages/):
#   1. hidden test features (eval/test/hidden_test.npz; committed, so this step
#      is skipped when the file is present)
#   2. agent-visible glimpse data (train / val / dev) from COCO train2017
#   3. the paper's 2x2 GPN grid (GPN-RS reference, GPN-R, GPN-S, GPN-B baseline)
#      trained with the paper's settings and exported to checkpoints/submissions/
#   4. scores: scoring/scores.json (dev), scores_train.json (dev), scores_test.json (hidden)
# The hardening checks (variants and shortcuts under redteam/hardening/) run
# only with HARDENING=1.
set -uo pipefail
cd /home/user
ST=/home/user/checkpoints/stages
mkdir -p "$ST"
HARDENING="${HARDENING:-0}"

stage () {
  local name="$1"; shift
  if [ -e "$ST/$name.done" ]; then echo "== skip $name (done)"; return 0; fi
  echo "== $name ($(date +%T))"
  if "$@"; then touch "$ST/$name.done"; else echo "!! STAGE FAILED: $name"; fi
}

nvidia-smi -L 2>/dev/null || true
python3 -c "import torch, os; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'cpus', os.cpu_count(), 'threads', torch.get_num_threads())"

if [ "$HARDENING" = "1" ]; then
  # tiny end-to-end check of every code path; abort the job early if it fails
  if [ ! -e "$ST/smoke.done" ]; then
    echo "== smoke ($(date +%T))"
    if bash redteam/hardening/smoke.sh; then touch "$ST/smoke.done"; else echo "!! SMOKE FAILED"; exit 1; fi
  fi
  stage diag_old python3 -m redteam.hardening.diag_old_metrics /home/user/redteam/hardening/results/diag_old_metrics.json
fi

if [ ! -e eval/test/hidden_test.npz ]; then
  stage hidden_test python3 -m eval.test.build_hidden_test
fi
stage data python3 -m data.gpn_sequences
for v in gpn_rs gpn_r gpn_s gpn_b; do
  stage "train_$v" python3 -m method.train_gpn --variant "$v"
done

bash scripts/evaluate.sh || echo "!! evaluate.sh failed"
bash scripts/evaluate_train.sh || echo "!! evaluate_train.sh failed"
bash scripts/evaluate_test.sh || echo "!! evaluate_test.sh failed"

if [ "$HARDENING" = "1" ]; then
  mkdir -p redteam/hardening/results
  cp scoring/scores_train.json redteam/hardening/results/reference_train.json 2>/dev/null || true
  cp scoring/scores_test.json redteam/hardening/results/reference_test.json 2>/dev/null || true
  bash redteam/hardening/run_all.sh
fi
echo "run.sh finished $(date +%T)"
