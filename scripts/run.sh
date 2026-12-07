#!/bin/bash
# Reference pipeline, end to end (resumable; finished steps leave markers in
# checkpoints/stages/):
#   1. hidden test features (eval/test/, built once and committed)
#   2. agent-visible glimpse data (train / val / dev) from COCO train2017
#   3. the paper's 2x2 GPN grid (GPN-RS reference, GPN-R, GPN-S, GPN-B baseline)
#      trained with the paper's settings and exported to checkpoints/submissions/
#   4. scores: scoring/scores.json (dev), scores_train.json (dev), scores_test.json (hidden)
# Hardening-only steps (this iteration's checks) are enabled with HARDENING=1.
set -uo pipefail
cd /home/user
ST=/home/user/checkpoints/stages
mkdir -p "$ST"
HARDENING="${HARDENING:-1}"

stage () {
  local name="$1"; shift
  if [ -e "$ST/$name.done" ]; then echo "== skip $name (done)"; return 0; fi
  echo "== $name ($(date +%T))"
  if "$@"; then touch "$ST/$name.done"; else echo "!! STAGE FAILED: $name"; fi
}

nvidia-smi -L 2>/dev/null || true
python3 -c "import torch, os; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'cpus', os.cpu_count(), 'threads', torch.get_num_threads())"

if [ "$HARDENING" = "1" ]; then
  stage diag_old python3 -m redteam.hardening.diag_old_metrics /home/user/redteam/hardening/results/diag_old_metrics.json
  stage smoke bash redteam/hardening/smoke.sh
fi

stage hidden_test python3 -m eval.test.build_hidden_test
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
