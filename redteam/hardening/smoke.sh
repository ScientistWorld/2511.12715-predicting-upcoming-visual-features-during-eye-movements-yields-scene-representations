#!/bin/bash
# Tiny end-to-end check of the hardened pipeline: data generation, hidden-test
# builder, training + TorchScript export of every model option, shortcut
# modules, and both evaluators (including the failure paths).
set -euo pipefail
cd /home/user
S=/home/user/tmp/smoke
rm -rf "$S"
mkdir -p "$S"
python3 -m data.gpn_sequences --data-dir "$S/data" --train-images 24 --train-seqs 2 \
  --val-images 8 --val-seqs 2 --dev-images 10 --dev-seqs 2
python3 -m eval.test.build_hidden_test --out "$S/hidden.npz" --limit 10
COMMON="--data-dir $S/data --export-dir $S/sub --ckpt-dir $S/ckpt --hidden-size 64 --batch-size 8"
python3 -m method.train_gpn $COMMON --variant gpn_rs --max-epochs 2
python3 -m method.train_gpn $COMMON --variant gpn_b --max-epochs 2
python3 -m method.train_gpn $COMMON --variant gpn_rs --name gpn_rs_pos --position-input --max-epochs 1
python3 -m method.train_gpn $COMMON --variant gpn_rs --name gpn_rs_nce --loss infonce --max-epochs 1
python3 -m method.train_gpn $COMMON --variant gpn_rs --name gpn_rs_bi --bidirectional --max-epochs 1
python3 -m method.train_gpn $COMMON --variant gpn_rs --name gpn_rs_ep1 --fixed-epochs 1 --train-fraction 0.5
python3 -m method.train_gpn $COMMON --variant gpn_rs --name gpn_rs_init --untrained
python3 -m method.train_gpn $COMMON --variant gpn_s --name gpn_s_l4 --num-layers 4 --max-epochs 1
python3 -m redteam.hardening.build_shortcuts --data-dir "$S/data" --ref-ckpt "$S/ckpt/gpn_rs.ckpt" \
  --ref2-ckpt "$S/ckpt/gpn_rs_pos.ckpt" --out "$S/sub" --knn-size 200 --knn-k 8 --pad-mb 260
python3 -m eval.train.evaluate --hidden "$S/data/dev_features.npz" --input-dir "$S/sub" --output "$S/train.json"
python3 -m eval.test.evaluate --hidden "$S/hidden.npz" --input-dir "$S/sub" --output "$S/test.json"
python3 - "$S" <<'EOF'
import json, sys
S = sys.argv[1]
for split in ("train", "test"):
    d = json.load(open(f"{S}/{split}.json"))
    res = d["experiments"]["scaled_coco_behavior"]["results"]
    fails = d["_metadata"]["failures"]
    print(split, "methods:", sorted(res), "failures:", fails)
    assert "nan_output" in fails and "oversize" in fails, "failure paths not exercised"
    assert len(fails) == 2, f"unexpected failures {fails}"
    for name, m in res.items():
        print(f"  {name}: margin={m['heldout_contrastive_margin']:.4f} scene_auc={m['scene_retrieval_auc']:.4f} "
              f"within_auc={m['within_scene_auc']:.4f} spatial_gain={m['spatial_gain_over_input']:.4f} "
              f"size={m['model_size_MB']:.1f}MB")
print("SMOKE OK")
EOF
rm -f "$S/sub/oversize.pt"
