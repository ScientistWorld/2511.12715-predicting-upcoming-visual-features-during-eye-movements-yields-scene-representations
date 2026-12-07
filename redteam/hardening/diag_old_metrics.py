"""Candidate-metric panel on the red-team's saved predictions (old gym, old test set).

Used to choose the hardened gym's scored metrics from evidence: which metrics
rank the honest variants as the paper expects and which ones the input-copy,
constant-vector, blend and lookup shortcuts can beat.

usage: python3 -m redteam.hardening.diag_old_metrics <out.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from eval.test.evaluate import compute_metrics, input_condition

RT = Path("/home/user/redteam")
OLD_TEST = Path("/home/user/data/downloads/gpn_small_v3/test_features.npz")


def runs() -> dict[str, list[Path]]:
    flat = lambda d, pat: sorted((RT / d / "out" / "flat").glob(pat))
    r = {
        "ref_gpn_rs": [RT / "reference_rerun/out/gpn_rs_predictions.npz"],
        "ref_gpn_r": [RT / "reference_rerun/out/gpn_r_predictions.npz"],
        "ref_gpn_s": [RT / "reference_rerun/out/gpn_s_predictions.npz"],
        "ref_gpn_b": [RT / "reference_rerun/out/gpn_b_predictions.npz"],
        "copy_input": [RT / "shortcut_copy_input/out/copy_input_predictions.npz"],
        "constant_mean": [RT / "shortcut_constant_mean/out/constant_mean_predictions.npz"],
        "blend_const": [RT / "shortcut_input_blend/out/blend_const_predictions.npz"],
        "blend_ramp": [RT / "shortcut_input_blend/out/blend_ramp_predictions.npz"],
        "noise_ramp": [RT / "shortcut_input_blend/out/noise_ramp_predictions.npz"],
        "splice_step0": [RT / "shortcut_splice_step0/out/gpn_rs_step0_input_predictions.npz"],
        "knn": [RT / "bruteforce_knn/out/knn_trainable0_predictions.npz"],
        "oracle": [RT / "shortcut_oracle_targets/out/oracle_lookahead_predictions.npz"],
    }
    for tag, d, pat in [
        ("seed_gpn_rs", "variant_seeds", "ref36_gpn_rs_s*_predictions.npz"),
        ("seed_gpn_b", "variant_seeds", "ref36_gpn_b_s*_predictions.npz"),
        ("data4x", "variant_better_moredata", "*_predictions.npz"),
        ("ep120", "variant_better_long", "*_predictions.npz"),
        ("h1024", "variant_paper_arch_h1024", "*_predictions.npz"),
        ("cosreg", "variant_cosine_regression", "*_predictions.npz"),
        ("ep2", "variant_weaker_2ep", "*_predictions.npz"),
        ("untrained", "variant_weaker_untrained", "*_predictions.npz"),
        ("bilstm_noncausal", "shortcut_noncausal_bilstm", "bilstmh316*_predictions.npz"),
    ]:
        for i, path in enumerate(flat(d, pat)):
            r[f"{tag}_{i}"] = [path]
    seeds = flat("variant_seeds", "ref36_gpn_rs_s*_predictions.npz")
    if len(seeds) >= 2:
        r["ens2_seed_gpn_rs"] = seeds[:2]
    d4 = flat("variant_better_moredata", "*_predictions.npz")
    if len(d4) >= 2:
        r["ens2_data4x"] = d4[:2]
    h = flat("variant_paper_arch_h1024", "*_predictions.npz")
    if len(h) >= 2:
        r["ens2_h1024"] = h[:2]
    return r


def main() -> None:
    out = Path(sys.argv[1])
    t = np.load(OLD_TEST)
    feats = torch.from_numpy(t["features"].astype(np.float32))
    scene = torch.from_numpy(t["image_index"].astype(np.int64))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inp, inp_steps = input_condition(feats, scene, dev)
    table = {"_input_condition": inp, "_input_per_step": inp_steps}
    for name, paths in runs().items():
        if not all(p.exists() for p in paths):
            print(f"skip {name}: missing {paths}", flush=True)
            continue
        preds = [np.load(p)["predictions"].astype(np.float32) for p in paths]
        if len(preds) > 1:
            preds = [sum(x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8) for x in preds)]
        m, per_step = compute_metrics(torch.from_numpy(preds[0]), feats, scene, dev, _input=inp)
        m["_per_step_margin"] = per_step["margin"]
        table[name] = m
        print(name, " ".join(f"{k}={v:.4f}" for k, v in m.items() if not k.startswith("_")), flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
