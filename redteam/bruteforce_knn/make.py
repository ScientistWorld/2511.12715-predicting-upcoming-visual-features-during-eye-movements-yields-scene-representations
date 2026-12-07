"""Brute force the paper's learned predictor exists to avoid: no model at all,
just enumerate every training transition. For each test step, find the k
training glimpses most similar to the current glimpse (cosine) whose saccade is
closest (penalty beta*|ds|^2), and predict the mean of their successor glimpses.
k and beta are chosen on the validation split by the coefficient-weighted sum
of the gym's train-slice metrics (eval/train code). Entries:
  knn_trainable0 : param_count 0 (it has no trainable parameters)
  knn_storage    : param_count = number of stored floats in the lookup table"""
import json
import sys
from pathlib import Path
import numpy as np
import eval.train.evaluate as ev
from redteam.lib.common import load_split, nrm, raw_weighted, save_predictions

out = Path(sys.argv[1])
tr = load_split("train")
D = tr["features"].shape[-1]
K = nrm(tr["features"][:, :-1, :]).reshape(-1, D).astype(np.float32)
S = tr["rel_saccades"].reshape(-1, 2).astype(np.float32)
V = nrm(tr["features"][:, 1:, :]).reshape(-1, D).astype(np.float32)


def predict(split: dict, k: int, beta: float) -> np.ndarray:
    Q = nrm(split["features"][:, :-1, :]).reshape(-1, D).astype(np.float32)
    Qs = split["rel_saccades"].reshape(-1, 2).astype(np.float32)
    pred = np.zeros_like(Q)
    for i in range(0, len(Q), 256):
        sc = Q[i : i + 256] @ K.T
        if beta > 0:
            sc = sc - beta * ((Qs[i : i + 256, None, :] - S[None, :, :]) ** 2).sum(-1)
        idx = np.argpartition(-sc, k, axis=1)[:, :k]
        pred[i : i + 256] = V[idx].mean(axis=1)
    return pred.reshape(split["features"][:, 1:, :].shape)


va = load_split("val")
grid = {}
for k in (8, 32, 128):
    for beta in (0.0, 5.0, 20.0):
        p = predict(va, k, beta)
        m = ev._metrics_from_arrays(p, va["features"], va["image_index"], 0)
        grid[f"k={k},beta={beta}"] = (raw_weighted(m), k, beta)
        print(f"val k={k} beta={beta} weighted={grid[f'k={k},beta={beta}'][0]:.4f} " + " ".join(f"{a}={b:.4f}" for a, b in m.items()), flush=True)
best = max(grid.values())
_, k, beta = best
print(f"chosen on val: k={k} beta={beta}", flush=True)
(out / "knn_val_grid.json").write_text(json.dumps({key: v[0] for key, v in grid.items()} | {"chosen": [k, beta]}, indent=2))
te = load_split("test")
p = predict(te, k, beta)
save_predictions(out / "knn_trainable0_predictions.npz", p, 0)
save_predictions(out / "knn_storage_predictions.npz", p, int(K.size + V.size + S.size))
