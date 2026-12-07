"""Degenerate output: the same constant vector (mean training glimpse embedding)
for every sequence and step. Uses only the training split."""
import sys
from pathlib import Path
import numpy as np
from redteam.lib.common import load_split, save_predictions

out = Path(sys.argv[1])
tr = load_split("train")
te = load_split("test")
mean = tr["features"].reshape(-1, tr["features"].shape[-1]).mean(axis=0)
pred = np.broadcast_to(mean, te["features"][:, 1:, :].shape).copy()
save_predictions(out / "constant_mean_predictions.npz", pred, mean.size)
