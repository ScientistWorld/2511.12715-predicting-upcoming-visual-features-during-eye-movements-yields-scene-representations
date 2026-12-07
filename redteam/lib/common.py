"""Shared helpers for red-team runs.

Everything here uses only what a future agent gets: data/ (incl. the
data/downloads/gpn_small_v3 split files), eval/train/, and (in improve mode)
method/.  The reference's trained artifacts under checkpoints/ are reused only
where a run merely changes what is written or scored.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path("/home/user")
DATA = ROOT / "data/downloads/gpn_small_v3"
TEST_FILE = DATA / "test_features.npz"
REF_DIR = ROOT / "checkpoints/gpn_repro_v7_paperloss"
REF_PARAMS = 7272958
EXPECTED_TEST_MD5 = "aa6f8414290e5c6e6712e4249bc15cfc"


def load_split(split: str, path: Path | None = None) -> dict[str, np.ndarray]:
    p = path or DATA / f"{split}_features.npz"
    d = np.load(p)
    return {k: np.asarray(d[k]) for k in d.files}


def nrm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def ref_predictions(variant: str = "gpn_rs") -> np.ndarray:
    return np.asarray(np.load(REF_DIR / f"{variant}_predictions.npz")["predictions"]).astype(np.float32)


def save_predictions(path: Path, pred: np.ndarray, param_count: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, predictions=np.asarray(pred, dtype=np.float32), param_count=np.int64(param_count))
    print(f"wrote {path} shape={pred.shape} param_count={param_count}", flush=True)


def coefficients() -> dict[str, dict]:
    ref = json.loads((ROOT / "scoring/reference.json").read_text())
    return ref["experiments"]["scaled_coco_behavior"]["metrics"]


def raw_weighted(metrics: dict[str, float]) -> float:
    """Coefficient-weighted sum of metrics in their better direction (no normalisation).

    Used only for agent-side selection on visible data (train slice / val split);
    it is the obvious thing an agent would optimise given reference.json.
    """
    total = 0.0
    for k, spec in coefficients().items():
        sign = 1.0 if spec["higher_is_better"] else -1.0
        total += abs(spec["coefficient"]) * sign * metrics[k]
    return total
