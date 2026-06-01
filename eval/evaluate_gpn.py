from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _mean_next_cos(pred: np.ndarray, feats: np.ndarray) -> float:
    return float((_norm(pred) * _norm(feats[:, 1:, :])).sum(axis=-1).mean())


def _cooccurrence_delta_for_repr(repr0: np.ndarray, feats: np.ndarray, image_index: np.ndarray) -> float:
    p0 = _norm(repr0)
    f = _norm(feats[:, 1:, :])
    flat_f = f.reshape(-1, f.shape[-1])
    flat_img = np.repeat(image_index, f.shape[1])
    vals = []
    for i in range(p0.shape[0]):
        sims = flat_f @ p0[i]
        same = flat_img == image_index[i]
        other = ~same
        vals.append(float(sims[same].mean() - sims[other].mean()))
    return float(np.mean(vals))


def _cooccurrence_delta(pred: np.ndarray, feats: np.ndarray, image_index: np.ndarray) -> float:
    return _cooccurrence_delta_for_repr(pred[:, 0, :], feats, image_index)


def _spatial_delta_for_repr(repr_seq: np.ndarray, feats: np.ndarray) -> float:
    p = _norm(repr_seq)
    targets = _norm(feats[:, 1:, :])
    next_sim = (p * targets).sum(axis=-1)
    vals = []
    for t in range(p.shape[1]):
        same_scene_other = []
        for j in range(targets.shape[1]):
            if j != t:
                same_scene_other.append((p[:, t, :] * targets[:, j, :]).sum(axis=-1))
        if same_scene_other:
            other = np.stack(same_scene_other, axis=1).mean(axis=1)
            vals.append(next_sim[:, t] - other)
    return float(np.concatenate(vals).mean())


def _spatial_delta(pred: np.ndarray, feats: np.ndarray) -> float:
    return _spatial_delta_for_repr(pred, feats)


def _identity_metrics(feats: np.ndarray, image_index: np.ndarray) -> dict[str, float]:
    pred = feats[:, :-1, :]
    return _metrics_from_arrays(pred, feats, image_index, param_count=0)


def _metrics_from_arrays(pred: np.ndarray, feats: np.ndarray, image_index: np.ndarray, param_count: int) -> dict[str, float]:
    next_cos_by_t = (_norm(pred) * _norm(feats[:, 1:, :])).sum(axis=-1).mean(axis=0)
    slope = float(np.polyfit(np.arange(len(next_cos_by_t)), next_cos_by_t, 1)[0]) if len(next_cos_by_t) > 1 else 0.0
    current = feats[:, :-1, :]
    input_next_cos = _mean_next_cos(current, feats)
    input_cooccurrence = _cooccurrence_delta_for_repr(feats[:, 0, :], feats, image_index)
    input_spatial = _spatial_delta_for_repr(current, feats)
    next_cos = _mean_next_cos(pred, feats)
    cooccurrence = _cooccurrence_delta(pred, feats, image_index)
    spatial = _spatial_delta(pred, feats)
    return {
        "next_glimpse_cosine": next_cos,
        "cooccurrence_delta": cooccurrence,
        "spatial_delta": spatial,
        "next_glimpse_gain_over_input": next_cos - input_next_cos,
        "cooccurrence_gain_over_input": cooccurrence - input_cooccurrence,
        "spatial_gain_over_input": spatial - input_spatial,
        "integration_slope": slope,
        "param_count_M": float(param_count) / 1_000_000.0,
    }


def evaluate_prediction_file(path: Path) -> tuple[str, dict[str, float]]:
    data = np.load(path)
    name = path.name.replace("_predictions.npz", "")
    metrics = _metrics_from_arrays(
        data["predictions"],
        data["features"],
        data["image_index"],
        int(np.asarray(data["param_count"]).item()),
    )
    return name, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default="/home/user/checkpoints/gpn_repro")
    parser.add_argument("--output", default="/home/user/scoring/scores.json")
    args = parser.parse_args()
    input_dir = Path(args.input_dir)
    results = {}
    identity_written = False
    for pred_path in sorted(input_dir.glob("*_predictions.npz")):
        name, metrics = evaluate_prediction_file(pred_path)
        results[name] = metrics
        if not identity_written:
            data = np.load(pred_path)
            results["input_identity"] = _identity_metrics(data["features"], data["image_index"])
            identity_written = True
    if not results:
        raise FileNotFoundError(f"No *_predictions.npz files found in {input_dir}")
    scores = {
        "experiments": {
            "scaled_coco_behavior": {
                "results": results,
            }
        }
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
