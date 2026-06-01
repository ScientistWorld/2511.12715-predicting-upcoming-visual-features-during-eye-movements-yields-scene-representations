from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


EXPERIMENT_NAME = "scaled_coco_behavior"
SPLIT_SEED = 251112715
SLICE = "test"
DEFAULT_TARGETS = "/home/user/data/downloads/gpn_small_v3/test_features.npz"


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


def _slice_indices(image_index: np.ndarray) -> np.ndarray:
    groups = np.unique(image_index)
    rng = np.random.default_rng(SPLIT_SEED)
    shuffled = groups[rng.permutation(len(groups))]

    target = len(image_index) / 2.0
    train_groups = []
    selected_count = 0
    for group in shuffled:
        group_count = int(np.count_nonzero(image_index == group))
        if train_groups and selected_count + group_count > target:
            break
        train_groups.append(group)
        selected_count += group_count

    if not train_groups:
        train_groups = [shuffled[0]]

    train_mask = np.isin(image_index, np.asarray(train_groups))
    return np.flatnonzero(~train_mask)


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


def _method_name(path: Path, root: Path) -> str:
    stem = path.name.replace("_predictions.npz", "")
    if path.parent.resolve() == root.resolve():
        return stem
    rel = path.relative_to(root).with_suffix("")
    return str(rel).replace("_predictions", "")


def _prediction_files(input_dir: Path) -> dict[str, Path]:
    if input_dir.is_file():
        return {input_dir.name.replace("_predictions.npz", ""): input_dir}

    direct = sorted(input_dir.glob("*_predictions.npz"))
    paths = direct if direct else sorted(input_dir.glob("**/*_predictions.npz"))
    files: dict[str, Path] = {}
    for path in paths:
        name = _method_name(path, input_dir)
        if name in files:
            raise ValueError(f"Duplicate method key {name!r} for {files[name]} and {path}")
        files[name] = path
    return files


def _train_methods(path: Path) -> tuple[list[str], str | None]:
    if not path.exists():
        return [], None

    data = json.loads(path.read_text())
    input_dir = data.get("_metadata", {}).get("input_dir")
    experiments = data.get("experiments", data)
    exp = experiments.get(EXPERIMENT_NAME, {})
    results = exp.get("results", exp)
    return [name for name in results if not name.startswith("_")], input_dir


def _load_targets(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return np.asarray(data["features"]), np.asarray(data["image_index"])


def _load_predictions(path: Path, expected_shape: tuple[int, ...]) -> tuple[np.ndarray, int]:
    data = np.load(path)
    if "predictions" not in data:
        raise KeyError(f"{path} is missing required 'predictions' array")
    pred = np.asarray(data["predictions"])
    if pred.shape != expected_shape:
        raise ValueError(f"{path} predictions shape {pred.shape} does not match expected {expected_shape}")
    if not np.isfinite(pred).all():
        raise ValueError(f"{path} contains non-finite predictions")
    if "param_count" not in data:
        raise KeyError(f"{path} is missing required 'param_count' scalar")
    return pred, int(np.asarray(data["param_count"]).item())


def evaluate_prediction_file(path: Path, target_features: np.ndarray, image_index: np.ndarray) -> dict[str, float]:
    pred, param_count = _load_predictions(path, target_features[:, 1:, :].shape)
    idx = _slice_indices(image_index)
    if len(idx) < 2:
        raise ValueError(f"{path} has too few {SLICE} examples after splitting")
    return _metrics_from_arrays(
        pred[idx],
        target_features[idx],
        image_index[idx],
        param_count,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir")
    parser.add_argument("--output", default="/home/user/scoring/scores_test.json")
    parser.add_argument("--match-train", default="/home/user/scoring/scores_train.json")
    parser.add_argument("--targets", default=DEFAULT_TARGETS)
    args = parser.parse_args()

    train_methods, train_input_dir = _train_methods(Path(args.match_train))
    input_dir = Path(args.input_dir or train_input_dir or "/home/user/checkpoints")
    target_features, image_index = _load_targets(Path(args.targets))
    pred_files = _prediction_files(input_dir)
    if not pred_files:
        raise FileNotFoundError(f"No *_predictions.npz files found in {input_dir}")

    if train_methods:
        missing = sorted(set(train_methods) - set(pred_files))
        if missing:
            raise FileNotFoundError(
                f"Missing prediction files for train-scored methods in {input_dir}: {', '.join(missing)}"
            )
        names = train_methods
    else:
        names = sorted(pred_files)

    results = {
        name: evaluate_prediction_file(pred_files[name], target_features, image_index)
        for name in names
    }
    scores = {
        "_metadata": {
            "slice": SLICE,
            "input_dir": str(input_dir),
            "targets": str(Path(args.targets)),
            "matched_train_scores": str(Path(args.match_train)),
            "split_seed": SPLIT_SEED,
            "split_style": "image-index grouped deterministic complement half split",
        },
        "experiments": {
            EXPERIMENT_NAME: {
                "slice": SLICE,
                "results": results,
            }
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
