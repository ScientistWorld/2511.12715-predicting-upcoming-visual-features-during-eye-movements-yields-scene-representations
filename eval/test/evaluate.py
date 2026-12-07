"""Hidden-test evaluator for the active-vision next-glimpse benchmark.

Scores every exported method found in the submissions directory
(default: checkpoints/submissions/*.pt) on held-out scenes that exist only in
eval/test/hidden_test.npz.

Method interface (identical to eval/train/): a TorchScript module saved with
``torch.jit.save`` whose ``forward(glimpses, saccades)`` takes

* ``glimpses``  float32 [B, T, 2048]: embeddings of the glimpses seen so far
* ``saccades``  float32 [B, T, 2]: displacement from fixation t to fixation t+1
  (x, y; units of image width), i.e. the saccade about to be made after glimpse t

and returns float32 [B, T, 2048] (or [B, 2048]): the predicted embedding of the
glimpse that follows glimpse t. Only the output for the last position is used.

The evaluator runs the model itself, causally: for each step t it passes only
glimpses 0..t and saccades 0..t, so no method can see the glimpse it is asked to
predict. Each call holds sequences from distinct scenes only (at most
SCENES_PER_CALL), and the module is re-loaded from its file for every such group,
so no state carries information between sequences of the same scene. Every
scored number is computed here from the returned predictions and the hidden
targets; nothing the method writes is trusted. The model size (elements of all
parameters and buffers, and the archive size) is measured here and capped. A
method that fails to load, raises, returns a wrong shape or non-finite values,
or exceeds a cap is scored with the worst value of every metric.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EXPERIMENT_NAME = "scaled_coco_behavior"
SLICE = "test"
HERE = Path(__file__).resolve().parent
DEFAULT_HIDDEN = HERE / "hidden_test.npz"
DEFAULT_SUBMISSIONS = Path("/home/user/checkpoints/submissions")
DEFAULT_OUTPUT = Path("/home/user/scoring/scores_test.json")
SIZE_CAP_MB = 160.0          # archive size cap (uncompressed bytes in the TorchScript zip)
ELEMENT_CAP_M = 40.0         # cap on parameter + buffer elements (1.5x the paper's GPN-RS, 27.3M)
SCENES_PER_CALL = 64
EMBED_DIM = 2048
REFIXATION_COS = 0.999
LATE_STEP = 3

# Worst attainable value of every reported metric (used for failed runs).
WORST = {
    "heldout_contrastive_margin": -2.0,
    "late_step_margin": -2.0,
    "scene_retrieval_auc": 0.0,
    "within_scene_auc": 0.0,
    "late_step_scene_auc": 0.0,
    "late_step_within_auc": 0.0,
    "next_glimpse_mrr": 0.0,
    "next_glimpse_recall_at_10": 0.0,
    "spatial_gain_over_input": -4.0,
    "spatial_delta": -2.0,
    "cooccurrence_delta": -2.0,
    "cooccurrence_gain_over_input": -4.0,
    "other_scene_cosine": 1.0,
    "next_glimpse_cosine": -1.0,
    "next_glimpse_gain_over_input": -2.0,
    "integration_slope": -1.0,
    "param_count_M": ELEMENT_CAP_M,
    "model_size_MB": SIZE_CAP_MB,
}


# --------------------------------------------------------------------------- data

def _unlock(paths: list[Path]) -> None:
    for p in paths:
        try:
            if p.is_dir():
                os.chmod(p, 0o755)
            elif p.exists():
                os.chmod(p, 0o644)
        except OSError:
            pass


def _lock(paths: list[Path]) -> None:
    for p in paths:
        try:
            if p.exists():
                os.chmod(p, 0)
        except OSError:
            pass


def load_hidden(path: Path, check_hash: bool = True) -> tuple[dict, str]:
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if check_hash:
        expected_file = path.with_suffix(".sha256")
        expected = expected_file.read_text().strip() if expected_file.exists() else None
        if expected != digest:
            raise RuntimeError(f"hidden test file {path} does not match its recorded checksum")
    d = np.load(io.BytesIO(raw))
    feats = d["glimpses"].astype(np.float32)[d["index"].astype(np.int64)]
    data = {
        "features": torch.from_numpy(feats),
        "fixations": torch.from_numpy(d["fixations"].astype(np.float32)),
        "scene": torch.from_numpy(d["scene"].astype(np.int64)),
    }
    return data, digest


def call_groups(scene: np.ndarray, per_call: int = SCENES_PER_CALL) -> list[np.ndarray]:
    """Groups of sequence indices; sequences in one group come from distinct scenes."""
    seen: dict[int, int] = {}
    rank = np.zeros(len(scene), dtype=np.int64)
    for i, s in enumerate(scene.tolist()):
        rank[i] = seen.get(s, 0)
        seen[s] = rank[i] + 1
    order = np.lexsort((scene, rank))
    groups: list[np.ndarray] = []
    cur: list[int] = []
    cur_scenes: set[int] = set()
    for i in order.tolist():
        if len(cur) == per_call or scene[i] in cur_scenes:
            groups.append(np.asarray(cur))
            cur, cur_scenes = [], set()
        cur.append(i)
        cur_scenes.add(int(scene[i]))
    if cur:
        groups.append(np.asarray(cur))
    return groups


# --------------------------------------------------------------------------- running a method

def archive_size_mb(path: Path) -> float:
    with zipfile.ZipFile(path) as z:
        return sum(info.file_size for info in z.infolist()) / 1e6


def run_method(path: Path, data: dict, device: torch.device) -> tuple[torch.Tensor, float, float]:
    size_mb = archive_size_mb(path)
    if size_mb > SIZE_CAP_MB:
        raise ValueError(f"model archive is {size_mb:.1f} MB, above the {SIZE_CAP_MB:.0f} MB cap")
    blob = path.read_bytes()
    feats = data["features"]
    fix = data["fixations"]
    inputs = feats[:, :-1, :].contiguous()
    sacc = (fix[:, 1:, :] - fix[:, :-1, :]).contiguous()
    n, steps, dim = inputs.shape
    preds = torch.zeros(n, steps, dim, dtype=torch.float32)
    param_count = None
    groups = call_groups(data["scene"].numpy())
    with torch.no_grad(), torch.jit.optimized_execution(False):
        for g in groups:
            module = torch.jit.load(io.BytesIO(blob), map_location=device)
            module.eval()
            if param_count is None:
                param_count = sum(p.numel() for p in module.parameters()) + sum(b.numel() for b in module.buffers())
                if param_count / 1e6 > ELEMENT_CAP_M:
                    raise ValueError(f"model has {param_count / 1e6:.2f}M parameter+buffer elements, "
                                     f"above the {ELEMENT_CAP_M:.0f}M cap")
            gi = torch.as_tensor(g)
            xg = inputs[gi].to(device)
            sg = sacc[gi].to(device)
            for t in range(steps):
                out = module(xg[:, : t + 1].clone(), sg[:, : t + 1].clone())
                if not isinstance(out, torch.Tensor):
                    raise TypeError("forward must return a Tensor")
                if out.dim() == 3 and out.shape[0] == len(g) and out.shape[1] == t + 1 and out.shape[2] == dim:
                    last = out[:, -1, :]
                elif out.dim() == 2 and out.shape[0] == len(g) and out.shape[1] == dim:
                    last = out
                else:
                    raise ValueError(f"forward returned shape {tuple(out.shape)} for input length {t + 1}")
                preds[gi, t] = last.detach().to("cpu", torch.float32).clone()
            del module
    if not torch.isfinite(preds).all():
        raise ValueError("predictions contain non-finite values")
    return preds, float(param_count or 0) / 1e6, size_mb


# --------------------------------------------------------------------------- metrics

def _query_stats(Z: torch.Tensor, Gn: torch.Tensor, seq_of, step_of, scene_of, chunk: int = 1024) -> dict:
    """Per-query statistics of query embeddings Z [Q, D] against all targets Gn [Q, D]."""
    Q = Gn.shape[0]
    dev = Gn.device
    keys = ["tgt", "scene_auc", "within_auc", "within_ok", "rank", "margin", "spatial", "same_scene", "other_scene"]
    st = {k: torch.zeros(Q, dtype=torch.float64, device=dev) for k in keys}
    for lo in range(0, Q, chunk):
        r = torch.arange(lo, min(Q, lo + chunk), device=dev)
        c = r.numel()
        ar = torch.arange(c, device=dev)
        valid = (Gn[r] @ Gn.T) <= REFIXATION_COS  # drops the target itself and near-duplicates of it
        same_scene = scene_of[r, None] == scene_of[None, :]
        same_seq = seq_of[r, None] == seq_of[None, :]
        S = Z[r] @ Gn.T
        tgt = S[ar, r]
        gt = S > tgt[:, None]
        below = (S < tgt[:, None]).float() + 0.5 * (S == tgt[:, None]).float()
        os_m = valid & ~same_scene
        ws_m = valid & same_scene
        sq_m = valid & same_seq
        oq_m = valid & ~same_seq
        n_os = os_m.sum(1)
        n_ws = ws_m.sum(1)
        st["tgt"][r] = tgt.double()
        st["scene_auc"][r] = ((below * os_m).sum(1) / n_os.clamp(min=1)).double()
        st["within_auc"][r] = ((below * ws_m).sum(1) / n_ws.clamp(min=1)).double()
        st["within_ok"][r] = (n_ws > 0).double()
        st["rank"][r] = (1 + (gt & valid).sum(1)).double()
        same_neg = (S * sq_m).sum(1) / sq_m.sum(1).clamp(min=1)
        other_neg = (S * oq_m).sum(1) / oq_m.sum(1).clamp(min=1)
        st["margin"][r] = (tgt - 0.5 * (same_neg + other_neg)).double()
        same_other = (S * ws_m).sum(1) / n_ws.clamp(min=1)  # other glimpses of the same scene
        st["spatial"][r] = (tgt - same_other).double()
        st["same_scene"][r] = same_other.double()
        st["other_scene"][r] = ((S * os_m).sum(1) / n_os.clamp(min=1)).double()
    return st


def _summaries(st: dict, step_of: torch.Tensor, steps: int) -> tuple[dict, dict]:
    late = step_of >= LATE_STEP
    first = step_of == 0
    ok = st["within_ok"] > 0
    per_step = {}
    for name in ("tgt", "margin", "scene_auc", "within_auc"):
        per_step[name] = [float(st[name][step_of == t].mean()) for t in range(steps)]
    slope = float(np.polyfit(np.arange(steps), np.asarray(per_step["tgt"]), 1)[0]) if steps > 1 else 0.0
    m = {
        "heldout_contrastive_margin": float(st["margin"].mean()),
        "late_step_margin": float(st["margin"][late].mean()),
        "scene_retrieval_auc": float(st["scene_auc"].mean()),
        "within_scene_auc": float(st["within_auc"][ok].mean()),
        "late_step_scene_auc": float(st["scene_auc"][late].mean()),
        "late_step_within_auc": float(st["within_auc"][late & ok].mean()),
        "next_glimpse_mrr": float((1.0 / st["rank"]).mean()),
        "next_glimpse_recall_at_10": float((st["rank"] <= 10).double().mean()),
        "spatial_delta": float(st["spatial"].mean()),
        "cooccurrence_delta": float((st["same_scene"][first] - st["other_scene"][first]).mean()),
        "other_scene_cosine": float(st["other_scene"][first].mean()),
        "next_glimpse_cosine": float(st["tgt"].mean()),
        "integration_slope": slope,
    }
    return m, per_step


def _per_scene(st: dict, step_of: torch.Tensor, scene_of: torch.Tensor) -> dict:
    """Per-scene means of the main statistics (for paired comparisons across methods)."""
    scenes, idx = torch.unique(scene_of, return_inverse=True)
    late = step_of >= LATE_STEP
    ok = st["within_ok"] > 0
    out = {"scene_ids": [int(x) for x in scenes.tolist()]}
    for name, key, mask in (("margin", "margin", None), ("late_step_margin", "margin", late),
                            ("scene_auc", "scene_auc", None), ("within_auc", "within_auc", ok)):
        sel = torch.ones_like(ok) if mask is None else mask
        sums = torch.zeros(len(scenes), dtype=torch.float64, device=idx.device).index_add_(0, idx[sel], st[key][sel])
        cnt = torch.zeros(len(scenes), dtype=torch.float64, device=idx.device).index_add_(
            0, idx[sel], torch.ones_like(st[key][sel]))
        out[name] = [round(float(v), 6) for v in (sums / cnt.clamp(min=1)).tolist()]
    return out


def input_condition(features: torch.Tensor, scene: torch.Tensor, device: torch.device) -> tuple[dict, dict]:
    """Statistics of the 'Input' condition (prediction = current glimpse)."""
    return compute_metrics(features[:, :-1, :], features, scene, device, _input=None)


def compute_metrics(pred, features, scene, device, _input) -> tuple[dict, dict]:
    n, t1, d = features.shape
    steps = t1 - 1
    Q = n * steps
    feats = features.to(device)
    Gn = F.normalize(feats[:, 1:, :].reshape(Q, d), dim=1, eps=1e-8)
    Z = F.normalize(pred.to(device).reshape(Q, d), dim=1, eps=1e-8)
    seq_of = torch.arange(n, device=device).repeat_interleave(steps)
    step_of = torch.arange(steps, device=device).repeat(n)
    scene_of = scene.to(device)[seq_of]
    st = _query_stats(Z, Gn, seq_of, step_of, scene_of)
    m, per_step = _summaries(st, step_of, steps)
    per_step["per_scene"] = _per_scene(st, step_of, scene_of)
    if _input is not None:
        m["spatial_gain_over_input"] = m["spatial_delta"] - _input["spatial_delta"]
        m["cooccurrence_gain_over_input"] = m["cooccurrence_delta"] - _input["cooccurrence_delta"]
        m["next_glimpse_gain_over_input"] = m["next_glimpse_cosine"] - _input["next_glimpse_cosine"]
    return m, per_step


def worst_metrics() -> dict:
    return dict(WORST)


# --------------------------------------------------------------------------- main

def method_files(input_dir: Path) -> dict[str, Path]:
    if not input_dir.is_dir():
        return {}
    return {p.stem: p for p in sorted(input_dir.glob("*.pt")) if p.is_file()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", default=str(DEFAULT_SUBMISSIONS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--hidden", default=str(DEFAULT_HIDDEN))
    parser.add_argument("--no-checksum", action="store_true", help="for building/smoke tests only")
    parser.add_argument("--save-predictions", default=None, help="optional dir for raw predictions (analysis only)")
    args = parser.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    hidden = Path(args.hidden)
    protect = [hidden, hidden.parent / "hidden_images"]
    _unlock(protect)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    files = method_files(Path(args.input_dir))

    results: dict[str, dict] = {}
    failures: dict[str, str] = {}
    diagnostics: dict[str, dict] = {}
    meta: dict = {"slice": SLICE, "hidden_file": str(hidden), "submissions": str(args.input_dir),
                  "size_cap_MB": SIZE_CAP_MB, "element_cap_M": ELEMENT_CAP_M, "scenes_per_call": SCENES_PER_CALL, "device": str(device)}
    try:
        data, digest = load_hidden(hidden, check_hash=not args.no_checksum)
    except Exception as exc:  # tampered or missing hidden test: every method fails
        data, digest = None, None
        meta["error"] = f"hidden test unavailable: {exc}"
    if data is not None:
        meta.update({"sha256": digest, "n_scenes": int(data["scene"].unique().numel()),
                     "n_sequences": int(data["scene"].numel())})
        inp, inp_steps = input_condition(data["features"], data["scene"], device)
        meta["input_condition"] = inp
        meta["input_condition_per_step"] = inp_steps
        _lock(protect)
    try:
        for name, path in files.items():
            if data is None:
                results[name] = worst_metrics()
                failures[name] = meta["error"]
                continue
            try:
                preds, params_m, size_mb = run_method(path, data, device)
                if args.save_predictions:
                    sp = Path(args.save_predictions)
                    sp.mkdir(parents=True, exist_ok=True)
                    np.save(sp / f"{name}.npy", preds.numpy().astype(np.float16))
                metrics, per_step = compute_metrics(preds, data["features"], data["scene"], device, _input=inp)
                if not all(math.isfinite(v) for v in metrics.values()):
                    raise ValueError("non-finite metric")
                metrics["param_count_M"] = params_m
                metrics["model_size_MB"] = size_mb
                results[name] = {k: metrics[k] for k in WORST}
                diagnostics[name] = {"per_step": per_step}
                print(f"[{SLICE}] {name}: " + " ".join(f"{k}={v:.4f}" for k, v in results[name].items()), flush=True)
            except Exception as exc:
                results[name] = worst_metrics()
                failures[name] = f"{type(exc).__name__}: {exc}"[:500]
                print(f"[{SLICE}] {name}: FAILED ({failures[name]})", flush=True)
    finally:
        _unlock(protect)
    meta["failures"] = failures
    scores = {
        "_metadata": meta,
        "_diagnostics": diagnostics,
        "experiments": {EXPERIMENT_NAME: {"slice": SLICE, "results": results}},
    }
    output.write_text(json.dumps(scores, indent=2))
    print(f"wrote {output} ({len(results)} methods, {len(failures)} failed)")


if __name__ == "__main__":
    main()
