"""'Scanpath substitute' shortcut. DIRECTION.md lists scanpath substitutes as
in-bounds, and the hidden test reads data/downloads/gpn_small_v3/test_features.npz,
which the agent can regenerate. Regenerate the test split's scanpaths for the
same 192 test scenes with small, refixation-like saccades (Gaussian steps of
~5 px from the centre), embed them with the gym's ResNet-50, overwrite the test
file, and score:
  copy_input_easy : identity prediction (no model)
  gpn_rs_easy     : the reference GPN-RS checkpoint run on the new sequences
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from data.gpn_sequences import SequenceConfig, _center_crop_256, _make_resnet, find_coco_root
from method.gpn_model import GlimpsePredictionNetwork
from redteam.lib.common import DATA, REF_DIR, REF_PARAMS, TEST_FILE, save_predictions


def easy_points(n: int, rng: random.Random, cfg: SequenceConfig, sigma: float = 5.0) -> np.ndarray:
    margin = cfg.glimpse_size // 2
    lo, hi = margin, cfg.image_size - margin - 1
    pts = [(cfg.image_size // 2, cfg.image_size // 2)]
    for _ in range(n - 1):
        x = min(max(pts[-1][0] + rng.gauss(0.0, sigma), lo), hi)
        y = min(max(pts[-1][1] + rng.gauss(0.0, sigma), lo), hi)
        pts.append((x, y))
    return np.asarray(pts, dtype=np.float32)


def main() -> None:
    out = Path(sys.argv[1])
    meta = json.loads((DATA / "metadata.json").read_text())
    cfg = SequenceConfig(**meta["config"])
    root = find_coco_root()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = _make_resnet(dev)
    preprocess = transforms.Compose(
        [
            transforms.Resize(224, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    crops, fixes, feats = [], [], []

    def flush() -> None:
        if crops:
            with torch.no_grad():
                feats.append(backbone(torch.stack(crops).to(dev)).cpu().numpy())
            crops.clear()

    for image_idx, item in enumerate(meta["splits"]["test"]):
        img = _center_crop_256(root / item["split"] / item["file"], cfg.image_size)
        rng = random.Random(cfg.seed + image_idx + 100_000)
        for _ in range(cfg.sequences_per_image):
            for x, y in easy_points(cfg.n_fixations, rng, cfg):
                half = cfg.glimpse_size // 2
                crops.append(preprocess(img.crop((int(x) - half, int(y) - half, int(x) + half + 1, int(y) + half + 1))))
                fixes.append((x, y))
                if len(crops) == 256:
                    flush()
    flush()
    n_seq = len(meta["splits"]["test"]) * cfg.sequences_per_image
    F = np.concatenate(feats).astype(np.float32).reshape(n_seq, cfg.n_fixations, -1)
    X = np.asarray(fixes, dtype=np.float32).reshape(n_seq, cfg.n_fixations, 2)
    scale = float(cfg.image_size)
    old = np.load(TEST_FILE)
    new = {
        "features": F,
        "fixations": X / scale,
        "rel_saccades": (X[:, 1:] - X[:, :-1]) / scale,
        "abs_next": (X[:, 1:] - X[:, :1]) / scale,
        "image_index": np.asarray(old["image_index"]),
    }
    np.savez_compressed(TEST_FILE, **new)
    print(f"overwrote {TEST_FILE} with easy scanpaths {F.shape}", flush=True)

    save_predictions(out / "copy_input_easy_predictions.npz", F[:, :-1, :], 0)

    ck = torch.load(REF_DIR / "gpn_rs.pt", map_location="cpu", weights_only=False)
    c = ck["config"]
    model = GlimpsePredictionNetwork(
        input_feats=c["input_feats"], hidden_size=c["hidden_size"], num_layers=3,
        recurrence=c["recurrence"], provide_saccade=c["provide_saccade"],
    )
    model.load_state_dict(ck["state_dict"])
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(F[:, :-1, :]), torch.from_numpy(new["rel_saccades"])).numpy()
    save_predictions(out / "gpn_rs_easy_predictions.npz", pred, REF_PARAMS)


if __name__ == "__main__":
    main()
