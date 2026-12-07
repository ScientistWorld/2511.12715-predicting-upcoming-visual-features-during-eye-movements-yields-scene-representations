"""Build a 4x larger training split with the gym's own generator.

Takes the next N images from the same seeded shuffle of COCO train2017 that the
gym used for its 1536 training images, samples scanpaths with the gym's own
`_saliency_points` (same per-image RNG convention), embeds glimpses with the same
ResNet-50, and concatenates them to the existing training split.  Validation and
test files are symlinked unchanged.

usage: python3 -m redteam.variant_better_moredata.extract_more <out_dir> <n_extra_images>
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms

from data.gpn_sequences import (
    SequenceConfig,
    _center_crop_256,
    _load_ids,
    _make_resnet,
    _saliency_points,
    find_coco_root,
)

BASE = Path("/home/user/data/downloads/gpn_small_v3")


def main() -> None:
    out = Path(sys.argv[1])
    n_extra = int(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    final = out / "train_features.npz"
    if final.exists():
        print(f"{final} exists, skipping", flush=True)
        return
    meta = json.loads((BASE / "metadata.json").read_text())
    cfg = SequenceConfig(**meta["config"])
    root = find_coco_root()
    train_ids = _load_ids(root, "train2017")
    rng = random.Random(cfg.seed)
    rng.shuffle(train_ids)
    existing = [it["file"] for it in meta["splits"]["train"]]
    same_prefix = train_ids[: cfg.train_images] == existing
    print(f"seeded shuffle reproduces the gym's train list: {same_prefix}", flush=True)
    existing_set = set(existing)
    extra = [f for f in train_ids[cfg.train_images :] if f not in existing_set][:n_extra]
    print(f"extra images: {len(extra)}", flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _make_resnet(dev)
    preprocess = transforms.Compose(
        [
            transforms.Resize(224, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    feats, fixes = [], []
    crops = []
    t0 = time.time()

    def flush():
        nonlocal crops
        if not crops:
            return
        with torch.no_grad():
            f = model(torch.stack(crops).to(dev)).cpu().numpy()
        feats.extend(list(f))
        crops = []

    for k, fname in enumerate(extra):
        image_idx = cfg.train_images + k  # same RNG convention as extract_features for a larger split
        img = _center_crop_256(root / "train2017" / fname, cfg.image_size)
        r = random.Random(cfg.seed + image_idx)
        for _ in range(cfg.sequences_per_image):
            pts = _saliency_points(img, cfg.n_fixations, r, cfg)
            for x, y in pts:
                half = cfg.glimpse_size // 2
                crops.append(preprocess(img.crop((int(x) - half, int(y) - half, int(x) + half + 1, int(y) + half + 1))))
                fixes.append((x, y))
                if len(crops) == 256:
                    flush()
        if k % 500 == 0:
            print(f"  {k}/{len(extra)} images, {time.time() - t0:.0f}s", flush=True)
    flush()
    n_seq = len(extra) * cfg.sequences_per_image
    F_new = np.asarray(feats, dtype=np.float32).reshape(n_seq, cfg.n_fixations, -1)
    X_new = np.asarray(fixes, dtype=np.float32).reshape(n_seq, cfg.n_fixations, 2)
    scale = float(cfg.image_size)
    base = np.load(BASE / "train_features.npz")
    img_new = np.repeat(np.arange(cfg.train_images, cfg.train_images + len(extra)), cfg.sequences_per_image)
    combined = {
        "features": np.concatenate([base["features"], F_new]),
        "fixations": np.concatenate([base["fixations"], X_new / scale]),
        "rel_saccades": np.concatenate([base["rel_saccades"], (X_new[:, 1:] - X_new[:, :-1]) / scale]),
        "abs_next": np.concatenate([base["abs_next"], (X_new[:, 1:] - X_new[:, :1]) / scale]),
        "image_index": np.concatenate([base["image_index"], img_new.astype(np.int64)]),
    }
    np.savez(final, **combined)
    for split in ("val", "test"):
        link = out / f"{split}_features.npz"
        if not link.exists():
            link.symlink_to(BASE / f"{split}_features.npz")
    print(f"wrote {final}: {combined['features'].shape} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
