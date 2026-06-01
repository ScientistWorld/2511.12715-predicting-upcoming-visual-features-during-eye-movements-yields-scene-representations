from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import resnet50


@dataclass(frozen=True)
class SequenceConfig:
    image_size: int = 256
    glimpse_size: int = 91
    n_fixations: int = 7
    sequences_per_image: int = 2
    train_images: int = 768
    val_images: int = 128
    test_images: int = 128
    seed: int = 12715


def find_coco_root() -> Path:
    candidates = [
        Path("/home/user/data/downloads/coco"),
        Path(os.environ.get("COCO_ROOT", "")),
    ]
    for root in candidates:
        if root and (root / "train2017").exists() and (root / "val2017").exists():
            return root
    raise FileNotFoundError(
        "COCO 2017 not found. Run scripts/download.sh or place COCO at data/downloads/coco."
    )


def _load_ids(root: Path, split: str) -> list[str]:
    image_dir = root / split
    return sorted(p.name for p in image_dir.glob("*.jpg"))


def _center_crop_256(path: Path, image_size: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = image_size / min(w, h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - image_size) // 2
    top = (new_h - image_size) // 2
    return img.crop((left, top, left + image_size, top + image_size))


def _saliency_points(img: Image.Image, n: int, rng: random.Random, cfg: SequenceConfig) -> np.ndarray:
    """Approximate human-like scanpaths with center-biased local saliency sampling.

    The paper used DeepGaze3. The public code's raw DeepGaze fixation HDF5 is not
    directly downloadable, so this generator preserves the same scanpath protocol
    with a deterministic center-biased saliency substitute. Subsequent fixations
    are sampled from local saliency around the current fixation so that the
    supplied saccade vector carries spatial information, as in the paper's active
    vision setting.
    """
    arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    gy, gx = np.gradient(arr)
    sal = np.sqrt(gx * gx + gy * gy)
    yy, xx = np.mgrid[0 : cfg.image_size, 0 : cfg.image_size]
    sigma = cfg.image_size * 0.28
    center = np.exp(-((xx - cfg.image_size / 2) ** 2 + (yy - cfg.image_size / 2) ** 2) / (2 * sigma**2))
    prob = 0.25 * center + 0.75 * (sal * center)
    margin = cfg.glimpse_size // 2
    prob[:margin, :] = 0
    prob[-margin:, :] = 0
    prob[:, :margin] = 0
    prob[:, -margin:] = 0
    pts = [(cfg.image_size // 2, cfg.image_size // 2)]
    step_sigma = cfg.image_size * 0.24
    novelty_sigma = cfg.glimpse_size * 0.75
    close_sigma = cfg.glimpse_size * 0.45
    for _ in range(n - 1):
        prev_x, prev_y = pts[-1]
        dist2 = (xx - prev_x) ** 2 + (yy - prev_y) ** 2
        local = np.exp(-dist2 / (2 * step_sigma**2))
        not_too_close = 1.0 - np.exp(-dist2 / (2 * close_sigma**2))
        visited = np.zeros_like(prob)
        if pts:
            for vx, vy in pts:
                visited += np.exp(-((xx - vx) ** 2 + (yy - vy) ** 2) / (2 * novelty_sigma**2))
        novelty = 1.0 / (1.0 + visited)
        step_prob = prob * (0.20 + 0.80 * local) * novelty * not_too_close
        flat = step_prob.reshape(-1)
        if flat.sum() <= 0:
            flat = prob.reshape(-1).copy()
        flat = flat / flat.sum()
        idx = rng.choices(range(flat.size), weights=flat.tolist(), k=1)[0]
        y, x = divmod(idx, cfg.image_size)
        pts.append((x, y))
    return np.asarray(pts, dtype=np.float32)


def build_metadata(output_dir: Path, cfg: SequenceConfig) -> None:
    root = find_coco_root()
    output_dir.mkdir(parents=True, exist_ok=True)
    train_ids = _load_ids(root, "train2017")
    val_ids = _load_ids(root, "val2017")
    rng = random.Random(cfg.seed)
    rng.shuffle(train_ids)
    rng.shuffle(val_ids)
    meta = {
        "coco_root": str(root),
        "config": cfg.__dict__,
        "splits": {
            "train": [{"split": "train2017", "file": f} for f in train_ids[: cfg.train_images]],
            "val": [{"split": "val2017", "file": f} for f in val_ids[: cfg.val_images]],
            "test": [{"split": "val2017", "file": f} for f in val_ids[cfg.val_images : cfg.val_images + cfg.test_images]],
        },
    }
    (output_dir / "metadata.json").write_text(json.dumps(meta, indent=2))


def _make_resnet(device: torch.device) -> torch.nn.Module:
    weights_path = Path("/home/user/data/downloads/resnet50-11ad3fa6.pth")
    model = resnet50(weights=None)
    if weights_path.exists():
        state = torch.load(weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
    else:
        raise FileNotFoundError(
            "Missing data/downloads/resnet50-11ad3fa6.pth. Run scripts/download.sh before submitting jobs."
        )
    model.fc = torch.nn.Identity()
    model.to(device).eval()
    return model


@torch.no_grad()
def extract_features(output_dir: Path, batch_size: int = 128, device: str | None = None) -> None:
    meta_path = output_dir / "metadata.json"
    if not meta_path.exists():
        build_metadata(output_dir, SequenceConfig())
    meta = json.loads(meta_path.read_text())
    cfg = SequenceConfig(**meta["config"])
    root = Path(meta["coco_root"])
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = _make_resnet(dev)
    preprocess = transforms.Compose(
        [
            transforms.Resize(224, antialias=True),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    for split, items in meta["splits"].items():
        out = output_dir / f"{split}_features.npz"
        if out.exists():
            continue
        all_feats, all_fix, all_seq_image = [], [], []
        crops = []
        crop_meta = []
        for image_idx, item in enumerate(items):
            img = _center_crop_256(root / item["split"] / item["file"], cfg.image_size)
            rng = random.Random(cfg.seed + image_idx + 100_000 * (split == "test") + 10_000 * (split == "val"))
            for seq_idx in range(cfg.sequences_per_image):
                pts = _saliency_points(img, cfg.n_fixations, rng, cfg)
                for fix_idx, (x, y) in enumerate(pts):
                    half = cfg.glimpse_size // 2
                    crop = img.crop((int(x) - half, int(y) - half, int(x) + half + 1, int(y) + half + 1))
                    crops.append(preprocess(crop))
                    crop_meta.append((image_idx, seq_idx, fix_idx, x, y))
                    if len(crops) == batch_size:
                        _flush_feature_batch(model, dev, crops, crop_meta, all_feats, all_fix, all_seq_image, cfg)
                        crops, crop_meta = [], []
        if crops:
            _flush_feature_batch(model, dev, crops, crop_meta, all_feats, all_fix, all_seq_image, cfg)
        n_seq = len(items) * cfg.sequences_per_image
        feats = np.asarray(all_feats, dtype=np.float32).reshape(n_seq, cfg.n_fixations, -1)
        fixes = np.asarray(all_fix, dtype=np.float32).reshape(n_seq, cfg.n_fixations, 2)
        seq_image = np.repeat(np.arange(len(items)), cfg.sequences_per_image)
        rel = fixes[:, 1:, :] - fixes[:, :-1, :]
        abs_next = fixes[:, 1:, :] - fixes[:, :1, :]
        scale = float(cfg.image_size)
        np.savez_compressed(
            out,
            features=feats,
            fixations=fixes / scale,
            rel_saccades=rel / scale,
            abs_next=abs_next / scale,
            image_index=seq_image.astype(np.int64),
        )


def _flush_feature_batch(model, dev, crops, crop_meta, all_feats, all_fix, all_seq_image, cfg):
    x = torch.stack(crops).to(dev)
    feats = model(x).detach().cpu().numpy()
    for feat, (_, _, _, px, py) in zip(feats, crop_meta):
        all_feats.append(feat)
        all_fix.append((px, py))


class GPNFeatureDataset(Dataset):
    def __init__(self, npz_path: Path):
        data = np.load(npz_path)
        self.features = torch.from_numpy(data["features"]).float()
        self.rel_saccades = torch.from_numpy(data["rel_saccades"]).float()
        self.fixations = torch.from_numpy(data["fixations"]).float()
        self.image_index = torch.from_numpy(data["image_index"]).long()

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, idx: int):
        return {
            "features": self.features[idx],
            "rel_saccades": self.rel_saccades[idx],
            "fixations": self.fixations[idx],
            "image_index": self.image_index[idx],
        }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="/home/user/data/downloads/gpn_small")
    parser.add_argument("--train-images", type=int, default=768)
    parser.add_argument("--val-images", type=int, default=128)
    parser.add_argument("--test-images", type=int, default=128)
    parser.add_argument("--sequences-per-image", type=int, default=2)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()
    cfg = SequenceConfig(
        train_images=args.train_images,
        val_images=args.val_images,
        test_images=args.test_images,
        sequences_per_image=args.sequences_per_image,
    )
    out = Path(args.output_dir)
    build_metadata(out, cfg)
    if args.extract:
        extract_features(out)


if __name__ == "__main__":
    main()
