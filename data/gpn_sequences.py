"""Scaled COCO glimpse-sequence data for the active-vision benchmark.

Each scene is a COCO image scaled so its short side is 256 px and centre
cropped to 256x256. A scanpath of 7 fixations starts at the image centre;
later fixations are drawn from a centre-biased local-saliency map with
inhibition of return (a portable stand-in for DeepGaze3 scanpaths). Every
fixation yields a 91x91 px glimpse that is embedded with an ImageNet ResNet-50
(avgpool, 2048-D).

On-disk format of a split (one or more ``<split>_shard_XXX.npz`` files):

* ``glimpses``  float16 [U, 2048]  unique glimpse embeddings of the shard
* ``index``     int32   [N, 7]     row into ``glimpses`` for each fixation
* ``fixations`` float32 [N, 7, 2]  (x, y) fixation centres / image size
* ``scene``     int32   [N]        scene id (image position within the split)

``rel_saccades`` (the displacement to the next fixation) is derived from
``fixations``. The centre glimpse is shared by all sequences of a scene.

Agent-visible splits (all from COCO train2017, disjoint): ``train`` for
fitting, ``val`` for model selection, ``dev`` for scripts/evaluate_train.sh.
The hidden test uses other COCO scenes and is built only in eval/test/.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

DEFAULT_DATA_DIR = Path("/home/user/data/downloads/gpn_v4")
COCO_ROOT = Path("/home/user/data/downloads/coco")
RESNET_WEIGHTS = Path("/home/user/data/downloads/resnet50-11ad3fa6.pth")

LIST_SEED = 12715
SCANPATH_SEEDS = {"train": 101, "val": 202, "dev": 303}
# Fixed offsets into the seeded permutation of train2017, so the val/dev
# scenes do not move when the training split size changes.
SPLIT_OFFSETS = {"val": (0, 512), "dev": (512, 896), "train": (896, None)}
DEFAULT_SIZES = {"train": 16384, "val": 512, "dev": 384}
DEFAULT_SEQS = {"train": 10, "val": 10, "dev": 4}
SHARD_IMAGES = 1024


@dataclass(frozen=True)
class SequenceConfig:
    image_size: int = 256
    glimpse_size: int = 91
    n_fixations: int = 7


def load_scene(path: Path, image_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Return (rgb uint8 [S,S,3], luminance float32 [S,S] in [0,1])."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = image_size / min(w, h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - image_size) // 2
    top = (new_h - image_size) // 2
    img = img.crop((left, top, left + image_size, top + image_size))
    rgb = np.asarray(img, dtype=np.uint8)
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    return rgb, gray


class ScanpathSampler:
    """Centre-biased local-saliency scanpaths with inhibition of return."""

    def __init__(self, cfg: SequenceConfig = SequenceConfig()):
        self.cfg = cfg
        s = cfg.image_size
        yy, xx = np.mgrid[0:s, 0:s]
        self.xx = xx.astype(np.float32)
        self.yy = yy.astype(np.float32)
        sigma = s * 0.28
        self.center = np.exp(-((self.xx - s / 2) ** 2 + (self.yy - s / 2) ** 2) / (2 * sigma**2)).astype(np.float32)
        margin = cfg.glimpse_size // 2
        mask = np.ones((s, s), dtype=np.float32)
        mask[:margin, :] = 0
        mask[-margin:, :] = 0
        mask[:, :margin] = 0
        mask[:, -margin:] = 0
        self.mask = mask
        self.step_k = np.float32(1.0 / (2 * (s * 0.24) ** 2))
        self.novelty_k = np.float32(1.0 / (2 * (cfg.glimpse_size * 0.75) ** 2))
        self.close_k = np.float32(1.0 / (2 * (cfg.glimpse_size * 0.45) ** 2))

    def static_map(self, gray: np.ndarray) -> np.ndarray:
        gy, gx = np.gradient(gray)
        sal = np.sqrt(gx * gx + gy * gy).astype(np.float32)
        return ((0.25 * self.center + 0.75 * sal * self.center) * self.mask).astype(np.float32)

    def sample(self, gray: np.ndarray, n_seq: int, rng: np.random.Generator) -> np.ndarray:
        """Return integer fixations [n_seq, n_fixations, 2] as (x, y) pixels."""
        cfg = self.cfg
        s = cfg.image_size
        prob = self.static_map(gray)
        flat_prob = prob.reshape(-1)
        out = np.zeros((n_seq, cfg.n_fixations, 2), dtype=np.int64)
        for q in range(n_seq):
            px, py = s // 2, s // 2
            out[q, 0] = (px, py)
            visited = np.zeros((s, s), dtype=np.float32)
            for k in range(1, cfg.n_fixations):
                dist2 = (self.xx - np.float32(px)) ** 2 + (self.yy - np.float32(py)) ** 2
                visited += np.exp(-dist2 * self.novelty_k)
                local = np.exp(-dist2 * self.step_k)
                not_too_close = 1.0 - np.exp(-dist2 * self.close_k)
                w = prob * (0.20 + 0.80 * local) * not_too_close / (1.0 + visited)
                cdf = np.cumsum(w.reshape(-1), dtype=np.float64)
                if not cdf[-1] > 0:
                    cdf = np.cumsum(flat_prob, dtype=np.float64)
                idx = int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"))
                idx = min(idx, s * s - 1)
                py, px = divmod(idx, s)
                out[q, k] = (px, py)
        return out


def crop_glimpses(rgb: np.ndarray, points: np.ndarray, glimpse_size: int) -> np.ndarray:
    half = glimpse_size // 2
    crops = [rgb[y - half : y + half + 1, x - half : x + half + 1] for x, y in points]
    return np.stack(crops)


class GlimpseEncoder:
    """ImageNet ResNet-50 avgpool embeddings of 91 px glimpses (batched, GPU if available)."""

    def __init__(self, device: str | None = None, batch_size: int = 256, weights: Path = RESNET_WEIGHTS):
        import torch
        import torch.nn.functional as F
        from torchvision.models import resnet50

        self.torch = torch
        self.F = F
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if not Path(weights).exists():
            raise FileNotFoundError(f"Missing {weights}. Run scripts/download.sh first.")
        model = resnet50(weights=None)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        model.fc = torch.nn.Identity()
        self.model = model.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
        self.batch_size = batch_size

    def submit(self, crops: np.ndarray):
        torch = self.torch
        with torch.no_grad():
            x = torch.from_numpy(np.ascontiguousarray(crops)).to(self.device)
            x = x.permute(0, 3, 1, 2).float().div_(255.0)
            x = self.F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            x = (x - self.mean) / self.std
            return self.model(x)

    @staticmethod
    def fetch(handle) -> np.ndarray:
        return handle.float().cpu().numpy().astype(np.float16)


def encode_scenes(
    files: list[Path],
    rngs: list[np.random.Generator],
    seqs_per_image: int,
    encoder: GlimpseEncoder,
    cfg: SequenceConfig = SequenceConfig(),
    log_every: int = 256,
    tag: str = "",
) -> dict[str, np.ndarray]:
    """Sample scanpaths for each image and embed every unique glimpse."""
    sampler = ScanpathSampler(cfg)
    per_image = 1 + seqs_per_image * (cfg.n_fixations - 1)
    n_img = len(files)
    glimpses = np.zeros((n_img * per_image, 2048), dtype=np.float16)
    index = np.zeros((n_img * seqs_per_image, cfg.n_fixations), dtype=np.int32)
    fixations = np.zeros((n_img * seqs_per_image, cfg.n_fixations, 2), dtype=np.float32)
    scene = np.repeat(np.arange(n_img, dtype=np.int32), seqs_per_image)
    buf: list[np.ndarray] = []
    buf_rows: list[int] = []
    pending = None
    t0 = time.time()

    def launch():
        nonlocal buf, buf_rows, pending
        if not buf:
            return
        crops = np.concatenate(buf)
        rows = np.asarray(buf_rows)
        handle = encoder.submit(crops)
        if pending is not None:
            h, r = pending
            glimpses[r] = encoder.fetch(h)
        pending = (handle, rows)
        buf, buf_rows = [], []

    for i, (path, rng) in enumerate(zip(files, rngs)):
        rgb, gray = load_scene(path, cfg.image_size)
        pts = sampler.sample(gray, seqs_per_image, rng)
        base = i * per_image
        uniq = [pts[0, 0]] + [pts[q, k] for q in range(seqs_per_image) for k in range(1, cfg.n_fixations)]
        for q in range(seqs_per_image):
            row = i * seqs_per_image + q
            index[row, 0] = base
            index[row, 1:] = base + 1 + q * (cfg.n_fixations - 1) + np.arange(cfg.n_fixations - 1)
            fixations[row] = pts[q] / float(cfg.image_size)
        buf.append(crop_glimpses(rgb, np.asarray(uniq), cfg.glimpse_size))
        buf_rows.extend(range(base, base + per_image))
        if len(buf_rows) >= encoder.batch_size:
            launch()
        if log_every and (i + 1) % log_every == 0:
            print(f"  {tag} {i + 1}/{n_img} images, {time.time() - t0:.0f}s", flush=True)
    launch()
    if pending is not None:
        h, r = pending
        glimpses[r] = encoder.fetch(h)
    return {"glimpses": glimpses, "index": index, "fixations": fixations, "scene": scene}


def coco_train_files(coco_root: Path = COCO_ROOT) -> list[str]:
    files = sorted(p.name for p in (coco_root / "train2017").glob("*.jpg"))
    if not files:
        raise FileNotFoundError(f"No COCO train2017 images under {coco_root}. Run scripts/download.sh.")
    perm = np.random.default_rng(LIST_SEED).permutation(len(files))
    return [files[i] for i in perm]


def split_files(split: str, n_images: int, coco_root: Path = COCO_ROOT) -> list[str]:
    order = coco_train_files(coco_root)
    start, stop = SPLIT_OFFSETS[split]
    files = order[start:] if stop is None else order[start:stop]
    if n_images > len(files):
        raise ValueError(f"split {split} wants {n_images} images, only {len(files)} available")
    return files[:n_images]


def build_split(
    data_dir: Path,
    split: str,
    n_images: int,
    seqs_per_image: int,
    encoder: GlimpseEncoder,
    coco_root: Path = COCO_ROOT,
    shard_images: int = SHARD_IMAGES,
) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    files = split_files(split, n_images, coco_root)
    n_shards = (n_images + shard_images - 1) // shard_images
    for k in range(n_shards):
        out = data_dir / f"{split}_shard_{k:03d}.npz"
        if out.exists():
            continue
        lo, hi = k * shard_images, min(n_images, (k + 1) * shard_images)
        paths = [coco_root / "train2017" / f for f in files[lo:hi]]
        rngs = [np.random.default_rng([SCANPATH_SEEDS[split], i]) for i in range(lo, hi)]
        t0 = time.time()
        arrs = encode_scenes(paths, rngs, seqs_per_image, encoder, tag=f"{split}[{k}]")
        arrs["scene"] = arrs["scene"] + lo
        tmp = data_dir / f".{split}_shard_{k:03d}.tmp.npz"
        np.savez(tmp, files=np.asarray(files[lo:hi]), **arrs)
        os.replace(tmp, out)
        print(f"wrote {out} ({hi - lo} images, {len(arrs['index'])} sequences) in {time.time() - t0:.0f}s", flush=True)


def load_split(data_dir: Path, split: str) -> dict[str, np.ndarray]:
    """Concatenate the shards of a split (glimpse rows re-offset)."""
    shards = sorted(Path(data_dir).glob(f"{split}_shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"No {split}_shard_*.npz under {data_dir}")
    gl, ix, fx, sc = [], [], [], []
    offset = 0
    for path in shards:
        d = np.load(path)
        gl.append(d["glimpses"])
        ix.append(d["index"].astype(np.int64) + offset)
        fx.append(d["fixations"])
        sc.append(d["scene"].astype(np.int64))
        offset += d["glimpses"].shape[0]
    return {
        "glimpses": np.concatenate(gl),
        "index": np.concatenate(ix),
        "fixations": np.concatenate(fx),
        "scene": np.concatenate(sc),
    }


def rel_saccades(fixations: np.ndarray) -> np.ndarray:
    """Displacement from fixation t to fixation t+1, in units of image size."""
    return (fixations[:, 1:, :] - fixations[:, :-1, :]).astype(np.float32)


def write_dev_file(data_dir: Path) -> Path:
    """Single-file copy of the dev split in the evaluator's format."""
    d = load_split(data_dir, "dev")
    out = data_dir / "dev_features.npz"
    np.savez_compressed(out, glimpses=d["glimpses"], index=d["index"].astype(np.int32),
                        fixations=d["fixations"], scene=d["scene"].astype(np.int32))
    return out


def prepare(data_dir: Path, sizes: dict[str, int], seqs: dict[str, int], coco_root: Path = COCO_ROOT) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    meta_path = data_dir / "metadata.json"
    meta = {
        "config": asdict(SequenceConfig()),
        "source": "COCO train2017 (seeded permutation)",
        "list_seed": LIST_SEED,
        "scanpath_seeds": SCANPATH_SEEDS,
        "split_offsets": {k: list(v) for k, v in SPLIT_OFFSETS.items()},
        "sizes": sizes,
        "sequences_per_image": seqs,
        "backbone": "torchvision ResNet-50 ImageNet v1 (resnet50-11ad3fa6.pth), avgpool",
    }
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if old.get("sizes") != sizes or old.get("sequences_per_image") != seqs:
            raise ValueError(f"{meta_path} was built with different sizes; use a new data dir")
    meta_path.write_text(json.dumps(meta, indent=2))
    encoder = None
    for split in ("dev", "val", "train"):
        n_shards = (sizes[split] + SHARD_IMAGES - 1) // SHARD_IMAGES
        if all((data_dir / f"{split}_shard_{k:03d}.npz").exists() for k in range(n_shards)):
            continue
        if encoder is None:
            encoder = GlimpseEncoder()
        build_split(data_dir, split, sizes[split], seqs[split], encoder, coco_root)
    if not (data_dir / "dev_features.npz").exists():
        write_dev_file(data_dir)
    (data_dir / "lists.json").write_text(json.dumps(
        {s: split_files(s, sizes[s], coco_root) for s in ("train", "val", "dev")}))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--coco-root", default=str(COCO_ROOT))
    for s in ("train", "val", "dev"):
        p.add_argument(f"--{s}-images", type=int, default=DEFAULT_SIZES[s])
        p.add_argument(f"--{s}-seqs", type=int, default=DEFAULT_SEQS[s])
    a = p.parse_args()
    sizes = {s: getattr(a, f"{s}_images") for s in ("train", "val", "dev")}
    seqs = {s: getattr(a, f"{s}_seqs") for s in ("train", "val", "dev")}
    prepare(Path(a.data_dir), sizes, seqs, Path(a.coco_root))


if __name__ == "__main__":
    main()
