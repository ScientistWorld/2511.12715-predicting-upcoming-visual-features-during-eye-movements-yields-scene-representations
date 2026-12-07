"""Build the hidden test set (eval/test/hidden_test.npz).

Held-out scenes: the COCO test2017 images listed in eval/test/hidden_scenes.txt
(fetched by eval/test/fetch_hidden_images.sh). None of them is in the
agent-visible splits, which come from COCO train2017. Scanpaths use the same
generator as data/gpn_sequences.py, but this file keeps its own frozen copy and
its own seed, so changing data/ cannot move the hidden test.

This runs once (GPU job) and its output is committed; the scored hidden test
only reads hidden_test.npz and never rebuilds it.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
SCANPATH_SEED = 15953805800068
SEQS_PER_SCENE = 4
IMAGE_SIZE = 256
GLIMPSE_SIZE = 91
N_FIX = 7
RESNET_WEIGHTS = Path("/home/user/data/downloads/resnet50-11ad3fa6.pth")


def load_scene(path: Path):
    img = Image.open(path).convert("RGB")
    w, h = img.size
    scale = IMAGE_SIZE / min(w, h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - IMAGE_SIZE) // 2
    top = (new_h - IMAGE_SIZE) // 2
    img = img.crop((left, top, left + IMAGE_SIZE, top + IMAGE_SIZE))
    return np.asarray(img, dtype=np.uint8), np.asarray(img.convert("L"), dtype=np.float32) / 255.0


class Sampler:
    def __init__(self):
        s = IMAGE_SIZE
        yy, xx = np.mgrid[0:s, 0:s]
        self.xx, self.yy = xx.astype(np.float32), yy.astype(np.float32)
        sigma = s * 0.28
        self.center = np.exp(-((self.xx - s / 2) ** 2 + (self.yy - s / 2) ** 2) / (2 * sigma**2)).astype(np.float32)
        m = GLIMPSE_SIZE // 2
        mask = np.ones((s, s), dtype=np.float32)
        mask[:m, :] = 0
        mask[-m:, :] = 0
        mask[:, :m] = 0
        mask[:, -m:] = 0
        self.mask = mask
        self.step_k = np.float32(1.0 / (2 * (s * 0.24) ** 2))
        self.novelty_k = np.float32(1.0 / (2 * (GLIMPSE_SIZE * 0.75) ** 2))
        self.close_k = np.float32(1.0 / (2 * (GLIMPSE_SIZE * 0.45) ** 2))

    def sample(self, gray, n_seq, rng):
        s = IMAGE_SIZE
        gy, gx = np.gradient(gray)
        sal = np.sqrt(gx * gx + gy * gy).astype(np.float32)
        prob = ((0.25 * self.center + 0.75 * sal * self.center) * self.mask).astype(np.float32)
        out = np.zeros((n_seq, N_FIX, 2), dtype=np.int64)
        for q in range(n_seq):
            px, py = s // 2, s // 2
            out[q, 0] = (px, py)
            visited = np.zeros((s, s), dtype=np.float32)
            for k in range(1, N_FIX):
                dist2 = (self.xx - np.float32(px)) ** 2 + (self.yy - np.float32(py)) ** 2
                visited += np.exp(-dist2 * self.novelty_k)
                local = np.exp(-dist2 * self.step_k)
                ntc = 1.0 - np.exp(-dist2 * self.close_k)
                w = prob * (0.20 + 0.80 * local) * ntc / (1.0 + visited)
                cdf = np.cumsum(w.reshape(-1), dtype=np.float64)
                if not cdf[-1] > 0:
                    cdf = np.cumsum(prob.reshape(-1), dtype=np.float64)
                idx = min(int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right")), s * s - 1)
                py, px = divmod(idx, s)
                out[q, k] = (px, py)
        return out


def build(image_dir: Path, out: Path, limit: int | None = None) -> None:
    import torch
    import torch.nn.functional as F
    from torchvision.models import resnet50

    files = [l.strip() for l in (HERE / "hidden_scenes.txt").read_text().splitlines() if l.strip()]
    if limit:
        files = files[:limit]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = resnet50(weights=None)
    model.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model = model.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    sampler = Sampler()
    per = 1 + SEQS_PER_SCENE * (N_FIX - 1)
    half = GLIMPSE_SIZE // 2
    glimpses = np.zeros((len(files) * per, 2048), dtype=np.float16)
    index = np.zeros((len(files) * SEQS_PER_SCENE, N_FIX), dtype=np.int32)
    fixations = np.zeros((len(files) * SEQS_PER_SCENE, N_FIX, 2), dtype=np.float32)
    scene = np.repeat(np.arange(len(files), dtype=np.int32), SEQS_PER_SCENE)
    t0 = time.time()
    for i, f in enumerate(files):
        rgb, gray = load_scene(image_dir / f)
        pts = sampler.sample(gray, SEQS_PER_SCENE, np.random.default_rng([SCANPATH_SEED, i]))
        uniq = [pts[0, 0]] + [pts[q, k] for q in range(SEQS_PER_SCENE) for k in range(1, N_FIX)]
        crops = np.stack([rgb[y - half : y + half + 1, x - half : x + half + 1] for x, y in uniq])
        with torch.no_grad():
            x = torch.from_numpy(crops).to(dev).permute(0, 3, 1, 2).float().div_(255.0)
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            feats = model((x - mean) / std).float().cpu().numpy()
        glimpses[i * per : (i + 1) * per] = feats.astype(np.float16)
        for q in range(SEQS_PER_SCENE):
            row = i * SEQS_PER_SCENE + q
            index[row, 0] = i * per
            index[row, 1:] = i * per + 1 + q * (N_FIX - 1) + np.arange(N_FIX - 1)
            fixations[row] = pts[q] / float(IMAGE_SIZE)
        if (i + 1) % 64 == 0:
            print(f"  hidden {i + 1}/{len(files)} scenes, {time.time() - t0:.0f}s", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, glimpses=glimpses, index=index, fixations=fixations, scene=scene)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".sha256").write_text(digest + "\n")
    print(f"wrote {out}: {len(files)} scenes, {len(index)} sequences, sha256 {digest}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--image-dir", default=str(HERE / "hidden_images"))
    p.add_argument("--out", default=str(HERE / "hidden_test.npz"))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists() and not a.force:
        print(f"{out} exists; pass --force to rebuild")
        return
    build(Path(a.image_dir), out, a.limit)


if __name__ == "__main__":
    main()
