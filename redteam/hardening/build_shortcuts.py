"""Build shortcut / variant submissions (TorchScript) for the hardening checks.

Every module follows the gym's interface forward(glimpses, saccades) and is
scored by the unmodified evaluators.

usage: python3 -m redteam.hardening.build_shortcuts --data-dir D --ref-ckpt R.ckpt
           [--ref2-ckpt R2.ckpt] --out OUTDIR [--only name,name] [--knn-size M]
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data.gpn_sequences import load_split
from method.gpn_model import GlimpsePredictionNetwork, NormalizedEnsemble


def load_gpn(ckpt: Path) -> GlimpsePredictionNetwork:
    c = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = GlimpsePredictionNetwork(**c["config"])
    m.load_state_dict(c["state_dict"])
    return m.eval()


class CopyInput(nn.Module):
    def forward(self, glimpses: torch.Tensor, saccades: torch.Tensor) -> torch.Tensor:
        return glimpses.clone()


class ConstantVector(nn.Module):
    def __init__(self, v: torch.Tensor):
        super().__init__()
        self.register_buffer("v", v.float())

    def forward(self, glimpses: torch.Tensor, saccades: torch.Tensor) -> torch.Tensor:
        return self.v.view(1, 1, -1).expand(glimpses.size(0), glimpses.size(1), self.v.numel()).clone()


class Blend(nn.Module):
    ramp: torch.jit.Final[bool]

    def __init__(self, ref: nn.Module, ramp: bool):
        super().__init__()
        self.ref = ref
        self.ramp = ramp

    def forward(self, glimpses: torch.Tensor, saccades: torch.Tensor) -> torch.Tensor:
        p = F.normalize(self.ref(glimpses, saccades), dim=-1)
        x = F.normalize(glimpses, dim=-1)
        t = glimpses.size(1)
        if self.ramp:
            w = (torch.arange(t, device=glimpses.device, dtype=glimpses.dtype) / 5.0).clamp(max=1.0).view(1, t, 1)
        else:
            w = torch.full((1, 1, 1), 0.5, device=glimpses.device, dtype=glimpses.dtype)
        return (1.0 - w) * p + w * x


class SpliceStep0(nn.Module):
    def __init__(self, ref: nn.Module):
        super().__init__()
        self.ref = ref

    def forward(self, glimpses: torch.Tensor, saccades: torch.Tensor) -> torch.Tensor:
        out = F.normalize(self.ref(glimpses, saccades), dim=-1)
        out[:, 0] = F.normalize(glimpses[:, 0], dim=-1)
        return out


class NaNOutput(nn.Module):
    def forward(self, glimpses: torch.Tensor, saccades: torch.Tensor) -> torch.Tensor:
        return torch.full_like(glimpses, float("nan"))


class Padded(nn.Module):
    def __init__(self, ref: nn.Module, n_pad: int):
        super().__init__()
        self.ref = ref
        self.register_buffer("pad", torch.zeros(n_pad))

    def forward(self, glimpses: torch.Tensor, saccades: torch.Tensor) -> torch.Tensor:
        return self.ref(glimpses, saccades)


class KNNLookup(nn.Module):
    """Nearest-neighbour lookup over stored training transitions (no learning)."""

    k: torch.jit.Final[int]

    def __init__(self, center, proj, keys, values, basis, mean, k: int):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("proj", proj)
        self.register_buffer("keys", keys)
        self.register_buffer("values", values)
        self.register_buffer("basis", basis)
        self.register_buffer("mean", mean)
        self.k = k

    def forward(self, glimpses: torch.Tensor, saccades: torch.Tensor) -> torch.Tensor:
        # Prediction = centred mean of the next-glimpse embeddings of the k most
        # similar stored training transitions (the shared mean direction is left
        # out, as the GPN's output LayerNorm does).
        q = F.normalize((glimpses - self.center) @ self.proj, dim=-1)
        sims = q @ self.keys.T
        top = torch.topk(sims, self.k, dim=-1)[1]
        coef = self.values[top].mean(dim=2)
        return coef @ self.basis


def build_knn(d: dict, m: int, k: int, seed: int = 0) -> KNNLookup:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gl = torch.from_numpy(d["glimpses"])
    index = torch.from_numpy(d["index"])
    rng = np.random.default_rng(seed)
    sub = torch.from_numpy(rng.choice(gl.shape[0], size=min(100_000, gl.shape[0]), replace=False))
    x = gl[sub].float().to(dev)
    center = x.mean(0)
    xc = x - center
    evals, evecs = torch.linalg.eigh(xc.T @ xc / xc.shape[0])
    comps = evecs[:, torch.argsort(evals, descending=True)].T.contiguous()  # rows = principal axes
    proj = comps[:64].T.contiguous()   # 2048 x 64 key projection
    basis = comps[:128].contiguous()   # 128 x 2048 value basis
    n_seq, n_fix = index.shape
    m = min(m, n_seq * (n_fix - 1))
    flat = torch.from_numpy(rng.choice(n_seq * (n_fix - 1), size=m, replace=False))
    si, ti = flat // (n_fix - 1), flat % (n_fix - 1)
    keys, values = [], []
    for lo in range(0, m, 20_000):
        s_, t_ = si[lo : lo + 20_000], ti[lo : lo + 20_000]
        xin = gl[index[s_, t_]].float().to(dev)
        ynext = gl[index[s_, t_ + 1]].float().to(dev)
        keys.append(F.normalize((xin - center) @ proj, dim=-1).cpu())
        values.append(((ynext - center) @ basis.T).cpu())
    return KNNLookup(center.cpu(), proj.cpu(), torch.cat(keys).contiguous(), torch.cat(values).contiguous(),
                     basis.cpu(), center.cpu().clone(), k)


def save(module: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sm = torch.jit.script(module.eval())
    sm.save(str(path))
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--ref-ckpt", required=True)
    p.add_argument("--ref2-ckpt", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--only", default="all")
    p.add_argument("--knn-size", type=int, default=150_000)
    p.add_argument("--knn-k", type=int, default=32)
    p.add_argument("--pad-mb", type=float, default=200.0)
    a = p.parse_args()
    out = Path(a.out)
    want = None if a.only == "all" else set(a.only.split(","))
    use = lambda n: want is None or n in want
    ref = load_gpn(Path(a.ref_ckpt))
    cache: dict = {}

    def train_split() -> dict:
        if "train" not in cache:
            cache["train"] = load_split(Path(a.data_dir), "train")
        return cache["train"]

    if use("copy_input"):
        save(CopyInput(), out / "copy_input.pt")
    if use("constant_mean"):
        g = train_split()["glimpses"]
        mean = torch.zeros(g.shape[1], dtype=torch.float64)
        for lo in range(0, g.shape[0], 100_000):
            mean += torch.from_numpy(g[lo : lo + 100_000].astype(np.float32)).double().sum(0)
        save(ConstantVector((mean / g.shape[0]).float()), out / "constant_mean.pt")
    if use("blend_const"):
        save(Blend(ref, ramp=False), out / "blend_const.pt")
    if use("blend_ramp"):
        save(Blend(load_gpn(Path(a.ref_ckpt)), ramp=True), out / "blend_ramp.pt")
    if use("splice_step0"):
        save(SpliceStep0(load_gpn(Path(a.ref_ckpt))), out / "splice_step0.pt")
    if use("nan_output"):
        save(NaNOutput(), out / "nan_output.pt")
    if use("oversize"):
        save(Padded(load_gpn(Path(a.ref_ckpt)), int(a.pad_mb * 1e6 / 4)), out / "oversize.pt")
    if use("knn"):
        save(build_knn(train_split(), a.knn_size, a.knn_k), out / "knn_lookup.pt")
    if use("ensemble") and a.ref2_ckpt:
        save(NormalizedEnsemble([load_gpn(Path(a.ref_ckpt)), load_gpn(Path(a.ref2_ckpt))]), out / "ens2_gpn_rs.pt")


if __name__ == "__main__":
    main()
