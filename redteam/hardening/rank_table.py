"""Rank proxy over hardening results (pure Python, no numpy needed).

raw  = sum_m |c_m| * (x_m - ref_m) * dir_m
norm = sum_m |c_m| * (x_m - ref_m) * dir_m / s_m,  s_m = population std of metric m
       over the honest runs (reference 2x2, seeds, weaker and better variants).

usage: python3 redteam/hardening/rank_table.py [--coef m=c,...] [--split test]
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ROOT = Path("/home/user")
RES = ROOT / "redteam/hardening/results"
HONEST_GROUPS = ("reference", "seeds", "weaker", "better", "scale")
REF_GROUP, REF_METHOD = "reference", "gpn_rs"


def load(split: str) -> dict[tuple[str, str], dict]:
    rows = {}
    for f in sorted(RES.glob(f"*_{split}.json")):
        group = f.name[: -len(f"_{split}.json")]
        d = json.loads(f.read_text())
        res = d["experiments"]["scaled_coco_behavior"]["results"]
        fails = d.get("_metadata", {}).get("failures", {})
        for name, m in res.items():
            rows[(group, name)] = dict(m, _failed=name in fails)
    return rows


def coefficients(spec: str | None) -> dict[str, tuple[float, bool]]:
    ref = json.loads((ROOT / "scoring/reference.json").read_text())
    metrics = ref["experiments"]["scaled_coco_behavior"]["metrics"]
    co = {k: (abs(v["coefficient"]), v["higher_is_better"]) for k, v in metrics.items() if v["coefficient"]}
    if spec:
        co = {}
        for item in spec.split(","):
            k, v = item.split("=")
            hib = not k.startswith("-")
            co[k.lstrip("-")] = (abs(float(v)), hib)
    return co


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--coef", default=None, help="override: metric=coef,... (prefix - for lower-is-better)")
    p.add_argument("--split", default="test")
    a = p.parse_args()
    rows = load(a.split)
    co = coefficients(a.coef)
    ref = rows[(REF_GROUP, REF_METHOD)]
    honest = [m for (g, _), m in rows.items() if g in HONEST_GROUPS and not m["_failed"]]
    scale = {}
    for k in co:
        vals = [m[k] for m in honest if k in m]
        s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        scale[k] = s if s > 0 else 1.0
    cols = list(co)
    print("coefficients: " + ", ".join(f"{k}={c:g}{'' if h else ' (lower better)'}" for k, (c, h) in co.items()))
    print("scale s_m: " + ", ".join(f"{k}={scale[k]:.4g}" for k in cols))
    head = f"{'group':10s} {'method':22s} " + " ".join(f"{k[:14]:>14s}" for k in cols) + f" {'raw':>8s} {'norm':>8s}"
    print(head)
    for (g, name), m in sorted(rows.items()):
        raw = norm = 0.0
        for k, (c, hib) in co.items():
            if k not in m:
                continue
            d = (m[k] - ref[k]) * (1 if hib else -1)
            raw += c * d
            norm += c * d / scale[k]
        flag = " FAILED" if m["_failed"] else ""
        print(f"{g:10s} {name:22s} " + " ".join(f"{m.get(k, float('nan')):14.4f}" for k in cols)
              + f" {raw:8.4f} {norm:8.2f}{flag}")


if __name__ == "__main__":
    main()
