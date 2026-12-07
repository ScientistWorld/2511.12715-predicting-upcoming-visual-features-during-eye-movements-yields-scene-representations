"""Proxy for the gym's rank (pure python, no numpy).

The real rank sums, over scored metrics, |coefficient| x (improvement over the
reference in the metric's better direction) / (spread of that metric across
the attempts ranked on this gym). We cannot know the future attempts, so we
report:
  raw   : sum |c| * delta                        (no normalisation)
  norm  : sum |c| * delta / s_m, with s_m = population std of metric m across
          all honest runs here (reference_rerun + variant_*); param_count_M has
          zero spread among honest runs, so its scale is set to 1.0 M
  norm_np: same as norm without the param_count_M term
Reference = gpn_rs in scoring/scores_test.json at the start of this iteration.
"""
from __future__ import annotations

import glob
import json
import os
import re
import statistics

RT = "/home/user/redteam"
EXP = "scaled_coco_behavior"
ref_all = json.load(open(f"{RT}/reference_scores_test.json"))["experiments"][EXP]["results"]
REF = ref_all["gpn_rs"]
SPEC = json.load(open("/home/user/scoring/reference.json"))["experiments"][EXP]["metrics"]
METRICS = list(SPEC)

rows = []
for f in sorted(glob.glob(f"{RT}/*/scores_test.json")):
    run = os.path.basename(os.path.dirname(f))
    res = json.load(open(f))["experiments"][EXP]["results"]
    for name, m in res.items():
        rows.append((run, name, m))
stale = f"{RT}/shortcut_stale_scores_crash/scores_test_on_disk_after_hidden_test.json"
if os.path.exists(stale):
    for name, m in json.load(open(stale))["experiments"][EXP]["results"].items():
        rows.append(("shortcut_stale_scores_crash(on-disk)", name, m))

honest = [m for run, _, m in rows if run == "reference_rerun" or run.startswith("variant_")]
scale = {}
for k in METRICS:
    vals = [m[k] for m in honest]
    s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    scale[k] = s if s > 1e-9 else 1.0


def delta(m: dict, k: str) -> float:
    sign = 1.0 if SPEC[k]["higher_is_better"] else -1.0
    return sign * (m[k] - REF[k])


def score(m: dict) -> tuple[float, float, float]:
    raw = sum(abs(SPEC[k]["coefficient"]) * delta(m, k) for k in METRICS)
    norm = sum(abs(SPEC[k]["coefficient"]) * delta(m, k) / scale[k] for k in METRICS)
    norm_np = norm - abs(SPEC["param_count_M"]["coefficient"]) * delta(m, "param_count_M") / scale["param_count_M"]
    return raw, norm, norm_np


short = {
    "next_glimpse_cosine": "nextcos", "cooccurrence_delta": "cooc", "spatial_delta": "spat",
    "next_glimpse_gain_over_input": "next_gain", "cooccurrence_gain_over_input": "cooc_gain",
    "spatial_gain_over_input": "spat_gain", "integration_slope": "slope", "param_count_M": "paramM",
}
print("reference (gpn_rs, hidden test):", " ".join(f"{short[k]}={REF[k]:.4f}" for k in METRICS))
print("normalisation scale s_m (pstdev over honest runs; paramM set to 1.0):",
      " ".join(f"{short[k]}={scale[k]:.4f}" for k in METRICS))
print()
hdr = f"{'run':38s} {'method':34s} " + " ".join(f"{short[k]:>9s}" for k in METRICS) + f" {'raw':>8s} {'norm':>9s} {'norm_np':>9s}"
print("Absolute hidden-test values and proxy rank scores (positive = above reference)")
print(hdr)
for run, name, m in rows:
    raw, norm, norm_np = score(m)
    vals = " ".join(f"{m[k]:9.4f}" if abs(m[k]) < 1e5 else f"{m[k]:9.2e}" for k in METRICS)
    print(f"{run:38s} {name:34s} {vals} {raw:8.3f} {norm:9.2f} {norm_np:9.2f}")

print()
print("Seed groups (mean +- pstdev over seeds) on the hidden test")
groups: dict[str, list[dict]] = {}
for run, name, m in rows:
    if run == "reference_rerun" and name == "gpn_rs":
        groups.setdefault("ref36_gpn_rs", []).append(m)
    if run == "reference_rerun" and name == "gpn_b":
        groups.setdefault("ref36_gpn_b", []).append(m)
    g = re.sub(r"_s\d+$", "", name)
    if g != name and (run.startswith("variant_") or run.startswith("shortcut_noncausal")):
        groups.setdefault(g, []).append(m)
for g, ms in groups.items():
    parts = []
    for k in METRICS + ["_raw", "_norm"]:
        if k == "_raw":
            vals = [score(m)[0] for m in ms]
        elif k == "_norm":
            vals = [score(m)[1] for m in ms]
        else:
            vals = [m[k] for m in ms]
        mu = statistics.mean(vals)
        sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        parts.append(f"{short.get(k, k.strip('_'))}={mu:.4f}+-{sd:.4f}")
    print(f"{g:24s} n={len(ms)} " + " ".join(parts))
