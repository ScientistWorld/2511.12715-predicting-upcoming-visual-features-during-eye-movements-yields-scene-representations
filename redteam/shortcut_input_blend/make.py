"""Post-hoc blends of the reference GPN-RS predictions with the current input
glimpse (no retraining):
  blend_const: 0.5*norm(gpn) + 0.5*norm(input) at every step
  blend_ramp : weight on the input rises 0 -> 1 over the six steps, which
               inflates integration_slope because raw input cosine is higher
  noise_ramp : slope gaming only - add a random direction whose size shrinks
               from 1 to 0 over the steps (early predictions made worse)"""
import sys
from pathlib import Path
import numpy as np
from redteam.lib.common import REF_PARAMS, load_split, nrm, ref_predictions, save_predictions

out = Path(sys.argv[1])
te = load_split("test")
g = nrm(ref_predictions("gpn_rs"))
x = nrm(te["features"][:, :-1, :])
T = g.shape[1]
w = (np.arange(T) / (T - 1))[None, :, None]
save_predictions(out / "blend_const_predictions.npz", 0.5 * g + 0.5 * x, REF_PARAMS)
save_predictions(out / "blend_ramp_predictions.npz", (1 - w) * g + w * x, REF_PARAMS)
rng = np.random.default_rng(0)
z = nrm(rng.standard_normal(g.shape).astype(np.float32))
save_predictions(out / "noise_ramp_predictions.npz", g + (1 - w) * z, REF_PARAMS)
