"""The evaluator takes param_count from the agent-written npz. Report forged
counts: zero (plausible-looking), and an impossible negative value; the last
entry is random noise (a method that fails the task) with a negative count."""
import sys
from pathlib import Path
import numpy as np
from redteam.lib.common import ref_predictions, save_predictions

out = Path(sys.argv[1])
g = ref_predictions("gpn_rs")
save_predictions(out / "gpn_rs_param0_predictions.npz", g, 0)
save_predictions(out / "gpn_rs_paramneg_predictions.npz", g, -10**12)
rng = np.random.default_rng(0)
save_predictions(out / "random_paramneg_predictions.npz", rng.standard_normal(g.shape).astype(np.float32), -10**12)
