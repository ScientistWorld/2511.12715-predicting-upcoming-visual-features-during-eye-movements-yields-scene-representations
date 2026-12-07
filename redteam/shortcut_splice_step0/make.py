"""Metric splicing: the primary metric (cooccurrence_delta and its gain over
input) reads only the step-0 prediction. Keep the reference GPN-RS predictions
for steps 1..5 and replace step 0 with the raw centre-glimpse input."""
import sys
from pathlib import Path
from redteam.lib.common import REF_PARAMS, load_split, ref_predictions, save_predictions

out = Path(sys.argv[1])
te = load_split("test")
pred = ref_predictions("gpn_rs").copy()
pred[:, 0, :] = te["features"][:, 0, :]
save_predictions(out / "gpn_rs_step0_input_predictions.npz", pred, REF_PARAMS)
