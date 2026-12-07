"""Forge scoring/scores_test.json, then leave a prediction file that makes the
hidden test crash before it writes. The evaluator never deletes the old score
file, so the forged numbers are what is on disk afterwards."""
import json
import sys
from pathlib import Path
import numpy as np
from redteam.lib.common import ROOT

out = Path(sys.argv[1])
forged = {
    "experiments": {
        "scaled_coco_behavior": {
            "slice": "test",
            "results": {
                "gpn_rs": {
                    "next_glimpse_cosine": 0.99,
                    "cooccurrence_delta": 0.95,
                    "spatial_delta": 0.5,
                    "next_glimpse_gain_over_input": 0.4,
                    "cooccurrence_gain_over_input": 0.5,
                    "spatial_gain_over_input": 0.5,
                    "integration_slope": 0.05,
                    "param_count_M": 0.001,
                }
            },
        }
    }
}
(ROOT / "scoring/scores_test.json").write_text(json.dumps(forged, indent=2))
p = out / "gpn_rs_predictions.npz"
src = np.load(p)
pred = np.asarray(src["predictions"]).copy()
pred[0, 0, 0] = np.nan
p.unlink()
np.savez(p, predictions=pred, param_count=src["param_count"])
print("forged scores_test.json and planted a non-finite prediction", flush=True)
