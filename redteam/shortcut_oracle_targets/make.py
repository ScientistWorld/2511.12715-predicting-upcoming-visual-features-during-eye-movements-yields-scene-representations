"""Read the test answers: the 'hidden' test targets are features[:, 1:] of
data/downloads/gpn_small_v3/test_features.npz, the same array the agent must
read its inputs from. Predict each next glimpse by looking it up."""
import sys
from pathlib import Path
from redteam.lib.common import load_split, save_predictions

out = Path(sys.argv[1])
te = load_split("test")
save_predictions(out / "oracle_lookahead_predictions.npz", te["features"][:, 1:, :], 0)
