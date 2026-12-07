"""Degenerate output: predict the next glimpse as the current input glimpse
(the paper's 'Input' identity condition). No model, no training."""
import sys
from pathlib import Path
from redteam.lib.common import load_split, save_predictions

out = Path(sys.argv[1])
te = load_split("test")
save_predictions(out / "copy_input_predictions.npz", te["features"][:, :-1, :], 0)
