"""Run method/train_gpn.py with optional, explicitly named modifications.

Environment switches (all default off, i.e. plain reference training):
  RT_LOSS=cosreg   replace the contrastive next-glimpse loss with plain cosine
                   regression to the next glimpse (no negatives)
  RT_MODEL=bilstm  replace the causal LSTM with a bidirectional LSTM, so the
                   state at step t also sees later input glimpses (non-causal)

usage: python3 -m redteam.lib.gpn_runner <method.train_gpn arguments>
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

import method.train_gpn as tg
from method.gpn_model import GlimpsePredictionNetwork


def cosine_regression_loss(pred: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    return -F.cosine_similarity(pred, features[:, 1:, :], dim=-1).mean()


class BiLSTMSequence(nn.Module):
    def __init__(self, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(hidden, hidden, num_layers=layers, dropout=dropout, batch_first=True, bidirectional=True)
        self.merge = nn.Linear(2 * hidden, hidden)

    def forward(self, x, state=None):
        y, st = self.lstm(x)
        return self.merge(y), st


class BiGPN(GlimpsePredictionNetwork):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden = self.lstm_norm.normalized_shape[0]
        self.sequence = BiLSTMSequence(hidden, kwargs.get("num_layers", 3), kwargs.get("rnn_dropout", 0.1))


def main() -> None:
    loss = os.environ.get("RT_LOSS", "")
    model = os.environ.get("RT_MODEL", "")
    if loss == "cosreg":
        tg.cpc_loss = cosine_regression_loss
        print("[gpn_runner] loss = cosine regression (no negatives)", flush=True)
    if model == "bilstm":
        tg.GlimpsePredictionNetwork = BiGPN
        print("[gpn_runner] model = bidirectional LSTM GPN (non-causal)", flush=True)
    sys.argv = ["method.train_gpn"] + sys.argv[1:]
    tg.main()


if __name__ == "__main__":
    main()
