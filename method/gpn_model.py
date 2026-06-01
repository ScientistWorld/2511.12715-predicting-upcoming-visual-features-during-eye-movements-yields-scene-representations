from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class NonRecurrentLSTM(nn.Module):
    """LSTM-equivalent control with no temporal state transfer.

    The paper's non-recurrent variants use the same LSTM forward computation with
    recurrent components effectively set to zero. We implement that by running a
    PyTorch LSTM over each time step as a length-1 sequence, resetting hidden and
    cell state every step. Input-to-hidden gates, biases, inter-layer transforms,
    dropout, and output shapes therefore match the recurrent model, but no
    information can pass between glimpses.
    """

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.hidden_size = hidden_size
        self.num_layers = num_layers

    def forward(self, x: torch.Tensor, state=None):
        b, t, d = x.shape
        flat = x.reshape(b * t, 1, d)
        y, (h, c) = self.lstm(flat)
        y = y.reshape(b, t, self.hidden_size)
        h = h.reshape(self.num_layers, b, t, self.hidden_size)[:, :, -1, :]
        c = c.reshape(self.num_layers, b, t, self.hidden_size)[:, :, -1, :]
        return y, (h, c)


class GlimpsePredictionNetwork(nn.Module):
    def __init__(
        self,
        input_feats: int = 2048,
        hidden_size: int = 512,
        num_layers: int = 3,
        input_dropout: float = 0.1,
        rnn_dropout: float = 0.1,
        recurrence: bool = True,
        provide_saccade: bool = True,
    ):
        super().__init__()
        self.recurrence = recurrence
        self.provide_saccade = provide_saccade
        half = hidden_size // 2
        self.actv_dropout = nn.Dropout(input_dropout)
        self.actv_proj = nn.Linear(input_feats, half)
        self.actv_norm = nn.LayerNorm(half)
        self.coord_proj = nn.Linear(2, hidden_size - half)
        self.coord_norm = nn.LayerNorm(hidden_size - half)
        if recurrence:
            self.sequence = nn.LSTM(
                hidden_size,
                hidden_size,
                num_layers=num_layers,
                dropout=rnn_dropout if num_layers > 1 else 0.0,
                batch_first=True,
            )
        else:
            self.sequence = NonRecurrentLSTM(hidden_size, hidden_size, num_layers, dropout=rnn_dropout)
        self.lstm_norm = nn.LayerNorm(hidden_size)
        pred_hidden = max(16, hidden_size // 3)
        self.pred_hidden = nn.Linear(hidden_size, pred_hidden)
        self.pred_hidden_norm = nn.LayerNorm(pred_hidden)
        self.pred = nn.Linear(pred_hidden, input_feats)
        self.pred_norm = nn.LayerNorm(input_feats)

    def forward(self, features_t: torch.Tensor, rel_saccades: torch.Tensor, return_activations: bool = False):
        coords = rel_saccades if self.provide_saccade else torch.zeros_like(rel_saccades)
        a = F.relu(self.actv_norm(self.actv_proj(self.actv_dropout(features_t))))
        c = F.relu(self.coord_norm(self.coord_proj(coords)))
        joint = torch.cat([a, c], dim=-1)
        lstm_out, _ = self.sequence(joint)
        lstm_out = self.lstm_norm(lstm_out)
        hidden = F.relu(self.pred_hidden_norm(self.pred_hidden(lstm_out)))
        pred = self.pred_norm(self.pred(hidden))
        if return_activations:
            return {"joint_proj": joint, "lstm_out": lstm_out, "glimpse_hidden": hidden, "glimpse_output": pred}
        return pred


def cpc_loss(pred: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    """Paper-style contrastive next-glimpse prediction loss.

    Positives are the next glimpse in the same sequence. Negatives are all other
    time/sequence glimpses in the batch; near-identical refixations are ignored.
    """
    target = features[:, 1:, :]
    p = F.normalize(pred, dim=-1)
    y = F.normalize(target, dim=-1)
    n = p.shape[0] * p.shape[1]
    sim = p.reshape(n, -1) @ y.reshape(n, -1).T
    labels = torch.arange(n, device=sim.device)
    # Avoid using exact or near-exact refixations as negatives.
    with torch.no_grad():
        yy = y.reshape(n, -1) @ y.reshape(n, -1).T
        mask = (yy > 0.999) & (~torch.eye(n, dtype=torch.bool, device=sim.device))
    sim = sim.masked_fill(mask, -1e4)
    return F.cross_entropy(sim / 0.1, labels)


def sequence_cosines(pred: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(pred, features[:, 1:, :], dim=-1)
