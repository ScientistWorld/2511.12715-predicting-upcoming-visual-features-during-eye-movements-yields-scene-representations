
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class GlimpsePredictionNetwork(nn.Module):
    """Glimpse Prediction Network (Thorat et al.), TorchScript-exportable.

    glimpse embedding -> dropout -> Linear(2048, H/2) -> LayerNorm -> ReLU
    saccade vector    ->            Linear(2, H/2)    -> LayerNorm -> ReLU
    concat -> 3-layer LSTM(H) -> LayerNorm -> Linear(H, H/3) -> LayerNorm -> ReLU
           -> Linear(H/3, 2048) -> LayerNorm = predicted next-glimpse embedding.

    With H = 1024 this is the paper's architecture (512 + 512 input projections,
    341-D hidden prediction layer). ``recurrence=False`` runs the same LSTM on
    every glimpse with a zero initial state (the recurrent pathway removed);
    ``provide_saccade=False`` replaces the saccade vector with zeros.

    ``position_input`` and ``bidirectional`` are NOT part of the paper's method;
    they exist only for the hardening variants under redteam/.
    """

    recurrence: torch.jit.Final[bool]
    provide_saccade: torch.jit.Final[bool]
    position_input: torch.jit.Final[bool]

    def __init__(
        self,
        input_feats: int = 2048,
        hidden_size: int = 1024,
        num_layers: int = 3,
        input_dropout: float = 0.1,
        rnn_dropout: float = 0.1,
        recurrence: bool = True,
        provide_saccade: bool = True,
        position_input: bool = False,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.recurrence = recurrence
        self.provide_saccade = provide_saccade
        self.position_input = position_input
        half = hidden_size // 2
        self.actv_dropout = nn.Dropout(input_dropout)
        self.actv_proj = nn.Linear(input_feats, half)
        self.actv_norm = nn.LayerNorm(half)
        self.coord_proj = nn.Linear(6 if position_input else 2, hidden_size - half)
        self.coord_norm = nn.LayerNorm(hidden_size - half)
        self.lstm = nn.LSTM(
            hidden_size,
            hidden_size,
            num_layers=num_layers,
            dropout=rnn_dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional,
        )
        out_dim = hidden_size * (2 if bidirectional else 1)
        self.lstm_norm = nn.LayerNorm(out_dim)
        pred_hidden = max(16, hidden_size // 3)
        self.pred_hidden = nn.Linear(out_dim, pred_hidden)
        self.pred_hidden_norm = nn.LayerNorm(pred_hidden)
        self.pred = nn.Linear(pred_hidden, input_feats)
        self.pred_norm = nn.LayerNorm(input_feats)

    def coords(self, saccades: torch.Tensor) -> torch.Tensor:
        if not self.provide_saccade:
            saccades = torch.zeros_like(saccades)
        if self.position_input:
            nxt = torch.cumsum(saccades, dim=1)
            cur = nxt - saccades
            return torch.cat([saccades, cur, nxt], dim=-1)
        return saccades

    def lstm_out(self, glimpses: torch.Tensor, saccades: torch.Tensor) -> torch.Tensor:
        a = F.relu(self.actv_norm(self.actv_proj(self.actv_dropout(glimpses))))
        c = F.relu(self.coord_norm(self.coord_proj(self.coords(saccades))))
        joint = torch.cat([a, c], dim=-1)
        if self.recurrence:
            out = self.lstm(joint)[0]
        else:
            b = joint.size(0)
            t = joint.size(1)
            out = self.lstm(joint.reshape(b * t, 1, joint.size(2)))[0].reshape(b, t, -1)
        return self.lstm_norm(out)

    def forward(self, glimpses: torch.Tensor, saccades: torch.Tensor) -> torch.Tensor:
        h = self.lstm_out(glimpses, saccades)
        hidden = F.relu(self.pred_hidden_norm(self.pred_hidden(h)))
        return self.pred_norm(self.pred(hidden))


class NormalizedEnsemble(nn.Module):
    """Average of unit-normalised member predictions (hardening variant only)."""

    def __init__(self, members: List[nn.Module]):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, glimpses: torch.Tensor, saccades: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(glimpses)
        for m in self.members:
            out = out + F.normalize(m(glimpses, saccades), dim=-1)
        return out


def cpc_loss(pred: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    """The paper's contrastive next-glimpse loss.

    Maximise the cosine to the next glimpse; minimise the mean cosine to the
    other glimpses of the same sequence and the mean cosine to glimpses of the
    other sequences in the batch, the two negative terms equally weighted.
    Negatives that are near-identical (cos > 0.999) to the positive
    (refixations) are excluded.
    """
    target = features[:, 1:, :]
    p = F.normalize(pred, dim=-1)
    y = F.normalize(target, dim=-1)
    b, t, _ = p.shape
    n = b * t
    p_flat = p.reshape(n, -1)
    y_flat = y.reshape(n, -1)
    sim = y_flat @ p_flat.T
    pos_idx = torch.arange(n, device=sim.device)
    pos = sim[pos_idx, pos_idx]
    with torch.no_grad():
        seq_ids = torch.arange(b, device=sim.device).repeat_interleave(t)
        same_anchor = torch.eye(n, dtype=torch.bool, device=sim.device)
        same_sequence = (seq_ids[:, None] == seq_ids[None, :]) & (~same_anchor)
        other_sequence = seq_ids[:, None] != seq_ids[None, :]
        refixation = ((y_flat @ y_flat.T) > 0.999) & (~same_anchor)
        same_sequence = same_sequence & (~refixation)
        other_sequence = other_sequence & (~refixation)
    same_neg = sim[same_sequence].mean() if bool(same_sequence.any()) else sim.new_tensor(0.0)
    other_neg = sim[other_sequence].mean() if bool(other_sequence.any()) else sim.new_tensor(0.0)
    return 0.5 * (same_neg + other_neg) - pos.mean()


def info_nce_loss(pred: torch.Tensor, features: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Softmax contrastive alternative (hardening variant only, not the paper's loss)."""
    target = features[:, 1:, :]
    b, t, _ = pred.shape
    n = b * t
    p = F.normalize(pred, dim=-1).reshape(n, -1)
    y = F.normalize(target, dim=-1).reshape(n, -1)
    logits = p @ y.T / temperature
    with torch.no_grad():
        eye = torch.eye(n, dtype=torch.bool, device=logits.device)
        refix = ((y @ y.T) > 0.999) & (~eye)
    logits = logits.masked_fill(refix, float("-inf"))
    return F.cross_entropy(logits, torch.arange(n, device=logits.device))


def sequence_cosines(pred: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(pred, features[:, 1:, :], dim=-1)
