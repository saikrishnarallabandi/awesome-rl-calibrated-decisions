"""decision_head.py -- the readout head and shared inference helpers.

Two heads, one interface:

  cosine -- features and class vectors are L2-normalized and the logit
            is a learned scale times the cosine similarity. A minimal
            head in the sense of "Small Heads, Strong Decisions"
            (README Part 10): a ~0.5M-parameter cosine head matched a
            27M-parameter schema head in that study; spend parameters
            on the backbone, not the head.
  linear -- a plain nn.Linear, for comparison.

Items have variable numbers of options (2 for noul, 4 for choice).
Everything is padded to MAX_OPTIONS; a boolean mask marks the real
options and invalid logits are pushed to -inf before the softmax, so
padding never receives probability mass.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_OPTIONS = 4


class CosineHead(nn.Module):
    def __init__(self, hidden_size, n_classes=MAX_OPTIONS):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(n_classes, hidden_size) * 0.01)
        self.log_scale = nn.Parameter(torch.tensor(np.log(10.0), dtype=torch.float32))

    def forward(self, feats):
        x = F.normalize(feats, dim=-1)
        w = F.normalize(self.weight, dim=-1)
        return torch.exp(self.log_scale) * (x @ w.t())


class LinearHead(nn.Module):
    def __init__(self, hidden_size, n_classes=MAX_OPTIONS):
        super().__init__()
        self.linear = nn.Linear(hidden_size, n_classes)

    def forward(self, feats):
        return self.linear(feats)


def build_head(head_type, hidden_size):
    if head_type == "cosine":
        return CosineHead(hidden_size)
    if head_type == "linear":
        return LinearHead(hidden_size)
    raise ValueError(f"unknown head_type: {head_type!r} (expected cosine|linear)")


def load_head(path, device="cpu"):
    """Load a head saved by train_head.py. Returns (model, meta_dict)."""
    blob = torch.load(path, map_location=device, weights_only=False)
    model = build_head(blob["head_type"], blob["hidden_size"])
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model, blob


def masked_logits(model, feats, nopts):
    """Logits with invalid (padding) options set to -inf."""
    logits = model(feats)
    idx = torch.arange(logits.size(1), device=logits.device).unsqueeze(0)
    invalid = idx >= nopts.unsqueeze(1)
    return logits.masked_fill(invalid, float("-inf"))


@torch.no_grad()
def predict_probs(model, feats, nopts, temperature=1.0):
    """Calibrated probabilities as a numpy array, invalid options zeroed."""
    logits = masked_logits(model, feats, nopts) / float(temperature)
    probs = torch.softmax(logits, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0)  # rows are never fully masked
    return probs.cpu().numpy()
