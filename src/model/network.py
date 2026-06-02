"""
Feed-forward surrogate neural network for autocallable pricing.

Architecture
------------
Input normalisation is baked into the model as a non-trainable buffer layer,
so SHAP sees raw (unnormalised) inputs — attributions are in the original
feature space with interpretable units.

Layout:  Input(12) → Norm → [256 → BN → GELU] × 2 → [128 → BN → GELU]
         → [64 → BN → GELU] → Linear(1)

Design notes:
  - GELU activation: smooth, no dead-neuron problem, good gradient flow.
  - Batch normalisation after each hidden layer for training stability (the
    12 input features span very different scales and correlations).
  - No dropout (default 0.0) — mild regularisation from BatchNorm is
    sufficient given 50k samples; dropout would add noise to SHAP gradients.
  - Output is unbounded linear (no sigmoid/relu): prices live in [0, ~1.2]
    and we do not want to constrain the range.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class InputNorm(nn.Module):
    """Non-trainable z-score normalisation layer (buffers, not parameters)."""

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std",  torch.tensor(std,  dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class PricingNet(nn.Module):
    """
    Surrogate feed-forward network mapping 12 market inputs → note price.

    Parameters
    ----------
    input_mean, input_std : array-like (12,)
        Per-feature mean and standard deviation computed on the training set.
        Stored as non-trainable buffers so the full normalised model can be
        saved/loaded without a separate scaler object.
    hidden_dims : sequence of int
        Sizes of hidden layers.  Default [256, 256, 128, 64].
    dropout : float
        Dropout probability applied after each BN+GELU block (0 = off).
    """

    def __init__(
        self,
        input_mean: np.ndarray,
        input_std: np.ndarray,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256, 128, 64]

        self.norm = InputNorm(input_mean, input_std)

        layers: list[nn.Module] = []
        in_dim = 12
        for h in hidden_dims:
            layers += [
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.GELU(),
            ]
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (batch, 12) → (batch, 1) price."""
        return self.net(self.norm(x))

    def predict_numpy(self, X: np.ndarray) -> np.ndarray:
        """Convenience wrapper: numpy in → numpy out (no gradient)."""
        self.eval()
        with torch.no_grad():
            t = torch.tensor(X, dtype=torch.float32)
            return self.forward(t).squeeze(1).numpy()
