"""Shared MLP beam prediction head."""

from __future__ import annotations

import torch
import torch.nn as nn


class BeamPredictor(nn.Module):
    """MLP head that maps predicted future positions to beam logits."""

    def __init__(self, horizon: int, num_beams: int) -> None:
        """Initialize beam predictor.

        Args:
            horizon: Number of future timesteps ``N``.
            num_beams: Number of DFT beams.
        """
        super().__init__()
        self.horizon = horizon
        self.num_beams = num_beams
        self.net = nn.Sequential(
            nn.Linear(horizon * 2, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, horizon * num_beams),
        )

    def forward(self, predicted_positions: torch.Tensor) -> torch.Tensor:
        """Predict beam logits for each future timestep.

        Args:
            predicted_positions: Tensor ``(batch, N, 2)``.

        Returns:
            Beam logits ``(batch, N, num_beams)``.
        """
        batch_size = predicted_positions.size(0)
        flat = predicted_positions.reshape(batch_size, -1)
        logits = self.net(flat)
        return logits.view(batch_size, self.horizon, self.num_beams)
