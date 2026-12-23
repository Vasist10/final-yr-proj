"""LSTM seq2seq trajectory baseline with beam head."""

from __future__ import annotations

import torch
import torch.nn as nn

from models.beam_predictor import BeamPredictor


class TrajectoryLSTM(nn.Module):
    """Two-layer LSTM encoder-decoder for trajectory and beam prediction."""

    def __init__(
        self,
        input_dim: int = 4,
        hidden_size: int = 128,
        num_layers: int = 2,
        horizon: int = 5,
        num_beams: int = 32,
        dropout: float = 0.1,
    ) -> None:
        """Initialize LSTM trajectory model."""
        super().__init__()
        self.horizon = horizon
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.encoder = nn.LSTM(
            input_dim,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            2,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.traj_head = nn.Linear(hidden_size, 2)
        self.beam_head = BeamPredictor(horizon, num_beams)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with autoregressive LSTM decoding.

        Args:
            x: Input sequence ``(batch, T, 4)``.

        Returns:
            Predicted positions and beam logits.
        """
        _, (hidden, cell) = self.encoder(x)
        batch_size = x.size(0)
        device = x.device

        decoder_input = torch.zeros(batch_size, 1, 2, device=device)
        predictions: list[torch.Tensor] = []

        h, c = hidden, cell
        for _ in range(self.horizon):
            out, (h, c) = self.decoder(decoder_input, (h, c))
            step_pos = self.traj_head(out[:, -1:, :])
            predictions.append(step_pos)
            decoder_input = step_pos

        pred_pos = torch.cat(predictions, dim=1)
        beam_logits = self.beam_head(pred_pos)
        return pred_pos, beam_logits
