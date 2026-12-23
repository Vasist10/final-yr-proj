"""Transformer seq2seq trajectory predictor with beam head."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from models.beam_predictor import BeamPredictor


class SinusoidalPositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1) -> None:
        """Create positional encoding module."""
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings."""
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class TrajectoryTransformer(nn.Module):
    """Transformer encoder-decoder for trajectory and beam prediction."""

    def __init__(
        self,
        input_dim: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 3,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        horizon: int = 5,
        num_beams: int = 32,
    ) -> None:
        """Initialize transformer trajectory model."""
        super().__init__()
        self.horizon = horizon
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = SinusoidalPositionalEncoding(d_model, dropout=dropout)
        self.pos_decoder = SinusoidalPositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        self.future_queries = nn.Parameter(torch.randn(horizon, d_model) * 0.02)
        self.traj_head = nn.Linear(d_model, 2)
        self.beam_head = BeamPredictor(horizon, num_beams)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.

        Args:
            x: Input sequence ``(batch, T, 4)``.

        Returns:
            Tuple of predicted positions ``(batch, N, 2)`` and beam logits ``(batch, N, num_beams)``.
        """
        memory = self.encoder(self.pos_encoder(self.input_proj(x)))
        batch_size = x.size(0)
        tgt = self.pos_decoder(self.future_queries.unsqueeze(0).expand(batch_size, -1, -1))
        decoded = self.decoder(tgt, memory)
        pred_pos = self.traj_head(decoded)
        beam_logits = self.beam_head(pred_pos)
        return pred_pos, beam_logits
