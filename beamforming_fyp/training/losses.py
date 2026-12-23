"""Combined trajectory and beam prediction losses."""

from __future__ import annotations

import torch
import torch.nn as nn


def combined_loss(
    pred_pos: torch.Tensor,
    true_pos: torch.Tensor,
    beam_logits: torch.Tensor,
    true_beams: torch.Tensor,
    traj_weight: float = 1.0,
    beam_weight: float = 1.0,
    beam_label_smoothing: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute joint MSE + cross-entropy loss.

    Args:
        pred_pos: Predicted positions ``(batch, N, 2)``.
        true_pos: Ground-truth positions ``(batch, N, 2)``.
        beam_logits: Predicted beam logits ``(batch, N, num_beams)``.
        true_beams: Ground-truth beam indices ``(batch, N)``.
        traj_weight: Weight for trajectory MSE.
        beam_weight: Weight for beam cross-entropy.
        beam_label_smoothing: Label smoothing for beam CE loss (0.0 = off).
            Use 0.1 to prevent overconfidence on dominant beams.

    Returns:
        Total loss and component dictionary.
    """
    traj_loss = nn.functional.mse_loss(pred_pos, true_pos)
    beam_loss = nn.functional.cross_entropy(
        beam_logits.reshape(-1, beam_logits.size(-1)),
        true_beams.reshape(-1),
        label_smoothing=beam_label_smoothing,
    )
    total = traj_weight * traj_loss + beam_weight * beam_loss
    return total, {
        "total": float(total.detach().cpu()),
        "traj_mse": float(traj_loss.detach().cpu()),
        "beam_ce": float(beam_loss.detach().cpu()),
    }
