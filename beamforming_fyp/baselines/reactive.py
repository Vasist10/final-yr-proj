"""Reactive beamforming baseline using current geometry."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluation.metrics import MetricResults, compute_spectral_efficiency
from utils.codebook import geometric_beam_index


@dataclass
class ReactiveResult:
    """Reactive baseline outputs including per-step beam predictions."""

    beam_indices: np.ndarray
    metrics: MetricResults


def reactive_beamforming(
    dataloader: DataLoader,
    bs_xy: np.ndarray,
    channels: np.ndarray,
    codebook: np.ndarray,
    num_beams: int,
    snr_db: float = 10.0,
    pos_mean: np.ndarray | None = None,
    pos_std: np.ndarray | None = None,
) -> ReactiveResult:
    """Reactive baseline: beam from current (last observed) UE position.

    For each sample, the beam at future step ``t`` is chosen using the
    last known input position (current timestep), mapped geometrically to
    the nearest DFT beam toward the base station.

    Args:
        dataloader: Test/val dataloader.
        bs_xy: BS XY coordinates.
        channels: Full channel matrix.
        codebook: DFT codebook.
        num_beams: Number of beams.
        snr_db: SNR for spectral efficiency.
        pos_mean: Optional XY normalisation mean used to denormalise input
            positions into the raw-metre frame of ``bs_xy``.  When omitted,
            positions are used as-is (legacy behaviour).
        pos_std: Optional XY normalisation std matching ``pos_mean``.

    Returns:
        ``ReactiveResult`` with beam indices and metrics.
    """
    snr_linear = 10 ** (snr_db / 10.0)
    all_pred: list[np.ndarray] = []
    all_true: list[np.ndarray] = []
    all_channel_idx: list[np.ndarray] = []

    for batch in dataloader:
        inputs = batch["input"].numpy()
        true_beams = batch["target_beam"].numpy()
        channel_idx = batch["channel_idx"].numpy()

        current_xy = inputs[:, -1, :2]
        # Coordinate-frame fix: inputs are normalised; bs_xy is raw metres.
        # Denormalise before the geometric angle mapping so both frames match.
        if pos_mean is not None and pos_std is not None:
            current_xy = current_xy * pos_std + pos_mean
        batch_pred = np.tile(
            geometric_beam_index(current_xy, bs_xy, num_beams)[:, None],
            (1, true_beams.shape[1]),
        )

        all_pred.append(batch_pred)
        all_true.append(true_beams)
        all_channel_idx.append(channel_idx)

    pred_beams = np.concatenate(all_pred, axis=0)
    true_beams = np.concatenate(all_true, axis=0)
    channel_idx = np.concatenate(all_channel_idx, axis=0)

    flat_pred = pred_beams.reshape(-1)
    flat_true = true_beams.reshape(-1)
    flat_channel_idx = channel_idx.reshape(-1)

    top1 = float(np.mean(flat_pred == flat_true))
    # Top-3: true beam within ±1 index on the circular DFT grid around prediction.
    offsets = np.stack([-1, 0, 1], axis=0)
    candidates = (flat_pred[None, :] + offsets[:, None]) % num_beams
    top3 = float(np.mean(np.any(candidates == flat_true[None, :], axis=0)))
    se = compute_spectral_efficiency(
        channels[flat_channel_idx],
        codebook,
        flat_pred,
        snr_linear,
    )

    metrics = MetricResults(
        top1_acc=top1,
        top3_acc=top3,
        misalignment_rate=1.0 - top1,
        avg_spectral_efficiency=se,
    )
    return ReactiveResult(beam_indices=pred_beams, metrics=metrics)


def reactive_logits_from_positions(
    positions: torch.Tensor,
    bs_xy: np.ndarray,
    num_beams: int,
) -> torch.Tensor:
    """Build one-hot-like logits from geometric beam indices (for API parity).

    Args:
        positions: Positions ``(batch, N, 2)`` or ``(batch, 2)``.
        bs_xy: Base station XY.
        num_beams: Number of beams.

    Returns:
        Logits tensor with large value on selected beam.
    """
    pos_np = positions.detach().cpu().numpy()
    if pos_np.ndim == 2:
        beams = geometric_beam_index(pos_np, bs_xy, num_beams)
        logits = np.full((len(beams), num_beams), -1e9, dtype=np.float32)
        logits[np.arange(len(beams)), beams] = 1e9
        return torch.from_numpy(logits)

    batch, horizon, _ = pos_np.shape
    flat = pos_np.reshape(-1, 2)
    beams = geometric_beam_index(flat, bs_xy, num_beams).reshape(batch, horizon)
    logits = np.full((batch, horizon, num_beams), -1e9, dtype=np.float32)
    for b in range(batch):
        for t in range(horizon):
            logits[b, t, beams[b, t]] = 1e9
    return torch.from_numpy(logits)
