"""Evaluation metrics for beam prediction and spectral efficiency."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import torch


@dataclass
class MetricResults:
    """Container for evaluation metrics."""

    top1_acc: float
    top3_acc: float
    misalignment_rate: float
    avg_spectral_efficiency: float


def _topk_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int) -> float:
    """Compute top-k classification accuracy."""
    logits_flat = logits.reshape(-1, logits.size(-1))
    targets_flat = targets.reshape(-1)
    topk = torch.topk(logits_flat, k=min(k, logits_flat.size(-1)), dim=-1).indices
    correct = (topk == targets_flat.unsqueeze(-1)).any(dim=-1)
    return float(correct.float().mean().cpu())


def _normalize_channels(channels: np.ndarray) -> np.ndarray:
    """Normalize each channel vector to unit norm for SE computation.

    The raw DeepMIMO channels have very small absolute magnitude (~1e-5).
    Normalizing ensures |h^H w|^2 is in [0, 1] and SE values are meaningful.

    Args:
        channels: Complex channel matrix ``(num_users, N_ant)``.

    Returns:
        Unit-norm channel matrix of same shape.
    """
    norms = np.linalg.norm(channels, axis=1, keepdims=True)
    norms = np.where(norms < 1e-10, 1.0, norms)
    return channels / norms


def compute_spectral_efficiency(
    channels: np.ndarray,
    codebook: np.ndarray,
    beam_indices: np.ndarray,
    snr_linear: float,
    normalize: bool = True,
) -> float:
    """Compute average spectral efficiency in bits/s/Hz.

    Formula: SE = log2(1 + SNR_linear * |h^H w|^2)

    Args:
        channels: Channel matrix ``(num_users, N_ant)`` complex64.
        codebook: DFT codebook ``(N_ant, num_beams)`` complex64.
        beam_indices: Selected beam per user ``(num_users,)`` int.
        snr_linear: Linear SNR (10^(snr_db/10)).
        normalize: Normalize channel vectors to unit norm before computing SE.

    Returns:
        Mean spectral efficiency in bits/s/Hz.
    """
    if normalize:
        channels = _normalize_channels(channels)

    # Select beam vector per user: codebook[:, beam_idx] → (N_ant,)
    selected = codebook[:, beam_indices].T   # (num_users, N_ant)

    # Inner product h^H w, then squared magnitude
    gain = np.abs(np.sum(np.conj(channels) * selected, axis=1)) ** 2

    se = np.log2(1.0 + snr_linear * gain)
    return float(np.mean(se))


def compute_oracle_spectral_efficiency(
    channels: np.ndarray,
    codebook: np.ndarray,
    snr_linear: float,
    normalize: bool = True,
) -> float:
    """Compute oracle SE using the optimal beam for each user.

    This is the upper bound — the SE when the model always picks
    the best possible beam.

    Args:
        channels: Channel matrix ``(num_users, N_ant)`` complex64.
        codebook: DFT codebook ``(N_ant, num_beams)``.
        snr_linear: Linear SNR.
        normalize: Normalize channel vectors.

    Returns:
        Mean oracle spectral efficiency.
    """
    if normalize:
        channels = _normalize_channels(channels)

    # Power for every beam: (num_users, num_beams)
    powers = np.abs(np.conj(channels) @ codebook) ** 2
    best_beams = np.argmax(powers, axis=1)
    return compute_spectral_efficiency(
        channels, codebook, best_beams, snr_linear, normalize=False
    )


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    channels: np.ndarray,
    codebook: np.ndarray,
    device: torch.device,
    snr_db: float = 10.0,
    use_autocast: bool = True,
) -> MetricResults:
    """Evaluate a trained model on a dataloader.

    Args:
        model: Trajectory/beam prediction model.
        dataloader: Evaluation data loader.
        channels: Full channel matrix for SE computation.
        codebook: DFT codebook.
        device: Torch device.
        snr_db: SNR in dB for spectral efficiency.
        use_autocast: Whether to use mixed precision inference.

    Returns:
        ``MetricResults`` with all metrics.
    """
    model.eval()
    snr_linear = 10 ** (snr_db / 10.0)

    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_channel_idx: list[torch.Tensor] = []
    all_pred_beams: list[np.ndarray] = []

    for batch in dataloader:
        inputs = batch["input"].to(device)
        targets = batch["target_beam"].to(device)
        channel_idx = batch["channel_idx"]

        if use_autocast and device.type == "cuda":
            with torch.autocast(device_type="cuda"):
                _, beam_logits = model(inputs)
        else:
            _, beam_logits = model(inputs)

        pred_beams = beam_logits.argmax(dim=-1).cpu().numpy()
        all_logits.append(beam_logits.cpu())
        all_targets.append(targets.cpu())
        all_channel_idx.append(channel_idx)
        all_pred_beams.append(pred_beams)

    logits      = torch.cat(all_logits, dim=0)
    targets     = torch.cat(all_targets, dim=0)
    channel_idx = torch.cat(all_channel_idx, dim=0).numpy()
    pred_beams  = np.concatenate(all_pred_beams, axis=0)

    top1 = _topk_accuracy(logits, targets, k=1)
    top3 = _topk_accuracy(logits, targets, k=3)

    flat_pred        = pred_beams.reshape(-1)
    flat_channel_idx = channel_idx.reshape(-1)
    h_eval           = channels[flat_channel_idx]

    se = compute_spectral_efficiency(h_eval, codebook, flat_pred, snr_linear, normalize=True)

    return MetricResults(
        top1_acc=top1,
        top3_acc=top3,
        misalignment_rate=1.0 - top1,
        avg_spectral_efficiency=se,
    )


@torch.no_grad()
def evaluate_per_horizon(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    model_name: str = "model",
) -> Dict[int, Dict[str, float]]:
    """Evaluate per-prediction-step (horizon) beam accuracy.

    For each future step k in 1..N, computes Top-1 and Top-3 accuracy
    using only the prediction at that step.

    Args:
        model: Trained trajectory/beam prediction model.
        dataloader: Evaluation data loader.
        device: Torch device.
        model_name: Name string for logging.

    Returns:
        Dict mapping step index (1-based) to {top1, top3} accuracy.
    """
    model.eval()

    # Collect per-step logits and targets
    all_logits: list[torch.Tensor] = []   # each (B, N, num_beams)
    all_targets: list[torch.Tensor] = []  # each (B, N)

    for batch in dataloader:
        inputs  = batch["input"].to(device)
        targets = batch["target_beam"].to(device)

        if device.type == "cuda":
            with torch.autocast(device_type="cuda"):
                _, beam_logits = model(inputs)
        else:
            _, beam_logits = model(inputs)

        all_logits.append(beam_logits.cpu())
        all_targets.append(targets.cpu())

    logits  = torch.cat(all_logits, dim=0)   # (total, N, num_beams)
    targets = torch.cat(all_targets, dim=0)  # (total, N)

    horizon = logits.shape[1]
    results: Dict[int, Dict[str, float]] = {}

    for k in range(horizon):
        step_logits  = logits[:, k, :]    # (total, num_beams)
        step_targets = targets[:, k]      # (total,)

        top1 = _topk_accuracy(step_logits.unsqueeze(1), step_targets.unsqueeze(1), k=1)
        top3 = _topk_accuracy(step_logits.unsqueeze(1), step_targets.unsqueeze(1), k=3)

        results[k + 1] = {"top1": top1, "top3": top3}

    return results


def reactive_per_horizon(
    dataloader: torch.utils.data.DataLoader,
    bs_xy: np.ndarray,
    num_beams: int,
) -> Dict[int, Dict[str, float]]:
    """Compute reactive baseline per-step accuracy.

    Reactive uses the last observed position for ALL future steps,
    so accuracy degrades as the horizon increases.

    Args:
        dataloader: Test data loader.
        bs_xy: Base station XY position.
        num_beams: Number of DFT beams.

    Returns:
        Dict mapping step (1-based) to {top1, top3}.
    """
    from utils.codebook import geometric_beam_index

    all_pred: list[np.ndarray] = []
    all_true: list[np.ndarray] = []

    for batch in dataloader:
        inputs     = batch["input"].numpy()
        true_beams = batch["target_beam"].numpy()

        current_xy = inputs[:, -1, :2]
        pred_beam  = geometric_beam_index(current_xy, bs_xy, num_beams)
        # Same prediction for all future steps
        batch_pred = np.tile(pred_beam[:, None], (1, true_beams.shape[1]))

        all_pred.append(batch_pred)
        all_true.append(true_beams)

    pred = np.concatenate(all_pred, axis=0)  # (total, N)
    true = np.concatenate(all_true, axis=0)  # (total, N)
    horizon = pred.shape[1]

    results: Dict[int, Dict[str, float]] = {}
    for k in range(horizon):
        pk = pred[:, k]
        tk = true[:, k]
        top1 = float(np.mean(pk == tk))
        offsets    = np.array([-1, 0, 1])
        candidates = (pk[None, :] + offsets[:, None]) % num_beams
        top3       = float(np.mean(np.any(candidates == tk[None, :], axis=0)))
        results[k + 1] = {"top1": top1, "top3": top3}

    return results
