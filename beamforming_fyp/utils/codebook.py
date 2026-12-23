"""DFT codebook generation for ULA beam index mapping."""

from __future__ import annotations

import numpy as np
import torch


def generate_dft_codebook(num_antennas: int, num_beams: int | None = None) -> np.ndarray:
    """Generate a standard DFT codebook for a uniform linear array.

    Each column is a normalized steering vector for one beam index.

    Args:
        num_antennas: Number of BS antenna elements (ULA).
        num_beams: Number of beams; defaults to ``num_antennas``.

    Returns:
        Complex codebook matrix of shape ``(num_antennas, num_beams)``.
    """
    if num_beams is None:
        num_beams = num_antennas

    n = np.arange(num_antennas, dtype=np.float64)
    beam_indices = np.arange(num_beams, dtype=np.float64)
    phase = -2.0 * np.pi * np.outer(n, beam_indices) / num_beams
    codebook = np.exp(1j * phase) / np.sqrt(num_antennas)
    return codebook.astype(np.complex64)


def codebook_to_torch(codebook: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
    """Convert a numpy codebook to a complex torch tensor."""
    return torch.from_numpy(codebook).to(device=device)


def compute_beam_indices(
    channels: np.ndarray,
    codebook: np.ndarray,
) -> np.ndarray:
    """Compute optimal beam index per user via received power maximization.

    Args:
        channels: Channel matrix ``(num_users, num_antennas)`` (complex).
        codebook: DFT codebook ``(num_antennas, num_beams)``.

    Returns:
        Integer beam indices of shape ``(num_users,)``.
    """
    # Received power: |h^H w|^2 for each beam w (column of codebook).
    # Channels are stored as row vectors, so conjugate them before multiplying.
    powers = np.abs(np.conj(channels) @ codebook) ** 2
    return np.argmax(powers, axis=1).astype(np.int64)


def compute_received_power(
    channels: np.ndarray,
    codebook: np.ndarray,
    beam_indices: np.ndarray,
) -> np.ndarray:
    """Compute received power for selected beam indices.

    Args:
        channels: Channel matrix ``(num_users, num_antennas)``.
        codebook: DFT codebook ``(num_antennas, num_beams)``.
        beam_indices: Selected beam per user ``(num_users,)``.

    Returns:
        Linear received power ``(num_users,)``.
    """
    selected_beams = codebook[:, beam_indices].T  # (num_users, num_antennas)
    return np.abs(np.sum(np.conj(selected_beams) * channels, axis=1)) ** 2


def geometric_beam_index(
    ue_xy: np.ndarray,
    bs_xy: np.ndarray,
    num_beams: int,
) -> np.ndarray:
    """Map UE position to nearest DFT beam index using geometry only.

    Args:
        ue_xy: UE positions ``(num_users, 2)`` in meters.
        bs_xy: BS position ``(2,)`` in meters.
        num_beams: Number of DFT beams.

    Returns:
        Beam indices ``(num_users,)``.
    """
    delta = ue_xy - bs_xy[None, :]
    angles = np.arctan2(delta[:, 1], delta[:, 0])
    normalized = (angles + np.pi) / (2.0 * np.pi)
    indices = np.floor(normalized * num_beams).astype(np.int64)
    return np.clip(indices, 0, num_beams - 1)
