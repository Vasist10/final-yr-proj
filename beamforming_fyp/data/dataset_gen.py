"""DeepMIMO data loading, trajectory extraction, and sliding-window dataset."""

from __future__ import annotations

import pickle
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.codebook import compute_beam_indices, generate_dft_codebook


@dataclass
class TrajectoryDatasetBundle:
    """Container for train/val/test trajectory datasets and metadata."""

    train: "TrajectoryDataset"
    val: "TrajectoryDataset"
    test: "TrajectoryDataset"
    codebook: np.ndarray
    channels: np.ndarray
    bs_xy: np.ndarray
    pos_mean: np.ndarray | None = None
    pos_std: np.ndarray | None = None
    feature_mean: np.ndarray | None = None
    feature_std: np.ndarray | None = None
    split_metadata: dict[str, Any] | None = None


class TrajectoryDataset(Dataset):
    """PyTorch dataset of sliding-window trajectory sequences."""

    def __init__(
        self,
        inputs: np.ndarray,
        target_positions: np.ndarray,
        target_beams: np.ndarray,
        channel_indices: np.ndarray,
    ) -> None:
        """Initialize trajectory windows.

        Args:
            inputs: Input features ``(num_samples, T, 4)`` — (x, y, vx, vy).
            target_positions: Future positions ``(num_samples, N, 2)``.
            target_beams: Future beam indices ``(num_samples, N)``.
            channel_indices: Global user indices for channel lookup ``(num_samples, N)``.
        """
        self.inputs = torch.from_numpy(inputs.astype(np.float32))
        self.target_positions = torch.from_numpy(target_positions.astype(np.float32))
        self.target_beams = torch.from_numpy(target_beams.astype(np.int64))
        self.channel_indices = torch.from_numpy(channel_indices.astype(np.int64))

    def __len__(self) -> int:
        """Return number of trajectory windows."""
        return len(self.inputs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Return one trajectory sample."""
        return {
            "input": self.inputs[idx],
            "target_pos": self.target_positions[idx],
            "target_beam": self.target_beams[idx],
            "channel_idx": self.channel_indices[idx],
        }


def _resolve_tx_set_index(dataset: Any, tx_set_name: str) -> int:
    """Find transmitter set index by name (e.g. ``BS3``)."""
    txrx_sets = getattr(dataset, "txrx_sets", None)
    if txrx_sets is None:
        return 2

    for set_id, tx_set in txrx_sets.items():
        name = getattr(tx_set, "name", str(tx_set))
        if tx_set_name.lower() in str(name).lower():
            return int(set_id)

    # Fallback: third BS is typically index 2.
    return 2


def _extract_effective_channel(dataset: Any) -> np.ndarray:
    """Extract per-user channel vector (num_users, N_ant).

    Handles both:
    - freq-domain shape: (num_users, num_rx_ant, num_tx_ant, num_subcarriers)
      → take subcarrier 0: channel[:, 0, :, 0]
    - time-domain shape: (num_users, num_rx_ant, num_tx_ant, num_paths)
      → coherently sum paths: channel[:, 0, :, :].sum(-1)
    """
    channel = np.asarray(dataset.channel)

    if channel.ndim == 4:
        # Both freq and time domain have 4 dims.
        # If last dim = 1 it's freq-domain subcarrier; else time-domain paths.
        if channel.shape[-1] == 1:
            h = channel[:, 0, :, 0]          # freq-domain: take subcarrier 0
        else:
            h = channel[:, 0, :, :].sum(-1)  # time-domain: coherent path sum
    elif channel.ndim == 3:
        h = channel[:, 0, :]
    elif channel.ndim == 2:
        h = channel
    else:
        raise ValueError(f"Unexpected channel shape: {channel.shape}")

    return h.astype(np.complex64)


def _compute_velocities(positions: np.ndarray) -> np.ndarray:
    """Compute causal first differences from current and previous XY positions.

    The first point in each row has no previous observation and is assigned
    zero displacement. A forward difference would reveal a future position.
    """
    velocities = np.zeros_like(positions, dtype=np.float32)
    velocities[1:] = positions[1:] - positions[:-1]
    return velocities


def _build_row_trajectories(
    row_indices_list: list[np.ndarray],
    positions_xy: np.ndarray,
    beam_indices: np.ndarray,
    t_window: int,
    n_future: int,
    min_row_length: int,
    return_meta: bool = False,
) -> tuple:
    """Build sliding-window samples from row-wise user indices.

    Args:
        return_meta: If True, also return a list of per-window metadata dicts
            with keys ``group_id`` (local index in ``row_indices_list``),
            ``start_off`` (window start offset within the row),
            ``vx_t0`` and ``vy_t0`` (velocity at the window's first timestep,
            computed from the full source-row velocity array).

    Returns:
        4-tuple ``(inputs, pos_targets, beam_targets, channel_idx_targets)``
        when ``return_meta=False``; 5-tuple with an additional list of dicts
        when ``return_meta=True``.
    """
    inputs_list: list[np.ndarray] = []
    pos_targets: list[np.ndarray] = []
    beam_targets: list[np.ndarray] = []
    channel_idx_targets: list[np.ndarray] = []
    meta_list: list[dict] = []

    total_len = t_window + n_future

    for group_id, row_idxs in enumerate(row_indices_list):
        if len(row_idxs) < max(min_row_length, total_len):
            continue

        row_pos = positions_xy[row_idxs]
        row_beams = beam_indices[row_idxs]
        row_vel = _compute_velocities(row_pos)
        row_features = np.concatenate([row_pos, row_vel], axis=1)

        for start in range(0, len(row_idxs) - total_len + 1):
            end_in = start + t_window
            end_out = end_in + n_future

            inputs_list.append(row_features[start:end_in])
            pos_targets.append(row_pos[end_in:end_out])
            beam_targets.append(row_beams[end_in:end_out])
            channel_idx_targets.append(row_idxs[end_in:end_out])

            if return_meta:
                meta_list.append({
                    "group_id":  group_id,
                    "start_off": start,
                    "vx_t0":     float(row_vel[start, 0]),
                    "vy_t0":     float(row_vel[start, 1]),
                })

    if not inputs_list:
        raise RuntimeError("No trajectory windows could be built from DeepMIMO rows.")

    core = (
        np.stack(inputs_list),
        np.stack(pos_targets),
        np.stack(beam_targets),
        np.stack(channel_idx_targets),
    )
    if return_meta:
        return core + (meta_list,)
    return core


def _normalize_features(
    inputs: np.ndarray,
    target_positions: np.ndarray,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize (x, y, vx, vy) features using train-set statistics."""
    if mean is None or std is None:
        flat = inputs.reshape(-1, inputs.shape[-1])
        mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)

    norm_inputs = (inputs - mean) / std
    pos_mean = mean[:2]
    pos_std = std[:2]
    norm_targets = (target_positions - pos_mean) / pos_std
    return norm_inputs, norm_targets, mean, std


def _split_row_groups(
    row_groups: list[np.ndarray], train_ratio: float, val_ratio: float, seed: int
) -> tuple[tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]], dict[str, list[int]]]:
    """Split complete receiver rows before constructing any overlapping windows."""
    if not 0.0 < train_ratio < 1.0 or not 0.0 < val_ratio < 1.0 or train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio and val_ratio must be positive and sum to less than 1")
    order = np.random.default_rng(seed).permutation(len(row_groups))
    train_end = int(len(order) * train_ratio)
    val_end = train_end + int(len(order) * val_ratio)
    partitions = (order[:train_end], order[train_end:val_end], order[val_end:])
    names = ("train", "validation", "test")
    split_ids = {name: [int(i) for i in part] for name, part in zip(names, partitions)}
    split_groups = tuple([[row_groups[int(i)] for i in part] for part in partitions])
    return split_groups, split_ids


def _build_disjoint_row_splits(
    row_groups: list[np.ndarray],
    positions_xy: np.ndarray,
    beam_indices: np.ndarray,
    config: dict[str, Any],
    return_meta: bool = False,
) -> tuple:
    """Split by whole receiver row, then make windows independently per split.

    Args:
        return_meta: If True, also return ``all_meta`` and ``all_row_groups``
            needed for validation.  The return tuple is then 9 elements instead
            of the standard 7.

    Returns:
        Standard 7-tuple ``(inputs, pos_targets, beam_targets, channel_idx,
        (train_idx, val_idx, test_idx), row_counts, row_ids)`` when
        ``return_meta=False``; extends to a 9-tuple by appending
        ``all_meta`` and ``all_row_groups`` when ``return_meta=True``.
    """
    groups, row_ids = _split_row_groups(
        row_groups,
        config.get("train_ratio", 0.6),
        config.get("val_ratio", 0.2),
        config.get("seed", 42),
    )
    parts = []
    row_counts = {}
    all_meta: dict[str, list[dict]] = {}
    all_row_groups: dict[str, list[np.ndarray]] = {}

    for name, split_groups in zip(("train", "val", "test"), groups):
        row_counts[name] = len(split_groups)
        if return_meta:
            all_row_groups[name] = split_groups
        if not split_groups:
            raise RuntimeError(f"The {name} split has no receiver rows.")

        result = _build_row_trajectories(
            split_groups,
            positions_xy,
            beam_indices,
            t_window=config["T"],
            n_future=config["N"],
            min_row_length=config.get("min_row_length", 20),
            return_meta=return_meta,
        )

        if return_meta:
            *four_arrays, meta = result
            parts.append(tuple(four_arrays))
            all_meta[name] = meta
        else:
            parts.append(result)

    arrays = [tuple(np.concatenate([part[i] for part in parts], axis=0) for i in range(4))]
    lengths = [len(part[0]) for part in parts]
    a, b, c = lengths
    indices = (
        np.arange(a),
        np.arange(a, a + b),
        np.arange(a + b, a + b + c),
    )
    core = (*arrays[0], indices, row_counts, row_ids)
    if return_meta:
        return core + (all_meta, all_row_groups)
    return core


def _load_deepmimo_dataset(config: dict[str, Any]) -> Any:
    """Download and compute channels for a DeepMIMO scenario.

    Handles both suburban (O1_28, BS3) and urban city scenarios
    (city_9_sanfrancisco_3p5, BS0). Merges all RX sets for the target
    transmitter, selects rows up to max_users, computes time-domain channels.

    Returns:
        Namespace with .channels, .positions_xy, .bs_xy, .row_groups
    """
    import deepmimo as dm

    scenario = config["scenario"]
    try:
        dm.download(scenario)
    except Exception:
        pass

    macro = dm.load(scenario)

    # Find all datasets for the target TX set
    target_tx_set = config.get("tx_set_idx", 0)
    target_datasets = [
        ds for ds in macro.datasets
        if ds._data.get("txrx", {}).get("tx_set_id") == target_tx_set
    ]
    if not target_datasets:
        print(f"[DeepMIMO] tx_set_id={target_tx_set} not found. Using first dataset.")
        target_datasets = [macro.datasets[0]]

    total_avail = sum(len(np.asarray(d.rx_pos)) for d in target_datasets)
    tag = config.get("tx_set_name", f"BS{target_tx_set}")
    print(f"[DeepMIMO] Found {len(target_datasets)} RX sets for {tag} "
          f"(total available users: {total_avail})")

    min_row_length = config.get("min_row_length", 20)
    total_len = config["T"] + config["N"]
    max_users = config.get("max_users", 10000)
    seed = config.get("seed", 42)

    # Build valid row groups across all RX sets
    all_rows_with_ds: list[tuple[Any, np.ndarray]] = []
    for ds in target_datasets:
        rows = _get_row_index_groups(ds, config.get("row_stride", 1))
        for r in rows:
            if len(r) >= max(min_row_length, total_len):
                all_rows_with_ds.append((ds, r))

    if not all_rows_with_ds:
        raise RuntimeError(
            f"No valid rows found for {scenario} tx_set_id={target_tx_set}. "
            f"Check tx_set_idx in config."
        )

    # Shuffle for spatial diversity then select up to max_users
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(all_rows_with_ds))

    selected: list[tuple[Any, np.ndarray]] = []
    total_selected = 0
    for i in order:
        ds, row = all_rows_with_ds[i]
        if total_selected + len(row) <= max_users:
            selected.append((ds, row))
            total_selected += len(row)
        if total_selected >= int(max_users * 0.95):
            break

    if not selected:
        ds, row = all_rows_with_ds[0]
        selected = [(ds, row[:max_users])]
        total_selected = len(selected[0][1])

    print(f"[DeepMIMO] Selected {len(selected)} rows, "
          f"{total_selected} users")

    # Group by dataset, trim each, compute channels, then reassemble
    from collections import defaultdict
    ds_to_rows: dict = defaultdict(list)
    for ds, row in selected:
        ds_to_rows[id(ds)].append((ds, row))

    ch_params = dm.ChannelParameters()
    ch_params.bs_antenna.shape = [config["N_ant"], 1]
    ch_params.bs_antenna.spacing = 0.5
    ch_params.ue_antenna.shape = [1, 1]
    ch_params.ofdm.subcarriers = 1
    ch_params.ofdm.selected_subcarriers = [0]
    ch_params.freq_domain = False   # time-domain: no path-clipping zeros

    channels_list: list[np.ndarray] = []
    positions_list: list[np.ndarray] = []
    final_rows: list[np.ndarray] = []
    compact_offset = 0

    for ds_id, rows_for_ds in ds_to_rows.items():
        ds = rows_for_ds[0][0]
        raw_rows = [r for _, r in rows_for_ds]

        all_idxs = np.sort(np.unique(np.concatenate(raw_rows)))
        trimmed = ds.trim(idxs=all_idxs) if hasattr(ds, "trim") else ds
        trimmed.compute_channels(ch_params)

        h = _extract_effective_channel(trimmed)
        pos = np.asarray(trimmed.rx_pos, dtype=np.float32)[:, :2]
        channels_list.append(h)
        positions_list.append(pos)

        idx_map = {old: new + compact_offset for new, old in enumerate(all_idxs)}
        for raw_row in raw_rows:
            final_rows.append(
                np.array([idx_map[i] for i in raw_row], dtype=np.int64)
            )
        compact_offset += len(all_idxs)

    channels = np.concatenate(channels_list, axis=0)
    positions_xy = np.concatenate(positions_list, axis=0)
    bs_xy = np.asarray(target_datasets[0].tx_pos, dtype=np.float32)[0, :2]

    class _Result:
        pass
    result = _Result()
    result.channels = channels
    result.positions_xy = positions_xy
    result.bs_xy = bs_xy
    result.row_groups = final_rows
    return result


def _get_row_index_groups(dataset: Any, row_stride: int) -> list[np.ndarray]:
    """Group receiver indices by grid row for trajectory simulation.

    Tries three strategies in order:
    1. Use grid_size metadata from scene (structured outdoor scenarios).
    2. Infer rows from Y-coordinate jumps (semi-structured grids).
    3. Artificial city-block rows: sort by (y, x) and chunk into fixed-length
       segments of 50 users — handles irregular urban layouts with no grid.
    """
    rx_pos = np.asarray(dataset.rx_pos)
    num_rx = len(rx_pos)

    # --- Strategy 1: scene grid_size metadata ---
    grid_size = None
    scene = dataset._data.get("scene", None) if hasattr(dataset, "_data") else None
    if scene is not None:
        grid_size = getattr(scene, "grid_size", None)

    if grid_size is not None and len(grid_size) >= 2:
        n_cols = int(grid_size[0])
        n_rows = int(grid_size[1])
        rows: list[np.ndarray] = []
        for row in range(0, n_rows, row_stride):
            row_idxs = np.arange(row * n_cols, (row + 1) * n_cols, dtype=np.int64)
            row_idxs = row_idxs[row_idxs < num_rx]
            if len(row_idxs) > 0:
                rows.append(row_idxs)
        if rows:
            return rows

    # --- Strategy 2: Y-coordinate jump detection ---
    xy = rx_pos[:, :2]
    order = np.lexsort((xy[:, 0], xy[:, 1]))   # sort by Y then X
    sorted_y = xy[order, 1]
    y_diff = np.abs(np.diff(sorted_y))
    if np.any(y_diff > 1e-4):
        min_spacing = np.min(y_diff[y_diff > 1e-4])
        breaks = np.where(y_diff > min_spacing * 0.5)[0] + 1
        split_points = np.concatenate([[0], breaks, [num_rx]])
        rows = []
        for i in range(0, len(split_points) - 1, row_stride):
            segment = order[split_points[i]: split_points[i + 1]]
            if len(segment) > 0:
                rows.append(segment.astype(np.int64))
        # If we got enough rows use them
        if len(rows) >= 10:
            return rows

    # --- Strategy 3: Artificial city-block rows (urban / irregular layout) ---
    # Sort all users by (y, x) and chunk into fixed-length segments.
    # Each chunk simulates a group of users walking along a city block.
    print("[DeepMIMO] Using artificial city-block row grouping (urban scenario).")
    city_row_len = 50
    order_city = np.lexsort((xy[:, 0], xy[:, 1]))
    rows = []
    for start in range(0, num_rx, city_row_len * row_stride):
        chunk = order_city[start: start + city_row_len]
        if len(chunk) > 0:
            rows.append(chunk.astype(np.int64))
    return rows


def _make_synthetic_channels(
    positions_xy: np.ndarray,
    bs_xy: np.ndarray,
    N_ant: int,
) -> np.ndarray:
    """Generate steering-vector channels based on geometry.

    Args:
        positions_xy: User positions ``(num_users, 2)``.
        bs_xy: Base-station position ``(2,)``.
        N_ant: Number of BS antennas.

    Returns:
        Complex channel matrix ``(num_users, N_ant)``.
    """
    directions = positions_xy - bs_xy[None, :]
    angles = np.arctan2(directions[:, 1], directions[:, 0])  # (num_users,)
    n = np.arange(N_ant)[None, :]                            # (1, N_ant)
    phase = np.pi * np.sin(angles)[:, None] * n              # (num_users, N_ant)
    channels = (np.exp(1j * phase) / np.sqrt(N_ant)).astype(np.complex64)
    return channels


def _sanity_check_beams(beam_indices: np.ndarray, tag: str = "") -> None:
    """Print beam label distribution stats and warn if labels are degenerate.

    Args:
        beam_indices: Flat array of beam label integers.
        tag: Label string for the print output.
    """
    unique, counts = np.unique(beam_indices, return_counts=True)
    print(f"[{tag}] Beam label sanity check:")
    print(f"  Num unique beams   : {len(unique)} / {beam_indices.max() + 1}")
    print(f"  Most common beam   : {unique[counts.argmax()]} "
          f"({counts.max() / len(beam_indices) * 100:.1f}%)")
    print(f"  Least common beam  : {unique[counts.argmin()]} "
          f"({counts.min() / len(beam_indices) * 100:.1f}%)")
    print(f"  Random-guess baseline would be: {100 / max(len(unique), 1):.1f}%")
    if len(unique) < 5:
        print(f"  WARNING: Only {len(unique)} unique beam labels — "
              "data pipeline is likely broken!")


def _build_synthetic_datasets(config: dict[str, Any]) -> TrajectoryDatasetBundle:
    """Build synthetic trajectory data when DeepMIMO is unavailable."""
    t_window = config["T"]
    n_future = config["N"]
    row_len = max(30, t_window + n_future + 5)
    num_rows = 100

    codebook = generate_dft_codebook(config["N_ant"], config["num_beams"])

    # Structured street layout: users walk along rows (x varies, y fixed per row)
    x_coords = np.tile(np.linspace(-200, 200, row_len), num_rows)
    y_coords = np.repeat(np.linspace(-50, 50, num_rows), row_len)
    positions_xy = np.stack([x_coords, y_coords], axis=1).astype(np.float32)
    bs_xy = np.array([0.0, 0.0], dtype=np.float32)

    # Steering-vector channels — beam labels have spatial structure
    channels = _make_synthetic_channels(positions_xy, bs_xy, config["N_ant"])
    beam_indices = compute_beam_indices(channels, codebook)
    _sanity_check_beams(beam_indices, tag="synthetic")

    row_groups = [
        np.arange(i * row_len, (i + 1) * row_len, dtype=np.int64)
        for i in range(num_rows)
    ]
    inputs, target_pos, target_beams, channel_idx, (train_idx, val_idx, test_idx), row_counts, row_ids = _build_disjoint_row_splits(
        row_groups, positions_xy, beam_indices, config
    )

    print("WARNING: Building an explicitly requested synthetic dataset.")
    return _finalize_splits(
        inputs,
        target_pos,
        target_beams,
        channel_idx,
        train_idx,
        val_idx,
        test_idx,
        codebook,
        channels,
        bs_xy,
        cache_file=None,
        split_metadata={
            "split_unit": "receiver_row",
            "rows": row_counts,
            "row_group_ids": row_ids,
            "seed": int(config.get("seed", 42)),
            "train_ratio": float(config.get("train_ratio", 0.6)),
            "validation_ratio": float(config.get("val_ratio", 0.2)),
            "source": "synthetic_explicit",
        },
    )


def _validate_target_pos_normalisation(
    raw_tp: np.ndarray,
    norm_tp: np.ndarray,
    pos_mean: np.ndarray,
    pos_std: np.ndarray,
    split_name: str,
) -> None:
    """Assert that normalised target positions exactly match the inverse transform.

    Verifies: ``norm_tp == (raw_tp - pos_mean) / pos_std``

    Args:
        raw_tp:     Raw (un-normalised) target positions ``(N, N_future, 2)``.
        norm_tp:    Normalised target positions ``(N, N_future, 2)``.
        pos_mean:   XY normalisation mean ``(2,)`` — equals ``feature_mean[:2]``.
        pos_std:    XY normalisation std  ``(2,)`` — equals ``feature_std[:2]``.
        split_name: Label used in the assertion message.

    Raises:
        AssertionError: if the maximum absolute error exceeds ``1e-4``.
    """
    expected = (raw_tp - pos_mean) / pos_std
    max_err  = float(np.abs(expected - norm_tp).max())
    assert max_err < 1e-4, (
        f"{split_name} target_pos normalisation identity failed: "
        f"max_err={max_err:.6f} (expected < 1e-4)"
    )
    print(f"  target_pos {split_name}: PASSED (max_err={max_err:.2e})")


def _finalize_splits(
    inputs: np.ndarray,
    target_pos: np.ndarray,
    target_beams: np.ndarray,
    channel_idx: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    codebook: np.ndarray,
    channels: np.ndarray,
    bs_xy: np.ndarray,
    cache_file: Path | None = None,
    split_metadata: dict[str, Any] | None = None,
    validate: bool = False,
) -> TrajectoryDatasetBundle:
    """Normalize features and build dataset bundle.

    Args:
        validate: When True, run ``_validate_target_pos_normalisation`` for
            all three splits immediately after normalisation, while raw target
            positions are still in scope.  Any mismatch raises ``AssertionError``
            before the cache is written.
    """
    split_metadata = dict(split_metadata or {})
    split_metadata["window_counts"] = {
        "train": int(len(train_idx)),
        "validation": int(len(val_idx)),
        "test": int(len(test_idx)),
    }
    split_metadata["python_version"] = platform.python_version()
    split_metadata["numpy_version"] = np.__version__
    split_metadata["channels_shape"] = list(channels.shape)
    split_metadata["codebook_shape"] = list(codebook.shape)
    try:
        from importlib.metadata import version
        for package in ("torch", "deepmimo", "PyYAML"):
            try:
                split_metadata[f"{package}_version"] = version(package)
            except Exception:
                split_metadata[f"{package}_version"] = "unavailable"
    except Exception:
        pass
    train_inputs, train_targets, mean, std = _normalize_features(
        inputs[train_idx], target_pos[train_idx]
    )
    val_inputs, val_targets, _, _ = _normalize_features(
        inputs[val_idx], target_pos[val_idx], mean, std
    )
    test_inputs, test_targets, _, _ = _normalize_features(
        inputs[test_idx], target_pos[test_idx], mean, std
    )

    if validate:
        # Raw target positions are still in scope here; after the dicts below
        # they are no longer accessible as separate arrays.
        _validate_target_pos_normalisation(
            target_pos[train_idx], train_targets, mean[:2], std[:2], "train"
        )
        _validate_target_pos_normalisation(
            target_pos[val_idx], val_targets, mean[:2], std[:2], "val"
        )
        _validate_target_pos_normalisation(
            target_pos[test_idx], test_targets, mean[:2], std[:2], "test"
        )

    train_data = {
        "inputs": train_inputs,
        "target_positions": train_targets,
        "target_beams": target_beams[train_idx],
        "channel_indices": channel_idx[train_idx],
    }
    val_data = {
        "inputs": val_inputs,
        "target_positions": val_targets,
        "target_beams": target_beams[val_idx],
        "channel_indices": channel_idx[val_idx],
    }
    test_data = {
        "inputs": test_inputs,
        "target_positions": test_targets,
        "target_beams": target_beams[test_idx],
        "channel_indices": channel_idx[test_idx],
    }

    if cache_file is not None:
        temp_cache = cache_file.with_suffix(cache_file.suffix + ".tmp")
        with open(temp_cache, "wb") as f:
            pickle.dump(
                {
                    "train": train_data,
                    "val": val_data,
                    "test": test_data,
                    "codebook": codebook,
                    "channels": channels,
                    "bs_xy": bs_xy,
                    "pos_mean": mean[:2],
                    "pos_std": std[:2],
                    "feature_mean": mean,
                    "feature_std": std,
                    "split_metadata": split_metadata,
                },
                f,
            )
        temp_cache.replace(cache_file)

    return TrajectoryDatasetBundle(
        train=TrajectoryDataset(**train_data),
        val=TrajectoryDataset(**val_data),
        test=TrajectoryDataset(**test_data),
        codebook=codebook,
        channels=channels,
        bs_xy=bs_xy,
        pos_mean=mean[:2],
        pos_std=std[:2],
        feature_mean=mean,
        feature_std=std,
        split_metadata=split_metadata,
    )


def build_datasets(
    config: dict[str, Any],
    project_root: Path | None = None,
    return_meta: bool = False,
    validate: bool = False,
) -> "TrajectoryDatasetBundle | tuple":
    """Load DeepMIMO data and build train/val/test trajectory datasets.

    Args:
        config: Hyperparameter dictionary from ``config.yaml``.
        project_root: Optional project root for cache paths.
        return_meta: When True, return a 4-tuple
            ``(bundle, all_meta, all_row_groups, positions_xy)`` instead of
            just ``bundle``.  ``all_meta`` maps split names to per-window
            metadata lists (see ``_build_row_trajectories``).
            ``all_row_groups`` maps split names to the lists of source-row
            index arrays.  ``positions_xy`` is the full ``(N_users, 2)``
            raw-position array required for source-to-feature validation.
            Requires a fresh DeepMIMO build; raises ``RuntimeError`` when a
            valid cache already exists (the cache does not store row-level
            source data).
        validate: When True, run ``_validate_target_pos_normalisation`` for all
            three splits inside ``_finalize_splits`` before writing the cache.

    Returns:
        ``TrajectoryDatasetBundle`` when ``return_meta=False`` (default).
        ``(TrajectoryDatasetBundle, all_meta, all_row_groups, positions_xy)``
        when ``return_meta=True``.
    """
    import os, sys
    # Fix Windows console encoding — deepmimo prints Unicode (Δ etc.) that
    # crashes on cp1252 terminals and causes a false fallback to synthetic data.
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if project_root is None:
        project_root = Path(__file__).resolve().parents[1]

    cache_dir = project_root / config.get("cache_dir", "data/cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_version = config.get("dataset_version", "rowsplit_v3_causal")
    cache_file = cache_dir / (
        f"{config['scenario']}_{config.get('tx_set_name', 'BS3')}_{cache_version}_"
        f"T{config['T']}_N{config['N']}.pkl"
    )

    if config.get("use_synthetic", False):
        return _build_synthetic_datasets(config)

    if cache_file.exists():
        # return_meta=True requires source-level data that is not stored in the
        # cache.  Raise immediately rather than silently deleting valid data.
        if return_meta:
            raise RuntimeError(
                f"return_meta=True requires building from source data, but a valid "
                f"cache already exists at:\n  {cache_file}\n"
                "Delete or rename that file to trigger a full rebuild, then retry."
            )
        try:
            with open(cache_file, "rb") as f:
                cached = pickle.load(f)
            required = {"train", "val", "test", "codebook", "channels", "bs_xy", "split_metadata", "feature_mean", "feature_std"}
            if not required.issubset(cached):
                raise ValueError(f"Cache is missing keys: {sorted(required - set(cached))}")
            for split in ("train", "val", "test"):
                payload = cached[split]
                fields = {"inputs", "target_positions", "target_beams", "channel_indices"}
                if not fields.issubset(payload):
                    raise ValueError(f"Cache split {split!r} is incomplete")
                if len(payload["inputs"]) != len(payload["target_beams"]) or len(payload["inputs"]) == 0:
                    raise ValueError(f"Cache split {split!r} has inconsistent or empty arrays")
            return TrajectoryDatasetBundle(
                train=TrajectoryDataset(**cached["train"]),
                val=TrajectoryDataset(**cached["val"]),
                test=TrajectoryDataset(**cached["test"]),
                codebook=cached["codebook"],
                channels=cached["channels"],
                bs_xy=cached["bs_xy"],
                pos_mean=cached.get("pos_mean"),
                pos_std=cached.get("pos_std"),
                feature_mean=cached.get("feature_mean"),
                feature_std=cached.get("feature_std"),
                split_metadata=cached.get("split_metadata"),
            )
        except Exception as exc:
            print(f"[build_datasets] Invalid cache {cache_file}: {exc}; rebuilding it.")
            cache_file.unlink(missing_ok=True)

    try:
        import deepmimo as dm  # noqa: F401
    except ImportError:
        raise RuntimeError(
            "DeepMIMO is not installed. Refusing to substitute synthetic data for "
            f"the requested scenario {config['scenario']!r}; set use_synthetic=true "
            "only for an explicitly synthetic experiment."
        )

    import deepmimo as dm

    result = _load_deepmimo_dataset(config)
    channels = result.channels
    positions_xy = result.positions_xy
    bs_xy = result.bs_xy
    row_groups = list(result.row_groups)

    # ---- Optional: merge a second scenario (e.g. O1_3p5) ----
    scenario_2 = config.get("scenario_2", None)
    if scenario_2:
        print(f"\n[build_datasets] Merging secondary scenario: {scenario_2}")
        config2 = dict(config)
        config2["scenario"] = scenario_2
        result2 = _load_deepmimo_dataset(config2)
        n_primary = len(channels)
        row_groups.extend([np.asarray(group, dtype=np.int64) + n_primary for group in result2.row_groups])
        positions_xy = np.concatenate([positions_xy, result2.positions_xy], axis=0)
        channels = np.concatenate([channels, result2.channels], axis=0)

    codebook = generate_dft_codebook(config["N_ant"], config["num_beams"])
    beam_indices = compute_beam_indices(channels, codebook)
    _sanity_check_beams(beam_indices, tag=config.get("scenario", "DeepMIMO"))
    if len(np.unique(beam_indices)) < 10:
        raise RuntimeError("Beam-label generation produced fewer than 10 distinct beams.")

    def _make_split_meta(rc, ri):
        return {
            "split_unit":      "receiver_row",
            "rows":            rc,
            "row_group_ids":   ri,
            "seed":            int(config.get("seed", 42)),
            "train_ratio":     float(config.get("train_ratio", 0.6)),
            "validation_ratio":float(config.get("val_ratio", 0.2)),
            "scenario":        config.get("scenario"),
            "tx_set_idx":      config.get("tx_set_idx"),
            "num_antennas":    config.get("N_ant"),
            "num_beams":       config.get("num_beams"),
            "codebook":        "unit_norm_ula_dft_columns",
            "beam_gain":       "abs(conj(channel_row) @ codebook_column)^2",
            "snr_db":          config.get("snr_db"),
            "num_paths":       config.get("num_paths"),
            "max_users":       config.get("max_users"),
            "row_stride":      config.get("row_stride"),
            "input_steps":     config.get("T"),
            "prediction_steps":config.get("N"),
        }

    if return_meta:
        (inputs, target_pos, target_beams, channel_idx,
         (train_idx, val_idx, test_idx), row_counts, row_ids,
         all_meta, all_row_groups) = _build_disjoint_row_splits(
            row_groups, positions_xy, beam_indices, config, return_meta=True
        )
        print(f"[build_datasets] Receiver rows per split: {row_counts}")
        bundle = _finalize_splits(
            inputs, target_pos, target_beams, channel_idx,
            train_idx, val_idx, test_idx,
            codebook, channels, bs_xy,
            cache_file=cache_file,
            split_metadata=_make_split_meta(row_counts, row_ids),
            validate=validate,
        )
        return bundle, all_meta, all_row_groups, positions_xy
    else:
        (inputs, target_pos, target_beams, channel_idx,
         (train_idx, val_idx, test_idx), row_counts, row_ids) = _build_disjoint_row_splits(
            row_groups, positions_xy, beam_indices, config, return_meta=False
        )
        print(f"[build_datasets] Receiver rows per split: {row_counts}")
        return _finalize_splits(
            inputs, target_pos, target_beams, channel_idx,
            train_idx, val_idx, test_idx,
            codebook, channels, bs_xy,
            cache_file=cache_file,
            split_metadata=_make_split_meta(row_counts, row_ids),
            validate=validate,
        )
