"""Export the paper's v3 causal row-split cache for NumPy pilot checks.

Reconstructs physical positions from the normalized sliding windows and
assigns source receiver-row IDs from the saved split manifest. Uses overlapping
future channel indices to identify row/window segment boundaries and verifies
the reconstruction before writing the NPZ.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
CACHE = PROJECT / "data/cache/rowsplit_v3_causal/O1_28_BS3_rowsplit_v3_causal_T10_N5.pkl"
OUT = Path(__file__).resolve().parent / "data" / "o1_28_rowsplit_v3_pilot.npz"
HIST, FUT = 10, 5


def assign(split: str, manifest_split: str, cache: dict,
           pos: np.ndarray, row_ids: np.ndarray, seen: np.ndarray) -> None:
    data = cache[split]
    idx = data["channel_indices"]
    inputs = data["inputs"]
    targets = data["target_positions"]
    # Consecutive windows from one source row share four of their five future
    # channel indices. This detects row boundaries without assuming that
    # different rows are contiguous in global channel storage.
    same_row = np.all(idx[:-1, 1:] == idx[1:, :-1], axis=1)
    cuts = np.r_[0, np.flatnonzero(~same_row) + 1, len(idx)]
    source_rows = cache["split_metadata"]["row_group_ids"][manifest_split]
    if len(cuts) - 1 != len(source_rows):
        raise ValueError(
            f"{split}: found {len(cuts)-1} window groups but manifest has "
            f"{len(source_rows)} rows"
        )

    mean = cache["feature_mean"][:2]
    std = cache["feature_std"][:2]
    pos_mean, pos_std = cache["pos_mean"], cache["pos_std"]
    for seg, row_id in enumerate(source_rows):
        first, end = int(cuts[seg]), int(cuts[seg + 1])
        first_target = idx[first, 0]
        row_start = int(first_target) - HIST
        n_windows = end - first
        n_points = n_windows + HIST + FUT - 1
        point_ids = np.arange(row_start, row_start + n_points, dtype=np.int64)
        if point_ids[0] < 0 or point_ids[-1] >= len(pos):
            raise ValueError(f"Row {row_id}: reconstructed indices out of bounds")

        for window_i in range(first, end):
            offset = window_i - first
            history_ids = row_start + offset + np.arange(HIST)
            future_ids = row_start + offset + HIST + np.arange(FUT)
            expected_future = idx[window_i]
            if not np.array_equal(future_ids, expected_future):
                raise ValueError(
                    f"Row {row_id}: future channel indices are not contiguous "
                    "in the reconstructed sample order"
                )
            history_xy = inputs[window_i, :, :2] * std + mean
            future_xy = targets[window_i] * pos_std + pos_mean
            for ids, xy in ((history_ids, history_xy), (future_ids, future_xy)):
                already = seen[ids]
                if np.any(already):
                    err = np.max(np.abs(pos[ids[already]] - xy[already]))
                    if err > 2e-3:
                        raise ValueError(f"Position overlap mismatch {err:g} m")
                pos[ids] = xy
                row_ids[ids] = int(row_id)
                seen[ids] = True


def main() -> None:
    if not CACHE.exists():
        raise FileNotFoundError(CACHE)
    with CACHE.open("rb") as f:
        cache = pickle.load(f)
    n = len(cache["channels"])
    pos = np.full((n, 2), np.nan, dtype=np.float32)
    row = np.full(n, -1, dtype=np.int32)
    seen = np.zeros(n, dtype=bool)
    for split, key in (("train", "train"), ("val", "validation"), ("test", "test")):
        assign(split, key, cache, pos, row, seen)
    if not seen.all():
        missing = np.flatnonzero(~seen)
        raise ValueError(f"Could not reconstruct {len(missing)} channel positions")
    if np.any(row < 0) or not np.isfinite(pos).all():
        raise ValueError("Position or row export contains invalid entries")

    train_rows = np.asarray(cache["split_metadata"]["row_group_ids"]["train"], dtype=np.int32)
    test_rows = np.asarray(cache["split_metadata"]["row_group_ids"]["test"], dtype=np.int32)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT, pos=pos, h=cache["channels"], row=row,
        train_rows=train_rows, test_rows=test_rows, W=cache["codebook"],
    )
    print(f"Wrote {OUT}")
    print(f"positions={pos.shape}, channels={cache['channels'].shape}, rows={len(np.unique(row))}")
    print(f"train_rows={len(train_rows)}, test_rows={len(test_rows)}, channel_spacing checks follow in pilot")


if __name__ == "__main__":
    main()
