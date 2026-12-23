"""Create and size-check a guarded spatial train/validation/test split.

Uses 20 m test tiles, a deterministic 80/20 row-disjoint train/validation
split on the remaining safe region, and a 5 m exclusion around test tiles.
It does not train models.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path

import numpy as np

from pilot_checks import exact_grid_neighbors

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "o1_28_rowsplit_v3_pilot.npz"
HIST, FUT = 10, 5


def main(tile_m: float, guard_m: float, seed: int, output_dir: Path | None = None) -> None:
    with np.load(DATA) as d:
        pos = d["pos"][:, :2].astype(np.float32)
        row = d["row"].astype(np.int32)

    tile_xy = np.floor(pos / tile_m).astype(np.int32)
    unique_tiles, inverse = np.unique(tile_xy, axis=0, return_inverse=True)
    rng = np.random.default_rng(seed)
    tile_order = rng.permutation(len(unique_tiles))
    n_test = max(1, round(0.2 * len(tile_order)))
    test_tiles = tile_order[:n_test]
    test_core = np.isin(inverse, test_tiles)
    test_ids = np.flatnonzero(test_core)
    other_ids = np.flatnonzero(~test_core)
    _, test_distance = exact_grid_neighbors(pos[test_ids], pos[other_ids], k=1,
                                             cell_size=10.0)
    safe_other = other_ids[test_distance[:, 0] >= guard_m]

    safe_rows = np.unique(row[safe_other])
    row_order = rng.permutation(safe_rows)
    n_val_rows = max(1, round(0.2 * len(row_order)))
    val_rows = row_order[:n_val_rows]
    train_rows = row_order[n_val_rows:]

    partition = np.full(len(pos), -1, dtype=np.int8)
    partition[test_ids] = 2
    partition[safe_other[np.isin(row[safe_other], train_rows)]] = 0
    partition[safe_other[np.isin(row[safe_other], val_rows)]] = 1

    counts: dict[str, dict[str, int]] = {}
    for stride in (1, 5, 10):
        windows = {"train": 0, "val": 0, "test": 0}
        for r in np.unique(row):
            ids = np.flatnonzero(row == r)[::stride]
            labels = partition[ids]
            for start in range(max(0, len(ids) - HIST - FUT + 1)):
                span = labels[start:start + HIST + FUT]
                if len(span) != HIST + FUT or np.any(span != span[0]):
                    continue
                name = {0: "train", 1: "val", 2: "test"}.get(int(span[0]))
                if name:
                    windows[name] += 1
        counts[str(stride)] = windows

    point_counts = {name: int(np.sum(partition == code))
                    for name, code in (("train", 0), ("val", 1), ("test", 2))}
    trainval_ids = np.flatnonzero((partition == 0) | (partition == 1))
    _, trainval_to_test = exact_grid_neighbors(pos[test_ids], pos[trainval_ids],
                                                k=1, cell_size=10.0)
    _, test_to_trainval = exact_grid_neighbors(pos[trainval_ids], pos[test_ids],
                                               k=1, cell_size=10.0)
    min_distances = {
        "train_validation_to_test_m": {
            "p10_m": float(np.percentile(trainval_to_test[:, 0], 10)),
            "median_m": float(np.median(trainval_to_test[:, 0])),
            "minimum_m": float(trainval_to_test[:, 0].min()),
        },
        "test_to_train_validation_m": {
            "p10_m": float(np.percentile(test_to_trainval[:, 0], 10)),
            "median_m": float(np.median(test_to_trainval[:, 0])),
            "minimum_m": float(test_to_trainval[:, 0].min()),
        },
    }

    custom_output = output_dir is not None
    if output_dir is None:
        output_dir = HERE / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_seed{seed}" if custom_output else "_v2"
    output = output_dir / f"guarded_spatial_split_{int(tile_m)}m_g{int(guard_m)}m{suffix}.npz"
    manifest_dir = output_dir if custom_output else HERE
    manifest_path = manifest_dir / f"guarded_spatial_split_{int(tile_m)}m_g{int(guard_m)}m{suffix}.json"
    np.savez_compressed(output, partition=partition, tile_xy=tile_xy,
                        row=row, pos=pos)
    manifest = {
        "source": "rowsplit_v3_causal O1_28 BS3 cache",
        "tile_width_m": tile_m, "guard_band_m": guard_m, "seed": seed,
        "tile_counts": {"train_validation": int(len(unique_tiles)-n_test),
                        "test": int(n_test)},
        "train_validation_row_counts": {"train": int(len(train_rows)),
                                         "val": int(len(val_rows))},
        "point_counts_after_guard": point_counts,
        "window_counts_history10_future5_by_stride": counts,
        "nearest_other_partition_distance_m": min_distances,
        "window_rule": "all 10 history and 5 future sampled points must belong to the same partition",
        "validation_rule": "row-disjoint from training; both remain at least guard_m from test points",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"\nWrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tile-m", type=float, default=20.0)
    parser.add_argument("--guard-m", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    main(args.tile_m, args.guard_m, args.seed, args.output_dir)
