"""Build v3 stride-matched windows on the guarded spatial split."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pilot_checks import gains

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "data" / "o1_28_rowsplit_v3_pilot.npz"
SPLIT = HERE / "data" / "guarded_spatial_split_20m_g5m_v2.npz"
OUT = HERE / "data" / "matched_windows_v2"
HIST, FUT = 10, 5
SPLIT_NAMES = {0: "train", 1: "val", 2: "test"}


def main(source: Path = SOURCE, split_path: Path = SPLIT, output_dir: Path = OUT) -> None:
    with np.load(source) as d:
        pos = d["pos"][:, :2].astype(np.float32)
        h = d["h"]
        row = d["row"].astype(np.int32)
        W = d["W"]
    with np.load(split_path) as d:
        partition = d["partition"].astype(np.int8)
    if len(partition) != len(pos):
        raise ValueError("Guarded split and cache lengths differ")
    beam_label = gains(h, W).argmax(axis=1).astype(np.int64)
    output_dir.mkdir(parents=True, exist_ok=True)

    for stride in (1, 5, 10):
        raw: dict[str, dict[str, list[np.ndarray]]] = {
            name: {key: [] for key in ("x", "pos", "beam", "cidx")}
            for name in SPLIT_NAMES.values()
        }
        for r in np.unique(row):
            ids = np.flatnonzero(row == r)[::stride]
            p = pos[ids]
            delta = np.zeros_like(p)
            delta[1:] = p[1:] - p[:-1]
            labels = partition[ids]
            # Do not let a partition's first feature encode a coordinate from
            # the preceding partition (or a guarded-out gap).
            delta[1:][labels[1:] != labels[:-1]] = 0.0
            feat = np.concatenate([p, delta], axis=1)
            for start in range(max(0, len(ids) - HIST - FUT + 1)):
                span = labels[start:start + HIST + FUT]
                if len(span) != HIST + FUT or np.any(span != span[0]):
                    continue
                name = SPLIT_NAMES.get(int(span[0]))
                if name is None:
                    continue
                in_end = start + HIST
                out_end = in_end + FUT
                raw[name]["x"].append(feat[start:in_end])
                raw[name]["pos"].append(p[in_end:out_end])
                raw[name]["beam"].append(beam_label[ids[in_end:out_end]])
                raw[name]["cidx"].append(ids[in_end:out_end])

        arrays: dict[str, dict[str, np.ndarray]] = {}
        for name, fields in raw.items():
            arrays[name] = {
                key: np.stack(value) if value else np.empty((0,), dtype=np.float32)
                for key, value in fields.items()
            }
        if not len(arrays["train"]["x"]):
            raise ValueError(f"Stride {stride}: no training windows")
        train_x = arrays["train"]["x"].reshape(-1, 4)
        train_pos = arrays["train"]["pos"].reshape(-1, 2)
        f_mean = train_x.mean(axis=0).astype(np.float32)
        f_std = train_x.std(axis=0).astype(np.float32)
        f_std[f_std < 1e-8] = 1.0
        p_mean = train_pos.mean(axis=0).astype(np.float32)
        p_std = train_pos.std(axis=0).astype(np.float32)
        p_std[p_std < 1e-8] = 1.0

        payload: dict[str, np.ndarray] = {
            "feature_mean": f_mean, "feature_std": f_std,
            "pos_mean": p_mean, "pos_std": p_std,
            "codebook": W,
        }
        counts = {}
        for name, fields in arrays.items():
            x = (fields["x"] - f_mean) / f_std if len(fields["x"]) else fields["x"]
            y_pos = (fields["pos"] - p_mean) / p_std if len(fields["pos"]) else fields["pos"]
            payload[f"x_{name}"] = x.astype(np.float32)
            payload[f"pos_{name}"] = y_pos.astype(np.float32)
            payload[f"beam_{name}"] = fields["beam"].astype(np.int64)
            payload[f"cidx_{name}"] = fields["cidx"].astype(np.int64)
            counts[name] = int(len(x))
        payload["channels"] = h
        out = output_dir / f"stride_{stride}.npz"
        np.savez_compressed(out, **payload)
        print(f"stride={stride}: windows={counts}; saved {out}")
        print(f"  feature std (raw units)={f_std}; position std={p_std}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--split-path", type=Path, default=SPLIT)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    main(args.source, args.split_path, args.output_dir)
