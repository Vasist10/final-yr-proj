"""Go/no-go pilot for spatial leakage, lookup baselines, and array mismatch.

Input NPZ fields: pos (N,2), h (N,32), row (N,), train_rows, test_rows,
and W (32,32). The exporter in this folder creates a verified NPZ from the
saved project cache. This is a rough analytic impairment screen, not full-wave
electromagnetic simulation or antenna calibration.
"""
from __future__ import annotations

import sys
import argparse
import csv
from pathlib import Path

import numpy as np

KS = (1, 3, 5)
HIST, FUT, SNR = 10, 5, 10.0


def dft_codebook(n: int = 32) -> np.ndarray:
    k = np.arange(n)
    return np.exp(2j * np.pi * np.outer(k, k) / n) / np.sqrt(n)


def gains(h: np.ndarray, W: np.ndarray) -> np.ndarray:
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    return np.abs(h.conj() @ W) ** 2


def impaired(W: np.ndarray, bits: int | None = None, phase_deg: float = 0.0,
             gain_db: float = 0.0, coupling_db: float | None = None,
             seed: int = 0) -> np.ndarray:
    """Analytic hardware-error stand-in; not a substitute for full-wave EM."""
    n = W.shape[0]
    rng = np.random.default_rng(seed)
    amp, ph = np.abs(W), np.angle(W)
    if bits:
        step = 2 * np.pi / 2 ** bits
        ph = np.round(ph / step) * step
    ph = ph + np.deg2rad(phase_deg) * rng.standard_normal((n, 1))
    amp = amp * 10 ** (gain_db * rng.standard_normal((n, 1)) / 20)
    out = amp * np.exp(1j * ph)
    if coupling_db is not None:
        c = 10 ** (coupling_db / 20) * np.exp(1j * np.pi / 3)
        coupling = np.eye(n) + c * (np.eye(n, k=1) + np.eye(n, k=-1))
        out = coupling @ out
    return out / np.maximum(np.linalg.norm(out, axis=0, keepdims=True), 1e-12)


def windows(row: np.ndarray, idx_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of each history's last point and its five future samples."""
    last, future = [], []
    for receiver_row in idx_rows:
        ids = np.flatnonzero(row == receiver_row)  # global order is path order
        for start in range(len(ids) - HIST - FUT + 1):
            last.append(ids[start + HIST - 1])
            future.append(ids[start + HIST:start + HIST + FUT])
    return np.asarray(last, dtype=np.int64), np.asarray(future, dtype=np.int64)


def exact_grid_neighbors(train_pos: np.ndarray, query: np.ndarray, k: int = 5,
                         cell_size: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Exact k-NN with a NumPy spatial hash instead of an N-by-M distance matrix."""
    train_keys = np.floor(train_pos / cell_size).astype(np.int64)
    buckets: dict[tuple[int, int], list[int]] = {}
    for i, key in enumerate(train_keys):
        buckets.setdefault((int(key[0]), int(key[1])), []).append(i)
    query_keys = np.floor(query / cell_size).astype(np.int64)
    groups: dict[tuple[int, int], list[int]] = {}
    for i, key in enumerate(query_keys):
        groups.setdefault((int(key[0]), int(key[1])), []).append(i)

    indices = np.empty((len(query), k), dtype=np.int64)
    distances = np.empty((len(query), k), dtype=np.float64)
    for key, qids_list in groups.items():
        qids = np.asarray(qids_list, dtype=np.int64)
        q = query[qids]
        radius = 0
        while True:
            candidates = [
                idx for x in range(key[0] - radius, key[0] + radius + 1)
                for y in range(key[1] - radius, key[1] + radius + 1)
                for idx in buckets.get((x, y), ())
            ]
            if len(candidates) >= k:
                cand = np.asarray(candidates, dtype=np.int64)
                delta = q[:, None, :] - train_pos[cand][None, :, :]
                d2 = np.einsum("qcd,qcd->qc", delta, delta)
                nearest = np.argpartition(d2, k - 1, axis=1)[:, :k]
                chosen_d2 = np.take_along_axis(d2, nearest, axis=1)
                # A point outside the searched square is at least radius*cell
                # widths away from any query point in the center cell.
                if radius > 0 and np.all(chosen_d2.max(axis=1) < (radius * cell_size) ** 2):
                    ord_k = np.argsort(chosen_d2, axis=1)
                    nearest = np.take_along_axis(nearest, ord_k, axis=1)
                    chosen_d2 = np.take_along_axis(chosen_d2, ord_k, axis=1)
                    indices[qids] = cand[nearest]
                    distances[qids] = np.sqrt(chosen_d2)
                    break
            radius += 1
            if radius > 100:
                raise RuntimeError(f"Spatial hash failed to find {k} neighbours for cell {key}")
    return indices, distances


def knn_scores(train_pos: np.ndarray, train_lab: np.ndarray,
               query: np.ndarray, n_beams: int = 32, k: int = 5) -> np.ndarray:
    out = np.zeros((len(query), n_beams), dtype=np.float64)
    nn, dist = exact_grid_neighbors(train_pos, query, k=k)
    weights = 1.0 / (dist + 1e-3)
    for j in range(k):
        np.add.at(out, (np.arange(len(query)), train_lab[nn[:, j]]), weights[:, j])
    out += 1e-6 * (np.roll(out, 1, axis=1) + np.roll(out, -1, axis=1))
    return out


def nearest_training_distances(train_pos: np.ndarray, query_pos: np.ndarray) -> np.ndarray:
    """Exact 2-D nearest distance from the same spatial hash used by 5-NN."""
    _, distance = exact_grid_neighbors(train_pos, query_pos, k=1)
    return distance[:, 0]


def report(name: str, scores: np.ndarray, true_gain: np.ndarray) -> None:
    order = np.argsort(-scores, axis=1, kind="stable")
    best = true_gain.argmax(axis=1)
    full = np.log2(1 + SNR * true_gain.max(axis=1)).mean()
    line = f"  {name:<34}"
    for K in KS:
        candidates = order[:, :K]
        acc = (candidates == best[:, None]).any(axis=1).mean()
        se = np.log2(1 + SNR * np.take_along_axis(true_gain, candidates, axis=1).max(axis=1)).mean()
        line += f" | top{K} {acc:6.2%} SE {se / full:6.2%}"
    print(line)


def print_spacing(pos: np.ndarray, row: np.ndarray) -> None:
    within = []
    for r in np.unique(row):
        p = pos[row == r]
        if len(p) > 1:
            within.extend(np.linalg.norm(np.diff(p, axis=0), axis=1).tolist())
    dist = np.asarray(within)
    print("Within-row adjacent sample spacing (m): "
          f"median={np.median(dist):.4f}, p10={np.percentile(dist, 10):.4f}, "
          f"p90={np.percentile(dist, 90):.4f}, min={dist.min():.4f}, max={dist.max():.4f}")


def evaluate(pos: np.ndarray, h: np.ndarray, row: np.ndarray, W: np.ndarray,
             train_mask: np.ndarray, test_rows: np.ndarray,
             test_mask: np.ndarray, title: str) -> None:
    G = gains(h, W)
    label = G.argmax(axis=1)
    train_pos = pos[train_mask]
    test_pos = pos[test_mask]
    near = nearest_training_distances(train_pos, test_pos)
    print(f"\n{title}")
    print("  nearest training-point distance (m): "
          f"median={np.median(near):.4f}, p10={np.percentile(near, 10):.4f}, "
          f"p90={np.percentile(near, 90):.4f}, max={near.max():.4f}")

    last, future = windows(row, test_rows)
    keep = test_mask[future].all(axis=1) & test_mask[last]
    last, future = last[keep], future[keep]
    if len(last) == 0:
        print("  no test windows; change block size or split seed")
        return

    step = pos[last] - pos[last - 1]
    pred_pos = pos[last][:, None, :] + step[:, None, :] * np.arange(1, FUT + 1)[None, :, None]
    scores = knn_scores(train_pos, label[train_mask], pred_pos.reshape(-1, 2))
    target = future.reshape(-1)
    print(f"  windows={len(last)}")
    report("extrapolate position + 5-NN", scores, G[target])

    previous = np.repeat(label[last], FUT)
    beams = np.arange(W.shape[1])
    dist = np.minimum((beams - previous[:, None]) % len(beams),
                      (previous[:, None] - beams) % len(beams))
    report("keep last beam + neighbours", -dist.astype(float), G[target])

    cases = {
        "3-bit phase shifters": dict(bits=3),
        "2-bit phase shifters": dict(bits=2),
        "10 deg / 1 dB rms errors": dict(phase_deg=10, gain_db=1),
        "-15 dB coupling": dict(coupling_db=-15),
        "3-bit + errors + coupling": dict(bits=3, phase_deg=10, gain_db=1, coupling_db=-15),
    }
    print("  -- ideal-array predictor, impaired beam weights --")
    for name, kwargs in cases.items():
        Gx = gains(h, impaired(W, **kwargs))
        moved = (Gx.argmax(axis=1) != label).mean()
        report(f"{name} ({moved:.1%} labels move)", scores, Gx[target])


def evaluate_saved_gru(npz_path: Path, pos: np.ndarray, h: np.ndarray,
                       W: np.ndarray, prediction_root: Path) -> None:
    """Evaluate the existing ideal-array GRU shortlist on impaired gains."""
    cases = {
        "ideal": {},
        "3-bit phase shifters": dict(bits=3),
        "2-bit phase shifters": dict(bits=2),
        "10 deg / 1 dB rms errors": dict(phase_deg=10, gain_db=1),
        "-15 dB coupling": dict(coupling_db=-15),
        "3-bit + errors + coupling": dict(bits=3, phase_deg=10, gain_db=1, coupling_db=-15),
    }
    seed_results: dict[str, list[np.ndarray]] = {name: [] for name in cases}
    seeds = sorted(prediction_root.glob("seed_*/predictions.npz"))
    if not seeds:
        print(f"\nNo saved GRU predictions found under {prediction_root}; skipping network check")
        return

    for seed_path in seeds:
        with np.load(seed_path) as pred:
            logits = pred["logits"].reshape(-1, W.shape[1])
            channel_idx = pred["channel_indices"].reshape(-1).astype(np.int64)
        if logits.shape[0] != len(channel_idx):
            raise ValueError(f"Prediction/channel-index length mismatch in {seed_path}")
        order = np.argsort(-logits, axis=1, kind="stable")
        channels = h[channel_idx]
        for name, kwargs in cases.items():
            gain = gains(channels, impaired(W, **kwargs))
            full = np.log2(1 + SNR * gain.max(axis=1)).mean()
            row_metrics = []
            for K in KS:
                candidate = order[:, :K]
                acc = (candidate == gain.argmax(axis=1)[:, None]).any(axis=1).mean()
                selected = np.take_along_axis(gain, candidate, axis=1).max(axis=1)
                retention = np.log2(1 + SNR * selected).mean() / full
                row_metrics.extend([acc, retention])
            seed_results[name].append(np.asarray(row_metrics))

    print("\nSaved GRU, unchanged ideal-array logits evaluated against target gains")
    print("  entries are mean +/- seed std: Top-K inclusion, then Top-K SE retention")
    for name in cases:
        values = np.stack(seed_results[name])
        means, stds = values.mean(axis=0), values.std(axis=0, ddof=1) if len(values) > 1 else np.zeros(6)
        line = f"  {name:<29}"
        for i, K in enumerate(KS):
            line += (f" | K={K}: {means[2*i]:.2%}+/-{stds[2*i]:.2%}, "
                     f"SE {means[2*i+1]:.2%}+/-{stds[2*i+1]:.2%}")
        print(line)


def track(G: np.ndarray, row: np.ndarray, test_rows: np.ndarray,
          half: int = 1, stride: int = 1, resweep_period: int | None = None
          ) -> tuple[float, float, float, int]:
    """Tracker scored on the same valid one-step targets as the GRU windows.

    The initial full sweep and all warm-up/transition probes are charged to the
    measurement budget. Only receiver samples with a complete 10-step history
    and five-step label horizon contribute accuracy and spectral efficiency.
    """
    hit = se = full = 0.0
    measurements = transitions = 0
    n_beams = G.shape[1]
    offsets = np.arange(-half, half + 1)
    for receiver_row in test_rows:
        ids = np.flatnonzero(row == receiver_row)[::stride]
        if len(ids) < 2:
            continue
        beam = int(G[ids[0]].argmax())
        measurements += n_beams
        last_eval_index = len(ids) - FUT
        for k in range(1, last_eval_index + 1):
            sample_id = ids[k]
            if resweep_period is not None and k % resweep_period == 0:
                candidates = np.arange(n_beams)
            else:
                candidates = (beam + offsets) % n_beams
            beam = int(candidates[G[sample_id, candidates].argmax()])
            measurements += len(candidates)
            if k < HIST:
                continue
            hit += beam == int(G[sample_id].argmax())
            se += np.log2(1.0 + SNR * G[sample_id, beam])
            full += np.log2(1.0 + SNR * G[sample_id].max())
            transitions += 1
    if transitions == 0:
        raise ValueError("No row transitions available for tracker evaluation")
    return hit / transitions, se / full, measurements / transitions, transitions


def report_tracker(h: np.ndarray, row: np.ndarray, test_rows: np.ndarray,
                   W: np.ndarray, output_path: Path) -> None:
    G = gains(h, W)
    periods: tuple[int | None, ...] = (None, 5, 10, 20, 50)
    rows = []
    print("\nGreedy local tracker (startup and periodic exhaustive sweeps included)")
    print("  stride | half | resweep N | matched targets | Top-1 | SE retention | measurements/target")
    for stride in (1, 5, 10):
        for half in (1, 2):
            for period in periods:
                acc, retention, cost, n = track(
                    G, row, test_rows, half=half, stride=stride,
                    resweep_period=period)
                row_result = {
                    "stride": stride, "half": half,
                    "resweep_period": "never" if period is None else period,
                    "matched_targets": n, "top1": acc,
                    "se_retention": retention,
                    "measurements_per_target": cost,
                }
                rows.append(row_result)
                label = "never" if period is None else str(period)
                print(f"  {stride:>6} | {half:>4} | {label:>9} | {n:>15} | "
                      f"{acc:>5.2%} | {retention:>12.2%} | {cost:>20.2f}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved tracker sweep results to {output_path}")


def report_gru_k_curve(npz_path: Path, pos: np.ndarray, h: np.ndarray,
                       row: np.ndarray, W: np.ndarray,
                       test_rows: np.ndarray) -> None:
    """Top-K GRU curve on exactly the tracker stride-1 target samples."""
    seeds = sorted((Path(__file__).resolve().parents[1]
                    / "results/rowsplit_v3_final/seeds/main/gru").glob(
                        "seed_*/predictions.npz"))
    last, future = windows(row, test_rows)
    expected_targets = future[:, 0]
    seed_rows = []
    for seed_path in seeds:
        with np.load(seed_path) as pred:
            logits = pred["logits"][:, 0, :]
            target_ids = pred["channel_indices"][:, 0].astype(np.int64)
        if not np.array_equal(target_ids, expected_targets):
            raise ValueError(
                f"GRU targets in {seed_path} do not match tracker target order; "
                "align by channel index before plotting"
            )
        gain = gains(h[target_ids], W)
        full = np.log2(1.0 + SNR * gain.max(axis=1)).mean()
        order = np.argsort(-logits, axis=1, kind="stable")
        values = []
        for k in range(1, 9):
            candidate = order[:, :k]
            inclusion = (candidate == gain.argmax(axis=1)[:, None]).any(axis=1).mean()
            selected = np.take_along_axis(gain, candidate, axis=1).max(axis=1)
            retention = np.log2(1.0 + SNR * selected).mean() / full
            values.append((inclusion, retention))
        seed_rows.append(np.asarray(values))
    if not seed_rows:
        raise FileNotFoundError("No saved v3 GRU predictions found")
    arr = np.stack(seed_rows)
    print("\nSaved GRU on exact stride-1 tracker target samples (t+1 only)")
    print("  K | inclusion (mean +/- seed SD) | SE retention (mean +/- seed SD)")
    curve_rows = []
    for ix, k in enumerate(range(1, 9)):
        inc = arr[:, ix, 0]
        ret = arr[:, ix, 1]
        sd_inc = inc.std(ddof=1) if len(inc) > 1 else 0.0
        sd_ret = ret.std(ddof=1) if len(ret) > 1 else 0.0
        print(f" {k:>2} | {inc.mean():.2%} +/- {sd_inc:.2%} | "
              f"{ret.mean():.2%} +/- {sd_ret:.2%}")
        curve_rows.append({
            "method": "GRU", "stride": 1, "k": k,
            "measurements_per_target": float(k),
            "top1_inclusion": float(inc.mean()),
            "top1_inclusion_seed_std": float(sd_inc),
            "se_retention": float(ret.mean()),
            "se_retention_seed_std": float(sd_ret),
            "target_samples": int(len(expected_targets)),
            "forecast_horizon": 1,
        })
    curve_path = Path(__file__).resolve().parent / "gru_k_curve_t1.csv"
    with curve_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(curve_rows[0]))
        writer.writeheader()
        writer.writerows(curve_rows)
    print(f"Saved matched-target GRU K curve to {curve_path}")


def main(path: str, prediction_root: Path) -> None:
    with np.load(path) as data:
        pos = data["pos"][:, :2].astype(np.float32)
        h, row = data["h"], data["row"].astype(np.int32)
        W = data["W"] if "W" in data.files else dft_codebook(h.shape[1])
        print_spacing(pos, row)
        rng = np.random.default_rng(42)
        if "train_rows" in data.files and "test_rows" in data.files:
            train_rows, test_rows = data["train_rows"], data["test_rows"]
        else:
            rows = rng.permutation(np.unique(row))
            n_test = max(1, round(0.2 * len(rows)))
            test_rows, train_rows = rows[:n_test], rows[n_test:]
            print("Random row split. Add saved train_rows/test_rows for reproduction.")
        evaluate(pos, h, row, W, np.isin(row, train_rows), test_rows,
                 np.isin(row, test_rows), "SAVED ROW SPLIT")
        report_tracker(h, row, test_rows, W,
                       Path(__file__).resolve().parent / "tracker_sweep_results.csv")
        report_gru_k_curve(Path(path), pos, h, row, W, test_rows)
        evaluate_saved_gru(Path(path), pos, h, W, prediction_root)

        for tile_size in (5.0, 10.0, 20.0):
            tile = np.floor(pos / tile_size).astype(np.int64)
            _, tile_id = np.unique(tile, axis=0, return_inverse=True)
            tiles = rng.permutation(tile_id.max() + 1)
            test_mask = np.isin(tile_id, tiles[:max(1, round(0.2 * len(tiles)))])
            evaluate(pos, h, row, W, ~test_mask, np.unique(row[test_mask]), test_mask,
                     f"SPATIAL BLOCK SPLIT ({tile_size:g} m tiles held out)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("npz", type=Path)
    parser.add_argument("--prediction-root", type=Path,
                        default=Path(__file__).resolve().parents[1]
                        / "results/rowsplit_v3_final/seeds/main/gru")
    args = parser.parse_args()
    main(str(args.npz), args.prediction_root)
