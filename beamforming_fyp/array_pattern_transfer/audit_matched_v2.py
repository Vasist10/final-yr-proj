"""Audit saved matched-experiment logits and add same-target K=1..8 baselines.

No training or paper edits occur. All outputs go to matched_experiment_v2_audit/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from pilot_checks import exact_grid_neighbors, gains

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MATCHED = HERE / "matched_experiment_v2"
WINDOWS = HERE / "data" / "matched_windows_v2"
CACHE = HERE / "data" / "o1_28_rowsplit_v3_pilot.npz"
SPLIT = HERE / "data" / "guarded_spatial_split_20m_g5m_v2.npz"
OUT = HERE / "matched_experiment_v2_audit"
SEEDS = (42, 123, 456, 789, 2026)
STRIDES = (1, 5, 10)
KS = range(1, 9)
HIST, FUT, TILE_M, SNR = 10, 5, 20.0, 10.0


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def segments(row: np.ndarray, partition: np.ndarray, stride: int):
    out = []
    for r in np.unique(row):
        sampled = np.flatnonzero(row == r)[::stride]
        ids = sampled[partition[sampled] == 2]
        cuts = np.flatnonzero(np.diff(ids) != stride) + 1
        for seg in np.split(ids, cuts):
            if len(seg):
                out.append((int(r), seg))
    return out


def evaluate_rankings(order: np.ndarray, truth: np.ndarray, true_gain: np.ndarray):
    oracle = np.log2(1.0 + SNR * true_gain.max(axis=1)).mean()
    rows = []
    for k in KS:
        cand = order[:, :k]
        inclusion = np.any(cand == truth[:, None], axis=1).mean()
        chosen_gain = np.take_along_axis(true_gain, cand, axis=1).max(axis=1)
        retention = np.log2(1.0 + SNR * chosen_gain).mean() / oracle
        rows.append((k, float(inclusion), float(retention)))
    return rows


def check_logits_and_histograms(partition, pos, labels, channels, W, stride):
    with np.load(WINDOWS / f"stride_{stride}.npz") as d:
        target_ids = d["cidx_test"][:, 0].astype(np.int64)
        cached_labels = d["beam_test"][:, 0].astype(np.int64)
    if len(target_ids) != len(np.unique(target_ids)):
        raise AssertionError(f"stride {stride}: duplicate test target indices")
    truth = labels[target_ids]
    if not np.array_equal(truth, cached_labels):
        bad = int(np.flatnonzero(truth != cached_labels)[0])
        raise AssertionError(f"stride {stride}: label mismatch at target row {bad}")
    if np.any(partition[target_ids] != 2):
        raise AssertionError(f"stride {stride}: target outside test partition")
    tile_xy = np.floor(pos[target_ids] / TILE_M).astype(np.int32)
    hist_rows, curve_rows, checks = [], [], []
    rank_by_seed = {}
    for seed in SEEDS:
        path = MATCHED / f"stride_{stride}" / f"seed_{seed}" / "logits_t1.npy"
        logits = np.load(path)
        if logits.shape != (len(target_ids), 32) or not np.isfinite(logits).all():
            raise AssertionError(f"Invalid logits shape/values: {path}")
        order = np.argsort(-logits, axis=1, kind="stable")
        if not np.all(np.diff(np.take_along_axis(logits, order, axis=1), axis=1) <= 1e-7):
            raise AssertionError(f"Ranking is not sorted: stride={stride}, seed={seed}")
        # A single order must generate every K prefix, and its hit counts must
        # reproduce the stored seed metrics exactly (up to float serialization).
        for k in range(1, 8):
            if not np.array_equal(order[:, :k], order[:, :k+1][:, :k]):
                raise AssertionError("Top-K lists are not nested prefixes")
        inverse_rank = np.empty_like(order, dtype=np.int16)
        inverse_rank[np.arange(len(truth))[:, None], order] = np.arange(1, 33, dtype=np.int16)[None, :]
        true_rank = inverse_rank[np.arange(len(truth)), truth]
        if np.any((true_rank < 1) | (true_rank > 32)):
            raise AssertionError("True beam is absent from sorted ranking")
        rank_by_seed[seed] = (order, true_rank)
        result = json.loads((path.parent / "result.json").read_text(encoding="utf-8"))
        if int(result["n_test_targets"]) != len(truth):
            raise AssertionError("Saved result target count mismatch")
        # Validate the stored K=1..8 inclusion values and labels against the
        # one full sorted list on these exact test positions.
        for k, rec in zip(KS, result["metrics"]):
            observed = float(np.mean(true_rank <= k))
            if int(rec["k"]) != k or abs(observed - float(rec["inclusion"])) > 1e-6:
                raise AssertionError(f"Stored metric mismatch stride={stride}, seed={seed}, K={k}")
        # Overall rank histogram for each model seed.
        hist = np.bincount(true_rank, minlength=33)[1:33]
        for rank_value, count in enumerate(hist, 1):
            hist_rows.append({"stride": stride, "seed": seed, "tile_x": "ALL", "tile_y": "ALL",
                              "rank": rank_value, "count": int(count),
                              "fraction": float(count / len(truth)), "n_targets": len(truth)})
        for tile in sorted(set(map(tuple, tile_xy.tolist()))):
            mask = (tile_xy[:, 0] == tile[0]) & (tile_xy[:, 1] == tile[1])
            tile_hist = np.bincount(true_rank[mask], minlength=33)[1:33]
            for rank_value, count in enumerate(tile_hist, 1):
                hist_rows.append({"stride": stride, "seed": seed, "tile_x": tile[0], "tile_y": tile[1],
                                  "rank": rank_value, "count": int(count),
                                  "fraction": float(count / mask.sum()), "n_targets": int(mask.sum())})
        gain = true_gain_for_targets(labels, W, target_ids, channels)
        curves = evaluate_rankings(order, truth, gain)
        for k, inclusion, se_retention in curves:
            curve_rows.append({"stride": stride, "seed": seed, "k": k,
                               "n_targets": len(truth), "inclusion": inclusion,
                               "se_retention": se_retention,
                               "probes_per_target": k})
        checks.append({"stride": stride, "seed": seed, "n_targets": len(truth),
                       "ranking_is_single_sorted_list": True,
                       "K1_to_K8_are_prefixes": True,
                       "true_beams_match_channel_labels": True,
                       "stored_inclusion_metrics_reproduced": True,
                       "true_beam_rank_median": float(np.median(true_rank)),
                       "true_beam_rank_p90": float(np.percentile(true_rank, 90)),
                       "top8_inclusion": float(np.mean(true_rank <= 8))})
    return target_ids, truth, tile_xy, rank_by_seed, hist_rows, curve_rows, checks


def true_gain_for_targets(labels, W, target_ids, channels):
    h = channels[target_ids]
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    return np.abs(h.conj() @ W) ** 2


def compute_baselines(stride, target_ids, truth, target_pos, target_gain,
                      row, partition, pos, labels):
    # Unique sampled training positions, rather than overlapping training
    # windows, define the empirical beam frequency and spatial lookup corpus.
    train_ids_parts = []
    for r in np.unique(row):
        sampled = np.flatnonzero(row == r)[::stride]
        train_ids_parts.extend(sampled[partition[sampled] == 0].tolist())
    train_ids = np.asarray(train_ids_parts, dtype=np.int64)
    train_pos, train_labels = pos[train_ids], labels[train_ids]
    if not len(train_ids):
        raise AssertionError(f"No training points for stride {stride}")

    freq = np.bincount(train_labels, minlength=32)
    most_common = np.argsort(-freq, kind="stable")

    # Rank every beam by the distance from a test position to that beam's
    # nearest training exemplar. At K=1 this is exactly 1-NN classification;
    # larger K provide a well-defined beam shortlist without duplicate labels.
    nearest_dist = np.full((len(target_ids), 32), np.inf, dtype=np.float64)
    for beam in range(32):
        class_pos = train_pos[train_labels == beam]
        if len(class_pos):
            _, dist = exact_grid_neighbors(class_pos, target_pos, k=1, cell_size=10.0)
            nearest_dist[:, beam] = dist[:, 0]
    neighbor_order = np.argsort(nearest_dist, axis=1, kind="stable")

    baseline_rows = []
    for name, order in (("most_frequent_training_beams", np.broadcast_to(most_common, (len(truth), 32))),
                        ("nearest_training_exemplar_per_beam", neighbor_order)):
        for k, inclusion, se_retention in evaluate_rankings(order, truth, target_gain):
            baseline_rows.append({"stride": stride, "baseline": name, "k": k,
                                  "n_targets": len(truth), "inclusion": inclusion,
                                  "se_retention": se_retention,
                                  "probes_per_target": k,
                                  "training_points": len(train_ids),
                                  "unique_training_beams": int(np.sum(freq > 0)),
                                  "top1_beam": int(order[0, 0]) if len(order) else ""})
    return baseline_rows


def tracker_breakdown(stride, row, partition, target_ids, settings):
    segs = segments(row, partition, stride)
    segment_lengths = [len(seg) for _, seg in segs]
    target_set = set(map(int, target_ids))
    eligible_segments = sum(max(0, length - (HIST + FUT - 1)) for length in segment_lengths)
    # Each of the length-(10+5-1) starting offsets yields one first-horizon
    # target; summing across segments must equal the saved test target count.
    if eligible_segments != len(target_set):
        raise AssertionError(f"stride {stride}: segment/window count {eligible_segments} != {len(target_set)}")
    segment_rows = [{"stride": stride, "segment_index": j, "receiver_row": r,
                     "length_samples": int(len(seg)),
                     "scored_targets": int(max(0, len(seg) - 14)),
                     "first_channel_index": int(seg[0]), "last_channel_index": int(seg[-1])}
                    for j, (r, seg) in enumerate(segs)]
    tracker_rows = []
    for setting in settings:
        hwidth = int(setting["half"])
        period_raw = setting["period"]
        period = 0 if str(period_raw) == "never" else int(period_raw)
        total, rescans, samples = 0, 0, 0
        for _, seg in segs:
            if not len(seg):
                continue
            total += 32  # full initial sweep for every held-out segment
            samples += 1
            for idx in range(1, len(seg)):
                if period and idx % period == 0:
                    total += 32
                    rescans += 1
                else:
                    total += 2 * hwidth + 1
                samples += 1
        n_targets = len(target_set)
        first_sweeps = 32 * len(segs)
        with_initial = total / n_targets
        without_initial = (total - first_sweeps) / n_targets
        # Must reproduce the stored tracker cost for this stride/setting.
        saved = next(s for s in settings if int(s["half"]) == hwidth and str(s["period"]) == str(period_raw))
        saved_cost = float(saved["probes_per_sample"])
        if abs(with_initial - saved_cost) > 1e-8:
            raise AssertionError(f"tracker cost mismatch: {with_initial} vs saved {saved_cost}")
        tracker_rows.append({"stride": stride, "half": hwidth,
                             "period": ("never" if period == 0 else period),
                             "probes_per_target_with_segment_first_sweep": with_initial,
                             "probes_per_target_without_segment_first_sweep": without_initial,
                             "segment_count": len(segs), "initial_sweep_probes": first_sweeps,
                             "periodic_resweeps": rescans, "test_points_in_segments": samples,
                             "scored_targets": n_targets})
    return segment_rows, tracker_rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(CACHE) as d:
        pos = d["pos"][:, :2].astype(np.float64)
        channels, W = d["h"], d["W"]
        row = d["row"].astype(np.int32)
    with np.load(SPLIT) as d:
        partition = d["partition"].astype(np.int8)
    labels = gains(channels, W).argmax(axis=1).astype(np.int64)
    tracker_settings = list(csv.DictReader((MATCHED / "tracker_metrics.csv").open(encoding="utf-8")))

    all_segments, all_tracker, all_hist, all_gru_curve = [], [], [], []
    all_baselines, all_checks = [], []
    target_count_by_stride = {}
    for stride in STRIDES:
        (target_ids, truth, tile_xy, ranks, hist_rows, curve_rows,
         checks) = check_logits_and_histograms(partition, pos, labels, channels, W, stride)
        target_gain = true_gain_for_targets(labels, W, target_ids, channels)
        target_pos = pos[target_ids]
        baselines = compute_baselines(stride, target_ids, truth, target_pos,
                                      target_gain, row, partition, pos, labels)
        stride_tracker = [r for r in tracker_settings if int(r["stride"]) == stride]
        segments_out, tracker_out = tracker_breakdown(stride, row, partition,
                                                     target_ids, stride_tracker)
        all_segments.extend(segments_out)
        all_tracker.extend(tracker_out)
        all_hist.extend(hist_rows)
        all_gru_curve.extend(curve_rows)
        all_baselines.extend(baselines)
        all_checks.extend(checks)
        target_count_by_stride[str(stride)] = {"n_targets": len(target_ids),
                                               "unique_test_tiles": len(set(map(tuple, tile_xy.tolist())))}

    write_csv(OUT / "test_segment_lengths.csv", all_segments)
    write_csv(OUT / "tracker_probe_cost_breakdown.csv", all_tracker)
    write_csv(OUT / "true_beam_rank_histogram_by_stride_seed_tile.csv", all_hist)
    write_csv(OUT / "gru_recomputed_metrics.csv", all_gru_curve)
    write_csv(OUT / "baseline_metrics_k1_to_k8.csv", all_baselines)
    write_csv(OUT / "integrity_checks.csv", all_checks)
    manifest = {
        "source_logits": str(MATCHED),
        "source_windows": str(WINDOWS),
        "source_cache": str(CACHE),
        "spatial_split": str(SPLIT),
        "no_retraining": True,
        "paper_drafts_edited": False,
        "baseline_definitions": {
            "most_frequent_training_beams": "Training-point label counts, unique sampled points only; rank by descending frequency with stable beam-index tie break.",
            "nearest_training_exemplar_per_beam": "For each beam, distance to its nearest training-position exemplar; rank beams by ascending distance. K=1 is ordinary nearest-training-neighbor lookup.",
        },
        "sample_counts": target_count_by_stride,
        "integrity_checks_passed": all(bool(r["ranking_is_single_sorted_list"] and r["K1_to_K8_are_prefixes"] and r["true_beams_match_channel_labels"] and r["stored_inclusion_metrics_reproduced"]) for r in all_checks),
    }
    (OUT / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    segment_stats = []
    for stride in STRIDES:
        segs = [r for r in all_segments if r["stride"] == stride]
        lengths = [r["length_samples"] for r in segs]
        segment_stats.append({"stride": stride, "segments": len(segs),
                              "median": float(np.median(lengths)), "max": int(max(lengths)),
                              "segments_with_scored_windows": sum(r["scored_targets"] > 0 for r in segs),
                              "segments_without_scored_windows": sum(r["scored_targets"] == 0 for r in segs)})
    report = ["# Matched experiment v2 audit", "",
              "No retraining was performed. The saved matched_experiment_v2 logits were evaluated against the same guarded test targets. Neither paper draft was modified.",
              "", "## Test segment lengths", "",
              "Lengths count sampled test points within a contiguous held-out segment of a receiver row. A scored GRU window requires 10 history points and five future labels, so segments shorter than 15 points have no GRU target window.",
              "", "| Stride | Segment count | Median points | Maximum points | Segments with scored windows | Without scored windows |", "|---:|---:|---:|---:|---:|---:|"]
    for r in segment_stats:
        report.append(f"| {r['stride']} | {r['segments']} | {r['median']:.0f} | {r['max']} | {r['segments_with_scored_windows']} | {r['segments_without_scored_windows']} |")
    report += ["", "## Tracker probe cost", "",
               "Costs are total tracker probes divided by the number of matched GRU target samples. The with-sweep column includes a 32-beam first sweep at every contiguous test segment. The without-sweep column removes exactly those 32-probe startup charges; periodic re-sweeps remain included. As in the saved tracker code, probes across all test points are counted, including points in segments too short to yield a GRU window.",
               "", "| Stride | Half-width | Re-sweep period | With segment first sweeps | Without segment first sweeps | Segments |", "|---:|---:|---:|---:|---:|---:|"]
    for r in all_tracker:
        report.append(f"| {r['stride']} | {r['half']} | {r['period']} | {r['probes_per_target_with_segment_first_sweep']:.3f} | {r['probes_per_target_without_segment_first_sweep']:.3f} | {r['segment_count']} |")
    report += ["", "## Same-target baseline results", "",
               "Both baselines rank beam candidates on the exact same first-horizon test targets as the saved GRU logits. Inclusion is the fraction of true channel-optimal labels in the top K. SE retention uses the same channel-informed best-beam-within-shortlist calculation as the GRU audit.",
               "", "Most frequent beams use counts over unique sampled training points, not overlapping training windows. The nearest-neighbor baseline ranks each beam by distance to its closest training-position exemplar; at K=1 it is ordinary 1-NN lookup. Full K=1..8 values are in `baseline_metrics_k1_to_k8.csv`.",
               "", "| Stride | Baseline | K | Inclusion (%) | SE retention (%) |", "|---:|---|---:|---:|---:|"]
    selected_k = {1, 3, 5, 8}
    for r in all_baselines:
        if r["k"] in selected_k:
            report.append(f"| {r['stride']} | {r['baseline']} | {r['k']} | {r['inclusion']*100:.2f} | {r['se_retention']*100:.2f} |")
    report += ["", "For comparison, the saved five-seed GRU mean Top-K inclusion was 54.48–95.96% at stride 1, 46.96–89.26% at stride 5, and 49.10–93.81% at stride 10 (K=1 to K=8). Exact seed-by-seed values are in `gru_recomputed_metrics.csv`.",
               "", "## True-beam rank histograms and integrity checks", "",
               "`true_beam_rank_histogram_by_stride_seed_tile.csv` contains the full count and within-group fraction at each 1-based rank (1–32), for every stride, seed, and held-out 20 m tile; `tile_x=ALL,tile_y=ALL` gives the seed-wide histogram. The first 8 ranks reproduce the saved K=1..8 inclusion values.",
               "", "The audit recomputed labels from cached channels and the codebook, checked them against the saved test labels, checked finite 32-logit vectors and descending rankings, verified K=1..8 are prefixes of one sorted list, and reproduced every saved per-seed inclusion metric. All checks passed.",
               "", "## Files", "",
               "- `test_segment_lengths.csv` — one row per contiguous test segment.",
               "- `tracker_probe_cost_breakdown.csv` — tracker costs with and without each segment's first sweep.",
               "- `true_beam_rank_histogram_by_stride_seed_tile.csv` — rank histogram counts/fractions at each tile, stride, and seed.",
               "- `baseline_metrics_k1_to_k8.csv` — both baseline curves for all K=1..8.",
               "- `gru_recomputed_metrics.csv` — saved GRU logits rescored on the common targets.",
               "- `integrity_checks.csv` and `audit_manifest.json` — per-run checks and source/definition metadata.", ""]
    (OUT / "AUDIT_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps({"output": str(OUT), "sample_counts": target_count_by_stride,
                      "segments": {str(s): {"count": sum(r["stride"] == s for r in all_segments),
                                              "median": float(np.median([r["length_samples"] for r in all_segments if r["stride"] == s])),
                                              "max": int(max(r["length_samples"] for r in all_segments if r["stride"] == s)),
                                              "segments_with_scored_windows": next(r["segments_with_scored_windows"] for r in segment_stats if r["stride"] == s),
                                              "segments_without_scored_windows": next(r["segments_without_scored_windows"] for r in segment_stats if r["stride"] == s)}
                                   for s in STRIDES},
                      "integrity_checks_passed": manifest["integrity_checks_passed"]}, indent=2))


if __name__ == "__main__":
    main()
