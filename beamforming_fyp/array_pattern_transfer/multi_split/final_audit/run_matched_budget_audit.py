#!/usr/bin/env python3
"""Validation-selected tracker and shortlist-hybrid audit on guarded splits."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
AT = ROOT / "array_pattern_transfer"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(AT))
from models.gru_model import TrajectoryGRU
from pilot_checks import exact_grid_neighbors, gains

SPLITS = {
    "2026": {
        "split": AT / "data" / "guarded_spatial_split_20m_g5m_v2.npz",
        "windows": AT / "data" / "matched_windows_v2",
        "models": AT / "matched_experiment_v2",
    },
    "2029": {"split": AT / "multi_split/seed_2029/split/guarded_spatial_split_20m_g5m_seed2029.npz",
             "windows": AT / "multi_split/seed_2029/windows", "models": AT / "multi_split/seed_2029/models"},
    "2030": {"split": AT / "multi_split/seed_2030/split/guarded_spatial_split_20m_g5m_seed2030.npz",
             "windows": AT / "multi_split/seed_2030/windows", "models": AT / "multi_split/seed_2030/models"},
}
SOURCE = AT / "data/o1_28_rowsplit_v3_pilot.npz"
MATCHED_MODEL_SEEDS = (42, 123, 456)
ORIGINAL_SPLIT_MODEL_SEEDS = (42, 123, 456, 789, 2026)
STRIDES = (1, 5, 10)
HALVES = (1, 2)
PERIODS = (0, 5, 10, 20, 50)  # 0 means no periodic re-sweep
NOISE_SIGMAS = (0.0, 1.0, 3.0, 6.0)
NOISE_SEEDS = (101, 202, 303, 404, 505)
SNR = 10.0
METHODS = ("gru_top8", "every_fourth", "train_frequency_top8", "nearest_neighbor_top8")


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def segments_for(row: np.ndarray, partition: np.ndarray, stride: int, part: int) -> list[np.ndarray]:
    result = []
    for rid in np.unique(row):
        ids = np.flatnonzero(row == rid)[::stride]
        ids = ids[partition[ids] == part]
        cuts = np.flatnonzero(np.diff(ids) != stride) + 1
        result.extend(x for x in np.split(ids, cuts) if len(x))
    return result


def select_tracker(segments, measured, true_beam, target_set, half: int, period: int) -> dict:
    """Tracker updates depend on measured powers only; truth is scoring only."""
    probes_total = startup = scored_probe_count = warmup_probe_count = 0
    hits = 0; se = oracle_se = 0.0; n = 0
    for seg in segments:
        if not len(seg):
            continue
        i0 = int(seg[0])
        b = int(np.argmax(measured[i0]))  # startup full sweep, never true_beam
        startup += 32; probes_total += 32
        for step, i0 in enumerate(seg[1:], 1):
            i = int(i0)
            if period and step % period == 0:
                b = int(np.argmax(measured[i])); used = 32
            else:
                cand = (b + np.arange(-half, half + 1)) % 32
                b = int(cand[np.argmax(measured[i, cand])]); used = len(cand)
            probes_total += used
            if i in target_set:
                scored_probe_count += used
                hits += int(b == true_beam[i])  # label is read only after beam choice
                n += 1
            else:
                warmup_probe_count += used
            if i in target_set:
                # SE is reported from the unperturbed channel power separately below.
                pass
    if n != len(target_set):
        raise AssertionError(f"Scored {n} targets, expected {len(target_set)}")
    return {"accuracy": hits / n, "probes_total": probes_total,
            "startup_sweeps": len(segments), "startup_probes": startup,
            "scored_point_probes": scored_probe_count, "unscored_nonstartup_probes": warmup_probe_count,
            "processed_points": sum(map(len, segments)), "scored_targets": n}


def select_hybrid(segments, measured, true_gain, true_beam, target_set, top8_by_id, half: int,
                  method: str, collect_misses: bool = False) -> dict:
    """Choose solely from measured powers; labels are used only for metrics."""
    probes_total = startup = scored_probe_count = warmup_probe_count = 0
    hits = 0; se = oracle_se = 0.0; n = 0; misses = []
    for seg in segments:
        if not len(seg):
            continue
        i = int(seg[0])
        b = int(np.argmax(measured[i]))  # only measured power sets initial state
        startup += 32; probes_total += 32
        for i0 in seg[1:]:
            i = int(i0)
            local = (b + np.arange(-half, half + 1)) % 32
            if i in target_set:
                cand = np.unique(np.concatenate((top8_by_id[i], local)))
            else:
                cand = local
            b = int(cand[np.argmax(measured[i, cand])])
            used = len(cand); probes_total += used
            if i in target_set:
                scored_probe_count += used
                truth = int(true_beam[i])
                hits += int(b == truth); n += 1
                se += float(np.log2(1 + SNR * true_gain[i, b]))
                oracle_se += float(np.log2(1 + SNR * true_gain[i].max()))
                if collect_misses and b != truth:
                    misses.append((i, truth, b))
            else:
                warmup_probe_count += used
    if n != len(target_set):
        raise AssertionError(f"{method}: scored {n} targets, expected {len(target_set)}")
    return {"accuracy": hits / n, "se_retention": se / oracle_se,
            "probes_total": probes_total, "startup_sweeps": len(segments),
            "startup_probes": startup, "scored_point_probes": scored_probe_count,
            "unscored_nonstartup_probes": warmup_probe_count,
            "processed_points": sum(map(len, segments)), "scored_targets": n,
            "probes_per_scored_target": probes_total / n,
            "startup_probes_per_scored_target": startup / n,
            "scored_point_probes_per_target": scored_probe_count / n,
            "unscored_nonstartup_probes_per_target": warmup_probe_count / n,
            "misses": misses}


def tracker_metrics(segments, measured, true_gain, true_beam, target_set, half, period):
    out = select_tracker(segments, measured, true_beam, target_set, half, period)
    se = oracle = 0.0
    # Recreate predictions in a clean scoring-only pass, with the same update rule.
    for seg in segments:
        if not len(seg): continue
        b = int(np.argmax(measured[int(seg[0])]))
        for step, i0 in enumerate(seg[1:], 1):
            i = int(i0)
            if period and step % period == 0:
                b = int(np.argmax(measured[i]))
            else:
                cand = (b + np.arange(-half, half + 1)) % 32
                b = int(cand[np.argmax(measured[i, cand])])
            if i in target_set:
                se += float(np.log2(1 + SNR * true_gain[i, b]))
                oracle += float(np.log2(1 + SNR * true_gain[i].max()))
    out["se_retention"] = se / oracle
    out["probes_per_scored_target"] = out["probes_total"] / out["scored_targets"]
    out["startup_probes_per_scored_target"] = out["startup_probes"] / out["scored_targets"]
    out["scored_point_probes_per_target"] = out["scored_point_probes"] / out["scored_targets"]
    out["unscored_nonstartup_probes_per_target"] = out["unscored_nonstartup_probes"] / out["scored_targets"]
    return out


def predict_logits(checkpoint: Path, x: np.ndarray, seed: int, stride: int) -> np.ndarray:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if int(state.get("seed", -1)) != seed or int(state.get("stride", -1)) != stride:
        raise AssertionError(f"Checkpoint identity mismatch: {checkpoint}")
    model = TrajectoryGRU(hidden_size=128, num_layers=2, horizon=5,
                          num_beams=32, dropout=0.1)
    model.load_state_dict(state["model_state_dict"]); model.eval()
    batches = []
    with torch.no_grad():
        for start in range(0, len(x), 512):
            _, logits = model(torch.from_numpy(x[start:start + 512]))
            batches.append(logits[:, 0, :].numpy())
    return np.concatenate(batches) if batches else np.empty((0, 32), np.float32)


def top8_neighbors(train_ids, query_ids, pos, truth):
    train_ids = np.asarray(train_ids, dtype=np.int64)
    query_ids = np.asarray(query_ids, dtype=np.int64)
    nn, dist = exact_grid_neighbors(pos[train_ids], pos[query_ids], k=min(8, len(train_ids)), cell_size=1.0)
    out = {}
    for qi, target in enumerate(query_ids):
        labels = truth[train_ids[nn[qi]]]
        # Rank beam hypotheses by nearest-neighbor vote, then proximity, then ID.
        count = np.bincount(labels, minlength=32)
        nearest_distance = np.full(32, np.inf)
        for d, b in zip(dist[qi], labels): nearest_distance[int(b)] = min(nearest_distance[int(b)], float(d))
        order = np.lexsort((np.arange(32), nearest_distance, -count))
        out[int(target)] = order[:8]
    return out


def list_top8(ids, values):
    values = np.asarray(values, dtype=np.int64)
    if values.ndim == 1:
        return {int(i): values for i in ids}
    if values.ndim != 2 or values.shape[0] != len(ids):
        raise ValueError(f"Candidate matrix does not align with target IDs: {values.shape}, {len(ids)}")
    return {int(i): values[j] for j, i in enumerate(ids)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args(); outdir = args.output_dir.resolve(); outdir.mkdir(parents=True, exist_ok=True)
    with np.load(SOURCE) as d:
        pos, h, row, W = d["pos"][:, :2], d["h"], d["row"].astype(np.int32), d["W"]
    true_gain = gains(h, W).astype(np.float32)
    true_beam = true_gain.argmax(axis=1).astype(np.int64)

    rows = []; val_rows = []; hashes = []; high_summary = []; miss_rows = []; diversity_rows = []
    controls = {"every_fourth": np.arange(0, 32, 4, dtype=np.int64)}
    for split, paths in SPLITS.items():
        model_seeds = ORIGINAL_SPLIT_MODEL_SEEDS if split == "2026" else MATCHED_MODEL_SEEDS
        with np.load(paths["split"]) as d:
            partition = d["partition"].astype(np.int8)
        for stride in STRIDES:
            with np.load(paths["windows"] / f"stride_{stride}.npz") as d:
                train_ids = np.unique(d["cidx_train"][:, 0]).astype(np.int64)
                val_ids = d["cidx_val"][:, 0].astype(np.int64)
                test_ids = d["cidx_test"][:, 0].astype(np.int64)
                xval = d["x_val"].astype(np.float32)
            if len(np.unique(val_ids)) != len(val_ids) or len(np.unique(test_ids)) != len(test_ids):
                raise AssertionError(f"Duplicate target IDs: {split} stride {stride}")
            if np.any(partition[val_ids] != 1) or np.any(partition[test_ids] != 2) or np.any(partition[train_ids] != 0):
                raise AssertionError(f"Partition leakage in window indices for {split}/{stride}")
            val_target_set, test_target_set = set(map(int, val_ids)), set(map(int, test_ids))
            val_segments = segments_for(row, partition, stride, 1)
            test_segments = segments_for(row, partition, stride, 2)
            freq = np.bincount(true_beam[train_ids], minlength=32)
            frequency_top8 = np.lexsort((np.arange(32), -freq))[:8]
            nearest_val = top8_neighbors(train_ids, val_ids, pos, true_beam)
            nearest_test = top8_neighbors(train_ids, test_ids, pos, true_beam)
            control_val = {
                "every_fourth": list_top8(val_ids, np.tile(controls["every_fourth"], (len(val_ids), 1))),
                "train_frequency_top8": list_top8(val_ids, np.tile(frequency_top8, (len(val_ids), 1))),
                "nearest_neighbor_top8": nearest_val,
            }
            control_test = {
                "every_fourth": list_top8(test_ids, np.tile(controls["every_fourth"], (len(test_ids), 1))),
                "train_frequency_top8": list_top8(test_ids, np.tile(frequency_top8, (len(test_ids), 1))),
                "nearest_neighbor_top8": nearest_test,
            }
            val_orders, test_orders = {}, {}
            for model_seed in model_seeds:
                run = paths["models"] / f"stride_{stride}" / f"seed_{model_seed}"
                ckpt = run / "best.pt"
                lpath = run / "logits_t1.npy"
                logits_test = np.load(lpath)
                if logits_test.shape != (len(test_ids), 32):
                    raise AssertionError(f"Logit/test alignment mismatch: {lpath}")
                result_meta = json.loads((run / "result.json").read_text(encoding="utf-8"))
                if int(result_meta["seed"]) != model_seed or int(result_meta["stride"]) != stride:
                    raise AssertionError(f"Result identity mismatch: {run}")
                saved_top8 = float(result_meta["metrics"][7]["inclusion"])
                replay_top8 = float(np.mean(np.any(np.argsort(-logits_test, axis=1, kind="stable")[:, :8]
                                                    == true_beam[test_ids, None], axis=1)))
                if abs(saved_top8 - replay_top8) > 1e-9:
                    raise AssertionError(f"Saved top-8 metric/order mismatch: {run}; {saved_top8} vs {replay_top8}")
                digest = hashlib.sha256(lpath.read_bytes()).hexdigest()
                hashes.append({"split": split, "stride": stride, "model_seed": model_seed,
                               "logits_path": str(lpath.relative_to(ROOT)), "sha256": digest,
                               "shape": str(logits_test.shape)})
                logits_val = predict_logits(ckpt, xval, model_seed, stride)
                if logits_val.shape != (len(val_ids), 32):
                    raise AssertionError(f"Validation logit alignment mismatch: {split}/{stride}/{model_seed}")
                val_orders[model_seed] = np.argsort(-logits_val, axis=1, kind="stable")[:, :8]
                test_orders[model_seed] = np.argsort(-logits_test, axis=1, kind="stable")[:, :8]

            order_arrays = [test_orders[s] for s in model_seeds]
            all_equal = np.ones(len(test_ids), dtype=bool)
            pair_jaccard = []
            pair_exact = []
            for ai in range(len(order_arrays)):
                sa = [set(map(int, z)) for z in order_arrays[ai]]
                for bi in range(ai + 1, len(order_arrays)):
                    sb = [set(map(int, z)) for z in order_arrays[bi]]
                    eq = np.fromiter((x == y for x, y in zip(sa, sb)), dtype=bool, count=len(sa))
                    all_equal &= eq
                    pair_exact.append(float(eq.mean()))
                    pair_jaccard.append(float(np.mean([len(x & y) / len(x | y) for x, y in zip(sa, sb)])))
            diversity_rows.append({"split": split, "stride": stride, "model_seed_count": len(model_seeds),
                                   "targets": len(test_ids), "all_seed_top8_sets_identical_fraction": float(all_equal.mean()),
                                   "pairwise_top8_set_exact_agreement_mean": float(np.mean(pair_exact)),
                                   "pairwise_top8_set_jaccard_mean": float(np.mean(pair_jaccard))})

            # Validation-only tracker selection. For each candidate source and
            # half-width, compare tracker settings at or below that source's
            # validation probe budget, including startup and unscored warm-up.
            val_sources = {name: mapping for name, mapping in control_val.items()}
            for model_seed, order in val_orders.items():
                val_sources[f"gru_top8_seed{model_seed}"] = list_top8(val_ids, order)
            val_sources["gru_top8"] = {
                int(i): val_sources[f"gru_top8_seed{model_seeds[0]}"][int(i)] for i in val_ids
            }
            val_meas = true_gain.copy()
            tracker_val_cache = {}
            for half in HALVES:
                for period in PERIODS:
                    tracker_val_cache[(half, period)] = tracker_metrics(
                        val_segments, val_meas, true_gain, true_beam, val_target_set, half, period)
            for method in METHODS:
                for half in HALVES:
                    if method == "gru_top8":
                        # Match budget to the mean per-seed validation candidate lists,
                        # rather than their union, preserving the actual learned cost.
                        bvals = []
                        for s in model_seeds:
                            hv = select_hybrid(val_segments, val_meas, true_gain, true_beam,
                                               val_target_set, list_top8(val_ids, val_orders[s]), half, method)
                            bvals.append(hv["probes_per_scored_target"])
                        budget = float(np.mean(bvals))
                    else:
                        hv = select_hybrid(val_segments, val_meas, true_gain, true_beam,
                                           val_target_set, val_sources[method], half, method)
                        budget = hv["probes_per_scored_target"]
                    eligible = [(m["accuracy"], -m["probes_per_scored_target"], hh, pp, m)
                                for (hh, pp), m in tracker_val_cache.items()
                                if m["probes_per_scored_target"] <= budget + 1e-9]
                    if not eligible:
                        raise AssertionError(f"No validation tracker setting within budget {budget}")
                    best = max(eligible, key=lambda x: (x[0], x[1]))
                    val_rows.append({"split": split, "stride": stride, "hybrid_method": method,
                                     "half": half, "hybrid_validation_budget": budget,
                                     "selected_tracker_half": best[2],
                                     "selected_tracker_period": ("never" if best[3] == 0 else best[3]),
                                     "tracker_validation_accuracy": best[0],
                                     "tracker_validation_probes_per_scored_target": best[4]["probes_per_scored_target"],
                                     "tracker_validation_startup_probes_per_target": best[4]["startup_probes_per_scored_target"],
                                     "selection_rule": "max validation accuracy subject to probes/target <= hybrid budget"})

            # Test with frozen validation-selected tracker settings.
            seed_hashes = [x["sha256"] for x in hashes if x["split"] == split and x["stride"] == stride]
            if len(set(seed_hashes)) != len(model_seeds):
                raise AssertionError(f"Prediction hashes are not distinct across seeds in {split}/{stride}")
            for noise_db in NOISE_SIGMAS:
                for noise_seed in NOISE_SEEDS:
                    rng = np.random.default_rng(noise_seed + 100000 * int(split) + 1000 * stride + int(noise_db * 10))
                    err = rng.normal(0.0, noise_db, size=true_gain.shape).astype(np.float32)
                    measured = true_gain * np.power(10.0, err / 10.0)
                    for method in METHODS:
                        seeds = model_seeds if method == "gru_top8" else (0,)
                        for model_seed in seeds:
                            source = (list_top8(test_ids, test_orders[model_seed]) if method == "gru_top8"
                                      else control_test[method])
                            for half in HALVES:
                                hybrid = select_hybrid(test_segments, measured, true_gain, true_beam,
                                                       test_target_set, source, half, method,
                                                       collect_misses=(noise_db == 0))
                                row_out = {"split": split, "stride": stride, "noise_db": noise_db,
                                           "noise_seed": noise_seed, "method": method,
                                           "model_seed": (model_seed if method == "gru_top8" else "NA"),
                                           "half": half,
                                           **{k: v for k, v in hybrid.items() if k != "misses"}}
                                rows.append(row_out)
                                if noise_db == 0 and noise_seed == NOISE_SEEDS[0] and hybrid["accuracy"] >= .998:
                                    high_summary.append({"split": split, "stride": stride, "method": method,
                                                         "model_seed": row_out["model_seed"], "half": half,
                                                         "accuracy": hybrid["accuracy"],
                                                         "n_targets": len(test_ids),
                                                         "miss_count": len(hybrid["misses"])})
                                    for idx, truth, pred in hybrid["misses"]:
                                        miss_rows.append({"split": split, "stride": stride, "method": method,
                                                          "model_seed": row_out["model_seed"], "half": half,
                                                          "target_index": idx, "true_beam": truth,
                                                          "selected_beam": pred})
                            # Freeze the tracker picked for this shortlist source/half.
                            vrow = next(x for x in reversed(val_rows) if x["split"] == split and x["stride"] == stride and x["hybrid_method"] == method and x["half"] == half)
                            t_half = int(vrow["selected_tracker_half"])
                            period = 0 if vrow["selected_tracker_period"] == "never" else int(vrow["selected_tracker_period"])
                            tr = tracker_metrics(test_segments, measured, true_gain, true_beam,
                                                 test_target_set, t_half, period)
                            if model_seed == seeds[-1]:
                                rows.append({"split": split, "stride": stride, "noise_db": noise_db,
                                             "noise_seed": noise_seed, "method": f"frozen_tracker_for_{method}",
                                             "model_seed": "NA", "half": t_half,
                                             "period": ("never" if period == 0 else period), **tr})
            print(f"done split={split} stride={stride}: val={len(val_ids)} test={len(test_ids)} segments={len(test_segments)}", flush=True)

    write_csv(outdir / "matched_target_hybrid_results.csv", rows)
    write_csv(outdir / "validation_selected_trackers.csv", val_rows)
    write_csv(outdir / "prediction_hashes.csv", hashes)
    write_csv(outdir / "top8_seed_diversity.csv", diversity_rows)
    write_csv(outdir / "near_perfect_rows.csv", high_summary)
    write_csv(outdir / "near_perfect_misses.csv", miss_rows)
    manifest = {
        "paper_drafts_edited": False,
        "retraining_for_hybrid_or_noise_tests": False,
        "model_seeds": {"2026": list(ORIGINAL_SPLIT_MODEL_SEEDS), "2029": list(MATCHED_MODEL_SEEDS), "2030": list(MATCHED_MODEL_SEEDS)},
        "checkpoint_inference": "Validation logits were generated from each split/stride/model-seed checkpoint after verifying checkpoint seed and stride metadata.",
        "test_logits": "Each test model seed loads its own saved logits_t1.npy; SHA-256 per file is in prediction_hashes.csv and hashes are checked distinct within split/stride.",
        "tracker_selection": "On validation only, choose max accuracy among half-width 1/2 and periods never/5/10/20/50 with probes per scored target (including startup and unscored maintenance) no greater than the candidate hybrid validation budget; freeze settings before test.",
        "selection_audit": "Candidate beam decisions use measured powers only; true labels enter only after selection for hit/SE metrics. Segment initialization uses argmax measured power from a 32-beam startup sweep.",
        "methods": {"gru_top8": "seed-specific saved GRU top-8", "every_fourth": "fixed beams [0,4,8,12,16,20,24,28]", "train_frequency_top8": "eight most common beams among unique training target points", "nearest_neighbor_top8": "top-8 beam classes from 8 nearest training target coordinates; vote ties break by nearest distance then beam index"},
        "noise": "i.i.d. Gaussian dB perturbation on powers, paired by split/stride/noise-seed across methods; simplified measurement model.",
        "limitations": ["Three spatial splits; preliminary.", "The tracker setting is validation-tuned and frozen.", "Measurement perturbation does not model pilots or receiver-chain noise."]
    }
    (outdir / "audit_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"saved audit under {outdir}", flush=True)


if __name__ == "__main__":
    main()
