"""Train and compare stride-matched GRUs and periodic-sweep trackers.

This is a separate, resumable experiment on the v3 causal cache and guarded
spatial holdout. It evaluates the first future sample so each window maps to
one tracker sample and one probe budget.
"""
from __future__ import annotations

import csv
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.gru_model import TrajectoryGRU
from training.losses import combined_loss
from training.train import set_seed

DATA = HERE / "data" / "matched_windows_v2"
SPLIT = HERE / "data" / "guarded_spatial_split_20m_g5m_v2.npz"
OUT = HERE / "matched_experiment_v2"
SEEDS = (42, 123, 456, 789, 2026)
STRIDES = (1, 5, 10)
PERIODS = (0, 5, 10, 20, 50)  # 0 means never re-sweep
HIST, HORIZON, SNR = 10, 5, 10.0


class WindowDataset(Dataset):
    def __init__(self, d, split: str):
        self.x = torch.from_numpy(d[f"x_{split}"])
        self.pos = torch.from_numpy(d[f"pos_{split}"])
        self.beam = torch.from_numpy(d[f"beam_{split}"]).long()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.pos[i], self.beam[i]


def metric(logits: np.ndarray, truth: np.ndarray, gains: np.ndarray, ks=range(1, 9)):
    oracle = np.log2(1 + SNR * gains.max(axis=1)).mean()
    rows = []
    ranking = np.argsort(-logits, axis=1)
    for k in ks:
        hit = np.any(ranking[:, :k] == truth[:, None], axis=1).mean()
        picked = ranking[:, :k]
        best = np.take_along_axis(gains, picked, axis=1).max(axis=1)
        retention = np.log2(1 + SNR * best).mean() / oracle
        rows.append((int(k), float(hit), float(retention)))
    return rows


def tracker_metrics(stride: int, target_ids: np.ndarray, channels: np.ndarray,
                    W: np.ndarray, row: np.ndarray, partition: np.ndarray,
                    periods=PERIODS):
    h = channels / np.maximum(np.linalg.norm(channels, axis=1, keepdims=True), 1e-12)
    gain = np.abs(h.conj() @ W) ** 2
    target_set = set(map(int, target_ids))
    truth_all = gain.argmax(axis=1)
    oracle = np.log2(1 + SNR * gain.max(axis=1))
    results = []
    for half in (1, 2):
        for period in periods:
            hits, se, oracle_sum, total_probes, n = 0, 0.0, 0.0, 0, 0
            for r in np.unique(row):
                sampled = np.flatnonzero(row == r)[::stride]
                ids = sampled[partition[sampled] == 2]
                if not len(ids):
                    continue
                # Partition gaps split a row into independent tracking segments.
                cuts = np.flatnonzero(np.diff(ids) != stride) + 1
                for seg in np.split(ids, cuts):
                    if not len(seg):
                        continue
                    b = int(truth_all[seg[0]])  # initial full sweep
                    probes = 32
                    for k, i in enumerate(seg[1:], 1):
                        full = period > 0 and k % period == 0
                        if full:
                            b = int(truth_all[i])
                            probes += 32
                        else:
                            cand = (b + np.arange(-half, half + 1)) % W.shape[1]
                            b = int(cand[np.argmax(gain[i, cand])])
                            probes += len(cand)
                        if int(i) in target_set:
                            hits += int(b == truth_all[i])
                            se += np.log2(1 + SNR * gain[i, b])
                            oracle_sum += oracle[i]
                            n += 1
                    total_probes += probes
            if n != len(target_set):
                raise AssertionError(f"Tracker targets mismatch: {n} vs {len(target_set)}")
            results.append({"stride": stride, "method": "tracker", "half": half,
                            "period": ("never" if period == 0 else period),
                            "probes_per_sample": float(total_probes / n),
                            "top1_inclusion": float(hits / n), "se_retention": float(se / oracle_sum),
                            "n_targets": n})
    return results


def train_one(stride: int, seed: int, device: torch.device):
    run_dir = OUT / f"stride_{stride}" / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt = run_dir / "best.pt"
    result_path = run_dir / "result.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    with np.load(DATA / f"stride_{stride}.npz") as d:
        train = WindowDataset(d, "train")
        val = WindowDataset(d, "val")
        test = WindowDataset(d, "test")
        channels = d["channels"]
        W = d["codebook"]
        cidx = d["cidx_test"][:, 0].astype(np.int64)
        ytest = d["beam_test"][:, 0].astype(np.int64)
    device_name = str(device)
    set_seed(seed)
    torch.backends.cudnn.benchmark = False
    train_loader = DataLoader(train, batch_size=256, shuffle=True, num_workers=0,
                              pin_memory=device.type == "cuda")
    val_loader = DataLoader(val, batch_size=512, shuffle=False, num_workers=0,
                            pin_memory=device.type == "cuda")
    test_loader = DataLoader(test, batch_size=512, shuffle=False, num_workers=0,
                             pin_memory=device.type == "cuda")
    model = TrajectoryGRU(hidden_size=128, num_layers=2, horizon=HORIZON,
                          num_beams=32, dropout=0.1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)
    best_val, patience, best_state = float("inf"), 0, None
    epochs = 100
    started = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for x, p, b in train_loader:
            x, p, b = x.to(device), p.to(device), b.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred_p, logits = model(x)
            loss, _ = combined_loss(pred_p, p, logits, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        vals, nb = 0.0, 0
        with torch.no_grad():
            for x, p, b in val_loader:
                x, p, b = x.to(device), p.to(device), b.to(device)
                pred_p, logits = model(x)
                l, _ = combined_loss(pred_p, p, logits, b)
                vals += float(l) * len(x); nb += len(x)
        v = vals / max(nb, 1)
        scheduler.step()
        if v < best_val - 1e-7:
            best_val, patience = v, 0
            best_state = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
            torch.save({"model_state_dict": best_state, "seed": seed, "stride": stride,
                        "best_val": best_val}, ckpt)
        else:
            patience += 1
        if epoch % 5 == 0 or epoch == 1:
            print(f"stride={stride} seed={seed} epoch={epoch} val={v:.5f} best={best_val:.5f}", flush=True)
        if patience >= 15:
            break
    if best_state is None:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        best_state = state["model_state_dict"]
    model.load_state_dict(best_state)
    model.eval()
    out = []
    with torch.no_grad():
        for x, _, _ in test_loader:
            _, logits = model(x.to(device))
            out.append(logits[:, 0, :].cpu().numpy())
    logits = np.concatenate(out)
    h = channels[cidx]
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    g = np.abs(h.conj() @ W) ** 2
    ks = metric(logits, ytest, g)
    result = {"stride": stride, "seed": seed, "best_val_loss": best_val,
              "epochs": epoch, "train_seconds": time.time() - started,
              "device": device_name, "n_test_targets": len(ytest),
              "feature_pipeline": "causal_difference_zeroed_at_partition_boundaries_v2",
              "metrics": [{"k": k, "inclusion": a, "se_retention": b,
                           "probes_per_sample": float(k)} for k, a, b in ks]}
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.save(run_dir / "logits_t1.npy", logits)
    print(f"completed stride={stride} seed={seed} epochs={epoch} sec={result['train_seconds']:.1f}", flush=True)
    return result


def main(data_dir: Path = DATA, split_path: Path = SPLIT, output_dir: Path = OUT,
         seeds: tuple[int, ...] = SEEDS):
    global DATA, SPLIT, OUT
    DATA, SPLIT, OUT = data_dir, split_path, output_dir
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_results = []
    for stride in STRIDES:
        for seed in seeds:
            all_results.append(train_one(stride, seed, device))
    with np.load(SPLIT) as d:
        row = d["row"].astype(np.int32)
        partition = d["partition"].astype(np.int8)
    with np.load(HERE / "data" / "o1_28_rowsplit_v3_pilot.npz") as d:
        channels, W = d["h"], d["W"]
    trackers = []
    for stride in STRIDES:
        with np.load(DATA / f"stride_{stride}.npz") as d:
            target_ids = d["cidx_test"][:, 0].astype(np.int64)
        trackers.extend(tracker_metrics(stride, target_ids, channels, W, row, partition))
    (OUT / "tracker_matched_all_strides.json").write_text(json.dumps(trackers, indent=2), encoding="utf-8")
    with (OUT / "gru_seed_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["stride", "seed", "k", "inclusion", "se_retention", "probes_per_sample", "n_test_targets"])
        for r in all_results:
            for m in r["metrics"]:
                w.writerow([r["stride"], r["seed"], m["k"], m["inclusion"], m["se_retention"], m["probes_per_sample"], r["n_test_targets"]])
    with (OUT / "tracker_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(trackers[0].keys()); w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(trackers)
    print(f"Saved matched experiment outputs to {OUT}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--split-path", type=Path, default=SPLIT)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    args = parser.parse_args()
    main(args.data_dir, args.split_path, args.output_dir,
         tuple(int(v) for v in args.seeds.split(",") if v))
