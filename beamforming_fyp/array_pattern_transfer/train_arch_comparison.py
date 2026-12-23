"""Three-architecture beam-tracking comparison on the guarded spatial split.

Trains GRU, LSTM, and Transformer on the same matched_windows_v2 data under
identical conditions (same strides, seeds, features, horizons).  For GRU the
existing logits from matched_experiment_v2 are reused when present; LSTM and
Transformer are always trained fresh inside arch_comparison_results/.

Evaluation:
  - Noise-free: beam quality via channel gains (same as train_matched_gru.py).
  - 3 dB SNR:   beam measurements corrupted by AWGN before argmax selection.
    At test time each sample's noisy received-power measurements are used to
    re-rank the architecture's top-8 shortlist; the final chosen beam is the
    shortlist member with highest noisy power.  This isolates the ML shortlist
    quality from full-search SNR effects.

Outputs (all under array_pattern_transfer/arch_comparison_results/):
  stride_{s}/{arch}/seed_{n}/best.pt          checkpoint
  stride_{s}/{arch}/seed_{n}/logits_t1.npy    test logits (N_test, 32)
  stride_{s}/{arch}/seed_{n}/result.json
  arch_comparison_metrics.csv                 K=1..8 curves, all conditions
  arch_comparison_noise.csv                   top-1/SE at K=1..8, noisy
  arch_comparison_summary.csv                 single-row means per (arch,stride)
  tracker_baselines.csv                       copied from matched_experiment_v2

Run from array_pattern_transfer/:
    py -3.11 train_arch_comparison.py
Or with options:
    py -3.11 train_arch_comparison.py --archs gru lstm --strides 1 5
"""
from __future__ import annotations

import argparse
import csv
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
from models.lstm_model import TrajectoryLSTM
from models.transformer_model import TrajectoryTransformer
from training.losses import combined_loss
from training.train import set_seed

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA    = HERE / "data" / "matched_windows_v2"
GRU_REF = HERE / "matched_experiment_v2"          # existing GRU logits
OUT     = HERE / "arch_comparison_results"

# ─── Experiment constants (must match train_matched_gru.py exactly) ────────────
SEEDS   = (42, 123, 456, 789, 2026)
STRIDES = (1, 5, 10)
HIST, HORIZON, NUM_BEAMS = 10, 5, 32
SNR_EVAL   = 10.0          # linear 10 dB — used for SE retention metric
SNR_3DB    = 10 ** (3 / 10)  # linear 3 dB  — noisy evaluation
EPOCHS     = 100
PATIENCE   = 15
LR         = 1e-3
BATCH      = 256
WEIGHT_DECAY = 1e-4

# ─── Architecture configs ──────────────────────────────────────────────────────
# Small Transformer matching checkpoints_rowsplit_v1 / configs/config.yaml.
# Large Transformer (checkpoints3) is for the dual-scenario O1_3p5 setting and
# is intentionally NOT used here.
ARCH_CONFIGS: dict[str, dict] = {
    "gru": {
        "hidden_size": 128,
        "num_layers":  2,
        "dropout":     0.1,
    },
    "lstm": {
        "hidden_size": 128,
        "num_layers":  2,
        "dropout":     0.1,
    },
    "transformer": {
        "d_model":        128,
        "nhead":          4,
        "num_layers":     3,
        "dim_feedforward": 256,
        "dropout":        0.05,
    },
}


# ─── Dataset ──────────────────────────────────────────────────────────────────

class WindowDataset(Dataset):
    """Thin wrapper around matched_windows_v2 NPZ arrays."""

    def __init__(self, d: np.lib.npyio.NpzFile, split: str) -> None:
        self.x    = torch.from_numpy(d[f"x_{split}"])       # (N, 10, 4)
        self.pos  = torch.from_numpy(d[f"pos_{split}"])     # (N,  5, 2)
        self.beam = torch.from_numpy(d[f"beam_{split}"]).long()  # (N, 5)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        return self.x[i], self.pos[i], self.beam[i]


# ─── Model factory ────────────────────────────────────────────────────────────

def build_model(arch: str) -> torch.nn.Module:
    cfg = ARCH_CONFIGS[arch]
    common = dict(input_dim=4, horizon=HORIZON, num_beams=NUM_BEAMS)
    if arch == "gru":
        return TrajectoryGRU(**common, **cfg)
    if arch == "lstm":
        return TrajectoryLSTM(**common, **cfg)
    if arch == "transformer":
        return TrajectoryTransformer(**common, **cfg)
    raise ValueError(f"Unknown arch: {arch!r}")


# ─── Metrics ──────────────────────────────────────────────────────────────────

def metric_rows(logits: np.ndarray, truth: np.ndarray, gains: np.ndarray,
                snr: float, ks=range(1, 9)) -> list[dict]:
    """Return K=1..8 inclusion and SE-retention rows (noise-free shortlist)."""
    oracle = np.log2(1 + snr * gains.max(axis=1)).mean()
    ranking = np.argsort(-logits, axis=1)
    rows = []
    for k in ks:
        hit = np.any(ranking[:, :k] == truth[:, None], axis=1).mean()
        best = np.take_along_axis(gains, ranking[:, :k], axis=1).max(axis=1)
        retention = np.log2(1 + snr * best).mean() / oracle
        rows.append({"k": k,
                     "inclusion": float(hit),
                     "se_retention": float(retention),
                     "probes_per_sample": float(k)})
    return rows


def noisy_metric_rows(logits: np.ndarray, truth: np.ndarray, gains: np.ndarray,
                      snr_eval: float, snr_noise: float, rng: np.random.Generator,
                      ks=range(1, 9)) -> list[dict]:
    """Noisy evaluation separating shortlist coverage from selection accuracy.

    Two distinct questions are answered per shortlist size K:

    1. shortlist_inclusion — is the true beam anywhere in the model's top-K?
       This is identical to the noisefree inclusion: the model's ranked list is
       fixed by its logits, which are computed before any measurement noise.
       Noise does not change which K beams the model nominates.

    2. noisy_top1_acc / noisy_se_retention — after probing all K shortlist
       beams with AWGN-corrupted power measurements, the system picks the
       noisy-argmax beam.  This measures whether that final selected beam is
       the true optimum, and what SE it achieves.

    The noise model: received power for beam b is  G[b] + n  where n ~ N(0,
    sigma^2) and sigma^2 = 1/snr_noise.  Noiseless gains G are used for
    SE computation after the beam is chosen, as the gains represent the true
    channel — noise only affects the measurement used to rank candidates.

    For K=1 noisy_top1_acc always equals noisefree inclusion: with one
    candidate there is no ranking choice to make, so noise cannot change the
    selected beam.  This is the correct physical behaviour.
    """
    oracle     = np.log2(1 + snr_eval * gains.max(axis=1)).mean()
    ranking    = np.argsort(-logits, axis=1)          # (N, 32)
    sigma      = np.sqrt(1.0 / snr_noise)
    N          = len(truth)
    rows = []
    for k in ks:
        cands      = ranking[:, :k]                   # (N, k)
        cand_gains = np.take_along_axis(gains, cands, axis=1)   # (N, k)

        # --- shortlist coverage (noise-independent) --------------------------
        shortlist_hit = np.any(cands == truth[:, None], axis=1)
        best_in_list  = cand_gains.max(axis=1)
        sl_inclusion  = float(shortlist_hit.mean())
        sl_se_ret     = float(np.log2(1 + snr_eval * best_in_list).mean() / oracle)

        # --- noisy argmax selection ------------------------------------------
        # Add independent Gaussian noise to each candidate's power measurement.
        noisy_power  = cand_gains + rng.standard_normal(cand_gains.shape) * sigma
        chosen_local = noisy_power.argmax(axis=1)         # (N,) index in cands
        chosen_gain  = cand_gains[np.arange(N), chosen_local]
        chosen_beam  = cands[np.arange(N), chosen_local]
        noisy_hit    = float((chosen_beam == truth).mean())
        noisy_se_ret = float(np.log2(1 + snr_eval * chosen_gain).mean() / oracle)

        rows.append({
            "k":                    k,
            # shortlist quality — independent of noise
            "shortlist_inclusion":  sl_inclusion,
            "shortlist_se_ret":     sl_se_ret,
            # selection accuracy after noisy probing
            "noisy_top1_acc":       noisy_hit,
            "noisy_se_retention":   noisy_se_ret,
            "probes_per_sample":    float(k),
        })
    return rows


# ─── Training ─────────────────────────────────────────────────────────────────

def train_one(arch: str, stride: int, seed: int,
              device: torch.device) -> tuple[np.ndarray, dict]:
    """Train one (arch, stride, seed) run and return (logits_t1, result_dict).

    If a completed result.json already exists the run is skipped and the
    saved logits are returned directly.
    """
    run_dir  = OUT / f"stride_{stride}" / arch / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt          = run_dir / "best.pt"
    result_path   = run_dir / "result.json"
    logits_path   = run_dir / "logits_t1.npy"

    if result_path.exists() and logits_path.exists():
        print(f"  [skip] stride={stride} {arch} seed={seed} — already done", flush=True)
        return np.load(logits_path), json.loads(result_path.read_text(encoding="utf-8"))

    # ── Load data ────────────────────────────────────────────────────────────
    with np.load(DATA / f"stride_{stride}.npz") as d:
        train_ds  = WindowDataset(d, "train")
        val_ds    = WindowDataset(d, "val")
        test_ds   = WindowDataset(d, "test")
        channels  = d["channels"]
        W         = d["codebook"]
        cidx_test = d["cidx_test"][:, 0].astype(np.int64)
        y_test    = d["beam_test"][:, 0].astype(np.int64)

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,
                              num_workers=0, pin_memory=pin)
    val_loader   = DataLoader(val_ds, batch_size=512, shuffle=False,
                              num_workers=0, pin_memory=pin)
    test_loader  = DataLoader(test_ds, batch_size=512, shuffle=False,
                              num_workers=0, pin_memory=pin)

    # ── Model / optimiser ────────────────────────────────────────────────────
    set_seed(seed)
    torch.backends.cudnn.benchmark = False
    model     = build_model(arch).to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                                            T_max=EPOCHS)

    best_val, patience_ctr, best_state = float("inf"), 0, None
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        # ── Train epoch ──────────────────────────────────────────────────────
        model.train()
        for x, p, b in train_loader:
            x, p, b = x.to(device), p.to(device), b.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred_p, logits_out = model(x)
            loss, _ = combined_loss(pred_p, p, logits_out, b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        # ── Validate ─────────────────────────────────────────────────────────
        model.eval()
        v_loss, nb = 0.0, 0
        with torch.no_grad():
            for x, p, b in val_loader:
                x, p, b = x.to(device), p.to(device), b.to(device)
                pred_p, logits_out = model(x)
                l, _ = combined_loss(pred_p, p, logits_out, b)
                v_loss += float(l) * len(x); nb += len(x)
        v = v_loss / max(nb, 1)
        scheduler.step()

        if v < best_val - 1e-7:
            best_val, patience_ctr = v, 0
            best_state = {k: val.detach().cpu().clone()
                          for k, val in model.state_dict().items()}
            torch.save({"model_state_dict": best_state, "arch": arch,
                        "seed": seed, "stride": stride, "best_val": best_val},
                       ckpt)
        else:
            patience_ctr += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"  stride={stride} {arch} seed={seed} "
                  f"epoch={epoch} val={v:.5f} best={best_val:.5f}", flush=True)

        if patience_ctr >= PATIENCE:
            break

    # ── Load best weights ────────────────────────────────────────────────────
    if best_state is None:
        saved = torch.load(ckpt, map_location="cpu", weights_only=False)
        best_state = saved["model_state_dict"]
    model.load_state_dict(best_state)
    model.eval()

    # ── Evaluate on test (t=1 step) ──────────────────────────────────────────
    out_logits = []
    with torch.no_grad():
        for x, _, _ in test_loader:
            _, lo = model(x.to(device))
            out_logits.append(lo[:, 0, :].cpu().numpy())
    logits = np.concatenate(out_logits)   # (N_test, 32)

    h = channels[cidx_test]
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    gains = np.abs(h.conj() @ W) ** 2    # (N_test, 32)

    result = {
        "arch": arch, "stride": stride, "seed": seed,
        "best_val_loss": float(best_val),
        "epochs": epoch,
        "train_seconds": round(time.time() - t0, 1),
        "n_test_targets": int(len(y_test)),
        "feature_pipeline": "causal_difference_zeroed_at_partition_boundaries_v2",
        "metrics_noisefree": metric_rows(logits, y_test, gains, SNR_EVAL),
    }
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    np.save(logits_path, logits)
    print(f"  done stride={stride} {arch} seed={seed} "
          f"epochs={epoch} sec={result['train_seconds']}", flush=True)
    return logits, result


# ─── GRU logit reuse ──────────────────────────────────────────────────────────

def load_or_link_gru(stride: int, seed: int) -> tuple[np.ndarray, dict] | None:
    """Return existing GRU logits from matched_experiment_v2 when available."""
    src_logits = GRU_REF / f"stride_{stride}" / f"seed_{seed}" / "logits_t1.npy"
    src_result = GRU_REF / f"stride_{stride}" / f"seed_{seed}" / "result.json"
    if not (src_logits.exists() and src_result.exists()):
        return None
    dest_dir = OUT / f"stride_{stride}" / "gru" / f"seed_{seed}"
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_logits = dest_dir / "logits_t1.npy"
    dest_result = dest_dir / "result.json"
    if not dest_logits.exists():
        import shutil
        shutil.copy2(src_logits, dest_logits)
    logits = np.load(dest_logits)
    orig   = json.loads(src_result.read_text(encoding="utf-8"))
    # Re-wrap to match the common format used by this script.
    with np.load(DATA / f"stride_{stride}.npz") as d:
        channels  = d["channels"]
        W         = d["codebook"]
        cidx_test = d["cidx_test"][:, 0].astype(np.int64)
        y_test    = d["beam_test"][:, 0].astype(np.int64)
    h      = channels[cidx_test]
    h      = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    gains  = np.abs(h.conj() @ W) ** 2
    result = {
        "arch": "gru", "stride": stride, "seed": seed,
        "best_val_loss": orig.get("best_val_loss", orig.get("best_val", None)),
        "epochs": orig.get("epochs", None),
        "train_seconds": orig.get("train_seconds", None),
        "n_test_targets": int(len(y_test)),
        "feature_pipeline": orig.get("feature_pipeline", ""),
        "metrics_noisefree": metric_rows(logits, y_test, gains, SNR_EVAL),
        "_source": "matched_experiment_v2",
    }
    if not dest_result.exists():
        dest_result.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return logits, result


# ─── Noise evaluation ─────────────────────────────────────────────────────────

def evaluate_noise(logits: np.ndarray, stride: int, seed: int, arch: str,
                   rng: np.random.Generator) -> list[dict]:
    with np.load(DATA / f"stride_{stride}.npz") as d:
        channels  = d["channels"]
        W         = d["codebook"]
        cidx_test = d["cidx_test"][:, 0].astype(np.int64)
        y_test    = d["beam_test"][:, 0].astype(np.int64)
    h     = channels[cidx_test]
    h     = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    gains = np.abs(h.conj() @ W) ** 2
    rows  = noisy_metric_rows(logits, y_test, gains,
                              snr_eval=SNR_EVAL, snr_noise=SNR_3DB,
                              rng=rng)
    for r in rows:
        r.update({"arch": arch, "stride": stride, "seed": seed,
                  "noise_snr_db": 3.0, "noise_model": "awgn_power_sigma_sqrt_1_over_snr"})
    return rows


# ─── Tracker baselines ────────────────────────────────────────────────────────

def copy_tracker_baselines() -> list[dict]:
    """Read tracker_matched_all_strides.json and return as a flat list."""
    src = GRU_REF / "tracker_matched_all_strides.json"
    if not src.exists():
        print(f"  [warn] tracker baseline file not found: {src}", flush=True)
        return []
    rows = json.loads(src.read_text(encoding="utf-8"))
    return rows


# ─── CSV helpers ──────────────────────────────────────────────────────────────

def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main(archs=("gru", "lstm", "transformer"),
         strides=STRIDES,
         seeds=SEEDS) -> None:

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    # Accumulate results
    all_noisefree: list[dict] = []   # arch_comparison_metrics.csv
    all_noisy: list[dict]     = []   # arch_comparison_noise.csv
    rng = np.random.default_rng(2026)

    for stride in strides:
        print(f"\n=== stride={stride} ===", flush=True)
        for arch in archs:
            for seed in seeds:
                # ── Obtain logits ─────────────────────────────────────────────
                if arch == "gru":
                    result_tuple = load_or_link_gru(stride, seed)
                    if result_tuple is None:
                        print(f"  GRU reference missing for stride={stride} "
                              f"seed={seed}; training fresh", flush=True)
                        logits, res = train_one("gru", stride, seed, device)
                    else:
                        logits, res = result_tuple
                        print(f"  [reuse GRU] stride={stride} seed={seed}", flush=True)
                else:
                    logits, res = train_one(arch, stride, seed, device)

                # ── Noise-free K-curve rows ───────────────────────────────────
                for r in res["metrics_noisefree"]:
                    all_noisefree.append({
                        "arch": arch, "stride": stride, "seed": seed,
                        "noise_snr_db": "noisefree",
                        **r,
                    })

                # ── Noisy evaluation rows ─────────────────────────────────────
                noisy_rows = evaluate_noise(logits, stride, seed, arch, rng)
                all_noisy.extend(noisy_rows)

    # ── Noisefree CSV ──────────────────────────────────────────────────────────
    nf_fields = ["arch", "stride", "seed", "noise_snr_db",
                 "k", "inclusion", "se_retention", "probes_per_sample"]
    write_csv(OUT / "arch_comparison_metrics.csv", all_noisefree, nf_fields)

    # ── Noisy CSV ─────────────────────────────────────────────────────────────
    noisy_fields = ["arch", "stride", "seed", "noise_snr_db", "noise_model",
                    "k",
                    "shortlist_inclusion", "shortlist_se_ret",
                    "noisy_top1_acc", "noisy_se_retention",
                    "probes_per_sample"]
    write_csv(OUT / "arch_comparison_noise.csv", all_noisy, noisy_fields)

    # ── Combined (both noise conditions together) ─────────────────────────────
    # Noisefree rows get the shortlist columns (they are equivalent).
    for r in all_noisefree:
        r.setdefault("shortlist_inclusion", r["inclusion"])
        r.setdefault("shortlist_se_ret",    r["se_retention"])
        r.setdefault("noisy_top1_acc",      r["inclusion"])
        r.setdefault("noisy_se_retention",  r["se_retention"])
        r.setdefault("noise_model",         "noisefree")
    all_combined = all_noisefree + all_noisy
    combined_fields = ["arch", "stride", "seed", "noise_snr_db", "noise_model",
                       "k",
                       "inclusion", "se_retention",
                       "shortlist_inclusion", "shortlist_se_ret",
                       "noisy_top1_acc", "noisy_se_retention",
                       "probes_per_sample"]
    write_csv(OUT / "arch_comparison_all_conditions.csv", all_combined, combined_fields)

    # ── Summary: mean over seeds at K=1, K=3, K=8 ────────────────────────────
    summary_rows: list[dict] = []

    # noisefree summary uses "inclusion" and "se_retention"
    for arch in archs:
        for stride in strides:
            for k in (1, 3, 8):
                subset = [r for r in all_noisefree
                          if r["arch"] == arch
                          and int(r["stride"]) == stride
                          and int(r["k"]) == k]
                if not subset:
                    continue
                summary_rows.append({
                    "arch": arch, "stride": stride, "noise": "noisefree", "k": k,
                    "n_seeds": len(subset),
                    "inclusion_mean":    round(np.mean([r["inclusion"]    for r in subset]), 4),
                    "inclusion_std":     round(np.std( [r["inclusion"]    for r in subset]), 4),
                    "se_retention_mean": round(np.mean([r["se_retention"] for r in subset]), 4),
                    "se_retention_std":  round(np.std( [r["se_retention"] for r in subset]), 4),
                    # noisy columns not applicable — fill with same values for table consistency
                    "noisy_top1_acc_mean":    round(np.mean([r["inclusion"]    for r in subset]), 4),
                    "noisy_top1_acc_std":     round(np.std( [r["inclusion"]    for r in subset]), 4),
                    "noisy_se_ret_mean":      round(np.mean([r["se_retention"] for r in subset]), 4),
                    "noisy_se_ret_std":       round(np.std( [r["se_retention"] for r in subset]), 4),
                })

    # 3 dB summary uses the two separate noisy columns
    for arch in archs:
        for stride in strides:
            for k in (1, 3, 8):
                subset = [r for r in all_noisy
                          if r["arch"] == arch
                          and int(r["stride"]) == stride
                          and int(r["k"]) == k]
                if not subset:
                    continue
                summary_rows.append({
                    "arch": arch, "stride": stride, "noise": "3dB", "k": k,
                    "n_seeds": len(subset),
                    # shortlist coverage (noise-independent)
                    "inclusion_mean":    round(np.mean([r["shortlist_inclusion"] for r in subset]), 4),
                    "inclusion_std":     round(np.std( [r["shortlist_inclusion"] for r in subset]), 4),
                    "se_retention_mean": round(np.mean([r["shortlist_se_ret"]    for r in subset]), 4),
                    "se_retention_std":  round(np.std( [r["shortlist_se_ret"]    for r in subset]), 4),
                    # noisy argmax selection accuracy
                    "noisy_top1_acc_mean":  round(np.mean([r["noisy_top1_acc"]    for r in subset]), 4),
                    "noisy_top1_acc_std":   round(np.std( [r["noisy_top1_acc"]    for r in subset]), 4),
                    "noisy_se_ret_mean":    round(np.mean([r["noisy_se_retention"] for r in subset]), 4),
                    "noisy_se_ret_std":     round(np.std( [r["noisy_se_retention"] for r in subset]), 4),
                })
    sum_fields = ["arch", "stride", "noise", "k", "n_seeds",
                  "inclusion_mean", "inclusion_std",
                  "se_retention_mean", "se_retention_std",
                  "noisy_top1_acc_mean", "noisy_top1_acc_std",
                  "noisy_se_ret_mean", "noisy_se_ret_std"]
    write_csv(OUT / "arch_comparison_summary.csv", summary_rows, sum_fields)

    # ── Tracker baselines ─────────────────────────────────────────────────────
    tracker = copy_tracker_baselines()
    if tracker:
        t_fields = list(tracker[0].keys())
        write_csv(OUT / "tracker_baselines.csv", tracker, t_fields)

    # ── Print summary table ───────────────────────────────────────────────────
    _print_summary(summary_rows, archs, strides)

    print(f"\nOutputs written to: {OUT}", flush=True)


def _print_summary(summary_rows: list[dict],
                   archs: tuple[str, ...],
                   strides: tuple[int, ...]) -> None:
    print("\n" + "=" * 88)
    print("Three-Architecture Comparison — mean over seeds")
    print(f"{'':>24}  {'K=1 incl':>8}  {'K=1 SE':>7}  "
          f"{'K=8 shortlist':>13}  {'K=8 noisy-top1':>14}  {'K=8 noisy-SE':>12}")
    for noise in ("noisefree", "3dB"):
        print(f"\n  Noise condition: {noise}")
        for stride in strides:
            print(f"  stride={stride}")
            for arch in archs:
                r1 = next((r for r in summary_rows
                            if r["arch"] == arch and int(r["stride"]) == stride
                            and r["noise"] == noise and int(r["k"]) == 1), None)
                r8 = next((r for r in summary_rows
                            if r["arch"] == arch and int(r["stride"]) == stride
                            and r["noise"] == noise and int(r["k"]) == 8), None)
                if r1 is None:
                    continue
                # For noisefree, noisy columns equal the shortlist columns.
                sl8  = r8["inclusion_mean"]  * 100 if r8 else float("nan")
                n1_8 = r8["noisy_top1_acc_mean"] * 100 if r8 else float("nan")
                ns8  = r8["noisy_se_ret_mean"] * 100 if r8 else float("nan")
                print(
                    f"    {arch:<12}  "
                    f"{r1['inclusion_mean']*100:>7.2f}%  "
                    f"{r1['se_retention_mean']*100:>6.2f}%  "
                    f"{sl8:>12.2f}%  "
                    f"{n1_8:>13.2f}%  "
                    f"{ns8:>11.2f}%"
                )
    print("=" * 88)
    if any(r["noise"] == "3dB" for r in summary_rows):
        print("\nNote: 'K=8 shortlist' = % windows where true beam is in top-8 (noise-independent).")
        print("      'K=8 noisy-top1' = % correct after noisy argmax from 8 candidates at 3 dB SNR.")
        print("      These should NOT be equal; if they are, re-check the noise model.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archs", nargs="+",
                        default=["gru", "lstm", "transformer"],
                        choices=["gru", "lstm", "transformer"])
    parser.add_argument("--strides", nargs="+", type=int,
                        default=list(STRIDES), choices=[1, 5, 10])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = parser.parse_args()
    main(archs=tuple(args.archs),
         strides=tuple(args.strides),
         seeds=tuple(args.seeds))
