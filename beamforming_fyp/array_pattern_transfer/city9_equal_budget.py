"""City9 within-scenario spatial generalisation — equal-probe-budget comparison.

Mirrors equal_budget_comparison.py exactly but loads from the City9 cache
(data/cache_city9/city_9_sanfrancisco_3p5_BS0_T10_N5.pkl) and uses the
City9 checkpoints (checkpoints_city9/).

Key City9-specific differences vs O1_28
----------------------------------------
1. Cache format: plain dicts (not TrajectoryDataset objects); inputs are
   already normalised — no additional normalisation applied here.

2. Codebook sign convention: the DFT codebook stored in the City9 cache has
   the opposite phase sign to the one used when computing beam labels.
   The relationship is:  stored_label = (32 - argmax_from_cache_codebook) % 32
   This is verified by 100% consistency on all usable training samples.

   Consequence:
   • Top-1 accuracy  → compare model predictions against STORED labels.
     The models were trained on stored labels so this is internally consistent.
   • SE computation  → use the CORRECTED codebook (negate spatial frequencies)
     so that gains reflect physical beamforming power.
     Corrected codebook: W_corr[:, k] = W_cache[:, (32-k) % 32]
     Equivalently: W_corr = W_cache[:, ::-1] rotated to keep beam-0 at index 0.
   • Oracle SE / outage oracle → also uses W_corr.

3. Zero-norm channels: 48.4% of channel vectors in the cache are zero-norm
   (blocked / inactive users in the DeepMIMO scenario). These produce
   undefined gains and cannot contribute a meaningful SE value.
   Steps whose target channel is zero-norm are EXCLUDED from SE and outage
   metrics. Top-1 accuracy includes them (the model still makes a prediction;
   we score it against the stored label).

4. Architecture: Transformer uses d_model=256, nhead=8, num_layers=4,
   dim_feedforward=512 (large). GRU and LSTM use hidden_size=128, 2 layers.

5. Split: row-disjoint (confirmed: 0 window overlap between train/val/test).
   No explicit spatial guard band — the split uses the same random row-based
   partitioning as the O1_28 rowsplit_v1 cache.

6. Val logits for GRU: GRU checkpoint IS present in checkpoints_city9/, so
   val logits are generated from the checkpoint (unlike O1_28 where the GRU
   checkpoint came from matched_experiment_v2 without a val set saved).

Outputs → results_city9/equal_budget/
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.gru_model import TrajectoryGRU
from models.lstm_model import TrajectoryLSTM
from models.transformer_model import TrajectoryTransformer

# ─── Paths ────────────────────────────────────────────────────────────────────
CACHE   = ROOT / "data" / "cache_city9" / "city_9_sanfrancisco_3p5_BS0_T10_N5.pkl"
CKPT    = ROOT / "checkpoints_city9"
OUT     = ROOT / "results_city9" / "equal_budget"

# ─── Experiment constants ─────────────────────────────────────────────────────
SEEDS    = (42, 123, 456, 789, 2026)
STRIDES  = ("row_split",)   # City9 cache has a single row-disjoint split; no
                             # stride axis here — stride is implicit in the rows.
                             # We label it "row_split" in the output.
BUDGETS  = (4, 6, 8, 10)
SNR_EVAL = 10.0
SNR_3DB  = 10 ** (3 / 10)
NUM_BEAMS = 32
HORIZON   = 5
SE_OUTAGE_THRESHOLD = 0.5
ARCHS    = ("gru", "lstm", "transformer")

TAU_GRID = np.arange(0.0, 0.96, 0.05)

ARCH_CONFIGS = {
    "gru":  dict(input_dim=4, hidden_size=128, num_layers=2,
                 horizon=HORIZON, num_beams=NUM_BEAMS, dropout=0.1),
    "lstm": dict(input_dim=4, hidden_size=128, num_layers=2,
                 horizon=HORIZON, num_beams=NUM_BEAMS, dropout=0.1),
    "transformer": dict(input_dim=4, d_model=256, nhead=8, num_layers=4,
                        dim_feedforward=512, dropout=0.1,
                        horizon=HORIZON, num_beams=NUM_BEAMS),
}


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_cache() -> dict:
    with open(CACHE, "rb") as f:
        b = pickle.load(f)
    # Normalise access: each split may be a plain dict or a Dataset object
    out = {}
    for split in ("train", "val", "test"):
        sd = b[split]
        def _get(sd, key):
            if isinstance(sd, dict):
                v = sd[key]
            else:
                v = getattr(sd, key)
            return v.numpy() if hasattr(v, "numpy") else np.array(v)
        out[split] = {
            "inputs":           _get(sd, "inputs").astype(np.float32),
            "target_beams":     _get(sd, "target_beams").astype(np.int64),
            "channel_indices":  _get(sd, "channel_indices").astype(np.int64),
        }
    out["channels"] = np.array(b["channels"])
    out["codebook"] = np.array(b["codebook"])     # original (possibly sign-flipped)
    # Build corrected codebook: W_corr[:, k] = W_cache[:, (32-k) % 32]
    W = out["codebook"]
    idx_corr = np.array([(32 - k) % 32 for k in range(NUM_BEAMS)])
    out["codebook_corr"] = W[:, idx_corr].copy()  # physically correct codebook
    out["bs_xy"]    = np.array(b["bs_xy"])
    out["pos_mean"] = np.array(b["pos_mean"])
    out["pos_std"]  = np.array(b["pos_std"])
    return out


def compute_gains_corr(channels: np.ndarray, W_corr: np.ndarray,
                       idx: np.ndarray) -> np.ndarray:
    """Unit-norm channel gains using the corrected codebook. Returns (N, 32)."""
    h = channels[idx].astype(np.complex64)
    norms = np.linalg.norm(h, axis=1, keepdims=True)
    zero  = norms.ravel() < 1e-10
    h     = h / np.maximum(norms, 1e-12)
    g     = np.abs(h.conj() @ W_corr) ** 2
    # Mark zero-norm rows so callers can exclude them
    g[zero] = -1.0   # sentinel: gain=-1 flags unusable channel
    return g


# ═══════════════════════════════════════════════════════════════════════════════
# Model loading and inference
# ═══════════════════════════════════════════════════════════════════════════════

def _build_model(arch: str) -> torch.nn.Module:
    if arch == "gru":         return TrajectoryGRU(**ARCH_CONFIGS["gru"])
    if arch == "lstm":        return TrajectoryLSTM(**ARCH_CONFIGS["lstm"])
    if arch == "transformer": return TrajectoryTransformer(**ARCH_CONFIGS["transformer"])
    raise ValueError(arch)


@torch.no_grad()
def _infer_logits(model: torch.nn.Module, x: np.ndarray,
                  device: torch.device) -> np.ndarray:
    model.eval()
    x_t = torch.from_numpy(x)
    out = []
    for i in range(0, len(x_t), 512):
        _, lo = model(x_t[i:i+512].to(device))
        out.append(lo[:, 0, :].cpu().numpy())
    return np.concatenate(out)   # (N, 32)


def load_logits(arch: str, x_val: np.ndarray, x_test: np.ndarray,
                device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Return (test_logits, val_logits).  Val logits are cached after first run."""
    ckpt_path = CKPT / f"{arch}_best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"City9 checkpoint missing: {ckpt_path}")

    model = _build_model(arch)
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state_dict"])
    model.to(device)

    test_cache = OUT / f"{arch}_test_logits.npy"
    val_cache  = OUT / f"{arch}_val_logits.npy"
    OUT.mkdir(parents=True, exist_ok=True)

    if test_cache.exists():
        test_logits = np.load(test_cache)
    else:
        test_logits = _infer_logits(model, x_test, device)
        np.save(test_cache, test_logits)

    if val_cache.exists():
        val_logits = np.load(val_cache)
    else:
        val_logits = _infer_logits(model, x_val, device)
        np.save(val_cache, val_logits)

    return test_logits, val_logits


# ═══════════════════════════════════════════════════════════════════════════════
# Frequency shortlist from training partition
# ═══════════════════════════════════════════════════════════════════════════════

def compute_freq_ranking(train: dict, channels: np.ndarray) -> np.ndarray:
    """Beam ranking by descending physical frequency on VALID training targets.

    Zero-norm channels (blocked users) produce stored label 0 as an argmax
    artefact (argmax of an all-zero gain vector returns 0).  Including them
    inflates stored beam 0 to rank first even though it never corresponds to
    a real receiver.  We exclude zero-norm target channels before counting.

    All indices are in stored-label space so they can be used directly as
    codebook column indices for W_corr (which maps stored→physical correctly).
    """
    all_norms = np.linalg.norm(channels, axis=1)
    ci        = train["channel_indices"][:, 0]       # first future channel per window
    stored    = train["target_beams"][:, 0]
    valid     = all_norms[ci] > 1e-10                # exclude zero-norm channels
    stored_valid = stored[valid]
    physical_valid = (NUM_BEAMS - stored_valid) % NUM_BEAMS
    phys_freq  = np.bincount(physical_valid, minlength=NUM_BEAMS)
    phys_rank  = np.argsort(-phys_freq, kind="stable")
    # Convert back to stored-label indices
    stored_rank = np.array([(NUM_BEAMS - p) % NUM_BEAMS for p in phys_rank],
                           dtype=np.int32)
    return stored_rank


# ═══════════════════════════════════════════════════════════════════════════════
# Candidate builders (identical logic to equal_budget_comparison.py)
# ═══════════════════════════════════════════════════════════════════════════════

def _local_candidates(b_prev: int, budget: int) -> list[int]:
    half  = (budget - 1) // 2
    return list(dict.fromkeys(
        [(b_prev + d) % NUM_BEAMS for d in range(-half, half + 1)]
    ))[:budget]


def _resweep_candidates(b_prev: int, budget: int, step: int) -> list[int]:
    n_blocks  = int(np.ceil(NUM_BEAMS / budget))
    start     = (step % n_blocks) * budget
    block     = [(start + i) % NUM_BEAMS for i in range(budget)]
    return list(dict.fromkeys([b_prev] + block))[:budget]


def _freq_candidates(b_prev: int, budget: int,
                     freq_ranking: np.ndarray) -> list[int]:
    top_b = freq_ranking[:budget].tolist()
    return list(dict.fromkeys([b_prev] + top_b))[:budget]


def _ml_candidates(b_prev: int, budget: int,
                   logits_row: np.ndarray) -> list[int]:
    ranking = np.argsort(-logits_row, kind="stable")[:budget]
    return list(dict.fromkeys([b_prev] + ranking.tolist()))[:budget]


# ═══════════════════════════════════════════════════════════════════════════════
# Measurement with optional AWGN
# ═══════════════════════════════════════════════════════════════════════════════

def measure(gains_row: np.ndarray, candidates: list[int],
            rng: np.random.Generator, snr_noise: float | None) -> int:
    cands  = np.asarray(candidates, dtype=np.int32)
    powers = gains_row[cands].astype(np.float64)
    if snr_noise is not None:
        powers = powers + rng.standard_normal(len(cands)) * np.sqrt(1.0 / snr_noise)
    return int(cands[np.argmax(powers)])


# ═══════════════════════════════════════════════════════════════════════════════
# Validation threshold selection
# ═══════════════════════════════════════════════════════════════════════════════

def select_threshold(val_logits: np.ndarray, y_val: np.ndarray,
                     val_gains_corr: np.ndarray, budget: int,
                     b_prev_default: int) -> float:
    """Pick τ on VALID validation windows only (zero-norm excluded).

    Zero-norm val windows have stored label 0 and g_row=-1 for every beam.
    Including them biases τ because the fallback argmax(all_-1)=index_0
    always returns cands[0], which may equal stored label 0, inflating
    hit counts at certain τ thresholds.  We exclude them from the sweep.
    """
    # Restrict to valid (non-zero-norm) validation windows
    valid_mask  = val_gains_corr.max(axis=1) >= 0   # (N_val,) bool
    if not valid_mask.any():
        return 0.0   # degenerate: no valid val windows, default τ=0

    vl   = val_logits[valid_mask]
    yv   = y_val[valid_mask]
    gc   = val_gains_corr[valid_mask]

    softmax = np.exp(vl - vl.max(axis=1, keepdims=True))
    softmax /= softmax.sum(axis=1, keepdims=True)
    conf = softmax.max(axis=1)
    best_tau, best_acc = 0.0, -1.0
    for tau in TAU_GRID:
        hits = 0
        for i in range(len(vl)):
            if conf[i] >= tau:
                cands = _ml_candidates(b_prev_default, budget, vl[i])
            else:
                cands = _local_candidates(b_prev_default, budget)
            g_row       = gc[i]
            valid_cands = [c for c in cands if g_row[c] >= 0]
            if not valid_cands:
                valid_cands = cands
            chosen = valid_cands[int(np.argmax(g_row[valid_cands]))]
            hits  += int(chosen == yv[i])
        acc = hits / len(vl)
        if acc > best_acc:
            best_acc, best_tau = acc, float(tau)
    return best_tau


# ═══════════════════════════════════════════════════════════════════════════════
# Window-level evaluation (City9 has no segment structure — each window is
# an independent sliding window from the row-disjoint split)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_one(
    method:        str,
    seed:          int,
    budget:        int,
    snr_noise:     float | None,
    test:          dict,
    gains_all_corr: np.ndarray,       # (N_channels, 32) corrected gains, -1 for zero-norm
    freq_ranking:  np.ndarray,
    test_logits:   np.ndarray | None,
    val_logits:    np.ndarray | None,
    y_val:         np.ndarray | None,
    val_gains_corr: np.ndarray | None,
    rng:           np.random.Generator,
) -> dict:
    cidx_test = test["channel_indices"][:, 0]   # first future step (t+1)
    y_test    = test["target_beams"][:, 0]       # stored labels
    N         = len(cidx_test)

    # Confidence threshold (val-tuned for ML methods)
    tau = 0.0
    tau_valid_n = 0   # number of valid val windows used for threshold selection
    b_prev_default = int(freq_ranking[0])
    if method in ("gru_hybrid", "lstm_hybrid", "transformer_hybrid"):
        tau = select_threshold(val_logits, y_val, val_gains_corr, budget, b_prev_default)
        tau_valid_n = int((val_gains_corr.max(axis=1) >= 0).sum())

    # Build logits lookup
    logits_arr = test_logits if test_logits is not None else None

    # For independent windows the causal "current beam" at the start of each
    # prediction horizon is not stored in the cache (only future indices are).
    # We initialise b_prev from the most frequent training beam, which is the
    # best a-priori estimate a system without tracking state could use.
    # This is fair across all methods and uses only training statistics.
    b_prev_default = int(freq_ranking[0])

    hits, se_sum, oracle_se_sum, outage_sum = 0, 0.0, 0.0, 0
    hits_valid = 0   # top-1 hits restricted to valid (non-zero-norm) windows
    probe_counts = []
    n_valid_se = 0   # steps with non-zero-norm channels (usable for SE)

    for i in range(N):
        g_row  = gains_all_corr[cidx_test[i]]   # (32,) with -1 for zero-norm
        is_valid_channel = g_row.max() >= 0      # at least one usable beam

        b_prev = b_prev_default

        # ── Candidate selection ──────────────────────────────────────────────
        if method == "local_tracker":
            cands = _local_candidates(b_prev, budget)
        elif method == "resweep_tracker":
            cands = _resweep_candidates(b_prev, budget, i)
        elif method == "freq_hybrid":
            cands = _freq_candidates(b_prev, budget, freq_ranking)
        else:
            lo    = logits_arr[i]
            softmax = np.exp(lo - lo.max()); softmax /= softmax.sum()
            if softmax.max() >= tau:
                cands = _ml_candidates(b_prev, budget, lo)
            else:
                cands = _local_candidates(b_prev, budget)

        cands = list(dict.fromkeys(cands))[:budget]

        # ── Filter to usable beams for measurement ───────────────────────────
        # Zero-norm channels give g=-1; we still probe them (the method has no
        # way to know in advance), but the noisy argmax will rank them last.
        b_chosen = measure(g_row, cands, rng, snr_noise)

        # ── Scoring ──────────────────────────────────────────────────────────
        hit = int(b_chosen == y_test[i])   # vs stored label (all windows)
        hits += hit
        probe_counts.append(len(cands))

        if is_valid_channel:
            oracle_g   = g_row[g_row >= 0].max()
            chosen_g   = max(0.0, float(g_row[b_chosen]))
            oracle_se  = float(np.log2(1 + SNR_EVAL * oracle_g))
            chosen_se  = float(np.log2(1 + SNR_EVAL * chosen_g))
            se_ret     = chosen_se / oracle_se if oracle_se > 1e-12 else 1.0
            se_sum    += se_ret
            oracle_se_sum += oracle_se
            outage_sum += int(se_ret < SE_OUTAGE_THRESHOLD)
            n_valid_se += 1
            hits_valid += hit   # same b_chosen, same hit flag, valid channel only

    top1_all   = hits / N                                            # all 5339 windows
    top1_valid = hits_valid / n_valid_se if n_valid_se > 0 else float("nan")  # valid only
    se_ret_avg = se_sum / n_valid_se if n_valid_se > 0 else float("nan")
    outage_p   = outage_sum / n_valid_se if n_valid_se > 0 else float("nan")
    avg_probes = float(np.mean(probe_counts))

    def _fmt(v): return round(v, 4) if not (isinstance(v, float) and np.isnan(v)) else "nan"

    return {
        "method":            method,
        "stride":            "row_split",
        "seed":              seed,
        "budget":            budget,
        "noise_snr_db":      "noisefree" if snr_noise is None else "3dB",
        # top1_acc_all: diagnostic only — includes zero-norm windows (beam-0 artefact hits)
        "top1_acc_all":      _fmt(top1_all),
        # top1_acc_valid: primary reporting metric — same beam as top1_acc_all,
        #                 but denominator is valid (non-zero-norm) windows only.
        #                 Consistent with SE and outage denominators.
        "top1_acc_valid":    _fmt(top1_valid),
        "se_retention":      _fmt(se_ret_avg),
        "avg_probes":        round(avg_probes, 4),
        "budget_util":       round(avg_probes / budget, 4),
        "outage_prob":       _fmt(outage_p),
        "n_steps_all":       N,
        "n_steps_valid":     n_valid_se,
        "tau":               round(tau, 4),
        "tau_valid_n":       tau_valid_n,   # val windows used for τ selection (0 for non-ML)
        "outage_threshold":  SE_OUTAGE_THRESHOLD,
        "note_b_prev":       f"b_prev=freq_ranking[0]={int(freq_ranking[0])} (most-frequent valid-training beam; independent windows)",
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main(archs=ARCHS, budgets=BUDGETS, seeds=SEEDS):
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading City9 cache...", flush=True)
    b = load_cache()
    channels     = b["channels"]
    W_corr       = b["codebook_corr"]
    train        = b["train"]
    val          = b["val"]
    test         = b["test"]

    # Precompute corrected gains for all channel indices that appear in test
    all_cidx = np.arange(len(channels), dtype=np.int64)
    gains_all_corr = compute_gains_corr(channels, W_corr, all_cidx)  # (N_ch, 32)

    # Precompute val gains for threshold selection
    val_cidx0       = val["channel_indices"][:, 0]
    val_gains_corr  = gains_all_corr[val_cidx0]   # (N_val, 32)
    y_val           = val["target_beams"][:, 0]

    # Frequency ranking from training
    freq_ranking = compute_freq_ranking(train, channels)
    print(f"Freq ranking top-8: {freq_ranking[:8].tolist()}", flush=True)

    # Load all arch logits once
    print("Loading model logits...", flush=True)
    arch_test_logits: dict[str, np.ndarray] = {}
    arch_val_logits:  dict[str, np.ndarray] = {}
    for arch in archs:
        tl, vl = load_logits(arch, val["inputs"], test["inputs"], device)
        arch_test_logits[arch] = tl
        arch_val_logits[arch]  = vl
        print(f"  {arch}: test={tl.shape}, val={vl.shape}", flush=True)

    noise_conditions = [("noisefree", None), ("3dB", SNR_3DB)]
    methods = ["local_tracker", "resweep_tracker", "freq_hybrid"] + \
              [f"{a}_hybrid" for a in archs]

    all_rows: list[dict] = []
    total = len(budgets) * len(noise_conditions) * len(seeds) * len(methods)
    done  = 0
    t0    = time.time()

    for budget in budgets:
        for noise_label, snr_noise in noise_conditions:
            for seed in seeds:
                rng = np.random.default_rng(
                    seed + budget * 100 + (0 if snr_noise is None else 1000)
                )
                for method in methods:
                    arch = method.replace("_hybrid", "") if "_hybrid" in method else None
                    row  = evaluate_one(
                        method         = method,
                        seed           = seed,
                        budget         = budget,
                        snr_noise      = snr_noise,
                        test           = test,
                        gains_all_corr = gains_all_corr,
                        freq_ranking   = freq_ranking,
                        test_logits    = arch_test_logits.get(arch) if arch else None,
                        val_logits     = arch_val_logits.get(arch)  if arch else None,
                        y_val          = y_val,
                        val_gains_corr = val_gains_corr,
                        rng            = rng,
                    )
                    all_rows.append(row)
                    done += 1

                elapsed = time.time() - t0
                print(f"  budget={budget} {noise_label} seed={seed} "
                      f"[{done}/{total}] {elapsed:.0f}s", flush=True)

    # ── Write per-seed CSV ────────────────────────────────────────────────────
    fields = ["method", "stride", "seed", "budget", "noise_snr_db",
              "top1_acc_all", "top1_acc_valid",
              "se_retention", "avg_probes", "budget_util",
              "outage_prob", "n_steps_all", "n_steps_valid",
              "tau", "tau_valid_n", "outage_threshold", "note_b_prev"]
    _write_csv(OUT / "city9_budget_results.csv", all_rows, fields)
    print(f"\nWrote {len(all_rows)} rows → {OUT / 'city9_budget_results.csv'}", flush=True)

    # ── Summary: mean ± std over seeds ───────────────────────────────────────
    summary_rows: list[dict] = []
    for method in methods:
        for budget in budgets:
            for noise_label, _ in noise_conditions:
                subset = [r for r in all_rows
                          if r["method"] == method
                          and int(r["budget"]) == budget
                          and r["noise_snr_db"] == noise_label]
                if not subset:
                    continue
                def _safe(key):
                    vals = [float(r[key]) for r in subset if r[key] != "nan"]
                    return vals
                top1a_v  = _safe("top1_acc_all")
                top1v_v  = _safe("top1_acc_valid")
                se_v     = _safe("se_retention")
                out_v    = _safe("outage_prob")
                prob_v   = _safe("avg_probes")
                summary_rows.append({
                    "method":               method,
                    "budget":               budget,
                    "noise_snr_db":         noise_label,
                    "n_seeds":              len(subset),
                    "top1_all_mean":        round(float(np.mean(top1a_v)), 4),
                    "top1_all_std":         round(float(np.std(top1a_v)),  4),
                    "top1_valid_mean":      round(float(np.mean(top1v_v)), 4) if top1v_v else "nan",
                    "top1_valid_std":       round(float(np.std(top1v_v)),  4) if top1v_v else "nan",
                    "se_ret_mean":          round(float(np.mean(se_v)),    4) if se_v else "nan",
                    "se_ret_std":           round(float(np.std(se_v)),     4) if se_v else "nan",
                    "outage_mean":          round(float(np.mean(out_v)),   4) if out_v else "nan",
                    "outage_std":           round(float(np.std(out_v)),    4) if out_v else "nan",
                    "avg_probes_mean":      round(float(np.mean(prob_v)),  4),
                    "budget_util_mean":     round(float(np.mean([float(r["budget_util"]) for r in subset])), 4),
                    "tau_mean":             round(float(np.mean([float(r["tau"]) for r in subset])), 4),
                    "n_steps_all":          int(subset[0]["n_steps_all"]),
                    "n_steps_valid":        int(subset[0]["n_steps_valid"]),
                })
    sum_fields = ["method", "budget", "noise_snr_db", "n_seeds",
                  "top1_all_mean", "top1_all_std",
                  "top1_valid_mean", "top1_valid_std",
                  "se_ret_mean", "se_ret_std",
                  "outage_mean", "outage_std",
                  "avg_probes_mean", "budget_util_mean", "tau_mean",
                  "n_steps_all", "n_steps_valid"]
    _write_csv(OUT / "city9_budget_summary.csv", summary_rows, sum_fields)

    _print_summary(summary_rows, methods, budgets)

    print(f"\nAll outputs in: {OUT}", flush=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _write_csv(path: Path, rows: list[dict],
               fields: list[str] | None = None) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _print_summary(summary_rows: list[dict], methods: list[str],
                   budgets: tuple) -> None:
    for noise in ("noisefree", "3dB"):
        print(f"\n{'='*80}")
        print(f"City9 Equal-Probe-Budget | noise={noise}  (top1=valid-only, 2632 windows)")
        print(f"{'method':<22}  " +
              "  ".join(f"B={b}  top1v  SE    out%" for b in budgets))
        print("-" * 80)
        for method in methods:
            parts = []
            for b in budgets:
                r = next((x for x in summary_rows
                          if x["method"] == method
                          and int(x["budget"]) == b
                          and x["noise_snr_db"] == noise), None)
                if r:
                    t1  = f"{float(r['top1_valid_mean'])*100:5.1f}%" if r['top1_valid_mean'] != 'nan' else "  — "
                    se  = f"{float(r['se_ret_mean'])*100:5.1f}%" if r['se_ret_mean'] != 'nan' else "  — "
                    out = f"{float(r['outage_mean'])*100:5.1f}%" if r['outage_mean'] != 'nan' else "  — "
                    parts.append(f"{t1}  {se}  {out}")
                else:
                    parts.append("  —     —     — ")
            print(f"  {method:<20}  " + "  ".join(parts))
        print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", nargs="+", type=int, default=list(BUDGETS))
    parser.add_argument("--seeds",   nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--archs",   nargs="+", default=list(ARCHS),
                        choices=["gru", "lstm", "transformer"])
    args = parser.parse_args()
    main(archs=tuple(args.archs), budgets=tuple(args.budgets), seeds=tuple(args.seeds))
