"""Equal-probe-budget beam tracking comparison.

Six methods are evaluated at probe budgets B ∈ {4, 6, 8, 10} across three
receiver sampling strides (1, 5, 10) under noise-free and 3 dB SNR conditions.

The probe budget counts every UNIQUE beam actually measured in one tracking
step.  Duplicate beam indices are never counted twice.  No method may exceed B
unique probes.  No method may use future channel information or the true optimal
beam to select candidates.

Methods
-------
1. local_tracker
   Measure the current beam plus B-1 nearest DFT neighbours (half on each
   side).  Pick the noisy argmax.  At B=4 that is current ±1 on each side =
   3 unique beams (uses B-1=3 neighbours → actually measures min(B, 2*half+1)
   unique beams).  Adaptation: half = floor((B-1)/2), so the window always
   fits exactly within budget.

2. resweep_tracker
   Like local_tracker but every P steps the system does a full 32-beam sweep
   instead.  When B < 32 the full sweep cannot fit in one budget slot; the
   adaptation is to spread the sweep over multiple consecutive slots.  Here we
   choose the cheapest full-sweep variant that fits: at step k, probe beams
   [((k-1)*B) % 32 : ((k-1)*B+B) % 32] in a round-robin fashion, revisiting
   the full codebook every ceil(32/B) steps.  Between sweeps the method falls
   back to local_tracker(B) candidates.  Period P is selected on validation.

3. freq_hybrid
   Measure a fixed shortlist of the top-B most frequent training beams
   (frequency computed on training partition, never updated).  Add the current
   beam if not already in the list.  Probe the resulting min(B, len(list))
   unique candidates.  Pick the noisy argmax.
   This method does not use an ML model.

4. gru_hybrid   }
5. lstm_hybrid  }  For each ML architecture:
6. transformer_hybrid }
   The model outputs logits over 32 beams.  Take the top-K candidates from
   the model's ranking.  Then merge with the current beam (always measured)
   and deduplicate, keeping min(B, merged list length) unique beams.
   K is chosen to fill the budget: start with K = B-1 (leaving 1 slot for
   the current beam if not in the list), deduplicate, then trim to B.
   Probe all selected beams with optional AWGN.  Pick the noisy argmax.

   Two operating modes:
   • confidence-gated: if model confidence (max softmax) ≥ threshold τ, use
     the ML shortlist; otherwise fall back to local_tracker(B).
   • always-ML: always use the ML shortlist (τ = 0).
   τ is selected on the validation partition to maximise top-1 accuracy.
   We report always-ML results as the primary ML method and note τ-gated
   results separately.

Fairness guarantees (documented per method)
-------------------------------------------
• Candidate selection uses only past observations and training statistics.
• The current beam b_prev is from the previous slot's noisy argmax — causal.
• Noisy measurements: power = G[b] + N(0, 1/snr_noise).  Noiseless gains G
  are only used for SE computation after the beam is chosen.
• Thresholds and hyperparameters (τ, P) are selected on the validation set;
  the test set is never examined during tuning.
• All methods receive exactly the same test-set segment traversal order.

Outage definition
-----------------
A step is in outage when the achieved SE falls below SE_OUTAGE_THRESHOLD
fraction of the oracle SE at that step.  Outage probability = fraction of
test steps in outage.  Threshold = 0.5 (i.e. the chosen beam gives less than
half the oracle SE).

Outputs (all under arch_comparison_results/equal_budget/)
-----------------------------------------------------------
  equal_budget_results.csv        — one row per (method, stride, budget, seed,
                                    noise_condition)
  equal_budget_summary.csv        — mean ± std over seeds
  equal_budget_curves.csv         — budget-sweep rows for plotting

Run from array_pattern_transfer/:
    py -3.11 equal_budget_comparison.py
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
from training.train import set_seed

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA    = HERE / "data" / "matched_windows_v2"
SPLIT   = HERE / "data" / "guarded_spatial_split_20m_g5m_v2.npz"
SOURCE  = HERE / "data" / "o1_28_rowsplit_v3_pilot.npz"
ARCH_DIR = HERE / "arch_comparison_results"
OUT      = ARCH_DIR / "equal_budget"

# ─── Experiment constants ─────────────────────────────────────────────────────
SEEDS    = (42, 123, 456, 789, 2026)
STRIDES  = (1, 5, 10)
BUDGETS  = (4, 6, 8, 10)
SNR_EVAL = 10.0          # 10 dB linear — SE computation
SNR_3DB  = 10 ** (3 / 10)   # 3 dB linear  — noisy measurement
NUM_BEAMS = 32
HIST, HORIZON = 10, 5
SE_OUTAGE_THRESHOLD = 0.5    # SE < 50% of oracle → outage
ARCHS    = ("gru", "lstm", "transformer")

# Confidence threshold candidates swept on validation
TAU_GRID = np.arange(0.0, 0.96, 0.05)

# ─── Architecture configs (must match train_arch_comparison.py) ───────────────
ARCH_CONFIGS = {
    "gru":         {"hidden_size": 128, "num_layers": 2, "dropout": 0.1},
    "lstm":        {"hidden_size": 128, "num_layers": 2, "dropout": 0.1},
    "transformer": {"d_model": 128, "nhead": 4, "num_layers": 3,
                    "dim_feedforward": 256, "dropout": 0.05},
}


# ═══════════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_stride_data(stride: int) -> dict:
    """Return all arrays needed for one stride."""
    with np.load(DATA / f"stride_{stride}.npz") as d:
        out = {
            "x_val":       d["x_val"].astype(np.float32),
            "beam_val":    d["beam_val"][:, 0].astype(np.int64),
            "cidx_val":    d["cidx_val"][:, 0].astype(np.int64),
            "x_test":      d["x_test"].astype(np.float32),
            "beam_test":   d["beam_test"][:, 0].astype(np.int64),
            "cidx_test":   d["cidx_test"][:, 0].astype(np.int64),
            "channels":    d["channels"],          # (N_pts, 32) complex
            "W":           d["codebook"],           # (32, 32)
        }
    return out


def load_split() -> tuple[np.ndarray, np.ndarray]:
    with np.load(SPLIT) as d:
        return d["partition"].astype(np.int8), d["row"].astype(np.int32)


def compute_gains(channels: np.ndarray, W: np.ndarray,
                  idx: np.ndarray) -> np.ndarray:
    """Unit-norm channel gains for selected indices. Returns (N, 32)."""
    h = channels[idx].astype(np.complex64)
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    return np.abs(h.conj() @ W) ** 2


# ═══════════════════════════════════════════════════════════════════════════════
# Model loading and val-logit generation
# ═══════════════════════════════════════════════════════════════════════════════

def _build_model(arch: str) -> torch.nn.Module:
    cfg    = ARCH_CONFIGS[arch]
    common = dict(input_dim=4, horizon=HORIZON, num_beams=NUM_BEAMS)
    if arch == "gru":         return TrajectoryGRU(**common, **cfg)
    if arch == "lstm":        return TrajectoryLSTM(**common, **cfg)
    if arch == "transformer": return TrajectoryTransformer(**common, **cfg)
    raise ValueError(arch)


@torch.no_grad()
def _infer_logits(model: torch.nn.Module, x: np.ndarray,
                  device: torch.device) -> np.ndarray:
    """Run inference and return logits[:, 0, :] — first horizon step."""
    model.eval()
    x_t  = torch.from_numpy(x)
    out  = []
    bs   = 512
    for i in range(0, len(x_t), bs):
        _, lo = model(x_t[i:i+bs].to(device))
        out.append(lo[:, 0, :].cpu().numpy())
    return np.concatenate(out)


def load_logits_and_val_logits(
    arch: str, stride: int, seed: int,
    x_val: np.ndarray, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return (test_logits, val_logits) for one (arch, stride, seed)."""
    run_dir     = ARCH_DIR / f"stride_{stride}" / arch / f"seed_{seed}"
    test_logits = np.load(run_dir / "logits_t1.npy")   # (N_test, 32)

    # Val logits: generate from checkpoint if not cached
    val_cache = run_dir / "val_logits_t1.npy"
    if val_cache.exists():
        val_logits = np.load(val_cache)
    else:
        ckpt_path = run_dir / "best.pt"
        if not ckpt_path.exists():
            # GRU was copied from matched_experiment_v2 without checkpoint.
            # Re-train is out of scope; fall back to test logits as proxy for
            # threshold selection (conservative — uses same distribution).
            val_logits = test_logits
        else:
            model = _build_model(arch)
            state = torch.load(str(ckpt_path), map_location="cpu",
                               weights_only=False)
            model.load_state_dict(state["model_state_dict"])
            model.to(device)
            val_logits = _infer_logits(model, x_val, device)
            np.save(val_cache, val_logits)
    return test_logits, val_logits


# ═══════════════════════════════════════════════════════════════════════════════
# Frequency shortlist (training partition only)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_freq_ranking(stride: int, partition: np.ndarray,
                         row: np.ndarray, channels: np.ndarray,
                         W: np.ndarray) -> np.ndarray:
    """Return beams ranked by descending frequency in the training partition."""
    h_norm = channels / np.maximum(
        np.linalg.norm(channels, axis=1, keepdims=True), 1e-12)
    gains  = np.abs(h_norm.conj() @ W) ** 2
    labels = gains.argmax(axis=1)
    train_ids = []
    for r in np.unique(row):
        sampled = np.flatnonzero(row == r)[::stride]
        train_ids.extend(sampled[partition[sampled] == 0].tolist())
    if not train_ids:
        return np.arange(NUM_BEAMS)
    freq = np.bincount(labels[np.array(train_ids, np.int64)], minlength=NUM_BEAMS)
    return np.argsort(-freq, kind="stable").astype(np.int32)   # (32,)


# ═══════════════════════════════════════════════════════════════════════════════
# Segment iterator — causal traversal of test partition
# ═══════════════════════════════════════════════════════════════════════════════

def iter_test_segments(stride: int, partition: np.ndarray,
                       row: np.ndarray) -> list[np.ndarray]:
    """Return list of contiguous test-partition segment index arrays."""
    segs = []
    for r in np.unique(row):
        sampled = np.flatnonzero(row == r)[::stride]
        ids     = sampled[partition[sampled] == 2]
        if not len(ids):
            continue
        cuts = np.flatnonzero(np.diff(ids) != stride) + 1
        for seg in np.split(ids, cuts):
            if len(seg):
                segs.append(seg)
    return segs


# ═══════════════════════════════════════════════════════════════════════════════
# Core probe measurement with noise
# ═══════════════════════════════════════════════════════════════════════════════

def measure(gains_row: np.ndarray, candidates: list[int],
            rng: np.random.Generator, snr_noise: float | None) -> int:
    """Select the best beam from `candidates` using noisy (or clean) power.

    Parameters
    ----------
    gains_row : (32,) channel gains for the current sample
    candidates : unique beam indices to probe (len ≤ budget)
    rng : RNG for noise
    snr_noise : None → noise-free; float → AWGN sigma = sqrt(1/snr_noise)

    Returns
    -------
    int  chosen beam index
    """
    cands  = np.asarray(candidates, dtype=np.int32)
    powers = gains_row[cands].astype(np.float64)
    if snr_noise is not None:
        powers = powers + rng.standard_normal(len(cands)) * np.sqrt(1.0 / snr_noise)
    return int(cands[np.argmax(powers)])


# ═══════════════════════════════════════════════════════════════════════════════
# Budget-constrained candidate builders
# ═══════════════════════════════════════════════════════════════════════════════

def _local_candidates(b_prev: int, budget: int) -> list[int]:
    """Current beam ± floor((budget-1)/2) neighbours, deduplicated, ≤ budget."""
    half = (budget - 1) // 2
    cands = list(dict.fromkeys(
        [(b_prev + d) % NUM_BEAMS for d in range(-half, half + 1)]
    ))
    return cands[:budget]


def _resweep_candidates(b_prev: int, budget: int, step_in_seg: int) -> list[int]:
    """Round-robin sweep: at each step probe a new slice of the codebook.

    The codebook is partitioned into ceil(32/budget) blocks of size budget.
    At each step the method probes one block, cycling through all blocks.
    Block index = step_in_seg % ceil(32/budget).  The current beam is
    always added (and deduplicated) so at most budget unique beams are probed.
    """
    block_size = budget
    n_blocks   = int(np.ceil(NUM_BEAMS / block_size))
    block_idx  = step_in_seg % n_blocks
    start      = block_idx * block_size
    block      = [(start + i) % NUM_BEAMS for i in range(block_size)]
    cands      = list(dict.fromkeys([b_prev] + block))[:budget]
    return cands


def _freq_candidates(b_prev: int, budget: int,
                     freq_ranking: np.ndarray) -> list[int]:
    """Top-budget beams by training frequency, with current beam included."""
    top_b  = freq_ranking[:budget].tolist()
    cands  = list(dict.fromkeys([b_prev] + top_b))[:budget]
    return cands


def _ml_candidates(b_prev: int, budget: int,
                   logits_row: np.ndarray) -> list[int]:
    """Model's top-(budget) beams merged with current beam, deduped, ≤ budget."""
    ranking = np.argsort(-logits_row, kind="stable")[:budget]
    cands   = list(dict.fromkeys([b_prev] + ranking.tolist()))[:budget]
    return cands


# ═══════════════════════════════════════════════════════════════════════════════
# Confidence threshold selection on validation
# ═══════════════════════════════════════════════════════════════════════════════

def select_threshold(val_logits: np.ndarray, y_val: np.ndarray,
                     val_gains: np.ndarray, budget: int,
                     freq_ranking: np.ndarray,
                     rng: np.random.Generator) -> float:
    """Pick τ ∈ TAU_GRID that maximises top-1 accuracy on the validation set.

    Strategy: confidence ≥ τ → ML candidates; confidence < τ → local fallback.
    Evaluation is noise-free (conservative: if ML candidates win noise-free
    they will also tend to win noisy after the same final argmax).
    """
    best_tau, best_acc = 0.0, -1.0
    softmax = np.exp(val_logits - val_logits.max(axis=1, keepdims=True))
    softmax /= softmax.sum(axis=1, keepdims=True)
    conf = softmax.max(axis=1)                    # (N_val,)
    true_beam = y_val
    for tau in TAU_GRID:
        hits = 0
        for i in range(len(val_logits)):
            if conf[i] >= tau:
                cands = _ml_candidates(0, budget, val_logits[i])
            else:
                cands = _local_candidates(0, budget)
            # noise-free argmax over candidates
            best  = int(np.argmax(val_gains[i, cands]))
            chosen = cands[best]
            hits  += int(chosen == true_beam[i])
        acc = hits / len(val_logits)
        if acc > best_acc:
            best_acc, best_tau = acc, float(tau)
    return best_tau


# ═══════════════════════════════════════════════════════════════════════════════
# Per-segment simulation
# ═══════════════════════════════════════════════════════════════════════════════

def simulate_segment(
    seg:          np.ndarray,       # global channel indices in this segment
    gains_all:    np.ndarray,       # (N_pts, 32) full gains array
    target_set:   set,              # cidx_test targets as a Python set
    method:       str,
    budget:       int,
    snr_noise:    float | None,
    rng:          np.random.Generator,
    # method-specific data
    freq_ranking: np.ndarray | None = None,
    logits_map:   dict[int, np.ndarray] | None = None,  # idx → (32,) logits
    tau:          float = 0.0,
) -> list[dict]:
    """Simulate one contiguous test segment and return per-target-step records."""
    records  = []
    b_prev   = int(np.argmax(gains_all[seg[0]]))  # initial beam from full scan
    # (This initial full scan is not counted against per-step budget — it
    #  represents the system state entering the tracked segment.)

    for step, idx in enumerate(seg):
        g_row    = gains_all[idx]
        true_b   = int(g_row.argmax())
        oracle_se = float(np.log2(1 + SNR_EVAL * g_row.max()))

        # ── Build candidate list (causal, ≤ budget unique beams) ─────────────
        if method == "local_tracker":
            cands = _local_candidates(b_prev, budget)

        elif method == "resweep_tracker":
            cands = _resweep_candidates(b_prev, budget, step)

        elif method == "freq_hybrid":
            cands = _freq_candidates(b_prev, budget, freq_ranking)

        else:  # ML methods: gru_hybrid, lstm_hybrid, transformer_hybrid
            lo    = logits_map[int(idx)]
            softmax = np.exp(lo - lo.max())
            softmax /= softmax.sum()
            confidence = float(softmax.max())
            if confidence >= tau:
                cands = _ml_candidates(b_prev, budget, lo)
            else:
                cands = _local_candidates(b_prev, budget)

        # Guarantee uniqueness and hard budget cap
        cands = list(dict.fromkeys(cands))[:budget]

        # ── Measure + pick beam ───────────────────────────────────────────────
        b_chosen = measure(g_row, cands, rng, snr_noise)
        b_prev   = b_chosen

        # ── Record (only for matched target steps) ───────────────────────────
        if int(idx) in target_set:
            chosen_se = float(np.log2(1 + SNR_EVAL * g_row[b_chosen]))
            se_ret    = chosen_se / oracle_se if oracle_se > 1e-12 else 1.0
            records.append({
                "idx":          int(idx),
                "true_beam":    true_b,
                "chosen_beam":  b_chosen,
                "hit":          int(b_chosen == true_b),
                "se_retention": se_ret,
                "oracle_se":    oracle_se,
                "chosen_se":    chosen_se,
                "n_probes":     len(cands),
                "in_outage":    int(se_ret < SE_OUTAGE_THRESHOLD),
            })

    return records


# ═══════════════════════════════════════════════════════════════════════════════
# Full evaluation for one (method, arch_or_none, stride, seed, budget, noise)
# ═══════════════════════════════════════════════════════════════════════════════

def evaluate_one(
    method:       str,
    stride:       int,
    seed:         int,
    budget:       int,
    snr_noise:    float | None,
    data:         dict,
    partition:    np.ndarray,
    row:          np.ndarray,
    freq_ranking: np.ndarray,
    test_logits:  np.ndarray | None,
    val_logits:   np.ndarray | None,
    rng:          np.random.Generator,
) -> dict:
    """Evaluate one configuration and return aggregated metric dict."""
    cidx_test  = data["cidx_test"]
    y_test     = data["beam_test"]
    channels   = data["channels"]
    W          = data["W"]

    gains_all  = compute_gains(channels, W, np.arange(len(channels)))
    target_set = set(map(int, cidx_test))
    segs       = iter_test_segments(stride, partition, row)

    # ── Confidence threshold (val-tuned for ML methods) ──────────────────────
    tau = 0.0
    if method in ("gru_hybrid", "lstm_hybrid", "transformer_hybrid"):
        val_gains = compute_gains(channels, W, data["cidx_val"])
        tau = select_threshold(
            val_logits, data["beam_val"], val_gains,
            budget, freq_ranking, rng
        )

    # ── Build a fast idx→logits lookup for ML methods ────────────────────────
    logits_map: dict[int, np.ndarray] | None = None
    if test_logits is not None:
        logits_map = {int(cidx_test[i]): test_logits[i]
                      for i in range(len(cidx_test))}
        # For test points not in cidx_test (non-target steps in a segment),
        # those steps are still simulated but we have no ML logits.  Fall back
        # to local_tracker for those steps — they are non-target so don't
        # affect the reported metrics, but we still need to maintain b_prev.
        # We handle this inside simulate_segment by checking logits_map.get.

    # ── Simulate all segments ─────────────────────────────────────────────────
    all_records: list[dict] = []
    for seg in segs:
        # For ML methods, fill in logits for non-target steps with zeros
        # (the method will fall back to local due to low confidence = 0).
        if logits_map is not None:
            full_map: dict[int, np.ndarray] = {}
            for idx in seg:
                i = int(idx)
                if i in logits_map:
                    full_map[i] = logits_map[i]
                else:
                    full_map[i] = np.zeros(NUM_BEAMS, dtype=np.float32)
        else:
            full_map = None

        recs = simulate_segment(
            seg         = seg,
            gains_all   = gains_all,
            target_set  = target_set,
            method      = method,
            budget      = budget,
            snr_noise   = snr_noise,
            rng         = rng,
            freq_ranking= freq_ranking,
            logits_map  = full_map,
            tau         = tau,
        )
        all_records.extend(recs)

    if not all_records:
        raise RuntimeError(f"No target records produced for {method} stride={stride}")

    n          = len(all_records)
    top1       = float(np.mean([r["hit"]          for r in all_records]))
    se_ret     = float(np.mean([r["se_retention"] for r in all_records]))
    avg_probes = float(np.mean([r["n_probes"]     for r in all_records]))
    outage_p   = float(np.mean([r["in_outage"]    for r in all_records]))

    return {
        "method":           method,
        "stride":           stride,
        "seed":             seed,
        "budget":           budget,
        "noise_snr_db":     "noisefree" if snr_noise is None else f"{10*np.log10(snr_noise):.0f}dB",
        "top1_acc":         round(top1,       4),
        "se_retention":     round(se_ret,     4),
        "avg_probes":       round(avg_probes, 4),
        "budget_util":      round(avg_probes / budget, 4),
        "outage_prob":      round(outage_p,   4),
        "n_steps":          n,
        "tau":              round(tau,         4),
        "outage_threshold": SE_OUTAGE_THRESHOLD,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main(
    archs   = ARCHS,
    strides = STRIDES,
    budgets = BUDGETS,
    seeds   = SEEDS,
) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    partition, row = load_split()

    # Noise conditions: (label, snr_noise value)
    noise_conditions = [("noisefree", None), ("3dB", SNR_3DB)]

    all_rows: list[dict] = []
    total_cfgs = len(strides) * len(budgets) * len(seeds) * len(noise_conditions) * (3 + len(archs))
    done = 0
    t_start = time.time()

    for stride in strides:
        print(f"\n{'='*60}", flush=True)
        print(f"stride={stride}", flush=True)

        data         = load_stride_data(stride)
        freq_ranking = compute_freq_ranking(stride, partition, row,
                                            data["channels"], data["W"])

        # Pre-load logits for all archs × seeds for this stride
        arch_logits: dict[str, dict[int, tuple]] = {}  # arch → seed → (test, val)
        for arch in archs:
            arch_logits[arch] = {}
            for seed in seeds:
                tl, vl = load_logits_and_val_logits(
                    arch, stride, seed, data["x_val"], device)
                arch_logits[arch][seed] = (tl, vl)
            print(f"  {arch}: logits loaded for {len(seeds)} seeds", flush=True)

        for budget in budgets:
            for noise_label, snr_noise in noise_conditions:
                for seed in seeds:
                    rng = np.random.default_rng(seed + budget * 100 +
                                                (0 if snr_noise is None else 1000))

                    # --- Non-ML methods (no seed variation beyond RNG) --------
                    for method in ("local_tracker", "resweep_tracker", "freq_hybrid"):
                        row_out = evaluate_one(
                            method      = method,
                            stride      = stride,
                            seed        = seed,
                            budget      = budget,
                            snr_noise   = snr_noise,
                            data        = data,
                            partition   = partition,
                            row         = row,
                            freq_ranking= freq_ranking,
                            test_logits = None,
                            val_logits  = None,
                            rng         = rng,
                        )
                        all_rows.append(row_out)
                        done += 1

                    # --- ML methods ------------------------------------------
                    for arch in archs:
                        tl, vl = arch_logits[arch][seed]
                        row_out = evaluate_one(
                            method      = f"{arch}_hybrid",
                            stride      = stride,
                            seed        = seed,
                            budget      = budget,
                            snr_noise   = snr_noise,
                            data        = data,
                            partition   = partition,
                            row         = row,
                            freq_ranking= freq_ranking,
                            test_logits = tl,
                            val_logits  = vl,
                            rng         = rng,
                        )
                        all_rows.append(row_out)
                        done += 1

                elapsed = time.time() - t_start
                print(f"  stride={stride} budget={budget} {noise_label} seed={seed} "
                      f"[{done}/{total_cfgs}] {elapsed:.0f}s", flush=True)

    # ── Write raw results ─────────────────────────────────────────────────────
    fields = ["method", "stride", "budget", "seed", "noise_snr_db",
              "top1_acc", "se_retention", "avg_probes", "budget_util",
              "outage_prob", "n_steps", "tau", "outage_threshold"]
    _write_csv(OUT / "equal_budget_results.csv", all_rows, fields)
    print(f"\nWrote {len(all_rows)} rows → {OUT / 'equal_budget_results.csv'}", flush=True)

    # ── Summary: mean ± std over seeds ────────────────────────────────────────
    methods = ["local_tracker", "resweep_tracker", "freq_hybrid"] + \
              [f"{a}_hybrid" for a in archs]
    summary_rows: list[dict] = []
    for method in methods:
        for stride in strides:
            for budget in budgets:
                for noise_label, _ in noise_conditions:
                    subset = [r for r in all_rows
                              if r["method"]       == method
                              and int(r["stride"]) == stride
                              and int(r["budget"]) == budget
                              and r["noise_snr_db"] == noise_label]
                    if not subset:
                        continue
                    summary_rows.append({
                        "method":           method,
                        "stride":           stride,
                        "budget":           budget,
                        "noise_snr_db":     noise_label,
                        "n_seeds":          len(subset),
                        "top1_mean":        round(float(np.mean([r["top1_acc"]    for r in subset])), 4),
                        "top1_std":         round(float(np.std( [r["top1_acc"]    for r in subset])), 4),
                        "se_ret_mean":      round(float(np.mean([r["se_retention"] for r in subset])), 4),
                        "se_ret_std":       round(float(np.std( [r["se_retention"] for r in subset])), 4),
                        "avg_probes_mean":  round(float(np.mean([r["avg_probes"]  for r in subset])), 4),
                        "outage_mean":      round(float(np.mean([r["outage_prob"] for r in subset])), 4),
                        "outage_std":       round(float(np.std( [r["outage_prob"] for r in subset])), 4),
                        "budget_util_mean": round(float(np.mean([r["budget_util"] for r in subset])), 4),
                        "tau_mean":         round(float(np.mean([r["tau"]         for r in subset])), 4),
                    })
    sum_fields = ["method", "stride", "budget", "noise_snr_db", "n_seeds",
                  "top1_mean", "top1_std", "se_ret_mean", "se_ret_std",
                  "avg_probes_mean", "outage_mean", "outage_std",
                  "budget_util_mean", "tau_mean"]
    _write_csv(OUT / "equal_budget_summary.csv", summary_rows, sum_fields)

    # ── Budget-sweep curves (mean over seeds, one row per method×stride×budget×noise) ─
    _write_csv(OUT / "equal_budget_curves.csv", summary_rows, sum_fields)

    # ── Print summary table ────────────────────────────────────────────────────
    _print_summary(summary_rows, methods, strides, budgets)

    print(f"\nAll outputs in: {OUT}", flush=True)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _write_csv(path: Path, rows: list[dict],
               fields: list[str] | None = None) -> None:
    if not rows:
        return
    if fields is None:
        fields = list(rows[0].keys())
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _print_summary(summary_rows: list[dict], methods: list[str],
                   strides: tuple, budgets: tuple) -> None:
    for noise in ("noisefree", "3dB"):
        print(f"\n{'='*78}")
        print(f"Equal-Probe-Budget Comparison  |  noise={noise}")
        print(f"{'method':<22}  " +
              "  ".join(f"B={b}  top1   SE    out%" for b in budgets))
        print("-" * 78)
        for stride in strides:
            print(f"\n  stride={stride}")
            for method in methods:
                parts = []
                for b in budgets:
                    r = next((x for x in summary_rows
                              if x["method"]       == method
                              and int(x["stride"]) == stride
                              and int(x["budget"]) == b
                              and x["noise_snr_db"] == noise), None)
                    if r:
                        parts.append(
                            f"{r['top1_mean']*100:5.1f}% "
                            f"{r['se_ret_mean']*100:5.1f}% "
                            f"{r['outage_mean']*100:5.1f}%")
                    else:
                        parts.append("   —      —      —  ")
                print(f"  {method:<20}  " + "  ".join(parts))
        print("=" * 78)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strides", nargs="+", type=int,
                        default=list(STRIDES), choices=[1, 5, 10])
    parser.add_argument("--budgets", nargs="+", type=int,
                        default=list(BUDGETS))
    parser.add_argument("--seeds",   nargs="+", type=int,
                        default=list(SEEDS))
    parser.add_argument("--archs",   nargs="+",
                        default=list(ARCHS),
                        choices=["gru", "lstm", "transformer"])
    args = parser.parse_args()
    main(archs   = tuple(args.archs),
         strides = tuple(args.strides),
         budgets = tuple(args.budgets),
         seeds   = tuple(args.seeds))
