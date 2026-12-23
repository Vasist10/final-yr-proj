"""Equal-probe-budget beam tracking comparison.

Six methods are evaluated at probe budgets B ∈ {4, 6, 8, 10} across three
receiver sampling strides (1, 5, 10) under clean and 3-dB-standard-deviation
log-power measurement perturbations.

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
• Noisy measurements: measured power = G[b] × 10^(ε/10), ε ~ N(0, σ_dB²),
  with σ_dB=3 for the noisy condition. This matches the guarded tracker study.
• Thresholds and hyperparameters (τ, P) are selected on the validation set;
  the test set is never examined during tuning.
• All methods receive exactly the same test-set segment traversal order.

Outage definition
-----------------
A step is in outage when the achieved SE falls below SE_OUTAGE_THRESHOLD
fraction of the oracle SE at that step.  Outage probability = fraction of
test steps in outage.  Threshold = 0.5 (i.e. the chosen beam gives less than
half the oracle SE).

Outputs (all under arch_comparison_results/equal_budget_audited/)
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
import hashlib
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
OUT      = ARCH_DIR / "equal_budget_audited"

# ─── Experiment constants ─────────────────────────────────────────────────────
SEEDS    = (42, 123, 456, 789, 2026)
STRIDES  = (1, 5, 10)
BUDGETS  = (4, 6, 8, 10)
SNR_EVAL = 10.0          # 10 dB linear — SE computation
NOISE_SIGMA_DB = 3.0         # dB-domain Gaussian standard deviation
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
            "valid_channel_mask": (np.linalg.norm(d["channels"], axis=1) > 1e-10),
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
    x_val: np.ndarray, x_test: np.ndarray, device: torch.device
) -> dict:
    """Infer both partitions from this run's checkpoint into audited caches."""
    run_dir = ARCH_DIR / f"stride_{stride}" / arch / f"seed_{seed}"
    ckpt_path = run_dir / "best.pt"
    if not ckpt_path.exists() and arch == "gru":
        # The archived O1_28 GRU logits were copied from this matched v2 run.
        ckpt_path = HERE / "matched_experiment_v2" / f"stride_{stride}" / f"seed_{seed}" / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing per-seed checkpoint for {arch}/stride{stride}/seed{seed}")
    digest = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if int(state.get("seed", -1)) != int(seed) or int(state.get("stride", -1)) != int(stride):
        raise AssertionError(f"Checkpoint metadata mismatch: {ckpt_path}")
    model = _build_model(arch)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.to(device).eval()

    cache_dir = OUT / "logits"
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{arch}_stride{stride}_seed{seed}_ckpt{digest}"
    test_cache = cache_dir / f"{stem}_test.npy"
    val_cache = cache_dir / f"{stem}_val.npy"
    test_logits = _infer_logits(model, x_test.astype(np.float32), device)
    val_logits = _infer_logits(model, x_val.astype(np.float32), device)
    np.save(test_cache, test_logits)
    np.save(val_cache, val_logits)
    test_sha = hashlib.sha256(test_cache.read_bytes()).hexdigest()
    val_sha = hashlib.sha256(val_cache.read_bytes()).hexdigest()
    assert np.array_equal(test_logits, np.load(test_cache, allow_pickle=False))
    assert np.array_equal(val_logits, np.load(val_cache, allow_pickle=False))
    assert len(test_logits) == len(x_test) and len(val_logits) == len(x_val)
    return {
        "test_logits": test_logits, "val_logits": val_logits,
        "checkpoint_path": str(ckpt_path.resolve()), "checkpoint_sha256": digest,
        "test_logits_cache": str(test_cache.resolve()), "test_logits_sha256": test_sha,
        "val_logits_cache": str(val_cache.resolve()), "val_logits_sha256": val_sha,
        "seed": int(seed), "stride": int(stride), "arch": arch,
    }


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
    valid_channels = np.linalg.norm(channels, axis=1) > 1e-10
    train_ids = np.asarray(train_ids, dtype=np.int64)
    train_ids = train_ids[valid_channels[train_ids]]
    if not len(train_ids):
        return np.arange(NUM_BEAMS, dtype=np.int32)
    freq = np.bincount(labels[train_ids], minlength=NUM_BEAMS)
    return np.argsort(-freq, kind="stable").astype(np.int32)   # (32,)


# ═══════════════════════════════════════════════════════════════════════════════
# Segment iterator — causal traversal of test partition
# ═══════════════════════════════════════════════════════════════════════════════

def iter_test_segments(stride: int, partition: np.ndarray,
                       row: np.ndarray, partition_value: int = 2) -> list[np.ndarray]:
    """Return contiguous sampled segments for one partition label."""
    segs = []
    for r in np.unique(row):
        sampled = np.flatnonzero(row == r)[::stride]
        ids     = sampled[partition[sampled] == partition_value]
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
            rng: np.random.Generator, noise_sigma_db: float | None,
            noise_db_row: np.ndarray | None = None) -> int:
    """Select the best beam from `candidates` using noisy (or clean) power.

    Parameters
    ----------
    gains_row : (32,) channel gains for the current sample
    candidates : unique beam indices to probe (len ≤ budget)
    rng : RNG for noise
    noise_sigma_db : None → noise-free; otherwise dB Gaussian std deviation.

    Returns
    -------
    int  chosen beam index
    """
    cands  = np.asarray(candidates, dtype=np.int32)
    powers = gains_row[cands].astype(np.float64)
    if noise_sigma_db is not None:
        err_db = (noise_db_row[cands] if noise_db_row is not None else
                  rng.normal(0.0, noise_sigma_db, size=len(cands)))
        powers = powers * np.power(10.0, err_db / 10.0)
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

def select_threshold(val_segments: list[np.ndarray], gains_all: np.ndarray,
                     val_target_set: set[int], val_labels: dict[int, int],
                     val_logits: dict[int, np.ndarray], valid_channel_set: set[int],
                     budget: int) -> float:
    """Tune confidence fallback by noise-free sequential validation replay.

    Each validation segment starts with a measured full scan, exactly as test
    segments do. Later candidate sets use the previous selected beam. Invalid
    zero-norm channels count for neither hits nor threshold accuracy and retain
    the current beam so an all-zero tie cannot arbitrarily move the tracker.
    """
    best_tau, best_acc = 0.0, -1.0
    for tau in TAU_GRID:
        hits = n_valid = 0
        for seg in val_segments:
            if not len(seg):
                continue
            b_prev = int(np.argmax(gains_all[int(seg[0])]))
            for step, idx0 in enumerate(seg):
                idx = int(idx0)
                g = gains_all[idx]
                valid = idx in valid_channel_set
                if step == 0:
                    chosen = b_prev  # startup full sweep already selects this point
                elif not valid:
                    chosen = b_prev
                else:
                    lo = val_logits.get(idx)
                    if lo is None:
                        cands = _local_candidates(b_prev, budget)
                    else:
                        probs = np.exp(lo - lo.max())
                        probs /= probs.sum()
                        cands = (_ml_candidates(b_prev, budget, lo)
                                 if float(probs.max()) >= tau
                                 else _local_candidates(b_prev, budget))
                    chosen = int(cands[int(np.argmax(g[cands]))])
                if idx in val_target_set and valid:
                    hits += int(chosen == val_labels[idx])
                    n_valid += 1
                b_prev = chosen
        acc = hits / n_valid if n_valid else -1.0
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
    valid_channel_set: set[int] | None = None,
    noise_db_table: np.ndarray | None = None,
) -> list[dict]:
    """Simulate one contiguous test segment and return per-target-step records."""
    records  = []
    b_prev   = None

    for step, idx in enumerate(seg):
        startup = False
        g_row    = gains_all[idx]
        true_b   = int(g_row.argmax())
        oracle_se = float(np.log2(1 + SNR_EVAL * g_row.max()))

        # ── Build candidate list (causal, ≤ budget unique beams) ─────────────
        if step == 0:
            # The initial full sweep both initializes the tracker and selects
            # the first evaluated target; do not charge a second shortlist.
            cands = list(range(NUM_BEAMS))
            noise_row = noise_db_table[int(idx)] if noise_db_table is not None else None
            b_chosen = measure(g_row, cands, rng, snr_noise, noise_row)
            startup = True
        elif valid_channel_set is not None and int(idx) not in valid_channel_set:
            # No directional information is present; retain state rather than
            # letting an arbitrary all-zero argmax redirect the next decision.
            cands = _local_candidates(int(b_prev), budget)
            b_chosen = int(b_prev)
            startup = False
        elif method == "local_tracker":
            cands = _local_candidates(b_prev, budget)
            startup = False

        elif method == "resweep_tracker":
            cands = _resweep_candidates(b_prev, budget, step)

        elif method == "freq_hybrid":
            cands = _freq_candidates(b_prev, budget, freq_ranking)

        else:  # ML methods; missing logits at non-target points use local rule
            lo    = None if logits_map is None else logits_map.get(int(idx))
            if lo is None:
                cands = _local_candidates(int(b_prev), budget)
                lo = None
            else:
                softmax = np.exp(lo - lo.max())
                softmax /= softmax.sum()
                confidence = float(softmax.max())
                if confidence >= tau:
                    cands = _ml_candidates(int(b_prev), budget, lo)
                else:
                    cands = _local_candidates(int(b_prev), budget)

        # Guarantee uniqueness and hard budget cap
        cands = list(dict.fromkeys(cands))
        if step != 0:
            cands = cands[:budget]

        # ── Measure + pick beam ───────────────────────────────────────────────
        if step != 0 and oracle_se > 1e-12:
            noise_row = noise_db_table[int(idx)] if noise_db_table is not None else None
            b_chosen = measure(g_row, cands, rng, snr_noise, noise_row)
        b_prev   = b_chosen

        # Record every executed measurement step, including unscored segment
        # warm-up points whose probe costs still consume resources.
        chosen_se = float(np.log2(1 + SNR_EVAL * g_row[b_chosen]))
        se_ret    = chosen_se / oracle_se if oracle_se > 1e-12 else 1.0
        records.append({
            "idx":          int(idx),
            "scored":       int(idx) in target_set,
            "true_beam":    true_b,
            "chosen_beam":  b_chosen,
            "hit":          int(b_chosen == true_b),
            "se_retention": se_ret,
            "oracle_se":    oracle_se,
            "chosen_se":    chosen_se,
            "n_probes":     (0 if step != 0 and oracle_se <= 1e-12 else len(cands)),
            "startup":      startup,
            "in_outage":    int(se_ret < SE_OUTAGE_THRESHOLD),
            "valid_target": bool(valid_channel_set is None or int(idx) in valid_channel_set),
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
    gains_all:   np.ndarray,
    val_valid_mask: np.ndarray,
    val_gains_valid: np.ndarray,
    test_logits:  np.ndarray | None,
    val_logits:   np.ndarray | None,
    rng:          np.random.Generator,
    noise_db_table: np.ndarray | None = None,
) -> dict:
    """Evaluate one configuration and return aggregated metric dict."""
    cidx_test  = data["cidx_test"]
    y_test     = data["beam_test"]
    channels   = data["channels"]
    W          = data["W"]

    valid_test_mask = np.linalg.norm(channels[cidx_test], axis=1) > 1e-10
    valid_channel_set = set(np.flatnonzero(data["valid_channel_mask"]).astype(int).tolist())
    n_steps_all = int(len(cidx_test))
    n_steps_valid = int(valid_test_mask.sum())
    n_steps_invalid = n_steps_all - n_steps_valid
    # Count measurement cost for every h=1 decision; exclude zero-norm rows
    # only from accuracy, SE-retention, and outage metrics.
    target_set = set(map(int, cidx_test))
    segs       = iter_test_segments(stride, partition, row)

    # ── Confidence threshold (val-tuned for ML methods) ──────────────────────
    tau = 0.0
    if method in ("gru_hybrid", "lstm_hybrid", "transformer_hybrid"):
        val_target_set = set(map(int, data["cidx_val"]))
        val_label_map = {int(i): int(y) for i, y in
                         zip(data["cidx_val"], data["beam_val"])}
        val_logit_map = ({int(i): val_logits[j] for j, i in
                          enumerate(data["cidx_val"])} if val_logits is not None else {})
        val_segments = iter_test_segments(stride, partition, row, partition_value=1)
        tau = select_threshold(val_segments, gains_all, val_target_set,
                               val_label_map, val_logit_map, valid_channel_set, budget)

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
        # Keep only logits that actually exist. Missing non-target logits use
        # the local candidate rule explicitly; zero vectors are not predictions.
        if logits_map is not None:
            full_map: dict[int, np.ndarray] = {}
            for idx in seg:
                i = int(idx)
                if i in logits_map:
                    full_map[i] = logits_map[i]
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
            valid_channel_set = valid_channel_set,
            noise_db_table = noise_db_table,
        )
        all_records.extend(recs)

    scored_records = [r for r in all_records if r["scored"]]
    recorded_ids = [int(r["idx"]) for r in scored_records]
    if len(recorded_ids) != len(set(recorded_ids)) or set(recorded_ids) != target_set:
        raise AssertionError("Test segment replay did not score each target exactly once")

    if not all_records:
        raise RuntimeError(f"No target records produced for {method} stride={stride}")

    valid_records = [r for r in scored_records if r["valid_target"]]
    n          = len(valid_records)
    top1       = float(np.mean([r["hit"]          for r in valid_records]))
    se_ret     = float(np.mean([r["se_retention"] for r in valid_records]))
    steady_records = [r for r in all_records if not r["startup"]]
    if not steady_records:
        raise RuntimeError("No post-startup O1_28 decisions to report")
    # All probes after initialization, including unscored leading/trailing
    # traversal points, are amortized over all h=1 decision windows.
    avg_probes_steady = float(sum(r["n_probes"] for r in steady_records) / n_steps_all)
    avg_probes_total = float(sum(r["n_probes"] for r in all_records) / n_steps_all)
    n_segments = len(segs)
    startup_probes = n_segments * NUM_BEAMS
    n_segment_points = len(all_records)
    expected_total_mean = sum(r["n_probes"] for r in all_records) / n_steps_all
    if not np.isclose(avg_probes_total, expected_total_mean, atol=1e-10):
        raise AssertionError("Amortized probe count disagrees with raw per-target records")
    avg_probes = avg_probes_steady
    outage_p   = float(np.mean([r["in_outage"]    for r in valid_records]))

    return {
        "method":           method,
        "stride":           stride,
        "seed":             seed,
        "budget":           budget,
        "noise_snr_db":     "noisefree" if snr_noise is None else f"{snr_noise:g}dB",
        "top1_acc":         round(top1,       8),
        "top1_acc_valid":   round(top1,       8),
        "se_retention":     round(se_ret,     8),
        "avg_probes":       round(avg_probes, 4),
        "avg_probes_steady": round(avg_probes_steady, 4),
        "startup_probe_total": startup_probes,
        "n_segments":       n_segments,
        "n_segment_points": n_segment_points,
        "avg_probes_including_startup": round(avg_probes_total, 4),
        "budget_util":      round(avg_probes_steady / budget, 4),
        "outage_prob":      round(outage_p,   8),
        "n_steps":          n_steps_valid,
        "n_steps_all":      n_steps_all,
        "n_steps_valid":    n_steps_valid,
        "n_steps_invalid":  n_steps_invalid,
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
    noise_replicates = 5,
    out_dir: Path | None = None,
) -> None:
    global OUT
    if out_dir is not None:
        OUT = Path(out_dir)
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}", flush=True)

    partition, row = load_split()

    # Noise conditions: (label, snr_noise value)
    noise_conditions = [("noisefree", None), ("3dB", NOISE_SIGMA_DB)]

    all_rows: list[dict] = []
    total_cfgs = len(strides) * len(budgets) * len(seeds) * (1 + noise_replicates) * (3 + len(archs))
    done = 0
    t_start = time.time()

    for stride in strides:
        print(f"\n{'='*60}", flush=True)
        print(f"stride={stride}", flush=True)

        data         = load_stride_data(stride)
        gains_all = compute_gains(data["channels"], data["W"], np.arange(len(data["channels"])))
        for split_name in ("val", "test"):
            ci = data[f"cidx_{split_name}"]
            y = data[f"beam_{split_name}"]
            valid = data["valid_channel_mask"][ci]
            if not np.array_equal(gains_all[ci[valid]].argmax(axis=1), y[valid]):
                raise AssertionError(f"Stored {split_name} beam labels disagree with channel/codebook at stride {stride}")
        val_valid_mask = np.linalg.norm(data["channels"][data["cidx_val"]], axis=1) > 1e-10
        val_gains_valid = compute_gains(
            data["channels"], data["W"], data["cidx_val"][val_valid_mask])
        freq_ranking = compute_freq_ranking(stride, partition, row,
                                            data["channels"], data["W"])
        # A shared target×beam error field makes method and budget comparisons
        # paired on measurement noise. Each replicate is independent and
        # reused across all model seeds, methods, and caps at this stride.
        noise_tables = {
            rep: np.random.default_rng(810000 + stride * 100000 + rep).normal(
                0.0, NOISE_SIGMA_DB,
                size=(len(gains_all), NUM_BEAMS)).astype(np.float32)
            for rep in range(noise_replicates)
        }

        # Pre-load logits for all archs × seeds for this stride
        arch_logits: dict[str, dict[int, dict]] = {}  # arch → seed → provenance + logits
        for arch in archs:
            arch_logits[arch] = {}
            for seed in seeds:
                info = load_logits_and_val_logits(
                    arch, stride, seed, data["x_val"], data["x_test"], device)
                assert info["arch"] == arch and info["stride"] == stride and info["seed"] == seed
                assert f"seed_{seed}" in info["checkpoint_path"]
                assert f"{arch}_stride{stride}_seed{seed}_ckpt{info['checkpoint_sha256']}" \
                       in info["test_logits_cache"]
                assert np.array_equal(np.load(info["test_logits_cache"], allow_pickle=False), info["test_logits"])
                assert np.array_equal(np.load(info["val_logits_cache"], allow_pickle=False), info["val_logits"])
                arch_logits[arch][seed] = info
            assert len({arch_logits[arch][s]["checkpoint_sha256"] for s in seeds}) == len(seeds), \
                f"Repeated checkpoint fingerprint for {arch}, stride={stride}"
            assert len({arch_logits[arch][s]["test_logits_sha256"] for s in seeds}) == len(seeds), \
                f"Repeated test-logit cache for {arch}, stride={stride}"
            print(f"  {arch}: logits loaded for {len(seeds)} seeds", flush=True)

        for budget in budgets:
            for noise_label, snr_noise in noise_conditions:
                rep_ids = (0,) if snr_noise is None else tuple(range(noise_replicates))
                for noise_rep in rep_ids:
                  for seed in seeds:
                    for method_idx, method in enumerate(
                        ("local_tracker", "resweep_tracker", "freq_hybrid", *[f"{a}_hybrid" for a in archs])
                    ):
                        # Noise seed is a separate crossed factor, independent
                        # of checkpoint seed. Each method gets its own stream.
                        noise_seed = 810000 + stride * 100000 + noise_rep
                        rng = np.random.default_rng(noise_seed)

                        arch = (method[:-7] if method.endswith("_hybrid")
                                and method[:-7] in archs else None)
                        info = arch_logits[arch][seed] if arch else None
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
                            gains_all   = gains_all,
                            val_valid_mask = val_valid_mask,
                            val_gains_valid = val_gains_valid,
                            test_logits = info["test_logits"] if info else None,
                            val_logits  = info["val_logits"] if info else None,
                            rng         = rng,
                            noise_db_table=(noise_tables[noise_rep]
                                            if snr_noise is not None else None),
                        )
                        row_out["noise_replicate"] = int(noise_rep)
                        row_out["noise_seed"] = int(noise_seed)
                        if info:
                            assert row_out["seed"] == info["seed"] == seed
                            assert row_out["stride"] == info["stride"] == stride
                            assert row_out["method"] == f"{info['arch']}_hybrid"
                            assert row_out["n_steps_valid"] == int((np.linalg.norm(
                                data["channels"][data["cidx_test"]], axis=1) > 1e-10).sum())
                            row_out.update({k: info[k] for k in (
                                "checkpoint_path", "checkpoint_sha256", "test_logits_cache",
                                "test_logits_sha256", "val_logits_cache", "val_logits_sha256")})
                        else:
                            row_out.update({"checkpoint_path":"", "checkpoint_sha256":"",
                                            "test_logits_cache":"", "test_logits_sha256":"",
                                            "val_logits_cache":"", "val_logits_sha256":""})
                        all_rows.append(row_out)
                        done += 1
                    elapsed = time.time() - t_start
                    print(f"  stride={stride} budget={budget} {noise_label} rep={noise_rep} seed={seed} "
                          f"[{done}/{total_cfgs}] {elapsed:.0f}s", flush=True)

    # ── Write raw results ─────────────────────────────────────────────────────
    fields = ["method", "stride", "budget", "seed", "noise_snr_db", "noise_replicate", "noise_seed",
              "top1_acc", "top1_acc_valid", "se_retention", "avg_probes", "budget_util",
              "avg_probes_steady", "startup_probe_total", "n_segments", "n_segment_points", "avg_probes_including_startup",
              "outage_prob", "n_steps", "n_steps_all", "n_steps_valid",
              "n_steps_invalid", "tau", "outage_threshold", "checkpoint_path",
              "checkpoint_sha256", "test_logits_cache", "test_logits_sha256",
              "val_logits_cache", "val_logits_sha256"]
    _write_csv(OUT / "equal_budget_results.csv", all_rows, fields)
    print(f"\nWrote {len(all_rows)} rows -> {OUT / 'equal_budget_results.csv'}", flush=True)

    # ── Summary: crossed checkpoint-seed and independent noise factors ────────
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
                    learned = method.endswith("_hybrid") and method != "freq_hybrid"
                    metric_summary = {}
                    for metric in ("top1_acc", "se_retention", "outage_prob"):
                        if noise_label == "noisefree":
                            by_seed = {int(seed): [float(r[metric]) for r in subset
                                       if int(r["seed"]) == int(seed)] for seed in seeds}
                            seed_means = [float(np.mean(v)) for v in by_seed.values() if v]
                            between = float(np.std(seed_means, ddof=1)) if len(seed_means)>1 else 0.0
                            within = 0.0
                            mean = float(np.mean(seed_means))
                        elif learned:
                            by_seed = {int(seed): [float(r[metric]) for r in subset
                                       if int(r["seed"]) == int(seed)] for seed in seeds}
                            seed_means = [float(np.mean(v)) for v in by_seed.values() if v]
                            within_vars = [float(np.var(v, ddof=1)) for v in by_seed.values() if len(v)>1]
                            between = float(np.std(seed_means, ddof=1)) if len(seed_means)>1 else 0.0
                            within = float(np.sqrt(np.mean(within_vars))) if within_vars else 0.0
                            mean = float(np.mean(seed_means))
                        else:
                            reps = {}
                            for r in subset:
                                reps[int(r["noise_replicate"])] = float(r[metric])
                            mean = float(np.mean(list(reps.values())))
                            between = 0.0
                            within = float(np.std(list(reps.values()), ddof=1)) if len(reps)>1 else 0.0
                        metric_summary[metric] = (mean, between, within)
                    summary_rows.append({
                        "method":           method,
                        "stride":           stride,
                        "budget":           budget,
                        "noise_snr_db":     noise_label,
                        "n_seeds":          len({int(r["seed"]) for r in subset}),
                        "n_noise_replicates": len({int(r["noise_replicate"]) for r in subset}) if noise_label != "noisefree" else 1,
                        "top1_mean":        round(metric_summary["top1_acc"][0], 8),
                        "top1_seed_sd":     round(metric_summary["top1_acc"][1], 8),
                        "top1_noise_sd":    round(metric_summary["top1_acc"][2], 8),
                        "se_ret_mean":      round(metric_summary["se_retention"][0], 8),
                        "se_ret_seed_sd":   round(metric_summary["se_retention"][1], 8),
                        "se_ret_noise_sd":  round(metric_summary["se_retention"][2], 8),
                        "avg_probes_mean":  round(float(np.mean([r["avg_probes_steady"] for r in subset])), 4),
                        "avg_probes_total_mean": round(float(np.mean([r["avg_probes_including_startup"] for r in subset])), 4),
                        "startup_probes_mean": round(float(np.mean([r["startup_probe_total"] for r in subset])), 2),
                        "n_segments_mean":  round(float(np.mean([r["n_segments"] for r in subset])), 2),
                        "outage_mean":      round(metric_summary["outage_prob"][0], 8),
                        "outage_seed_sd":   round(metric_summary["outage_prob"][1], 8),
                        "outage_noise_sd":  round(metric_summary["outage_prob"][2], 8),
                        "budget_util_mean": round(float(np.mean([r["budget_util"] for r in subset])), 4),
                        "tau_mean":         round(float(np.mean([r["tau"]         for r in subset])), 4),
                    })
    sum_fields = ["method", "stride", "budget", "noise_snr_db", "n_seeds", "n_noise_replicates",
                  "top1_mean", "top1_seed_sd", "top1_noise_sd",
                  "se_ret_mean", "se_ret_seed_sd", "se_ret_noise_sd",
                  "avg_probes_mean", "avg_probes_total_mean", "startup_probes_mean", "n_segments_mean",
                  "outage_mean", "outage_seed_sd", "outage_noise_sd",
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
    parser.add_argument("--noise-replicates", type=int, default=5)
    parser.add_argument("--out-dir", type=Path,
                        default=ARCH_DIR / "equal_budget_repeated_noise_audited")
    parser.add_argument("--archs",   nargs="+",
                        default=list(ARCHS),
                        choices=["gru", "lstm", "transformer"])
    args = parser.parse_args()
    main(archs   = tuple(args.archs),
         strides = tuple(args.strides),
         budgets = tuple(args.budgets),
         seeds   = tuple(args.seeds),
         noise_replicates=args.noise_replicates,
         out_dir=args.out_dir)
