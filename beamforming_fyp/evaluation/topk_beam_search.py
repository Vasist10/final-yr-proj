"""
evaluation/topk_beam_search.py

Top-K Restricted Beam Search.

Three-tier hybrid strategy:
  confidence ≥ tau_high  →  use ML Top-1 prediction directly
  tau_low ≤ conf < tau_high  →  restricted search among Top-K candidates
                                (use channel/SE to pick best from K beams)
  confidence < tau_low   →  full reactive search (entire codebook)

Compares:
  1. Full reactive (all 32 beams)
  2. ML Top-1
  3. Top-K restricted (default K=3)
  4. Confidence-gated hybrid

Metrics:
  Top-1 beam accuracy
  Spectral efficiency
  Beam search reduction (how many fewer beams tested vs full search)

Outputs:
  results_rowsplit_v1/topk/{scenario}/topk_comparison_{scenario}_{model}.csv
  results_rowsplit_v1/plots/topk_comparison.png

Usage:
  python beamforming_fyp/evaluation/topk_beam_search.py --scenario o1_28 --model all
  python beamforming_fyp/evaluation/topk_beam_search.py --scenario city9  --model lstm --top_k 5
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path

_HERE    = Path(__file__).resolve().parent
_PROJECT = _HERE.parent
_WS      = _PROJECT.parent
for p in [str(_PROJECT), str(_WS)]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    sns.set_style("whitegrid")
except ImportError:
    pass

from torch.utils.data import DataLoader
from data.dataset_gen import TrajectoryDataset
from evaluation.metrics import compute_spectral_efficiency, _normalize_channels
from evaluation.confidence_eval import (
    SCENARIO_CFG, _collate, load_cache,
    build_model, load_checkpoint, collect_softmax_distributions,
)


# ──────────────────────────────────────────────────────────────
# Top-K Restricted Search
# ──────────────────────────────────────────────────────────────

def topk_restricted_search(
    probs:        np.ndarray,   # (N, num_beams) softmax probs
    channels:     np.ndarray,   # (N, N_ant)   complex channel vectors
    codebook:     np.ndarray,   # (N_ant, num_beams)
    channel_idx:  np.ndarray,   # (N,) indices into channels array
    top_k:        int,
    snr_linear:   float,
) -> np.ndarray:
    """
    For each sample, search only among the top-K candidate beams.
    Pick the beam with highest spectral efficiency among the K candidates.

    Returns selected beam indices (N,).
    """
    N, K_beams = probs.shape
    # Top-K beam indices per sample: (N, top_k)
    topk_idx  = np.argsort(probs, axis=1)[:, -top_k:][:, ::-1]  # highest prob first

    # Normalise channels
    h = _normalize_channels(channels[channel_idx])   # (N, N_ant)

    selected_beams = np.zeros(N, dtype=np.int64)

    # Vectorised over top_k candidates
    # Powers: (N, top_k)
    beam_vecs = np.stack([codebook[:, topk_idx[:, k]].T for k in range(top_k)], axis=1)
    # beam_vecs: (N, top_k, N_ant)
    gains = np.abs(np.einsum("na,nka->nk", np.conj(h), beam_vecs)) ** 2
    best_local = np.argmax(gains, axis=1)  # (N,) index within top_k
    selected_beams = topk_idx[np.arange(N), best_local]

    return selected_beams


def full_reactive_search(
    channels:    np.ndarray,   # full channel matrix (N_users, N_ant)
    codebook:    np.ndarray,   # (N_ant, num_beams)
    channel_idx: np.ndarray,   # (N_flat,) indices into channels
    snr_linear:  float,
) -> np.ndarray:
    """
    Full reactive search: exhaustive search over all beams using channel gains.

    Selects beam = argmax_b |h^H w_b|^2 for each sample.
    This represents the optimal beam given the current channel measurement —
    i.e. what a perfectly calibrated reactive system would choose.

    Returns optimal beam indices (N_flat,).
    """
    from evaluation.metrics import _normalize_channels
    h = _normalize_channels(channels[channel_idx])   # (N, N_ant)
    powers = np.abs(np.conj(h) @ codebook) ** 2      # (N, num_beams)
    return np.argmax(powers, axis=1).astype(np.int64)


# ──────────────────────────────────────────────────────────────
# Per-sample hybrid decision
# ──────────────────────────────────────────────────────────────

def hybrid_topk_decision(
    probs:          np.ndarray,   # (N, num_beams)
    confidence:     np.ndarray,   # (N,)
    pred_beams:     np.ndarray,   # (N,)  ML Top-1
    reactive_beams: np.ndarray,   # (N,)  geometric fallback
    channels:       np.ndarray,   # full channel matrix
    codebook:       np.ndarray,
    channel_idx:    np.ndarray,   # (N,)
    top_k:          int,
    tau_high:       float,        # above → use ML Top-1
    tau_low:        float,        # below → use full reactive
    snr_linear:     float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns (selected_beams, beams_searched) where beams_searched is how many
    beams were considered per sample (1, top_k, or num_beams).
    """
    N          = len(pred_beams)
    num_beams  = probs.shape[1]
    selected   = np.zeros(N, dtype=np.int64)
    n_searched = np.zeros(N, dtype=np.int64)

    high_mask = confidence >= tau_high
    low_mask  = confidence <  tau_low
    mid_mask  = ~high_mask & ~low_mask

    # High confidence → ML Top-1
    selected[high_mask]   = pred_beams[high_mask]
    n_searched[high_mask] = 1

    # Low confidence → full reactive
    selected[low_mask]    = reactive_beams[low_mask]
    n_searched[low_mask]  = num_beams

    # Medium confidence → restricted top-K search
    if mid_mask.sum() > 0:
        mid_probs = probs[mid_mask]
        mid_cidx  = channel_idx[mid_mask]
        mid_sel   = topk_restricted_search(
            mid_probs, channels, codebook, mid_cidx, top_k, snr_linear
        )
        selected[mid_mask]   = mid_sel
        n_searched[mid_mask] = top_k

    return selected, n_searched


# ──────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate_topk(
    model_name:   str,
    model:        torch.nn.Module,
    loader:       DataLoader,
    data:         dict,
    device:       torch.device,
    top_k:        int,
    tau_high:     float = 0.70,
    tau_low:      float = 0.40,
) -> pd.DataFrame:
    """
    Compare four strategies on the test set and return a results DataFrame.
    """
    channels  = data["channels"]
    codebook  = data["codebook"]
    bs_xy     = data["bs_xy"]
    num_beams = codebook.shape[1]
    snr_db    = 10.0
    snr_linear = 10 ** (snr_db / 10.0)

    # Collect softmax distributions
    dist = collect_softmax_distributions(model, loader, device)
    probs      = dist["probs"]         # (N, num_beams)
    confidence = dist["confidence"]    # (N,)
    pred_ml    = dist["pred_beams"]    # (N,) ML Top-1
    true_beams = dist["true_beams"]    # (N,)

    # Reconstruct positions and channel indices from test set
    test_inputs = data["test"]["inputs"]   # (N_win, T, 4)
    test_cidx   = data["test"]["channel_indices"]  # (N_win, horizon)

    # Flatten to match probs (N_win * horizon)
    horizon     = test_cidx.shape[1]
    N_flat      = len(probs)
    cidx_flat   = test_cidx.reshape(N_flat)             # (N_flat,)

    # 1. Full reactive: oracle argmax over all beams using channel gains
    reactive_beams = full_reactive_search(channels, codebook, cidx_flat, snr_linear)

    # 2. ML Top-1 (already in pred_ml)

    # 3. Top-K restricted. This is a channel-informed choice among the
    # classifier's K candidates; report its accuracy separately from
    # classifier Top-K inclusion accuracy.
    topk1_beams = topk_restricted_search(
        probs, channels, codebook, cidx_flat, 1, snr_linear
    )
    topk_beams = topk_restricted_search(
        probs, channels, codebook, cidx_flat, top_k, snr_linear
    )

    # 4. Hybrid confidence-gated
    hybrid_beams, n_searched = hybrid_topk_decision(
        probs, confidence, pred_ml, reactive_beams,
        channels, codebook, cidx_flat,
        top_k=top_k, tau_high=tau_high, tau_low=tau_low,
        snr_linear=snr_linear,
    )

    # Compute metrics for each strategy
    def _acc(pred): return float(np.mean(pred == true_beams)) * 100

    def _se(pred):
        h = channels[cidx_flat]
        return compute_spectral_efficiency(h, codebook, pred, snr_linear, normalize=True)

    def _search_reduction(n_searched):
        return float(1 - n_searched.mean() / num_beams) * 100

    top3_idx = np.argsort(probs, axis=1)[:, -3:]
    classifier_top3 = float(np.mean(np.any(top3_idx == true_beams[:, None], axis=1)) * 100.0)
    classification_metrics = {
        "classifier_top1_accuracy": round(_acc(pred_ml), 3),
        "classifier_top3_accuracy": round(classifier_top3, 3),
        "evaluation_samples": int(len(true_beams)),
    }
    rows = [
        {
            "strategy":          "reactive_full",
            "top1_accuracy":     round(_acc(reactive_beams), 3),
            "spectral_eff":      round(_se(reactive_beams), 4),
            "avg_beams_searched": num_beams,
            "search_reduction":  0.0,
        },
        {
            "strategy":          "restricted_k1",
            "top1_accuracy":     round(_acc(topk1_beams), 3),
            "spectral_eff":      round(_se(topk1_beams), 4),
            "avg_beams_searched": 1.0,
            "search_reduction":  round(100 * (1 - 1 / num_beams), 2),
        },
        {
            "strategy":          "ml_top1",
            "top1_accuracy":     round(_acc(pred_ml), 3),
            "spectral_eff":      round(_se(pred_ml), 4),
            "avg_beams_searched": 1.0,
            "search_reduction":  round(100 * (1 - 1 / num_beams), 2),
        },
        {
            "strategy":          f"topk_restricted_k{top_k}",
            "top1_accuracy":     round(_acc(topk_beams), 3),
            "spectral_eff":      round(_se(topk_beams), 4),
            "avg_beams_searched": float(top_k),
            "search_reduction":  round(100 * (1 - top_k / num_beams), 2),
        },
        {
            "strategy":          f"hybrid_gated_k{top_k}",
            "top1_accuracy":     round(_acc(hybrid_beams), 3),
            "spectral_eff":      round(_se(hybrid_beams), 4),
            "avg_beams_searched": round(float(n_searched.mean()), 2),
            "search_reduction":  round(_search_reduction(n_searched), 2),
        },
    ]
    return pd.DataFrame([{**classification_metrics, **row} for row in rows])


# ──────────────────────────────────────────────────────────────
# Plot
# ──────────────────────────────────────────────────────────────

def plot_topk_comparison(
    all_results: dict[str, pd.DataFrame],
    scenario_label: str,
    out_path: Path,
):
    """Bar chart comparing accuracy and SE across strategies for each model."""
    strategies = ["reactive_full", "ml_top1", "topk_restricted_k3", "hybrid_gated_k3"]
    bar_labels  = ["Reactive\n(full)", "ML Top-1", "Top-3\nRestricted", "Hybrid\nGated"]
    colors      = ["#ef4444", "#3b82f6", "#22c55e", "#8b5cf6"]

    n_models = len(all_results)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle(f"Top-K Beam Search Comparison — {scenario_label}", fontsize=13)

    x = np.arange(len(bar_labels))
    width = 0.8 / max(n_models, 1)
    offsets = np.linspace(-0.3, 0.3, n_models) if n_models > 1 else [0]

    model_colors = {"transformer": "blue", "lstm": "orange", "gru": "green"}

    for i, (mname, df) in enumerate(all_results.items()):
        acc_vals = []
        se_vals  = []
        for strat in strategies:
            row = df[df["strategy"] == strat]
            if row.empty:
                # Try partial match for k values
                row = df[df["strategy"].str.startswith(strat.split("_k")[0])]
            acc_vals.append(row["top1_accuracy"].values[0] if not row.empty else 0)
            se_vals.append(row["spectral_eff"].values[0] if not row.empty else 0)

        mc = model_colors.get(mname, "gray")
        axes[0].bar(x + offsets[i], acc_vals, width, label=mname.upper(), color=mc, alpha=0.8)
        axes[1].bar(x + offsets[i], se_vals,  width, label=mname.upper(), color=mc, alpha=0.8)

    for ax, ylabel, title in [
        (axes[0], "Top-1 Accuracy (%)",      "Beam Accuracy by Strategy"),
        (axes[1], "Spectral Efficiency (b/s/Hz)", "Spectral Efficiency by Strategy"),
    ]:
        ax.set_xticks(x); ax.set_xticklabels(bar_labels, fontsize=9)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, axis="y", alpha=0.4)

    plt.tight_layout()
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


# ──────────────────────────────────────────────────────────────
# Main runner
# ──────────────────────────────────────────────────────────────

def run_topk_eval(scenario: str, model_names: list[str], top_k: int,
                  tau_high: float, tau_low: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg    = SCENARIO_CFG[scenario]
    print(f"\n{'='*60}")
    print(f"Top-K Beam Search — {cfg['label']}")
    print(f"{'='*60}")
    print(f"K={top_k} | tau_high={tau_high} | tau_low={tau_low} | device={device}")

    data    = load_cache(cfg["cache_path"])
    test_ds = TrajectoryDataset(**data["test"])
    loader  = DataLoader(test_ds, batch_size=256, shuffle=False,
                         collate_fn=_collate, num_workers=0)
    horizon   = data["test"]["target_beams"].shape[1]
    num_beams = data["codebook"].shape[1]

    out_dir = _PROJECT / "results_rowsplit_v1" / "topk" / cfg["out_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, pd.DataFrame] = {}

    for mname in model_names:
        ckpt_path = cfg["ckpt_dir"] / f"{mname}_best.pt"
        if not ckpt_path.exists():
            print(f"  SKIP {mname}: {ckpt_path} not found")
            continue

        print(f"\n  [{mname}] Loading checkpoint …")
        model = build_model(mname, cfg, horizon, num_beams)
        model = load_checkpoint(model, ckpt_path, device, data.get("split_metadata"))

        print(f"  [{mname}] Running top-K evaluation …")
        df = evaluate_topk(mname, model, loader, data, device, top_k, tau_high, tau_low)

        csv_path = out_dir / f"topk_comparison_{cfg['out_subdir']}_{mname}.csv"
        df.to_csv(csv_path, index=False)
        print(f"  Saved → {csv_path}")

        all_results[mname] = df
        print(df.to_string(index=False))

    if not all_results:
        print("No models evaluated.")
        return

    plots_dir = _PROJECT / "results_rowsplit_v1" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_topk_comparison(
        all_results, cfg["label"],
        plots_dir / f"topk_comparison_{scenario}.png",
    )


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Top-K restricted beam search evaluation")
    p.add_argument("--scenario",   type=str, default="o1_28",
                   choices=list(SCENARIO_CFG.keys()))
    p.add_argument("--model",      type=str, default="all",
                   help="lstm | gru | transformer | all")
    p.add_argument("--top_k",      type=int, default=3)
    p.add_argument("--tau_high",   type=float, default=0.70,
                   help="Confidence above which ML Top-1 is used directly")
    p.add_argument("--tau_low",    type=float, default=0.40,
                   help="Confidence below which full reactive search is used")
    p.add_argument("--checkpoint", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    args     = parse_args()
    models   = ["transformer", "lstm", "gru"] if args.model == "all" else [args.model]
    run_topk_eval(args.scenario, models, args.top_k, args.tau_high, args.tau_low)
