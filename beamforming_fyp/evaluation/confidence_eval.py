"""
evaluation/confidence_eval.py

Confidence-Gated Proactive/Reactive Beam Management.

For each test sample the model outputs a full softmax distribution over 32 beams.
The maximum probability is used as a confidence score.

A threshold τ gates the decision:
  - confidence ≥ τ  →  accept ML prediction (proactive)
  - confidence < τ  →  trigger reactive fallback (search entire codebook)

Sweeps τ ∈ {0.30, 0.35, ..., 0.90} and reports:
  accepted_percentage   — fraction of samples going proactive
  fallback_percentage   — fraction requiring reactive fallback
  proactive_accuracy    — accuracy among accepted proactive samples
  simulated_hybrid_accuracy — accuracy with an explicit exhaustive-search fallback

Outputs:
  results_rowsplit_v1/confidence/{scenario}/confidence_{scenario}_{model}.csv
  results_rowsplit_v1/plots/confidence_accuracy_curve.png
  results_rowsplit_v1/plots/fallback_tradeoff.png

Usage:
  python beamforming_fyp/evaluation/confidence_eval.py --scenario o1_28 --model lstm
  python beamforming_fyp/evaluation/confidence_eval.py --scenario o1_28 --model all
  python beamforming_fyp/evaluation/confidence_eval.py --scenario city9  --model all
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
from models.transformer_model import TrajectoryTransformer
from models.lstm_model import TrajectoryLSTM
from models.gru_model import TrajectoryGRU

# ──────────────────────────────────────────────────────────────
# Scenario config registry
# ──────────────────────────────────────────────────────────────
SCENARIO_CFG = {
    "o1_28": {
        "cache_path": _PROJECT / "data" / "cache" / "O1_28_BS3_rowsplit_v1_T10_N5.pkl",
        "ckpt_dir":   _PROJECT / "checkpoints_rowsplit_v1",
        "label":      "O1_28 (LOS)",
        "out_subdir": "o1_28",
        # O1_28 architecture (d_model=128, 3 layers, 4 heads)
        "transformer_cfg": dict(d_model=128, nhead=4, num_layers=3, dim_feedforward=256, dropout=0.05),
        "hidden_size": 128,
    },
    "city9": {
        "cache_path": _PROJECT / "data" / "cache_city9" / "city_9_sanfrancisco_3p5_BS0_T10_N5.pkl",
        "ckpt_dir":   _PROJECT / "checkpoints_city9",
        "label":      "city_9_sanfrancisco (NLOS)",
        "out_subdir": "city9",
        # architecture for checkpoints_city9 (d_model=256, 4 layers, 8 heads)
        "transformer_cfg": dict(d_model=256, nhead=8, num_layers=4, dim_feedforward=512, dropout=0.1),
        "hidden_size": 128,
    },
}


# ──────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────

def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _collate(batch):
    return {
        "input":       torch.stack([b["input"]       for b in batch]),
        "target_beam": torch.stack([b["target_beam"] for b in batch]),
        "channel_idx": torch.stack([b["channel_idx"] for b in batch]),
    }


def load_cache(cache_path: Path) -> dict:
    if not cache_path.exists():
        raise FileNotFoundError(f"Expected experiment cache does not exist: {cache_path}")
    with open(cache_path, "rb") as f:
        return pickle.load(f)


def build_model(name: str, cfg: dict, horizon: int, num_beams: int) -> torch.nn.Module:
    common = {"horizon": horizon, "num_beams": num_beams}
    if name == "transformer":
        return TrajectoryTransformer(**cfg["transformer_cfg"], **common)
    if name == "lstm":
        return TrajectoryLSTM(hidden_size=cfg["hidden_size"], **common)
    if name == "gru":
        return TrajectoryGRU(hidden_size=cfg["hidden_size"], **common)
    raise ValueError(name)


def load_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device, expected_split_metadata=None):
    state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    stored_split = state.get("config", {}).get("split_metadata")
    if expected_split_metadata is not None and stored_split != expected_split_metadata:
        raise RuntimeError(f"Checkpoint/cache split metadata mismatch: {ckpt_path}")
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()
    return model


# ──────────────────────────────────────────────────────────────
# Core: collect softmax distributions
# ──────────────────────────────────────────────────────────────

@torch.no_grad()
def collect_softmax_distributions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """
    Run model on full test set and return per-sample softmax distributions.

    Returns dict with:
      probs       : (N_samples * horizon, num_beams)  — softmax probs
      pred_beams  : (N_samples * horizon,)            — argmax beam
      true_beams  : (N_samples * horizon,)            — ground truth
      confidence  : (N_samples * horizon,)            — max softmax prob
      top3_beams  : (N_samples * horizon, 3)          — top-3 beam indices
    """
    all_probs:      list[np.ndarray] = []
    all_true:       list[np.ndarray] = []
    all_channel_idx: list[np.ndarray] = []

    for batch in loader:
        inputs  = batch["input"].to(device)
        targets = batch["target_beam"]        # (B, horizon)
        channel_idx = batch["channel_idx"]

        if device.type == "cuda":
            with torch.autocast(device_type="cuda"):
                _, logits = model(inputs)     # (B, horizon, num_beams)
        else:
            _, logits = model(inputs)

        probs = F.softmax(logits.float(), dim=-1).cpu().numpy()  # (B, H, num_beams)
        all_probs.append(probs)
        all_true.append(targets.numpy())
        all_channel_idx.append(channel_idx.numpy())

    probs_arr = np.concatenate(all_probs, axis=0)   # (N, H, num_beams)
    true_arr  = np.concatenate(all_true,  axis=0)   # (N, H)

    # Flatten samples × horizon
    N, H, K = probs_arr.shape
    probs_flat = probs_arr.reshape(N * H, K)
    true_flat  = true_arr.reshape(N * H)
    channel_idx_flat = np.concatenate(all_channel_idx, axis=0).reshape(N * H)

    pred_flat  = probs_flat.argmax(axis=1)
    conf_flat  = probs_flat.max(axis=1)
    top3_flat  = np.argsort(probs_flat, axis=1)[:, -3:][:, ::-1]  # (N*H, 3)

    return {
        "probs":      probs_flat,
        "pred_beams": pred_flat,
        "true_beams": true_flat,
        "confidence": conf_flat,
        "top3_beams": top3_flat,
        "channel_indices": channel_idx_flat,
    }


# ──────────────────────────────────────────────────────────────
# Threshold sweep
# ──────────────────────────────────────────────────────────────

def threshold_sweep(
    distributions: dict[str, np.ndarray],
    tau_values: np.ndarray,
    exhaustive_beams: np.ndarray,
) -> pd.DataFrame:
    """
    For each threshold τ compute hybrid system metrics.

    Hybrid logic:
      confidence ≥ τ  →  use ML prediction (proactive)
      confidence < τ  →  run explicit exhaustive search over all codebook beams
    """
    pred       = distributions["pred_beams"]
    true       = distributions["true_beams"]
    confidence = distributions["confidence"]
    exhaustive_beams = np.asarray(exhaustive_beams).reshape(-1)
    if len(exhaustive_beams) != len(pred):
        raise ValueError("Exhaustive fallback predictions do not match classifier sample count.")
    n_total    = len(pred)

    rows = []
    for tau in tau_values:
        proactive_mask  = confidence >= tau
        n_proactive     = proactive_mask.sum()
        n_fallback      = n_total - n_proactive

        accepted_pct    = 100.0 * n_proactive / n_total
        fallback_pct    = 100.0 * n_fallback  / n_total

        # Proactive accuracy: among accepted, how many correct?
        if n_proactive > 0:
            pro_correct  = (pred[proactive_mask] == true[proactive_mask]).sum()
            pro_acc      = pro_correct / n_proactive
        else:
            pro_acc      = 0.0

        fallback_mask = ~proactive_mask
        fallback_acc = (
            float(np.mean(exhaustive_beams[fallback_mask] == true[fallback_mask]))
            if n_fallback else 0.0
        )
        hybrid_correct = (
            (pred[proactive_mask] == true[proactive_mask]).sum()
            + (exhaustive_beams[fallback_mask] == true[fallback_mask]).sum()
        )
        hybrid_acc = hybrid_correct / n_total
        full_search_acc = float(np.mean(exhaustive_beams == true))
        avg_candidates = (n_proactive + 32 * n_fallback) / n_total

        rows.append({
            "threshold":           round(float(tau), 3),
            "accepted_percentage": round(accepted_pct, 3),
            "fallback_percentage": round(fallback_pct, 3),
            "proactive_accuracy":  round(float(pro_acc) * 100, 3),
            "fallback_accuracy": round(fallback_acc * 100, 3),
            "simulated_hybrid_accuracy": round(float(hybrid_acc) * 100, 3),
            "full_search_accuracy": round(full_search_acc * 100, 3),
            "avg_candidate_beams": round(float(avg_candidates), 3),
            "candidate_reduction_percentage": round((1.0 - avg_candidates / 32.0) * 100, 3),
        })

    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────

MODEL_STYLES = {
    "transformer": dict(color="blue",   marker="o", ls="-",  label="Transformer"),
    "lstm":        dict(color="orange",  marker="s", ls="-",  label="LSTM"),
    "gru":         dict(color="green",   marker="^", ls="-",  label="GRU"),
}


def plot_confidence_accuracy_curve(
    results: dict[str, pd.DataFrame],
    scenario_label: str,
    out_path: Path,
):
    """Plot proactive accuracy vs fallback rate for each model."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for mname, df in results.items():
        style = MODEL_STYLES.get(mname, {})
        ax.plot(
            df["fallback_percentage"],
            df["proactive_accuracy"],
            color=style.get("color", "gray"),
            marker=style.get("marker", "o"),
            linestyle=style.get("ls", "-"),
            linewidth=2, markersize=6,
            label=style.get("label", mname),
        )
    ax.set_xlabel("Fallback Rate (%)", fontsize=12)
    ax.set_ylabel("Proactive Accuracy (%)", fontsize=12)
    ax.set_title(f"Confidence-Accuracy Tradeoff — {scenario_label}", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


def plot_fallback_tradeoff(
    results: dict[str, pd.DataFrame],
    scenario_label: str,
    out_path: Path,
):
    """Plot threshold vs fallback rate for each model."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for mname, df in results.items():
        style = MODEL_STYLES.get(mname, {})
        ax.plot(
            df["threshold"],
            df["fallback_percentage"],
            color=style.get("color", "gray"),
            marker=style.get("marker", "o"),
            linestyle=style.get("ls", "-"),
            linewidth=2, markersize=6,
            label=style.get("label", mname),
        )
    ax.set_xlabel("Confidence Threshold τ", fontsize=12)
    ax.set_ylabel("Fallback Rate (%)", fontsize=12)
    ax.set_title(f"Threshold vs Fallback Rate — {scenario_label}", fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {out_path}")


# ──────────────────────────────────────────────────────────────
# Main runner
# ──────────────────────────────────────────────────────────────

def run_confidence_eval(scenario: str, model_names: list[str], tau_values: np.ndarray):
    device = _device()
    cfg    = SCENARIO_CFG[scenario]
    print(f"\n{'='*60}")
    print(f"Confidence Evaluation — {cfg['label']}")
    print(f"{'='*60}")
    print(f"Device: {device}")

    # Load cache
    data     = load_cache(cfg["cache_path"])
    test_ds  = TrajectoryDataset(**data["test"])
    loader   = DataLoader(test_ds, batch_size=256, shuffle=False,
                          collate_fn=_collate, num_workers=0)
    horizon   = data["test"]["target_beams"].shape[1]
    num_beams = data["codebook"].shape[1]
    print(f"Test samples: {len(test_ds)} | horizon: {horizon} | beams: {num_beams}")

    out_dir = _PROJECT / "results_rowsplit_v1" / "confidence" / cfg["out_subdir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results: dict[str, pd.DataFrame] = {}

    for mname in model_names:
        ckpt_path = cfg["ckpt_dir"] / f"{mname}_best.pt"
        if not ckpt_path.exists():
            print(f"  SKIP {mname}: {ckpt_path} not found")
            continue

        print(f"\n  Loading {mname} …")
        model = build_model(mname, cfg, horizon, num_beams)
        model = load_checkpoint(model, ckpt_path, device, data.get("split_metadata"))

        print(f"  Collecting softmax distributions …")
        dist = collect_softmax_distributions(model, loader, device)

        # Quick sanity print
        mean_conf = dist["confidence"].mean()
        base_acc  = (dist["pred_beams"] == dist["true_beams"]).mean() * 100
        print(f"  Mean confidence: {mean_conf:.3f} | Baseline top-1: {base_acc:.2f}%")

        print(f"  Sweeping {len(tau_values)} thresholds …")
        channel_idx = dist["channel_indices"]
        h = data["channels"][channel_idx]
        codebook = data["codebook"]
        exhaustive_beams = np.argmax(np.abs(np.conj(h) @ codebook) ** 2, axis=1)
        df = threshold_sweep(dist, tau_values, exhaustive_beams)

        csv_path = out_dir / f"confidence_{cfg['out_subdir']}_{mname}.csv"
        df.to_csv(csv_path, index=False)
        print(f"  Saved CSV → {csv_path}")

        all_results[mname] = df

    if not all_results:
        print("No models evaluated.")
        return

    # Plots
    plots_dir = _PROJECT / "results_rowsplit_v1" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_confidence_accuracy_curve(
        all_results, cfg["label"],
        plots_dir / f"confidence_accuracy_curve_{scenario}.png",
    )
    plot_fallback_tradeoff(
        all_results, cfg["label"],
        plots_dir / f"fallback_tradeoff_{scenario}.png",
    )

    # Console summary at τ=0.5
    print(f"\n  Summary at τ=0.50:")
    print(f"  {'Model':15s} {'Accepted%':>10s} {'Fallback%':>10s} {'Pro.Acc%':>10s} {'Hybrid sim.%':>12s}")
    for mname, df in all_results.items():
        row = df[df["threshold"] == 0.5]
        if row.empty:
            row = df.iloc[(df["threshold"] - 0.5).abs().argsort()[:1]]
        r = row.iloc[0]
        print(f"  {mname:15s} {r['accepted_percentage']:>10.1f} {r['fallback_percentage']:>10.1f} "
              f"{r['proactive_accuracy']:>10.2f} {r['simulated_hybrid_accuracy']:>12.2f}")


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Confidence-gated beam management evaluation")
    p.add_argument("--scenario",         type=str, default="o1_28",
                   choices=list(SCENARIO_CFG.keys()),
                   help="Scenario: o1_28 or city9")
    p.add_argument("--model",            type=str, default="all",
                   help="Model: lstm | gru | transformer | all")
    p.add_argument("--checkpoint",       type=str, default=None,
                   help="Override checkpoint path (optional)")
    p.add_argument("--threshold_start",  type=float, default=0.30)
    p.add_argument("--threshold_end",    type=float, default=0.90)
    p.add_argument("--threshold_step",   type=float, default=0.05)
    p.add_argument("--top_k",           type=int,   default=3)
    return p.parse_args()


if __name__ == "__main__":
    args     = parse_args()
    scenario = args.scenario
    models   = ["transformer", "lstm", "gru"] if args.model == "all" else [args.model]
    taus     = np.arange(args.threshold_start,
                         args.threshold_end + 1e-9,
                         args.threshold_step)
    taus     = np.round(taus, 3)

    run_confidence_eval(scenario, models, taus)
