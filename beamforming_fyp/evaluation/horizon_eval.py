"""
evaluation/horizon_eval.py

Per-horizon beam accuracy breakdown for both experiments:
  Experiment 1: O1_28 (LOS)           — checkpoints2/
  Experiment 2: city_9_sanfrancisco_3p5 (Urban NLOS) — checkpoints_city9/

Outputs saved to results_viz/:
  horizon_accuracy_o1_28.csv
  horizon_accuracy_city9.csv
  horizon_plot.png

Run from D:\\vid-to-audio:
    $env:PYTHONIOENCODING="utf-8"
    python beamforming_fyp/evaluation/horizon_eval.py
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_HERE    = Path(__file__).resolve().parent   # evaluation/
_PROJECT = _HERE.parent                      # beamforming_fyp/
_WS      = _PROJECT.parent                  # D:/vid-to-audio/

for p in [str(_PROJECT), str(_WS)]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import torch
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
from utils.codebook import geometric_beam_index


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _collate(batch):
    return {
        "input":        torch.stack([b["input"]        for b in batch]),
        "target_pos":   torch.stack([b["target_pos"]   for b in batch]),
        "target_beam":  torch.stack([b["target_beam"]  for b in batch]),
        "channel_idx":  torch.stack([b["channel_idx"]  for b in batch]),
    }


def load_cache(pkl_path: Path) -> dict:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def find_pkl(folder: Path) -> Path:
    """Return first .pkl file found in folder."""
    pkls = list(folder.glob("*.pkl"))
    if not pkls:
        raise FileNotFoundError(f"No .pkl cache found in {folder}")
    return pkls[0]


def build_model_from_config(name: str, cfg: dict) -> torch.nn.Module:
    common = {"horizon": cfg["N"], "num_beams": cfg["num_beams"]}
    if name == "transformer":
        return TrajectoryTransformer(
            d_model=cfg["d_model"], nhead=cfg["nhead"],
            num_layers=cfg["num_layers"], dim_feedforward=cfg["dim_feedforward"],
            dropout=cfg.get("dropout", 0.1), **common,
        )
    if name == "lstm":
        return TrajectoryLSTM(hidden_size=cfg["hidden_size"], **common)
    if name == "gru":
        return TrajectoryGRU(hidden_size=cfg["hidden_size"], **common)
    raise ValueError(name)


def load_checkpoint(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg   = state["config"]
    name  = ckpt_path.stem.replace("_best", "")
    model = build_model_from_config(name, cfg)
    model.load_state_dict(state["model_state_dict"])
    model.to(device).eval()
    return model, cfg


# ---------------------------------------------------------------------------
# Per-horizon evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_per_horizon_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    horizon: int = 5,
) -> dict[int, dict[str, float]]:
    """Compute top-1 / top-3 accuracy at each prediction step independently."""
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    for batch in loader:
        inputs  = batch["input"].to(device)
        targets = batch["target_beam"].to(device)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda"):
                _, logits = model(inputs)
        else:
            _, logits = model(inputs)
        all_logits.append(logits.cpu())
        all_targets.append(targets.cpu())

    logits  = torch.cat(all_logits,  dim=0)   # (N, horizon, num_beams)
    targets = torch.cat(all_targets, dim=0)   # (N, horizon)

    results = {}
    for k in range(horizon):
        l_k = logits[:, k, :]    # (N, num_beams)
        t_k = targets[:, k]      # (N,)

        pred   = l_k.argmax(dim=-1)
        top1   = float((pred == t_k).float().mean())

        top3_idx = torch.topk(l_k, k=min(3, l_k.shape[-1]), dim=-1).indices
        top3   = float((top3_idx == t_k.unsqueeze(-1)).any(dim=-1).float().mean())

        results[k + 1] = {"top1": top1, "top3": top3}

    return results


def eval_per_horizon_reactive(
    loader: DataLoader,
    bs_xy: np.ndarray,
    num_beams: int,
    horizon: int = 5,
) -> dict[int, dict[str, float]]:
    """Reactive: uses last observed position for all future steps."""
    all_pred: list[np.ndarray]  = []
    all_true: list[np.ndarray]  = []

    for batch in loader:
        inputs     = batch["input"].numpy()       # (B, T, 4)
        true_beams = batch["target_beam"].numpy() # (B, horizon)
        current_xy = inputs[:, -1, :2]            # last observed position
        pred_beam  = geometric_beam_index(current_xy, bs_xy, num_beams)
        all_pred.append(np.tile(pred_beam[:, None], (1, true_beams.shape[1])))
        all_true.append(true_beams)

    pred = np.concatenate(all_pred, axis=0)  # (N, horizon)
    true = np.concatenate(all_true, axis=0)

    results = {}
    for k in range(horizon):
        pk = pred[:, k]
        tk = true[:, k]
        top1 = float(np.mean(pk == tk))
        cands = (pk[None, :] + np.array([-1, 0, 1])[:, None]) % num_beams
        top3  = float(np.mean(np.any(cands == tk[None, :], axis=0)))
        results[k + 1] = {"top1": top1, "top3": top3}

    return results


# ---------------------------------------------------------------------------
# Run one experiment
# ---------------------------------------------------------------------------

def run_experiment(
    label: str,
    cache_folder: Path,
    ckpt_folder: Path,
    device: torch.device,
) -> pd.DataFrame:
    print(f"\n{'='*60}")
    print(f"Experiment: {label}")
    print(f"{'='*60}")

    pkl  = find_pkl(cache_folder)
    data = load_cache(pkl)
    print(f"Cache: {pkl.name}")

    test_ds = TrajectoryDataset(**data["test"])
    loader  = DataLoader(test_ds, batch_size=256, shuffle=False,
                         collate_fn=_collate, num_workers=0)

    bs_xy     = data["bs_xy"]
    num_beams = data["codebook"].shape[1]
    horizon   = 5

    rows = []

    for model_name in ["transformer", "lstm", "gru"]:
        ckpt_path = ckpt_folder / f"{model_name}_best.pt"
        try:
            model, _ = load_checkpoint(ckpt_path, device)
            print(f"  Loaded {model_name} from {ckpt_path.name}")
        except FileNotFoundError as e:
            print(f"  SKIP {model_name}: {e}")
            continue

        step_results = eval_per_horizon_model(model, loader, device, horizon)
        for step, acc in step_results.items():
            rows.append({
                "model_name": model_name,
                "step":       step,
                "top1_acc":   round(acc["top1"], 6),
                "top3_acc":   round(acc["top3"], 6),
            })
        step_summary = [f"step{k}={v['top1']*100:.1f}%" for k, v in step_results.items()]
        print(f"  {model_name}: {step_summary}")

    # Reactive
    react_results = eval_per_horizon_reactive(loader, bs_xy, num_beams, horizon)
    for step, acc in react_results.items():
        rows.append({
            "model_name": "reactive",
            "step":       step,
            "top1_acc":   round(acc["top1"], 6),
            "top3_acc":   round(acc["top3"], 6),
        })
    react_summary = [f"step{k}={v['top1']*100:.1f}%" for k, v in react_results.items()]
    print(f"  reactive: {react_summary}")

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------

def plot_horizon(
    df_o1: pd.DataFrame,
    df_city: pd.DataFrame,
    out_path: Path,
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    fig.suptitle(
        "Beam Prediction Accuracy vs Prediction Horizon",
        fontsize=14, fontweight="bold", y=1.02,
    )

    style_map = {
        "transformer": dict(color="blue",   ls="-",  marker="o", label="Transformer"),
        "lstm":        dict(color="orange",  ls="-",  marker="s", label="LSTM"),
        "gru":         dict(color="green",   ls="-",  marker="^", label="GRU"),
        "reactive":    dict(color="red",     ls="--", marker="x", label="Reactive"),
    }

    datasets = [
        (axes[0], df_o1,   "O1_28 (LOS)"),
        (axes[1], df_city, "city_9_sanfrancisco_3p5 (Urban NLOS)"),
    ]

    for ax, df, title in datasets:
        for mname, style in style_map.items():
            sub = df[df["model_name"] == mname].sort_values("step")
            if sub.empty:
                continue
            ax.plot(
                sub["step"], sub["top1_acc"] * 100,
                color=style["color"], linestyle=style["ls"],
                marker=style["marker"], linewidth=2, markersize=7,
                label=style["label"],
            )
        ax.set_xlabel("Prediction Horizon (steps)", fontsize=11)
        ax.set_ylabel("Top-1 Beam Accuracy (%)", fontsize=11)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(range(1, 6))
        ax.set_ylim(0, 100)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.4)

    plt.tight_layout()
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"\nPlot saved → {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    device     = _device()
    results_viz = _PROJECT / "results_viz"
    results_viz.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}")

    # Experiment 1 — O1_28
    df_o1 = run_experiment(
        label        = "O1_28 (LOS)",
        cache_folder = _PROJECT / "data" / "cache3",
        ckpt_folder  = _PROJECT / "checkpoints2",
        device       = device,
    )
    out1 = results_viz / "horizon_accuracy_o1_28.csv"
    df_o1.to_csv(out1, index=False)
    print(f"Saved → {out1}")

    # Experiment 2 — city_9
    df_city = run_experiment(
        label        = "city_9_sanfrancisco_3p5 (Urban NLOS)",
        cache_folder = _PROJECT / "data" / "cache_city9",
        ckpt_folder  = _PROJECT / "checkpoints_city9",
        device       = device,
    )
    out2 = results_viz / "horizon_accuracy_city9.csv"
    df_city.to_csv(out2, index=False)
    print(f"Saved → {out2}")

    # Plot
    plot_horizon(df_o1, df_city, results_viz / "horizon_plot.png")

    # Console summary
    print("\n" + "="*60)
    print("O1_28 Horizon Summary:")
    print(df_o1.pivot(index="model_name", columns="step", values="top1_acc").mul(100).round(1).to_string())
    print("\ncity_9 Horizon Summary:")
    print(df_city.pivot(index="model_name", columns="step", values="top1_acc").mul(100).round(1).to_string())
    print("="*60)


if __name__ == "__main__":
    main()
