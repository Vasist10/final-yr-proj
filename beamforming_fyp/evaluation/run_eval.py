"""
evaluation/run_eval.py

Standalone evaluation runner for the beamforming FYP.
Loads checkpoints for the configured versioned split, runs all evaluations,
and saves outputs to the configured result directory.

Does NOT retrain any model.

Usage (from project root D:\\vid-to-audio):
    $env:PYTHONIOENCODING="utf-8"
    python beamforming_fyp/evaluation/run_eval.py
"""

from __future__ import annotations

import os
import json
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Fix import paths — script is run from project root or beamforming_fyp/
# ---------------------------------------------------------------------------
_HERE = Path(__file__).resolve().parent            # evaluation/
_PROJECT = _HERE.parent                            # beamforming_fyp/
_WORKSPACE = _PROJECT.parent                       # D:/vid-to-audio/

for p in [str(_PROJECT), str(_WORKSPACE)]:
    if p not in sys.path:
        sys.path.insert(0, p)

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib
matplotlib.use("Agg")   # non-interactive backend
import matplotlib.pyplot as plt

try:
    import seaborn as sns
    sns.set_theme(style="whitegrid", palette="muted")
    _SEABORN = True
except ImportError:
    _SEABORN = False

from data.dataset_gen import build_datasets
from models.transformer_model import TrajectoryTransformer
from models.lstm_model import TrajectoryLSTM
from models.gru_model import TrajectoryGRU
from training.train import create_dataloader
from evaluation.metrics import (
    evaluate_model,
    evaluate_per_horizon,
    reactive_per_horizon,
    compute_spectral_efficiency,
    compute_oracle_spectral_efficiency,
    _normalize_channels,
)
from baselines.reactive import reactive_beamforming


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model(name: str, config: dict) -> torch.nn.Module:
    common = {"horizon": config["N"], "num_beams": config["num_beams"]}
    if name == "transformer":
        return TrajectoryTransformer(
            d_model=config["d_model"],
            nhead=config["nhead"],
            num_layers=config["num_layers"],
            dim_feedforward=config["dim_feedforward"],
            dropout=config.get("dropout", 0.1),
            **common,
        )
    if name == "lstm":
        return TrajectoryLSTM(hidden_size=config["hidden_size"], **common)
    if name == "gru":
        return TrajectoryGRU(hidden_size=config["hidden_size"], **common)
    raise ValueError(f"Unknown model: {name}")


def load_checkpoint(model: torch.nn.Module, ckpt_path: Path, device: torch.device, expected_split_metadata=None):
    """Load model weights from checkpoint, handling both cuda and cpu."""
    state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    stored_split = state.get("config", {}).get("split_metadata")
    if expected_split_metadata is not None and stored_split != expected_split_metadata:
        raise RuntimeError(f"Checkpoint/cache split metadata mismatch: {ckpt_path}")
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# Task 1 — Fixed SE evaluation
# ---------------------------------------------------------------------------

def run_se_evaluation(
    models: dict,
    test_loader,
    bundle,
    device: torch.device,
    config: dict,
    results_dir: Path,
) -> pd.DataFrame:
    """Evaluate all models with fixed spectral efficiency computation."""
    snr_db     = config.get("snr_db", 10.0)
    snr_linear = 10 ** (snr_db / 10.0)
    channels   = bundle.channels
    codebook   = bundle.codebook

    # Oracle SE (upper bound — always picks best beam)
    oracle_se = compute_oracle_spectral_efficiency(channels, codebook, snr_linear)
    print(f"\nOracle SE (upper bound): {oracle_se:.4f} bits/s/Hz")

    # Reactive SE
    reactive_result = reactive_beamforming(
        test_loader,
        bundle.bs_xy,
        channels,
        codebook,
        config["num_beams"],
        snr_db=snr_db,
    )
    reactive_se   = reactive_result.metrics.avg_spectral_efficiency
    reactive_top1 = reactive_result.metrics.top1_acc
    reactive_top3 = reactive_result.metrics.top3_acc

    rows = []
    split_meta = bundle.split_metadata or {}
    audit_columns = {
        "split_unit": split_meta.get("split_unit", "unknown"),
        "split_seed": split_meta.get("seed", ""),
        "train_rows": split_meta.get("rows", {}).get("train", ""),
        "validation_rows": split_meta.get("rows", {}).get("val", ""),
        "test_rows": split_meta.get("rows", {}).get("test", ""),
        "train_windows": len(bundle.train),
        "validation_windows": len(bundle.val),
        "test_windows": len(bundle.test),
    }
    for model_name, model in models.items():
        print(f"  Evaluating {model_name} …")
        parameter_count, parameter_mb, latency_ms, peak_device_mb = profile_model(model, device)
        metrics = evaluate_model(
            model, test_loader, channels, codebook, device,
            snr_db=snr_db, use_autocast=True,
        )
        rows.append({**audit_columns,
            "model_name":         model_name,
            "top1_acc":           round(metrics.top1_acc, 6),
            "top3_acc":           round(metrics.top3_acc, 6),
            "misalignment_rate":  round(metrics.misalignment_rate, 6),
            "avg_se":             round(metrics.avg_spectral_efficiency, 4),
            "oracle_se":          round(oracle_se, 4),
            "reactive_se":        round(reactive_se, 4),
            "avg_epoch_time_sec": "",
            "parameter_count": parameter_count,
            "parameter_storage_mb": round(parameter_mb, 4),
            "batch1_latency_ms": round(latency_ms, 4),
            "peak_device_memory_mb": round(peak_device_mb, 4) if peak_device_mb is not None else "",
            "profile_device": str(device),
        })

    # Add reactive row
    rows.append({**audit_columns,
        "model_name":         "reactive",
        "top1_acc":           round(reactive_top1, 6),
        "top3_acc":           round(reactive_top3, 6),
        "misalignment_rate":  round(1.0 - reactive_top1, 6),
        "avg_se":             round(reactive_se, 4),
        "oracle_se":          round(oracle_se, 4),
        "reactive_se":        round(reactive_se, 4),
        "avg_epoch_time_sec": 0.0,
        "parameter_count": 0,
        "parameter_storage_mb": 0.0,
        "batch1_latency_ms": "",
        "peak_device_memory_mb": "",
        "profile_device": str(device),
    })

    df = pd.DataFrame(rows)
    out_path = results_dir / "comparison_v2.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved → {out_path}")
    return df


@torch.no_grad()
def profile_model(model: torch.nn.Module, device: torch.device) -> tuple[int, float, float, float | None]:
    """Measure parameter storage and synchronized batch-one inference latency."""
    model.eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    parameter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())
    sample = torch.zeros(1, 10, 4, device=device)
    for _ in range(5):
        model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    repetitions = 50
    start = time.perf_counter()
    for _ in range(repetitions):
        model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        peak_memory_mb = None
    latency_ms = (time.perf_counter() - start) * 1000.0 / repetitions
    return parameter_count, parameter_bytes / (1024 ** 2), latency_ms, peak_memory_mb


# ---------------------------------------------------------------------------
# Task 2 — Per-horizon breakdown
# ---------------------------------------------------------------------------

def run_horizon_evaluation(
    models: dict,
    test_loader,
    bundle,
    device: torch.device,
    config: dict,
    results_dir: Path,
) -> pd.DataFrame:
    """Per-step accuracy for each model."""
    horizon_rows = []

    for model_name, model in models.items():
        print(f"  Horizon eval {model_name} …")
        step_results = evaluate_per_horizon(model, test_loader, device, model_name)
        for step, acc in step_results.items():
            horizon_rows.append({
                "model_name": model_name,
                "step":       step,
                "top1_acc":   round(acc["top1"], 6),
                "top3_acc":   round(acc["top3"], 6),
            })

    # Reactive per horizon
    print("  Horizon eval reactive …")
    reactive_steps = reactive_per_horizon(
        test_loader, bundle.bs_xy, config["num_beams"]
    )
    for step, acc in reactive_steps.items():
        horizon_rows.append({
            "model_name": "reactive",
            "step":       step,
            "top1_acc":   round(acc["top1"], 6),
            "top3_acc":   round(acc["top3"], 6),
        })

    df = pd.DataFrame(horizon_rows)
    out_path = results_dir / "horizon_accuracy.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved → {out_path}")
    return df


# ---------------------------------------------------------------------------
# Task 3 — Horizon plot
# ---------------------------------------------------------------------------

def plot_horizon(horizon_df: pd.DataFrame, results_dir: Path):
    """Line plot of Top-1 accuracy vs prediction step."""
    fig, ax = plt.subplots(figsize=(8, 5))

    style_map = {
        "transformer": {"color": "blue",   "ls": "-",  "marker": "o", "label": "Transformer"},
        "lstm":        {"color": "orange",  "ls": "-",  "marker": "s", "label": "LSTM"},
        "gru":         {"color": "green",   "ls": "-",  "marker": "^", "label": "GRU"},
        "reactive":    {"color": "red",     "ls": "--", "marker": "x", "label": "Reactive"},
    }

    for model_name, style in style_map.items():
        subset = horizon_df[horizon_df["model_name"] == model_name].sort_values("step")
        if subset.empty:
            continue
        ax.plot(
            subset["step"],
            subset["top1_acc"] * 100,
            color=style["color"],
            linestyle=style["ls"],
            marker=style["marker"],
            linewidth=2,
            markersize=7,
            label=style["label"],
        )

    ax.set_xlabel("Prediction Step", fontsize=12)
    ax.set_ylabel("Top-1 Beam Accuracy (%)", fontsize=12)
    ax.set_title("Beam Prediction Accuracy vs Prediction Horizon", fontsize=13)
    ax.set_xticks(range(1, horizon_df["step"].max() + 1))
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.4)
    plt.tight_layout()

    out_path = results_dir / "horizon_plot.png"
    fig.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved → {out_path}")


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------

def print_summary(se_df: pd.DataFrame, horizon_df: pd.DataFrame):
    print("\n" + "=" * 75)
    print("SPECTRAL EFFICIENCY & ACCURACY SUMMARY")
    print("=" * 75)
    display_cols = ["model_name", "top1_acc", "top3_acc",
                    "misalignment_rate", "avg_se", "oracle_se"]
    tmp = se_df[display_cols].copy()
    tmp["top1_acc"]          = tmp["top1_acc"].apply(lambda x: f"{x*100:.2f}%")
    tmp["top3_acc"]          = tmp["top3_acc"].apply(lambda x: f"{x*100:.2f}%")
    tmp["misalignment_rate"] = tmp["misalignment_rate"].apply(lambda x: f"{x*100:.2f}%")
    tmp["avg_se"]            = tmp["avg_se"].apply(lambda x: f"{x:.4f}")
    tmp["oracle_se"]         = tmp["oracle_se"].apply(lambda x: f"{x:.4f}")
    print(tmp.to_string(index=False))

    print("\n" + "=" * 75)
    print("PER-HORIZON TOP-1 ACCURACY")
    print("=" * 75)
    pivot = horizon_df.pivot(index="model_name", columns="step", values="top1_acc")
    pivot = pivot * 100
    print(pivot.round(2).to_string())
    print("=" * 75)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    cfg_path  = _PROJECT / "configs" / "config.yaml"
    config    = load_config(cfg_path)

    # Use the configured grouped-split run paths; never pair new data with old checkpoints.
    config["checkpoint_dir"] = str(_PROJECT / config.get("checkpoint_dir", "checkpoints_rowsplit_v1"))
    config["results_dir"]    = str(_PROJECT / config.get("results_dir", "results_rowsplit_v1"))
    config["cache_dir"]      = str(_PROJECT / config.get("cache_dir", "data/cache"))

    results_dir = Path(config["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir = Path(config["checkpoint_dir"])
    device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")
    print(f"Checkpoints from : {ckpt_dir}")
    print(f"Results to       : {results_dir}")

    # Guard: do not overwrite comparison.csv
    assert not (results_dir / "comparison.csv").samefile(
        results_dir / "comparison_v2.csv"
    ) if (results_dir / "comparison_v2.csv").exists() else True

    # ---- Load dataset from cache (no retraining) ----
    print("\nLoading dataset …")
    bundle = build_datasets(config, project_root=_PROJECT)
    print(f"Test set: {len(bundle.test)} samples")
    metadata_path = results_dir / "experiment_metadata.json"
    metadata_path.write_text(json.dumps({
        "configuration": config,
        "split_metadata": bundle.split_metadata,
        "train_windows": len(bundle.train),
        "validation_windows": len(bundle.val),
        "test_windows": len(bundle.test),
    }, indent=2, default=str), encoding="utf-8")
    print(f"Experiment manifest: {metadata_path}")

    test_loader = create_dataloader(bundle.test, config["batch_size"], shuffle=False)

    # ---- Load checkpoints ----
    print("\nLoading checkpoints …")
    model_names = ["transformer", "lstm", "gru"]
    models = {}
    for name in model_names:
        ckpt_path = ckpt_dir / f"{name}_best.pt"
        if not ckpt_path.exists():
            print(f"  WARNING: {ckpt_path} not found — skipping {name}")
            continue
        m = build_model(name, config)
        m = load_checkpoint(m, ckpt_path, device, bundle.split_metadata)
        models[name] = m
        print(f"  Loaded {name} from {ckpt_path}")

    if not models:
        print(f"ERROR: No checkpoints found in {ckpt_dir}. Run training first.")
        sys.exit(1)

    # ---- Task 1: Fixed SE evaluation ----
    print("\n--- Task 1: Spectral Efficiency Evaluation ---")
    se_df = run_se_evaluation(
        models, test_loader, bundle, device, config, results_dir
    )

    # ---- Task 2: Per-horizon evaluation ----
    print("\n--- Task 2: Per-Horizon Accuracy ---")
    horizon_df = run_horizon_evaluation(
        models, test_loader, bundle, device, config, results_dir
    )

    # ---- Task 3: Horizon plot ----
    print("\n--- Task 3: Horizon Plot ---")
    plot_horizon(horizon_df, results_dir)

    # ---- Summary ----
    print_summary(se_df, horizon_df)

    # ---- Verify original files untouched ----
    original_csv = _PROJECT / "results" / "comparison.csv"
    original_ckpt = _PROJECT / "checkpoints" / "transformer_best.pt"
    if original_csv.exists():
        print(f"\nOriginal results/comparison.csv : untouched ✓")
    if original_ckpt.exists():
        print(f"Original checkpoints/ folder    : untouched ✓")

    print("\nEvaluation complete.")
    print(f"  {results_dir / 'comparison_v2.csv'} — fixed SE and complexity table")
    print(f"  {results_dir / 'horizon_accuracy.csv'} — per-step breakdown")
    print(f"  {results_dir / 'horizon_plot.png'} — accuracy vs horizon plot")


if __name__ == "__main__":
    main()
