"""
main3.py — Experiment 3 entry point.

Uses configs/config3.yaml:
  - Dual scenario: O1_28 + O1_3p5 merged (~55k samples)
  - Larger Transformer (d_model=256, 4 layers, 8 heads)
  - Label smoothing=0.1 on beam CE loss
  - LR warmup for Transformer (5 epochs)
  - Saves to checkpoints3/ and results3/

Run from D:\\vid-to-audio:
    $env:PYTHONIOENCODING="utf-8"
    .\\venv\\Scripts\\Activate.ps1
    python beamforming_fyp/main3.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from baselines.reactive import reactive_beamforming
from data.dataset_gen import build_datasets
from models.gru_model import TrajectoryGRU
from models.lstm_model import TrajectoryLSTM
from models.transformer_model import TrajectoryTransformer
from training.train import create_dataloader, set_seed, train_model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> dict:
    """Load YAML configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def print_comparison_table(results: list[dict]) -> None:
    """Print formatted comparison table to console."""
    df = pd.DataFrame(results)
    columns = [
        "model_name",
        "top1_acc",
        "top3_acc",
        "misalignment_rate",
        "avg_spectral_efficiency",
        "avg_epoch_time_sec",
    ]
    display = df[columns].copy()
    display["top1_acc"]              = display["top1_acc"].map(lambda x: f"{100*x:.2f}%")
    display["top3_acc"]              = display["top3_acc"].map(lambda x: f"{100*x:.2f}%")
    display["misalignment_rate"]     = display["misalignment_rate"].map(lambda x: f"{100*x:.2f}%")
    display["avg_spectral_efficiency"] = display["avg_spectral_efficiency"].map(lambda x: f"{x:.4f}")
    display["avg_epoch_time_sec"]    = display["avg_epoch_time_sec"].map(lambda x: f"{x:.2f}")

    print("\n" + "=" * 90)
    print("MODEL COMPARISON — Experiment 3 (dual-scenario + larger Transformer)")
    print("=" * 90)
    print(display.to_string(index=False))
    print("=" * 90 + "\n")


def build_model(name: str, config: dict) -> torch.nn.Module:
    """Instantiate model by name using config3 settings."""
    common = {"horizon": config["N"], "num_beams": config["num_beams"]}
    if name == "transformer":
        return TrajectoryTransformer(
            d_model=config["d_model"],
            nhead=config["nhead"],
            num_layers=config["num_layers"],
            dim_feedforward=config["dim_feedforward"],
            dropout=config["dropout"],
            **common,
        )
    if name == "lstm":
        return TrajectoryLSTM(hidden_size=config["hidden_size"], **common)
    if name == "gru":
        return TrajectoryGRU(hidden_size=config["hidden_size"], **common)
    raise ValueError(f"Unknown model: {name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run Experiment 3 training and evaluation pipeline."""
    import os
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    parser = argparse.ArgumentParser(description="Beamforming FYP — Experiment 3")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "config3.yaml"),
        help="Path to config YAML (default: configs/config3.yaml)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["transformer", "lstm", "gru"],
        help="Models to train",
    )
    parser.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip ML training (reactive baseline only — requires cache)",
    )
    args = parser.parse_args()

    config = load_config(Path(args.config))

    # Resolve all paths relative to project root
    config["checkpoint_dir"] = str(PROJECT_ROOT / config.get("checkpoint_dir", "checkpoints3"))
    config["results_dir"]    = str(PROJECT_ROOT / config.get("results_dir",    "results3"))
    config["cache_dir"]      = str(PROJECT_ROOT / config.get("cache_dir",      "data/cache3"))

    # Enable label smoothing (0.1 for beam CE)
    config.setdefault("beam_label_smoothing", 0.1)
    # LR warmup epochs for Transformer
    config.setdefault("warmup_epochs", 5)

    set_seed(config.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device        : {device}")
    print(f"Config        : {args.config}")
    print(f"Checkpoints → : {config['checkpoint_dir']}")
    print(f"Results →     : {config['results_dir']}")
    print(f"Cache →       : {config['cache_dir']}")
    print(f"Scenarios     : {config['scenario']} + {config.get('scenario_2', 'none')}")
    print(f"Label smooth  : {config['beam_label_smoothing']}")
    print(f"LR warmup     : {config['warmup_epochs']} epochs (Transformer only)")

    # Guard — never touch old folders (exact name match only)
    ckpt_dir_name    = Path(config["checkpoint_dir"]).name
    results_dir_name = Path(config["results_dir"]).name
    for forbidden in ["checkpoints", "checkpoints2", "results", "results2"]:
        assert ckpt_dir_name != forbidden, \
            f"SAFETY: checkpoint_dir name must not be '{forbidden}'"
        assert results_dir_name != forbidden, \
            f"SAFETY: results_dir name must not be '{forbidden}'"

    print("\nBuilding datasets …")
    bundle = build_datasets(config, project_root=PROJECT_ROOT)
    print(
        f"Samples — train: {len(bundle.train)}, "
        f"val: {len(bundle.val)}, test: {len(bundle.test)}"
    )

    train_loader = create_dataloader(bundle.train, config["batch_size"], shuffle=True)
    val_loader   = create_dataloader(bundle.val,   config["batch_size"], shuffle=False)
    test_loader  = create_dataloader(bundle.test,  config["batch_size"], shuffle=False)

    results: list[dict] = []

    if not args.skip_train:
        for model_name in args.models:
            print(f"\nTraining {model_name.upper()} …")
            model = build_model(model_name, config).to(device)
            n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"  Parameters: {n_params:,}")
            result = train_model(
                model,
                model_name,
                train_loader,
                val_loader,
                test_loader,
                config,
                bundle.channels,
                bundle.codebook,
                device,
            )
            results.append(result)

    print("\nEvaluating reactive beamforming baseline …")
    reactive = reactive_beamforming(
        test_loader,
        bundle.bs_xy,
        bundle.channels,
        bundle.codebook,
        config["num_beams"],
        snr_db=config.get("snr_db", 10.0),
    )
    results.append({
        "model_name":              "reactive",
        "top1_acc":                reactive.metrics.top1_acc,
        "top3_acc":                reactive.metrics.top3_acc,
        "misalignment_rate":       reactive.metrics.misalignment_rate,
        "avg_spectral_efficiency": reactive.metrics.avg_spectral_efficiency,
        "avg_epoch_time_sec":      0.0,
        "best_val_loss":           float("nan"),
        "checkpoint":              "N/A",
    })

    # Save results
    results_dir = Path(config["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results)
    csv_path = results_dir / "comparison.csv"
    df.to_csv(csv_path, index=False)

    print_comparison_table(results)
    print(f"Results saved → {csv_path}")


if __name__ == "__main__":
    main()
