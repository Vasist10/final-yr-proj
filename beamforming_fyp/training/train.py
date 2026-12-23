"""Main training loop with mixed precision and early stopping."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from evaluation.metrics import MetricResults, evaluate_model
from training.losses import combined_loss


def set_seed(seed: int) -> None:
    """Fix random seeds for reproducibility."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def create_dataloader(dataset: torch.utils.data.Dataset, batch_size: int, shuffle: bool) -> DataLoader:
    """Create a standard DataLoader."""
    use_pin = torch.cuda.is_available()
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=use_pin,
    )


def train_one_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    grad_clip: float,
    label_smoothing: float = 0.0,
) -> tuple[float, float]:
    """Train model for one epoch.

    Args:
        label_smoothing: Label smoothing for beam CE loss. 0.0 = off.

    Returns:
        Mean loss and epoch duration in seconds.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0
    start = time.perf_counter()
    _label_smoothing = label_smoothing

    for batch in dataloader:
        inputs = batch["input"].to(device)
        target_pos = batch["target_pos"].to(device)
        target_beam = batch["target_beam"].to(device)

        optimizer.zero_grad(set_to_none=True)

        if scaler is not None and device.type == "cuda":
            with torch.autocast(device_type="cuda"):
                pred_pos, beam_logits = model(inputs)
                loss, _ = combined_loss(pred_pos, target_pos, beam_logits, target_beam,
                                        beam_label_smoothing=_label_smoothing)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            pred_pos, beam_logits = model(inputs)
            loss, _ = combined_loss(pred_pos, target_pos, beam_logits, target_beam,
                                    beam_label_smoothing=_label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += float(loss.detach().cpu())
        num_batches += 1

    duration = time.perf_counter() - start
    return total_loss / max(num_batches, 1), duration


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> float:
    """Compute validation loss."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        inputs = batch["input"].to(device)
        target_pos = batch["target_pos"].to(device)
        target_beam = batch["target_beam"].to(device)

        if device.type == "cuda":
            with torch.autocast(device_type="cuda"):
                pred_pos, beam_logits = model(inputs)
                loss, _ = combined_loss(pred_pos, target_pos, beam_logits, target_beam,
                                        beam_label_smoothing=0.0)
        else:
            pred_pos, beam_logits = model(inputs)
            loss, _ = combined_loss(pred_pos, target_pos, beam_logits, target_beam,
                                    beam_label_smoothing=0.0)

        total_loss += float(loss.detach().cpu())
        num_batches += 1

    return total_loss / max(num_batches, 1)


def train_model(
    model: torch.nn.Module,
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    config: dict[str, Any],
    channels,
    codebook,
    device: torch.device,
) -> dict[str, Any]:
    """Full training loop with checkpointing and early stopping.

    Returns:
        Dictionary with metrics, timings, and checkpoint path.
    """
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config.get("weight_decay", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["epochs"],
    )
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    checkpoint_dir = Path(config.get("checkpoint_dir", "checkpoints"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = checkpoint_dir / f"{model_name}_best.pt"

    best_val = float("inf")
    patience_counter = 0
    epoch_times: list[float] = []
    warmup_epochs = config.get("warmup_epochs", 5)
    base_lr = config["lr"]

    for epoch in range(1, config["epochs"] + 1):
        # Linear LR warmup for Transformer only (first warmup_epochs epochs)
        if model_name == "transformer" and epoch <= warmup_epochs:
            lr_scale = epoch / warmup_epochs
            for pg in optimizer.param_groups:
                pg["lr"] = base_lr * lr_scale

        train_loss, epoch_time = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            scaler,
            config.get("grad_clip", 1.0),
            label_smoothing=config.get("beam_label_smoothing", 0.0),
        )
        val_loss = validate(model, val_loader, device)
        scheduler.step()
        epoch_times.append(epoch_time)

        print(
            f"[{model_name}] Epoch {epoch:03d}/{config['epochs']} | "
            f"train={train_loss:.4f} val={val_loss:.4f} time={epoch_time:.1f}s"
        )

        if val_loss < best_val:
            best_val = val_loss
            patience_counter = 0
            torch.save({"model_state_dict": model.state_dict(), "config": config}, ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= config.get("patience", 10):
                print(f"[{model_name}] Early stopping at epoch {epoch}.")
                break

    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model_state_dict"])

    metrics: MetricResults = evaluate_model(
        model,
        test_loader,
        channels,
        codebook,
        device,
        snr_db=config.get("snr_db", 10.0),
    )

    return {
        "model_name": model_name,
        "top1_acc": metrics.top1_acc,
        "top3_acc": metrics.top3_acc,
        "misalignment_rate": metrics.misalignment_rate,
        "avg_spectral_efficiency": metrics.avg_spectral_efficiency,
        "avg_epoch_time_sec": float(sum(epoch_times) / max(len(epoch_times), 1)),
        "best_val_loss": best_val,
        "checkpoint": str(ckpt_path),
    }
