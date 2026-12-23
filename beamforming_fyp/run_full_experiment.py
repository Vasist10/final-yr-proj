"""Resumable, leakage-audited experiment for O1_28 / BS3.

Run from this directory with ``python run_full_experiment.py``. The script
keeps final corrected outputs under results/rowsplit_v3_final and preserves older runs.
Completed artifacts are validated and reused; incomplete epoch checkpoints resume.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "rowsplit_v3_final"
STATE_PATH = OUT / "run_state.json"
SEEDS = [42, 123, 456, 789, 2026]
MODELS = ["transformer", "lstm", "gru"]
EVALUATION_SCHEMA = 3
TOPK_SCHEMA = 3

for _path in (str(ROOT), str(ROOT.parent)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from data.dataset_gen import TrajectoryDataset, build_datasets
from evaluation.metrics import compute_spectral_efficiency
from models.gru_model import TrajectoryGRU
from models.lstm_model import TrajectoryLSTM
from models.transformer_model import TrajectoryTransformer
from training.losses import combined_loss
from training.train import create_dataloader, set_seed
from utils.codebook import compute_beam_indices


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def replace_with_retry(temp: Path, destination: Path, attempts: int = 12) -> None:
    """Atomically replace files with retries for transient Windows file locks."""
    for attempt in range(attempts):
        try:
            os.replace(temp, destination)
            return
        except PermissionError:
            if attempt + 1 == attempts:
                raise
            time.sleep(.05 * (attempt + 1))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    replace_with_retry(tmp, path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    frame.to_csv(tmp, index=False)
    replace_with_retry(tmp, path)


class RunState:
    STATES = {"completed", "running", "failed", "skipped"}

    def __init__(self, path: Path):
        self.path = path
        try:
            self.data = json.loads(path.read_text(encoding="utf-8"))
            if self.data.get("schema_version") != 1 or not isinstance(self.data.get("experiments"), dict):
                raise ValueError("unrecognized state schema")
        except (OSError, ValueError, json.JSONDecodeError):
            self.data = {"schema_version": 1, "created_at": now(), "updated_at": now(), "experiments": {}}
            self.save()
        # A process left in "running" did not record a successful terminal state.
        # Convert it to failed so the next invocation visibly resumes/retries it.
        for key, item in self.data["experiments"].items():
            if item.get("status") == "running":
                item.update({"status": "failed", "error": "Interrupted before completion; eligible for resume.", "updated_at": now()})
        self.save()

    def save(self) -> None:
        self.data["updated_at"] = now()
        atomic_json(self.path, self.data)

    def set(self, key: str, status: str, **details: Any) -> None:
        if status not in self.STATES:
            raise ValueError(f"Invalid experiment status: {status}")
        entry = self.data["experiments"].setdefault(key, {})
        if status in {"running", "completed", "skipped"}:
            entry.pop("error", None)
        entry.update(details)
        entry.update({"status": status, "updated_at": now()})
        if status == "running":
            entry["started_at"] = now()
            entry.pop("finished_at", None)
        if status in {"completed", "failed", "skipped"}:
            entry["finished_at"] = now()
        self.save()


def fingerprint(config: dict[str, Any], split: dict[str, Any], model: str, seed: int, variant: str) -> str:
    payload = {"config": config, "split": split, "model": model, "seed": seed, "variant": variant,
               "feature_pipeline": "causal_backward_difference_v1"}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def dataset_fingerprint(bundle: Any) -> str:
    digest = hashlib.sha256()
    for tensor in (bundle.test.inputs, bundle.test.target_beams, bundle.test.channel_indices):
        arr = tensor.detach().cpu().contiguous().numpy()
        digest.update(arr.tobytes())
    return digest.hexdigest()


def assert_split_integrity(meta: dict[str, Any]) -> None:
    ids = meta.get("row_group_ids", {})
    groups = [set(ids.get(k, [])) for k in ("train", "validation", "test")]
    if any(not g for g in groups):
        raise AssertionError("Missing receiver-row group IDs in split metadata")
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise AssertionError("Receiver rows overlap across partitions")
    if meta.get("split_unit") != "receiver_row":
        raise AssertionError("Expected group split by complete receiver row")
    if meta.get("window_counts", {}).get("test", 0) <= 0:
        raise AssertionError("Empty canonical test partition")


def validate_bundle(bundle: Any, cfg: dict[str, Any]) -> None:
    """Cheap fail-fast checks run before allocating GPU work or training."""
    assert_split_integrity(bundle.split_metadata or {})
    if bundle.codebook.shape != (cfg["N_ant"], cfg["num_beams"]):
        raise AssertionError(f"Unexpected codebook shape {bundle.codebook.shape}")
    if bundle.channels.ndim != 2 or bundle.channels.shape[1] != cfg["N_ant"]:
        raise AssertionError(f"Unexpected channel matrix shape {bundle.channels.shape}")
    for name, ds in (("train", bundle.train), ("validation", bundle.val), ("test", bundle.test)):
        if ds.inputs.ndim != 3 or ds.inputs.shape[1:] != (cfg["T"], 4):
            raise AssertionError(f"{name} inputs have unexpected shape {tuple(ds.inputs.shape)}")
        if ds.target_beams.shape != (len(ds), cfg["N"]) or ds.channel_indices.shape != (len(ds), cfg["N"]):
            raise AssertionError(f"{name} targets/channel indices have inconsistent shape")
        if int(ds.channel_indices.min()) < 0 or int(ds.channel_indices.max()) >= len(bundle.channels):
            raise AssertionError(f"{name} has out-of-range channel indices")
        if int(ds.target_beams.min()) < 0 or int(ds.target_beams.max()) >= cfg["num_beams"]:
            raise AssertionError(f"{name} has invalid beam labels")
        if not torch.isfinite(ds.inputs).all() or not torch.isfinite(ds.target_positions).all():
            raise AssertionError(f"{name} contains non-finite tensors")
    channel_sets = [set(ds.channel_indices.numpy().reshape(-1).tolist())
                    for ds in (bundle.train, bundle.val, bundle.test)]
    if any(channel_sets[i] & channel_sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise AssertionError("Channel indices overlap across train/validation/test partitions")
    train_mean = bundle.train.inputs.mean(dim=(0, 1)).numpy()
    train_std = bundle.train.inputs.std(dim=(0, 1), unbiased=False).numpy()
    # Float32 conversion and large-magnitude source coordinates leave small
    # aggregate residuals; these tolerances detect split/normalization errors.
    if np.max(np.abs(train_mean)) > 1e-2 or np.any(np.abs(train_std[train_std > 1e-6] - 1.) > 2e-3):
        raise AssertionError("Training feature normalization is not consistent with train-only standardization")
    test_idx = np.unique(bundle.test.channel_indices.numpy())
    labels = compute_beam_indices(bundle.channels[test_idx], bundle.codebook)
    observed = bundle.test.target_beams.numpy()
    position = {int(channel): int(label) for channel, label in zip(test_idx, labels)}
    expected = np.vectorize(position.__getitem__)(bundle.test.channel_indices.numpy())
    if not np.array_equal(expected, observed):
        raise AssertionError("Test beam labels do not match canonical exhaustive beam assignment")


def build_model(name: str, cfg: dict[str, Any], input_dim: int | None = None) -> torch.nn.Module:
    d = input_dim or cfg.get("input_dim", 4)
    common = {"horizon": cfg["N"], "num_beams": cfg["num_beams"]}
    if name == "transformer":
        return TrajectoryTransformer(input_dim=d, d_model=cfg["d_model"], nhead=cfg["nhead"],
                                     num_layers=cfg["num_layers"], dim_feedforward=cfg["dim_feedforward"],
                                     dropout=cfg.get("dropout", .05), **common)
    if name == "lstm":
        return TrajectoryLSTM(input_dim=d, hidden_size=cfg["hidden_size"], **common)
    if name == "gru":
        return TrajectoryGRU(input_dim=d, hidden_size=cfg["hidden_size"], **common)
    raise ValueError(name)


class InputView(Dataset):
    def __init__(self, base: Dataset, history: int | None = None, features: tuple[int, ...] = (0, 1, 2, 3),
                 noise_std_units: float = 0., feature_std: np.ndarray | None = None):
        self.base, self.history, self.features = base, history, features
        self.noise_std_units = noise_std_units
        self.feature_std = np.asarray(feature_std if feature_std is not None else [1., 1., 1., 1.], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        item = self.base[i]
        x = item["input"]
        if self.history is not None:
            x = x[-self.history:]
        x = x[:, self.features].clone()
        if self.noise_std_units:
            # Independent Gaussian perturbations to x/y and causal first
            # differences. Position noise is in coordinate units; difference
            # noise is in coordinate units per receiver-index step.
            full_sigma = torch.as_tensor(self.noise_std_units / np.maximum(self.feature_std, 1e-8), dtype=x.dtype)
            sigma = full_sigma[list(self.features)]
            x = x + torch.randn_like(x) * sigma
        item = dict(item)
        item["input"] = x
        return item


def batch_loss(model: torch.nn.Module, loader: DataLoader, device: torch.device, train: bool,
               optimizer: torch.optim.Optimizer | None = None, scaler: Any = None,
               grad_clip: float = 1.) -> float:
    model.train(train)
    total, batches = 0., 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch in loader:
            x = batch["input"].to(device)
            pos = batch["target_pos"].to(device)
            beams = batch["target_beam"].to(device)
            if train:
                optimizer.zero_grad(set_to_none=True)
            if device.type == "cuda":
                with torch.autocast(device_type="cuda"):
                    p, logits = model(x)
                    loss, _ = combined_loss(p, pos, logits, beams)
            else:
                p, logits = model(x)
                loss, _ = combined_loss(p, pos, logits, beams)
            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
            total += float(loss.detach().cpu())
            batches += 1
    return total / max(batches, 1)


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits, truth, cidx = [], [], []
    for batch in loader:
        x = batch["input"].to(device)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda"):
                _, out = model(x)
        else:
            _, out = model(x)
        logits.append(out.float().cpu().numpy())
        truth.append(batch["target_beam"].numpy())
        cidx.append(batch["channel_idx"].numpy())
    return np.concatenate(logits), np.concatenate(truth), np.concatenate(cidx)


def score_predictions(logits: np.ndarray, truth: np.ndarray, cidx: np.ndarray,
                      channels: np.ndarray, codebook: np.ndarray, snr_linear: float) -> dict[str, float]:
    order = np.argsort(-logits, axis=-1)
    flat_truth = truth.reshape(-1)
    flat_idx = cidx.reshape(-1)
    pred = order[..., 0].reshape(-1)
    top3 = np.any(order[..., :3] == truth[..., None], axis=-1).mean()
    raw_distance = np.abs(pred - flat_truth)
    circular_distance = np.minimum(raw_distance, logits.shape[-1] - raw_distance)
    h = channels[flat_idx]
    top1 = float((pred == flat_truth).mean())
    se = compute_spectral_efficiency(h, codebook, pred, snr_linear)
    return {"top1": top1, "top3": float(top3), "misalignment": 1. - top1, "se": se,
            "mean_circular_beam_index_error": float(circular_distance.mean()),
            "median_circular_beam_index_error": float(np.median(circular_distance))}


def oracle(channels: np.ndarray, codebook: np.ndarray, cidx: np.ndarray, snr: float) -> tuple[np.ndarray, float]:
    h = channels[cidx.reshape(-1)]
    powers = np.abs(np.conj(h) @ codebook) ** 2
    beams = powers.argmax(axis=1)
    se = compute_spectral_efficiency(h, codebook, beams, snr)
    return beams.reshape(cidx.shape), se


def validate_checkpoint(path: Path, fp: str, model: torch.nn.Module, device: torch.device) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        state = torch.load(path, map_location=device, weights_only=False)
        if state.get("fingerprint") != fp:
            print(f"  Stale checkpoint {path}: experiment fingerprint changed; recreating it.")
            path.unlink(missing_ok=True)
            return None
        model.load_state_dict(state["best_state"])
        return state
    except Exception as exc:
        print(f"  Invalid checkpoint {path}: {exc}; recreating it.")
        path.unlink(missing_ok=True)
        return None


def train_resumable(name: str, seed: int, cfg: dict[str, Any], train_ds: Dataset, val_ds: Dataset,
                    device: torch.device, state: RunState, variant: str = "main",
                    input_dim: int = 4, epochs: int | None = None) -> tuple[torch.nn.Module, dict[str, Any]]:
    key = f"train/{variant}/{name}/seed_{seed}"
    run_cfg = dict(cfg)
    run_cfg["epochs"] = epochs or cfg["epochs"]
    fp = fingerprint(run_cfg, cfg["split_metadata"], name, seed, variant)
    folder = OUT / "seeds" / variant / name / f"seed_{seed}"
    ckpt_path, hist_path, done_path = folder / "checkpoint.pt", folder / "training_history.csv", folder / "evaluation.json"
    model = build_model(name, run_cfg, input_dim).to(device)
    saved = validate_checkpoint(ckpt_path, fp, model, device)
    if done_path.exists() and saved and saved.get("finished"):
        try:
            evaluation = json.loads(done_path.read_text(encoding="utf-8"))
            if evaluation.get("fingerprint") == fp and {"top1", "top3", "se"}.issubset(evaluation):
                state.set(key, "completed", artifact=str(done_path), reused=True)
                return model, evaluation
        except Exception:
            done_path.unlink(missing_ok=True)

    state.set(key, "running", checkpoint=str(ckpt_path), fingerprint=fp)
    train_loader = create_dataloader(train_ds, cfg["batch_size"], shuffle=True)
    val_loader = create_dataloader(val_ds, cfg["batch_size"], shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=run_cfg["epochs"])
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None
    history: list[dict[str, float]] = []
    best_state = None
    best_val = float("inf")
    start_epoch = 1
    patience_count = 0
    if saved:
        if saved.get("finished"):
            best_state = saved.get("best_state")
            best_val = saved.get("best_val", best_val)
            start_epoch = run_cfg["epochs"] + 1
        else:
            start_epoch = int(saved.get("epoch", 0)) + 1
            best_val = float(saved.get("best_val", best_val))
            best_state = saved.get("best_state")
            patience_count = int(saved.get("patience_count", 0))
            try:
                model.load_state_dict(saved["latest_state"])
                optimizer.load_state_dict(saved["optimizer_state"])
                scheduler.load_state_dict(saved["scheduler_state"])
                if scaler is not None and saved.get("scaler_state"):
                    scaler.load_state_dict(saved["scaler_state"])
            except Exception as exc:
                print(f"  Incomplete resume state invalid ({exc}); restarting this run.")
                ckpt_path.unlink(missing_ok=True)
                start_epoch, best_val, best_state, patience_count = 1, float("inf"), None, 0
        if hist_path.exists():
            try:
                history = pd.read_csv(hist_path).to_dict("records")
            except Exception:
                history = []
    if start_epoch > run_cfg["epochs"]:
        model.load_state_dict(best_state)
        done_meta = {"fingerprint": fp, "best_val": best_val,
                     "training_seconds": float(saved.get("training_seconds", sum(r["epoch_seconds"] for r in history))),
                     "avg_epoch_seconds": float(np.mean([r["epoch_seconds"] for r in history])) if history else None,
                     "parameter_count": sum(p.numel() for p in model.parameters()),
                     "history_path": str(hist_path), "checkpoint_path": str(ckpt_path)}
        state.set(key, "completed", artifact=str(ckpt_path), reused=True)
        return model, done_meta

    started = time.perf_counter()
    for epoch in range(start_epoch, run_cfg["epochs"] + 1):
        t0 = time.perf_counter()
        train_loss = batch_loss(model, train_loader, device, True, optimizer, scaler, cfg.get("grad_clip", 1.))
        val_loss = batch_loss(model, val_loader, device, False)
        scheduler.step()
        record = {"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                  "epoch_seconds": time.perf_counter() - t0}
        history.append(record)
        atomic_csv(hist_path, pd.DataFrame(history))
        if val_loss < best_val:
            best_val, best_state, patience_count = val_loss, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            patience_count += 1
        state_payload = {
            "fingerprint": fp, "epoch": epoch, "best_val": best_val, "best_state": best_state,
            "latest_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict() if scaler else None,
            "patience_count": patience_count, "finished": False, "seed": seed, "variant": variant,
            "experiment_config": run_cfg, "split_metadata": cfg["split_metadata"],
            "environment": {"python": platform.python_version(), "torch": torch.__version__,
                            "numpy": np.__version__, "device": str(device)},
        }
        tmp = ckpt_path.with_name(ckpt_path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
        torch.save(state_payload, tmp)
        replace_with_retry(tmp, ckpt_path)
        print(f"[{variant}/{name}/seed={seed}] epoch {epoch}/{run_cfg['epochs']} train={train_loss:.4f} val={val_loss:.4f}")
        if patience_count >= cfg.get("patience", 15):
            break

    if best_state is None:
        raise RuntimeError(f"No valid best checkpoint was produced for {key}")
    model.load_state_dict(best_state)
    final_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    final_state.update({"best_state": best_state, "finished": True,
                        "training_seconds": float(sum(r["epoch_seconds"] for r in history)),
                        "best_val": best_val, "parameter_count": sum(p.numel() for p in model.parameters())})
    tmp = ckpt_path.with_name(ckpt_path.name + f".{os.getpid()}.{uuid.uuid4().hex}.tmp")
    torch.save(final_state, tmp)
    replace_with_retry(tmp, ckpt_path)
    done_meta = {"fingerprint": fp, "best_val": best_val,
                   "training_seconds": final_state["training_seconds"],
                   "avg_epoch_seconds": float(np.mean([r["epoch_seconds"] for r in history])) if history else None,
                   "parameter_count": final_state["parameter_count"], "history_path": str(hist_path),
                   "checkpoint_path": str(ckpt_path)}
    state.set(key, "completed", artifact=str(ckpt_path), reused=False)
    return model, done_meta


def eval_experiment(name: str, seed: int, model: torch.nn.Module, train_meta: dict[str, Any],
                    bundle: Any, cfg: dict[str, Any], device: torch.device,
                    state: RunState, variant: str = "main", test_ds: Dataset | None = None,
                    val_ds: Dataset | None = None) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    key = f"evaluate/{variant}/{name}/seed_{seed}"
    fp = train_meta["fingerprint"]
    folder = OUT / "seeds" / variant / name / f"seed_{seed}"
    out = folder / "evaluation.json"
    if out.exists():
        try:
            cached = json.loads(out.read_text(encoding="utf-8"))
            pred_path = folder / "predictions.npz"
            val_path = folder / "validation_predictions.npz"
            if cached.get("fingerprint") == fp and cached.get("evaluation_schema") == EVALUATION_SCHEMA and {"top1", "top3", "se"}.issubset(cached) and pred_path.exists() and val_path.exists():
                state.set(key, "completed", artifact=str(out), reused=True)
                with np.load(pred_path) as saved:
                    logits, truth, cidx = saved["logits"], saved["truth"], saved["channel_indices"]
                return cached, logits, truth, cidx
        except Exception:
            out.unlink(missing_ok=True)
    state.set(key, "running", fingerprint=fp)
    test_view = test_ds or bundle.test
    val_view = val_ds or bundle.val
    test_loader = create_dataloader(test_view, cfg["batch_size"], False)
    logits, truth, cidx = predict(model, test_loader, device)
    val_logits, val_truth, val_cidx = predict(model, create_dataloader(val_view, cfg["batch_size"], False), device)
    pred_path = folder / "predictions.npz"
    tmp_pred = pred_path.with_suffix(".npz.tmp")
    with open(tmp_pred, "wb") as stream:
        np.savez_compressed(stream, logits=logits, truth=truth, channel_indices=cidx)
    tmp_pred.replace(pred_path)
    val_path = folder / "validation_predictions.npz"
    tmp_val = val_path.with_suffix(".npz.tmp")
    with open(tmp_val, "wb") as stream:
        np.savez_compressed(stream, logits=val_logits, truth=val_truth, channel_indices=val_cidx)
    tmp_val.replace(val_path)
    snr = 10 ** (cfg.get("snr_db", 10.) / 10.)
    metrics = score_predictions(logits, truth, cidx, bundle.channels, bundle.codebook, snr)
    validation_metrics = score_predictions(val_logits, val_truth, val_cidx, bundle.channels, bundle.codebook, snr)
    metrics["validation_metrics"] = validation_metrics
    metrics.update({k: v for k, v in train_meta.items() if k != "fingerprint"})
    metrics.update({"fingerprint": fp, "evaluation_schema": EVALUATION_SCHEMA,
                    "seed": seed, "model": name, "variant": variant,
                    "windows": len(test_view), "horizons": truth.shape[1],
                    "beam_predictions": int(truth.size)})
    # Per-horizon metrics and ECE use exactly this test set.
    order = np.argsort(-logits, axis=-1)
    metrics["horizon_top1"] = [float((order[:, h, 0] == truth[:, h]).mean()) for h in range(truth.shape[1])]
    metrics["horizon_top3"] = [float(np.any(order[:, h, :3] == truth[:, h, None], axis=1).mean()) for h in range(truth.shape[1])]
    probs = torch.softmax(torch.from_numpy(logits.reshape(-1, logits.shape[-1])), dim=-1).numpy()
    true = truth.reshape(-1)
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    metrics["ece"] = expected_calibration_error(conf, pred == true)
    atomic_json(out, metrics)
    atomic_csv(folder / "horizon.csv", pd.DataFrame([{"step": h+1, "top1": a, "top3": b}
                                                        for h, (a,b) in enumerate(zip(metrics["horizon_top1"], metrics["horizon_top3"]))]))
    state.set(key, "completed", artifact=str(out), reused=False)
    return metrics, logits, truth, cidx


def expected_calibration_error(confidence: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    edges = np.linspace(0., 1., bins + 1)
    ece = 0.
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (confidence >= lo) & (confidence < hi if hi < 1 else confidence <= hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(confidence[mask].mean()) - float(correct[mask].mean()))
    return ece


def choose_threshold(val_logits: np.ndarray, val_truth: np.ndarray, target_accuracy: float = .95) -> tuple[float, dict[str, float]]:
    probs = torch.softmax(torch.from_numpy(val_logits.reshape(-1, val_logits.shape[-1])), dim=-1).numpy()
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    correct = pred == val_truth.reshape(-1)
    best = None
    for tau in np.unique(np.r_[0., conf, 1.]):
        accepted = conf >= tau
        if accepted.any():
            acc = float(correct[accepted].mean())
            if acc >= target_accuracy and (best is None or accepted.mean() > best[1]):
                best = (float(tau), float(accepted.mean()), acc)
    if best is None:
        return 1.000001, {"validation_accepted": 0., "validation_accepted_accuracy": 0.}
    return best[0], {"validation_accepted": best[1], "validation_accepted_accuracy": best[2]}


def evaluate_baselines(bundle: Any, cfg: dict[str, Any], state: RunState) -> tuple[float, pd.DataFrame]:
    key = "baselines/exhaustive"
    state.set(key, "running")
    snr = 10 ** (cfg.get("snr_db", 10.) / 10.)
    truth = bundle.test.target_beams.numpy()
    cidx = bundle.test.channel_indices.numpy()
    oracle_beams, oracle_se = oracle(bundle.channels, bundle.codebook, cidx, snr)
    if not np.array_equal(oracle_beams.reshape(-1), truth.reshape(-1)):
        raise AssertionError("Canonical labels disagree with exhaustive per-test beam search")
    recomputed = compute_spectral_efficiency(bundle.channels[cidx.reshape(-1)], bundle.codebook,
                                             oracle_beams.reshape(-1), snr)
    if not np.isclose(oracle_se, recomputed, rtol=0, atol=1e-10):
        raise AssertionError("Oracle and exhaustive SE differ")
    rows = [{"baseline": "exhaustive_search", "top1": 1., "top3": 1., "se": oracle_se,
             "windows": len(bundle.test), "horizons": truth.shape[1], "beam_predictions": truth.size}]
    frame = pd.DataFrame(rows)
    atomic_csv(OUT / "baselines" / "baseline_results.csv", frame)
    state.set(key, "completed", artifact=str(OUT / "baselines" / "baseline_results.csv"),
              note="Exhaustive scan enumerates all 32 beams for each canonical test target.")
    return oracle_se, frame


def topk_rows(name: str, logits: np.ndarray, truth: np.ndarray, cidx: np.ndarray, bundle: Any,
              snr: float, oracle_se: float) -> list[dict[str, Any]]:
    order = np.argsort(-logits, axis=-1)
    rows = []
    for k in (1, 3, 5):
        selected = order[..., :k]
        hit = np.any(selected == truth[..., None], axis=-1)
        if k == 3:
            top3 = float(hit.mean())
            if not np.isclose(top3, float(np.any(order[..., :3] == truth[..., None], axis=-1).mean()), rtol=0, atol=1e-12):
                raise AssertionError("Top-3 and restricted K=3 definitions disagree")
        flat_selected = selected.reshape(-1, k)
        h = bundle.channels[cidx.reshape(-1)]
        candidate_vectors = bundle.codebook[:, flat_selected].transpose(1, 2, 0)
        powers = np.abs(np.sum(np.conj(h)[:, None, :] * candidate_vectors, axis=2)) ** 2
        best = flat_selected[np.arange(len(flat_selected)), powers.argmax(axis=1)]
        se = compute_spectral_efficiency(h, bundle.codebook, best, snr)
        rows.append({"model": name, "k": k, "accuracy": float(hit.mean()), "se": se,
                     "average_beams_searched": k, "search_reduction": 1. - k / bundle.codebook.shape[1],
                     "windows": len(bundle.test), "horizons": truth.shape[1], "beam_predictions": truth.size,
                     "se_retention": se / oracle_se})
    return rows


def latency_profile(model: torch.nn.Module, device: torch.device, input_dim: int, history: int) -> dict[str, Any]:
    model.eval()
    sample = torch.zeros(1, history, input_dim, device=device)
    for _ in range(25):
        with torch.no_grad():
            model(sample)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times = []
    with torch.no_grad():
        for _ in range(200):
            start = time.perf_counter()
            model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append((time.perf_counter() - start) * 1000.)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    batch_input = torch.zeros(256, history, input_dim, device=device)
    for _ in range(5):
        with torch.no_grad():
            model(batch_input)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    batch_times = []
    with torch.no_grad():
        for _ in range(50):
            start = time.perf_counter()
            model(batch_input)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            batch_times.append((time.perf_counter() - start) * 1000.)
    count = sum(p.numel() for p in model.parameters())
    size = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    return {"single_sample_p50_ms": float(np.percentile(times, 50)), "single_sample_p95_ms": float(np.percentile(times, 95)),
            "single_sample_p99_ms": float(np.percentile(times, 99)), "parameter_count": count,
            "batch256_p50_ms": float(np.percentile(batch_times, 50)),
            "batch256_p95_ms": float(np.percentile(batch_times, 95)),
            "batch256_p99_ms": float(np.percentile(batch_times, 99)),
            "peak_cuda_memory_mb": torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else None,
            "model_size_mb": size, "device": str(device)}


def main() -> int:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    for dirname in ("main", "seeds", "baselines", "topk", "confidence", "feature_ablation",
                    "history_ablation", "noise_robustness", "spatial_holdout", "latency", "plots", "manifests"):
        (OUT / dirname).mkdir(parents=True, exist_ok=True)
    state = RunState(STATE_PATH)
    config_path = ROOT / "configs" / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg.update({"seed": 42, "dataset_version": "rowsplit_v3_causal",
                "cache_dir": "data/cache/rowsplit_v3_causal", "epochs": int(cfg.get("epochs", 100)),
                "patience": int(cfg.get("patience", 15))})
    cfg["split_metadata"] = {"split_unit": "receiver_row", "split_seed": 42,
                             "train_ratio": .6, "validation_ratio": .2}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state.set("dataset/prepare", "running", config=str(config_path), device=str(device))
    try:
        bundle = build_datasets(cfg, project_root=ROOT)
        assert_split_integrity(bundle.split_metadata or {})
        split_payload = bundle.split_metadata or {}
        split_payload["window_counts"] = {"train": len(bundle.train), "validation": len(bundle.val), "test": len(bundle.test)}
        test_id = dataset_fingerprint(bundle)
        split_payload["canonical_test_fingerprint"] = test_id
        cfg["split_metadata"] = split_payload
        state.set("dataset/prepare", "completed", test_fingerprint=test_id,
                  split=split_payload, test_windows=len(bundle.test), horizons=cfg["N"],
                  beam_predictions=len(bundle.test) * cfg["N"],
                  normalization="train partition statistics only",
                  feature_mean=np.asarray(bundle.feature_mean).tolist(),
                  feature_std=np.asarray(bundle.feature_std).tolist(),
                  windows_built_after_group_split=True,
                  future_targets_excluded_from_inputs=True)
        atomic_json(OUT / "manifests" / "experiment_config.json", cfg)
        atomic_json(OUT / "manifests" / "split_manifest.json", split_payload)
    except Exception as exc:
        state.set("dataset/prepare", "failed", error=repr(exc))
        raise

    # Fail-fast invariants before any GPU training starts.
    state.set("sanity/pretraining", "running")
    validate_bundle(bundle, cfg)
    if len(bundle.test) * cfg["N"] != int(bundle.test.target_beams.numel()):
        raise AssertionError("Canonical test count invariant failed")
    state.set("sanity/pretraining", "completed", checks=["disjoint receiver-row IDs", "train-only normalization",
              "finite tensors", "target dimensions and index ranges", "exhaustive beam labels", "canonical prediction count"])
    oracle_se, baseline = evaluate_baselines(bundle, cfg, state)
    print(f"Canonical test: {len(bundle.test)} windows x {cfg['N']} horizons = {len(bundle.test)*cfg['N']} predictions; exhaustive SE={oracle_se:.4f}")
    state.set("history_ablation/15", "skipped", reason="Canonical cache contains 10 historical samples. Building 15-step histories while preserving identical target indices requires a longer-history canonical cache.")
    state.set("history_ablation/20", "skipped", reason="Canonical cache contains 10 historical samples. Building 20-step histories while preserving identical target indices requires a longer-history canonical cache.")
    state.set("spatial_holdout", "skipped", reason="Canonical cache does not retain source row centroids or spatial region IDs; spatial holdout requires a separate validated extraction and split.")
    state.set("baselines/last_beam", "skipped", reason="Historical beam labels are absent from canonical model inputs/cache, so the last-beam baseline cannot be computed rigorously from current artifacts.")
    state.set("baselines/constant_velocity", "skipped", reason="The position-to-DFT beam mapping has not been validated for this channel/codebook convention; the earlier geometric baseline produced 0% Top-1 and is excluded pending calibration.")

    train_views = {s: bundle.train for s in ("main",)}
    val_views = {s: bundle.val for s in ("main",)}
    test_views = {s: bundle.test for s in ("main",)}
    main_records, horizon_records, topk_records, confidence_records, latency_records, reliability_records = [], [], [], [], [], []
    confidence_tradeoff_records = []
    snr = 10 ** (cfg.get("snr_db", 10.) / 10.)

    # Three architectures x five predeclared seeds.
    models_by_seed: dict[tuple[str, int], torch.nn.Module] = {}
    for model_name in MODELS:
        for seed in SEEDS:
            set_seed(seed)
            model, train_meta = train_resumable(model_name, seed, cfg, bundle.train, bundle.val, device, state)
            metrics, logits, truth, cidx = eval_experiment(model_name, seed, model, train_meta,
                                                           bundle, cfg, device, state)
            models_by_seed[(model_name, seed)] = model
            metrics["se_retention"] = metrics["se"] / oracle_se
            main_records.append(metrics)
            reliability_probs = torch.softmax(torch.from_numpy(logits.reshape(-1, logits.shape[-1])), dim=-1).numpy()
            reliability_conf = reliability_probs.max(axis=1)
            reliability_correct = reliability_probs.argmax(axis=1) == truth.reshape(-1)
            edges = np.linspace(0., 1., 11)
            for bin_idx, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
                mask = (reliability_conf >= lo) & (reliability_conf < hi if hi < 1 else reliability_conf <= hi)
                if mask.any():
                    reliability_records.append({"model": model_name, "seed": seed, "bin": bin_idx,
                        "confidence": float(reliability_conf[mask].mean()),
                        "accuracy": float(reliability_correct[mask].mean()), "count": int(mask.sum())})
            for step, (a, b) in enumerate(zip(metrics["horizon_top1"], metrics["horizon_top3"]), 1):
                horizon_records.append({"model": model_name, "seed": seed, "step": step, "top1": a, "top3": b})
            job_folder = OUT / "topk" / model_name / f"seed_{seed}"
            topk_artifact = job_folder / "result.json"
            try:
                cached_topk = json.loads(topk_artifact.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                cached_topk = {}
            if cached_topk.get("fingerprint") == train_meta["fingerprint"] and cached_topk.get("topk_schema") == TOPK_SCHEMA and len(cached_topk.get("rows", [])) == 3:
                topk_records.extend(cached_topk["rows"])
                state.set(f"topk/{model_name}/seed_{seed}", "completed", artifact=str(topk_artifact), reused=True)
            else:
                state.set(f"topk/{model_name}/seed_{seed}", "running", fingerprint=train_meta["fingerprint"])
                rows = topk_rows(model_name, logits, truth, cidx, bundle, snr, oracle_se)
                topk_records.extend(rows)
                atomic_json(topk_artifact, {"fingerprint": train_meta["fingerprint"], "topk_schema": TOPK_SCHEMA, "rows": rows})
                state.set(f"topk/{model_name}/seed_{seed}", "completed", artifact=str(topk_artifact), reused=False)
            current_topk = cached_topk.get("rows", []) if cached_topk.get("topk_schema") == TOPK_SCHEMA else rows
            if len(current_topk) != 3 or not np.isclose(current_topk[1]["accuracy"], metrics["top3"], rtol=0, atol=1e-12):
                raise AssertionError(f"Top-3 / restricted K=3 mismatch for {model_name}, seed {seed}")
            if not np.isclose(current_topk[0]["se"], metrics["se"], rtol=0, atol=1e-5):
                raise AssertionError(f"K=1 / ML Top-1 SE mismatch for {model_name}, seed {seed}")

            # Threshold is selected on validation only and frozen before test.
            confidence_artifact = OUT / "confidence" / model_name / f"seed_{seed}.json"
            try:
                cached_conf = json.loads(confidence_artifact.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                cached_conf = {}
            if cached_conf.get("fingerprint") == train_meta["fingerprint"]:
                confidence_records.append(cached_conf)
                state.set(f"confidence/{model_name}/seed_{seed}", "completed", artifact=str(confidence_artifact),
                          threshold_source="validation", reused=True)
            else:
                state.set(f"confidence/{model_name}/seed_{seed}", "running", fingerprint=train_meta["fingerprint"])
                val_path = OUT / "seeds" / "main" / model_name / f"seed_{seed}" / "validation_predictions.npz"
                if val_path.exists():
                    with np.load(val_path) as saved_val:
                        val_logits, val_truth = saved_val["logits"], saved_val["truth"]
                else:
                    val_logits, val_truth, _ = predict(model, create_dataloader(bundle.val, cfg["batch_size"], False), device)
                tau, val_diag = choose_threshold(val_logits, val_truth, float(cfg.get("confidence_target_accuracy", .95)))
                probs = torch.softmax(torch.from_numpy(logits.reshape(-1, logits.shape[-1])), dim=-1).numpy()
                conf, pred = probs.max(1), probs.argmax(1)
                true = truth.reshape(-1)
                accepted = conf >= tau
                oracle_beams, _ = oracle(bundle.channels, bundle.codebook, cidx, snr)
                hybrid_pred = np.where(accepted, pred, oracle_beams.reshape(-1))
                hybrid_acc = float((hybrid_pred == true).mean())
                chosen = np.where(accepted, pred, oracle_beams.reshape(-1))
                hybrid_se = compute_spectral_efficiency(bundle.channels[cidx.reshape(-1)], bundle.codebook, chosen, snr)
                searched = float(accepted.mean() * 1. + (~accepted).mean() * bundle.codebook.shape[1])
                conf_row = {"model": model_name, "seed": seed, "fingerprint": train_meta["fingerprint"], "threshold": tau,
                "validation_target_accepted_accuracy": cfg.get("confidence_target_accuracy", .95), **val_diag,
                "test_accepted_percentage": float(accepted.mean() * 100),
                "test_fallback_percentage": float((~accepted).mean() * 100),
                "test_accepted_accuracy": float((pred[accepted] == true[accepted]).mean()) if accepted.any() else float("nan"),
                "hybrid_accuracy_with_exhaustive_fallback": hybrid_acc, "hybrid_se": hybrid_se,
                "average_beams_searched": searched, "search_reduction": 1. - searched / bundle.codebook.shape[1],
                "fallback_definition": "exhaustive search on the same test channel"}
                confidence_records.append(conf_row)
                atomic_json(confidence_artifact, conf_row)
                state.set(f"confidence/{model_name}/seed_{seed}", "completed", artifact=str(confidence_artifact),
                          threshold_source="validation", reused=False)
            # Predeclared operating-point sweep. These fixed values are not
            # selected from test performance; the operating threshold above
            # remains selected using validation predictions only.
            test_probs = torch.softmax(torch.from_numpy(logits.reshape(-1, logits.shape[-1])), dim=-1).numpy()
            test_conf, test_pred = test_probs.max(axis=1), test_probs.argmax(axis=1)
            test_true = truth.reshape(-1)
            for fixed_tau in (.50, .60, .70, .80, .90, .95):
                sweep_key = f"confidence_tradeoff/{model_name}/seed_{seed}/tau_{fixed_tau:.2f}"
                state.set(sweep_key, "running", fingerprint=train_meta["fingerprint"], test_evaluated=True)
                accepted_mask = test_conf >= fixed_tau
                accept_fraction = float(accepted_mask.mean())
                fallback_mask = ~accepted_mask
                accepted_acc = float((test_pred[accepted_mask] == test_true[accepted_mask]).mean()) if accepted_mask.any() else float("nan")
                hybrid_acc = float(((test_pred[accepted_mask] == test_true[accepted_mask]).sum() + fallback_mask.sum()) / len(test_true))
                avg_beams = accept_fraction + float(fallback_mask.mean()) * bundle.codebook.shape[1]
                confidence_tradeoff_records.append({
                    "model": model_name, "seed": seed, "threshold": fixed_tau,
                    "accepted_percentage": accept_fraction * 100,
                    "fallback_percentage": float(fallback_mask.mean()) * 100,
                    "accepted_accuracy": accepted_acc,
                    "hybrid_accuracy_with_ideal_exhaustive_fallback": hybrid_acc,
                    "average_beams_searched": avg_beams,
                    "search_reduction": 1. - avg_beams / bundle.codebook.shape[1],
                    "fallback_assumption": "exhaustive search returns the exact oracle beam",
                })
                state.set(sweep_key, "completed", fingerprint=train_meta["fingerprint"])
            latency_artifact = OUT / "latency" / model_name / f"seed_{seed}.json"
            try:
                cached_latency = json.loads(latency_artifact.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                cached_latency = {}
            if cached_latency.get("fingerprint") == train_meta["fingerprint"]:
                latency_records.append(cached_latency)
                state.set(f"latency/{model_name}/seed_{seed}", "completed", artifact=str(latency_artifact), reused=True)
            else:
                state.set(f"latency/{model_name}/seed_{seed}", "running", fingerprint=train_meta["fingerprint"])
                latency = latency_profile(model, device, 4, cfg["T"])
                latency_row = {"model": model_name, "seed": seed, "fingerprint": train_meta["fingerprint"], **latency}
                latency_records.append(latency_row)
                atomic_json(latency_artifact, latency_row)
                state.set(f"latency/{model_name}/seed_{seed}", "completed", artifact=str(latency_artifact), reused=False)

    atomic_csv(OUT / "main" / "seed_results.csv", pd.DataFrame(main_records))
    atomic_csv(OUT / "main" / "horizon_results.csv", pd.DataFrame(horizon_records))
    horizon_frame = pd.DataFrame(horizon_records)
    horizon_agg = horizon_frame.groupby(["model", "step"])[["top1", "top3"]].agg(["mean", "std"]).reset_index()
    horizon_agg.columns = ["_".join(str(x) for x in col if x) if isinstance(col, tuple) else col for col in horizon_agg.columns]
    atomic_csv(OUT / "main" / "horizon_aggregate.csv", horizon_agg)
    atomic_csv(OUT / "topk" / "topk_results.csv", pd.DataFrame(topk_records))
    atomic_csv(OUT / "confidence" / "confidence_results.csv", pd.DataFrame(confidence_records))
    confidence_tradeoff_frame = pd.DataFrame(confidence_tradeoff_records)
    atomic_csv(OUT / "confidence" / "confidence_tradeoff_seed_results.csv", confidence_tradeoff_frame)
    confidence_tradeoff_agg = confidence_tradeoff_frame.groupby(["model", "threshold"]).agg(
        accepted_percentage_mean=("accepted_percentage", "mean"), accepted_percentage_std=("accepted_percentage", "std"),
        fallback_percentage_mean=("fallback_percentage", "mean"), fallback_percentage_std=("fallback_percentage", "std"),
        accepted_accuracy_mean=("accepted_accuracy", "mean"), accepted_accuracy_std=("accepted_accuracy", "std"),
        hybrid_accuracy_mean=("hybrid_accuracy_with_ideal_exhaustive_fallback", "mean"),
        hybrid_accuracy_std=("hybrid_accuracy_with_ideal_exhaustive_fallback", "std"),
        average_beams_mean=("average_beams_searched", "mean"), average_beams_std=("average_beams_searched", "std"),
        search_reduction_mean=("search_reduction", "mean"), search_reduction_std=("search_reduction", "std"),
    ).reset_index()
    atomic_csv(OUT / "confidence" / "confidence_tradeoff_aggregate.csv", confidence_tradeoff_agg)
    atomic_csv(OUT / "latency" / "latency_results.csv", pd.DataFrame(latency_records))
    reliability_frame = pd.DataFrame(reliability_records)
    atomic_csv(OUT / "main" / "reliability_diagram.csv", reliability_frame)

    # Three-seed feature and history ablations. Full-feature T=10 reuses the
    # main GRU run for each seed; T=5 and feature subsets are independently fit.
    ablation_records = []
    for variant, features, history in (
        ("features/xy", (0, 1), 10),
        ("features/vxy", (2, 3), 10),
        ("features/xy_vxy", (0, 1, 2, 3), 10),
        ("history/5", (0, 1, 2, 3), 5),
        ("history/10", (0, 1, 2, 3), 10),
    ):
        variant_key = variant.replace("/", "_")
        for seed in [42, 123, 456]:
            if variant in {"features/xy_vxy", "history/10"}:
                result = next(r for r in main_records if r["model"] == "gru" and r["seed"] == seed).copy()
                state.set(f"ablation/{variant_key}/seed_{seed}", "completed", reused=True,
                          source=f"main/gru/seed_{seed}")
            else:
                tr = InputView(bundle.train, history, features, feature_std=bundle.feature_std)
                va = InputView(bundle.val, history, features, feature_std=bundle.feature_std)
                te = InputView(bundle.test, history, features, feature_std=bundle.feature_std)
                subcfg = dict(cfg)
                model, tmeta = train_resumable("gru", seed, subcfg, tr, va, device, state,
                                              variant=variant_key, input_dim=len(features),
                                              epochs=int(cfg.get("ablation_epochs", cfg["epochs"])))
                result, _, _, _ = eval_experiment("gru", seed, model, tmeta, bundle, subcfg, device, state,
                                                  variant=variant_key, test_ds=te, val_ds=va)
            result.update({"ablation": variant, "history_length": history, "features": list(features),
                           "seed": seed, "model": "gru"})
            result_path = OUT / ("feature_ablation" if variant.startswith("features") else "history_ablation") / variant_key / f"seed_{seed}.json"
            atomic_json(result_path, result)
            ablation_records.append(result)
            state.set(f"ablation/{variant_key}/seed_{seed}", "completed", artifact=str(result_path))
    atomic_csv(OUT / "feature_ablation" / "feature_ablation_results.csv",
               pd.DataFrame([r for r in ablation_records if r["ablation"].startswith("features")]))
    atomic_csv(OUT / "history_ablation" / "history_ablation_results.csv",
               pd.DataFrame([r for r in ablation_records if r["ablation"].startswith("history")]))

    # Robustness adds independent Gaussian perturbations to all input features.
    robustness_rows = []
    for model_name in MODELS:
        for seed in SEEDS:
            model = models_by_seed[(model_name, seed)]
            for sigma_units in (0., .1, .5, 1.):
                noise_key = f"noise_robustness/{model_name}/seed_{seed}/sigma_{sigma_units:g}_coordinate_units"
                noise_artifact = OUT / "noise_robustness" / model_name / f"seed_{seed}" / f"sigma_{sigma_units:g}_coordinate_units.json"
                try:
                    cached_noise = json.loads(noise_artifact.read_text(encoding="utf-8"))
                    if cached_noise.get("test_fingerprint") == test_id and cached_noise.get("noise_schema") == 2:
                        robustness_rows.append(cached_noise)
                        state.set(noise_key, "completed", artifact=str(noise_artifact), reused=True)
                        continue
                except (OSError, ValueError, json.JSONDecodeError):
                    noise_artifact.unlink(missing_ok=True)
                state.set(noise_key, "running", test_fingerprint=test_id)
                set_seed(seed + int(sigma_units * 1000) + (0 if model_name == "transformer" else 10000 if model_name == "lstm" else 20000))
                view = InputView(bundle.test, features=(0,1,2,3), noise_std_units=sigma_units, feature_std=bundle.feature_std)
                logits, truth, cidx = predict(model, create_dataloader(view, cfg["batch_size"], False), device)
                metrics = score_predictions(logits, truth, cidx, bundle.channels, bundle.codebook, snr)
                noise_row = {"model": model_name, "seed": seed, "noise_std_coordinate_units": sigma_units,
                                        "noise_schema": 2,
                                        "noise_model": "independent zero-mean Gaussian per timestep and input feature; added to normalized x,y and causal position differences, scaled from raw feature standard deviation; labels unchanged",
                                        "test_fingerprint": test_id, **metrics}
                robustness_rows.append(noise_row)
                atomic_json(noise_artifact, noise_row)
                state.set(noise_key, "completed", artifact=str(noise_artifact), reused=False)
    atomic_csv(OUT / "noise_robustness" / "noise_results.csv", pd.DataFrame(robustness_rows))

    seeds_frame = pd.DataFrame(main_records)
    numeric = ["top1", "top3", "misalignment", "se", "se_retention", "mean_circular_beam_index_error",
               "median_circular_beam_index_error", "parameter_count", "training_seconds"]
    agg_rows = []
    for model_name in MODELS:
        group = seeds_frame[seeds_frame.model == model_name]
        row = {"model": model_name, "n_seeds": len(group)}
        for metric in numeric:
            values = pd.to_numeric(group[metric], errors="coerce").dropna().to_numpy()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else None
            row[f"{metric}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.
        agg_rows.append(row)
    agg = pd.DataFrame(agg_rows)
    atomic_csv(OUT / "main" / "aggregate_results.csv", agg)
    atomic_csv(OUT / "main" / "main_results.csv", seeds_frame)

    # Plots are regenerated cheaply from validated CSV outputs.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plots = OUT / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in MODELS:
        g = pd.DataFrame(horizon_records)
        g = g[g.model == name].groupby("step").top1.agg(["mean", "std"])
        ax.plot(g.index, 100*g["mean"], marker="o", label=name.upper())
        ax.fill_between(g.index, 100*(g["mean"]-g["std"]), 100*(g["mean"]+g["std"]), alpha=.15)
    ax.set(xlabel="Future prediction step", ylabel="Top-1 accuracy (%)", title="Row-disjoint test accuracy by horizon")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(plots / "horizon_accuracy.png", dpi=300); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    for name in MODELS:
        rel = reliability_frame[reliability_frame.model == name].groupby("bin")[["confidence", "accuracy"]].mean()
        ax.plot(rel.confidence, rel.accuracy, marker="o", label=name.upper())
    ax.set(xlabel="Mean confidence", ylabel="Observed accuracy", title="Test-set reliability diagram")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout(); fig.savefig(plots / "reliability_diagram.png", dpi=300); plt.close(fig)

    topk_frame = pd.DataFrame(topk_records)
    topk_summary = topk_frame.groupby(["model", "k"])[["accuracy", "se", "search_reduction", "se_retention"]].agg(["mean", "std"]).reset_index()
    topk_summary.columns = ["_".join(str(x) for x in col if x) if isinstance(col, tuple) else col for col in topk_summary.columns]
    conf_frame = pd.DataFrame(confidence_records)
    conf_cols = ["threshold", "test_accepted_percentage", "test_fallback_percentage",
                 "test_accepted_accuracy", "hybrid_accuracy_with_exhaustive_fallback", "hybrid_se",
                 "average_beams_searched", "search_reduction"]
    conf_summary = conf_frame.groupby("model")[conf_cols].mean().reset_index()
    noise_summary = pd.DataFrame(robustness_rows).groupby(["model", "noise_std_coordinate_units"])[["top1", "top3", "se"]].agg(["mean", "std"]).reset_index()
    noise_summary.columns = ["_".join(str(x) for x in col if x) if isinstance(col, tuple) else col for col in noise_summary.columns]
    latency_frame = pd.DataFrame(latency_records)
    latency_summary = latency_frame.groupby("model")[["single_sample_p50_ms", "single_sample_p95_ms", "single_sample_p99_ms",
                                                        "batch256_p50_ms", "parameter_count", "model_size_mb"]].mean().reset_index()
    ablation_rows = [{"experiment": r.get("ablation"), "seed": r.get("seed"),
                      "history_length": r.get("history_length"), "features": r.get("features"),
                      "top1": r.get("top1"), "top3": r.get("top3"), "se": r.get("se")}
                     for r in ablation_records]
    ablation_summary = pd.DataFrame(ablation_rows)
    status_counts = {}
    for entry in state.data["experiments"].values():
        status_counts[entry.get("status", "unknown")] = status_counts.get(entry.get("status", "unknown"), 0) + 1
    status_summary = ", ".join(f"{name}: {count}" for name, count in sorted(status_counts.items()))

    report = ["# Final Experiment Report", "", "## Dataset and split", "",
              f"Scenario: {cfg.get('scenario')}; transmitter set: {cfg.get('tx_set_name')}; antennas/beams: {cfg['N_ant']}/{cfg['num_beams']}.",
              f"History/horizon: {cfg['T']}/{cfg['N']}; split by complete receiver rows; split seed 42.",
              f"Windows: train {len(bundle.train)}, validation {len(bundle.val)}, test {len(bundle.test)}; test beam predictions {len(bundle.test)*cfg['N']}.",
              "Leakage checks: split row IDs are disjoint; dataset builder splits rows before windows; normalization statistics come from training inputs only.",
              "", "## Main results", "", "```text", agg.to_string(index=False), "```", "",
              "## Per-horizon accuracy", "", "```text", horizon_agg.to_string(index=False), "```", "",
              "## Exhaustive baseline", "", "```text", baseline.to_string(index=False), "```", "",
              "## Top-K, confidence, robustness, and latency outputs", "",
              "Top-K mean and standard deviation across seeds:", "", "```text", topk_summary.to_string(index=False), "```", "",
              "Validation-selected confidence gate averaged across seeds:", "", "```text", conf_summary.to_string(index=False), "```", "",
              "Input-noise robustness mean and standard deviation:", "", "```text", noise_summary.to_string(index=False), "```", "",
              "Latency and model size averaged across seeds:", "", "```text", latency_summary.to_string(index=False), "```", "",
              "Each row uses the canonical test fingerprint recorded in `manifests/split_manifest.json`. Confidence thresholds are selected on validation data; the hybrid's fallback is exhaustive search.",
              "", "## Calibration", "", "Test-set expected calibration error is included in `main/main_results.csv`; the reliability diagram is in `plots/reliability_diagram.png`.",
              "Circular beam-index distance is also reported. Physical angular error is omitted because this setup does not establish a validated mapping from the DFT beam index to azimuth angle.",
              "", "## Ablations", "", "```text", ablation_summary.to_string(index=False), "```", "",
              "The 15- and 20-step history jobs are explicitly skipped because the versioned canonical windows store only 10 history samples.",
              "", "## Status and limitations", "",
              "The master ledger records every experiment as completed, running, failed, or skipped. Spatial holdout is skipped because the current canonical cache does not retain spatial region IDs. Last-beam and constant-velocity baselines are skipped because the canonical artifacts lack historical beam labels and the geometric-to-codebook mapping has not been validated. Confidence thresholds are selected on validation data; exhaustive fallback is labeled separately.",
              f"Run-state totals at report generation: {status_summary}.",
              "", "## Reproducibility", "", f"Seeds: {', '.join(map(str, SEEDS))}.",
              f"Command: `python run_full_experiment.py` from `{ROOT}`.",
              f"Python: {platform.python_version()}; PyTorch: {torch.__version__}; device: {device}.",
              "Artifacts are written under `results/rowsplit_v3_final/`; checkpoints are saved after each epoch and resume on restart."]
    (OUT / "FINAL_EXPERIMENT_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    state.set("aggregation/report", "completed", artifact=str(OUT / "FINAL_EXPERIMENT_REPORT.md"))
    print(f"Experiment artifacts: {OUT}")
    print(agg.to_string(index=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BaseException:
        try:
            failed_state = RunState(STATE_PATH)
            for key, entry in list(failed_state.data["experiments"].items()):
                if entry.get("status") == "running":
                    failed_state.set(key, "failed", error="Master process exited before this experiment completed.")
        except Exception:
            pass
        raise
