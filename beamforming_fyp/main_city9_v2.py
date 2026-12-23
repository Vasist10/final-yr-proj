"""
main_city9_v2.py — City9 v2: validated preprocessing + matched O1_28 architecture

Differences from main_city9.py:
  - Uses config_city9_v2.yaml (d_model=128, matched O1_28 Transformer, batch=256).
  - Calls build_datasets(return_meta=True, validate=True) to trigger Phase 1
    target-position normalisation checks inside _finalize_splits.
  - Runs a full validation suite before training:
      1. Source-to-feature identity  (all splits, all timesteps)
      2. History/future index alignment  (all splits, all windows)
      3. Global-user split disjointness
      4. Beam-label consistency  (all splits, all 5 horizons; zero mismatches required)
      5. Post-filter feature statistics  (reported, not asserted)
  - Filters zero-norm target windows from train and val only; test is unchanged.
  - Saves to checkpoints_city9_v2/ and results_city9_v2/.

Run from d:\\vid-to-audio:
    $env:PYTHONIOENCODING="utf-8"
    python beamforming_fyp/main_city9_v2.py
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset_gen import (
    TrajectoryDataset,
    TrajectoryDatasetBundle,
    _compute_velocities,          # canonical implementation — do not duplicate
    build_datasets,
)
from models.gru_model import TrajectoryGRU
from models.lstm_model import TrajectoryLSTM
from models.transformer_model import TrajectoryTransformer
from training.train import create_dataloader, set_seed, train_model
from baselines.reactive import reactive_beamforming


# ─── Safety guard ─────────────────────────────────────────────────────────────
_FORBIDDEN_DIRS = {
    "checkpoints", "checkpoints2", "checkpoints3",
    "checkpoints_city9",          # original city9 — must NOT be overwritten
    "results", "results2", "results3",
    "results_city9",              # original city9 results
    "data/cache_city9",           # original city9 cache
}

def _guard_dirs(config: dict) -> None:
    for key in ("checkpoint_dir", "results_dir", "cache_dir"):
        val = Path(config[key])
        assert val.name not in _FORBIDDEN_DIRS and str(val) not in _FORBIDDEN_DIRS, (
            f"SAFETY: config['{key}'] = '{val}' would overwrite a protected directory."
        )


# ─── Config ───────────────────────────────────────────────────────────────────

def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_paths(config: dict) -> dict:
    """Expand relative paths in config relative to PROJECT_ROOT."""
    for key in ("checkpoint_dir", "results_dir", "cache_dir"):
        config[key] = str(PROJECT_ROOT / config[key])
    return config


# ─── Model factory ────────────────────────────────────────────────────────────

def build_model(name: str, config: dict) -> torch.nn.Module:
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
    raise ValueError(f"Unknown model: {name!r}")


# ─── Zero-norm filter ─────────────────────────────────────────────────────────

def filter_zero_norm(
    bundle: TrajectoryDatasetBundle,
) -> TrajectoryDatasetBundle:
    """Remove windows whose ALL 5 future target channels are zero-norm from
    train and val.  Test is left completely unchanged.

    Returns a new TrajectoryDatasetBundle with the same .channels, .codebook,
    .bs_xy, .pos_mean, .pos_std, .feature_mean, .feature_std, .split_metadata
    but with filtered train and val TrajectoryDataset objects.
    """
    channels = bundle.channels
    all_norms = np.linalg.norm(channels, axis=1)

    def _mask(ds: TrajectoryDataset) -> np.ndarray:
        ci = ds.channel_indices.numpy()          # (N, 5)
        return np.all(all_norms[ci] > 1e-10, axis=1)

    mask_tr = _mask(bundle.train)
    mask_va = _mask(bundle.val)

    def _apply(ds: TrajectoryDataset, mask: np.ndarray) -> TrajectoryDataset:
        idx = torch.from_numpy(np.where(mask)[0])
        return TrajectoryDataset(
            inputs          = ds.inputs[idx].numpy(),
            target_positions= ds.target_positions[idx].numpy(),
            target_beams    = ds.target_beams[idx].numpy(),
            channel_indices = ds.channel_indices[idx].numpy(),
        )

    print(f"  Zero-norm filter:")
    for name, ds, mask in [("train", bundle.train, mask_tr),
                             ("val",   bundle.val,   mask_va)]:
        n_zero = int((~mask).sum())
        print(f"    {name}: {len(ds)} → {int(mask.sum())} "
              f"({n_zero} zero-norm windows removed)")

    n_test_zero = int(np.any(all_norms[bundle.test.channel_indices.numpy()] < 1e-10,
                             axis=1).sum())
    print(f"    test:  {len(bundle.test)} unchanged "
          f"({n_test_zero} windows have ≥1 zero-norm target — excluded from SE/outage at eval time)")

    return TrajectoryDatasetBundle(
        train          = _apply(bundle.train, mask_tr),
        val            = _apply(bundle.val,   mask_va),
        test           = bundle.test,            # unchanged
        codebook       = bundle.codebook,
        channels       = bundle.channels,
        bs_xy          = bundle.bs_xy,
        pos_mean       = bundle.pos_mean,
        pos_std        = bundle.pos_std,
        feature_mean   = bundle.feature_mean,
        feature_std    = bundle.feature_std,
        split_metadata = bundle.split_metadata,
    )


# ─── Validation functions ──────────────────────────────────────────────────────

def validate_beam_labels(bundle: TrajectoryDatasetBundle) -> None:
    """Zero mismatches between stored target_beams and physical argmax of gains.

    Uses the exact same multiplication as compute_beam_indices in utils/codebook.py:
        powers = np.abs(np.conj(channels) @ codebook) ** 2
    Checks all 3 splits × 5 horizons.  Raises AssertionError on any mismatch.
    """
    channels = bundle.channels
    codebook = bundle.codebook
    norms    = np.linalg.norm(channels, axis=1)
    splits   = {"train": bundle.train, "val": bundle.val, "test": bundle.test}
    any_fail = False
    for sp, ds in splits.items():
        ci = ds.channel_indices.numpy()   # (N, 5)
        tb = ds.target_beams.numpy()      # (N, 5)
        for h in range(5):
            ci_h   = ci[:, h]
            tb_h   = tb[:, h]
            valid  = norms[ci_h] > 1e-10
            n_val  = int(valid.sum())
            if n_val == 0:
                print(f"  beam_labels {sp} h={h+1}: no valid channels — skip")
                continue
            hv = channels[ci_h[valid]].astype(np.complex64)
            hv = hv / np.maximum(np.linalg.norm(hv, axis=1, keepdims=True), 1e-12)
            powers  = np.abs(np.conj(hv) @ codebook) ** 2
            argmax  = powers.argmax(axis=1)
            stored  = tb_h[valid]
            mismatch = int((argmax != stored).sum())
            if mismatch > 0:
                print(f"  FAIL beam_labels {sp} h={h+1}: "
                      f"{mismatch}/{n_val} mismatches  "
                      f"(agree={100*(argmax==stored).mean():.2f}%)")
                any_fail = True
            else:
                print(f"  beam_labels {sp} h={h+1}: PASSED "
                      f"({n_val} valid, 0 mismatches)")
    assert not any_fail, (
        "Beam-label validation failed — stored target_beams do not match "
        "physical argmax(gains) for valid channels. "
        "Delete the cache and rebuild before training."
    )


def validate_history_indices(
    bundle: TrajectoryDatasetBundle,
    all_meta: dict,
    all_row_groups: dict,
) -> None:
    """Check every window's source-row membership and history/future disjointness.

    For each split:
      - fut_actual  = row_idxs[start_off + T : start_off + T + N]  must equal ci[w]
      - hist_actual = row_idxs[start_off     : start_off + T]
      - hist ∩ fut  must be empty
      - Both must be subsets of the source row

    Also checks global user disjointness across all three split pairs.
    """
    T = bundle.train.inputs.shape[1]
    N = bundle.train.channel_indices.shape[1]
    splits = {"train": bundle.train, "val": bundle.val, "test": bundle.test}

    # Global user sets (from future indices)
    global_users = {
        sp: set(int(x) for grp in all_row_groups[sp] for x in grp)
        for sp in ("train", "val", "test")
    }
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = global_users[a] & global_users[b]
        assert not overlap, (
            f"Global user overlap {a}∩{b}: {len(overlap)} users. "
            "Split is not user-disjoint — rebuild cache."
        )
    print("  global user disjointness: PASSED (all pairs)")

    for sp, ds in splits.items():
        ci     = ds.channel_indices.numpy()   # (N_win, N)
        meta   = all_meta[sp]
        row_gs = all_row_groups[sp]
        assert len(meta) == len(ci), f"{sp}: len(meta)={len(meta)} != len(ci)={len(ci)}"
        for w, m in enumerate(meta):
            row_idxs  = row_gs[m["group_id"]]
            start_off = m["start_off"]
            hist_a = row_idxs[start_off         : start_off + T]
            fut_a  = row_idxs[start_off + T     : start_off + T + N]
            # (a) future matches stored channel_indices
            assert np.array_equal(fut_a, ci[w]), (
                f"{sp} window {w}: future mismatch "
                f"row[{start_off+T}:{start_off+T+N}]={fut_a.tolist()} "
                f"ci[w]={ci[w].tolist()}"
            )
            # (b) history and future disjoint
            h_set, f_set = set(hist_a.tolist()), set(fut_a.tolist())
            assert not (h_set & f_set), (
                f"{sp} window {w}: history∩future = {h_set & f_set}"
            )
            # (c) both subsets of source row
            row_set = set(row_idxs.tolist())
            assert h_set <= row_set, f"{sp} window {w}: history not subset of source row"
            assert f_set <= row_set, f"{sp} window {w}: future not subset of source row"
        print(f"  history/future indices {sp}: PASSED ({len(meta)} windows)")


def validate_features(
    bundle: TrajectoryDatasetBundle,
    all_meta: dict,
    all_row_groups: dict,
    positions_xy: np.ndarray,
) -> None:
    """Compare every cached normalised input against source positions/velocities.

    For each window w in each split:
      raw_pos  = positions_xy[row_idxs[start_off : start_off + T]]
      raw_vel  = _compute_velocities(full_row_pos)[start_off : start_off + T]
      raw_feat = concat([raw_pos, raw_vel], axis=1)   shape (T, 4)
      expected = (raw_feat - feature_mean) / feature_std
      assert max|expected - cached| < 1e-3

    Also validates:
      - t=0 vx/vy against metadata vx_t0/vy_t0
      - Training-only: normalised mean ≈ 0 and std ≈ 1 for non-constant columns
      - pos_mean/pos_std match feature_mean/std[:2]
    """
    fm = bundle.feature_mean
    fs = bundle.feature_std
    assert fm is not None, "feature_mean missing — rebuild cache with return_meta=True"
    assert fs is not None, "feature_std  missing — rebuild cache with return_meta=True"

    splits = {"train": bundle.train, "val": bundle.val, "test": bundle.test}
    T = bundle.train.inputs.shape[1]

    for sp, ds in splits.items():
        x       = ds.inputs.numpy()      # (N_win, T, 4) normalised
        meta    = all_meta[sp]
        row_gs  = all_row_groups[sp]

        assert np.isfinite(x).all(), f"{sp}: non-finite values in inputs"
        assert len(meta) == len(x),  f"{sp}: meta length {len(meta)} != windows {len(x)}"

        max_err_sp = 0.0
        for w, m in enumerate(meta):
            row_idxs  = row_gs[m["group_id"]]
            start_off = m["start_off"]
            end_in    = start_off + T

            # Reconstruct raw features using the SAME logic as _build_row_trajectories
            raw_pos_win  = positions_xy[row_idxs[start_off:end_in]]   # (T, 2)
            full_row_vel = _compute_velocities(positions_xy[row_idxs]) # (row_len, 2)
            raw_vel_win  = full_row_vel[start_off:end_in]               # (T, 2)
            raw_feat     = np.concatenate(
                [raw_pos_win, raw_vel_win], axis=1
            ).astype(np.float32)                                        # (T, 4)

            expected = (raw_feat - fm) / fs
            err      = float(np.abs(expected - x[w]).max())
            if err > max_err_sp:
                max_err_sp = err
            assert err < 1e-3, (
                f"{sp} window {w}: source-to-feature max_err={err:.6f} "
                f"(group={m['group_id']}, start_off={m['start_off']})"
            )

            # Exact t=0 velocity check
            vx_recovered = float(x[w, 0, 2]) * fs[2] + fm[2]
            vy_recovered = float(x[w, 0, 3]) * fs[3] + fm[3]
            assert abs(vx_recovered - m["vx_t0"]) < 1e-3, (
                f"{sp} window {w} vx t=0: recovered={vx_recovered:.6f} "
                f"expected={m['vx_t0']:.6f}"
            )
            assert abs(vy_recovered - m["vy_t0"]) < 1e-3, (
                f"{sp} window {w} vy t=0: recovered={vy_recovered:.6f} "
                f"expected={m['vy_t0']:.6f}"
            )

        print(f"  source-to-feature {sp}: PASSED "
              f"({len(meta)} windows, max_err={max_err_sp:.2e})")

    # Training-only: exact normalisation identity (non-constant columns)
    # Tolerances are float32 aggregation noise floors over ~1.6e5 samples:
    # observed mean residual ~4e-5, std residual ~1e-5. A genuine normalisation
    # failure produces residuals of order 0.1-1, three orders larger.
    flat_tr = splits["train"].inputs.numpy().reshape(-1, 4)
    orig_std = flat_tr.std(axis=0, ddof=0)
    is_constant = orig_std < 1e-5
    for col in range(4):
        if not is_constant[col]:
            assert abs(flat_tr[:, col].mean())          < 1e-4, \
                f"train col {col} mean={flat_tr[:,col].mean():.2e} (expected ≈ 0)"
            assert abs(flat_tr[:, col].std(ddof=0) - 1) < 1e-3, \
                f"train col {col} std={flat_tr[:,col].std(ddof=0):.6f} (expected ≈ 1)"
        else:
            assert flat_tr[:, col].std(ddof=0) < 1e-5, \
                f"train constant col {col} std non-zero"
            assert len(np.unique(flat_tr[:, col])) == 1, \
                f"train constant col {col} has multiple values"

    # pos_mean/pos_std consistency
    assert np.allclose(bundle.pos_mean, fm[:2], atol=1e-5), \
        f"pos_mean {bundle.pos_mean} != feature_mean[:2] {fm[:2]}"
    assert np.allclose(bundle.pos_std,  fs[:2], atol=1e-5), \
        f"pos_std  {bundle.pos_std}  != feature_std[:2]  {fs[:2]}"
    print("  feature normalisation: PASSED (training identity, constant cols, pos stats)")


def report_post_filter_stats(bundle_filtered: TrajectoryDatasetBundle) -> None:
    """Report feature statistics after zero-norm filtering (no assertions)."""
    for sp, ds in [("train", bundle_filtered.train), ("val", bundle_filtered.val)]:
        flat = ds.inputs.numpy().reshape(-1, 4)
        print(f"  Post-filter {sp} ({len(ds)} windows):")
        print(f"    normalised mean: {flat.mean(axis=0).round(5)}")
        print(f"    normalised std:  {flat.std(axis=0, ddof=0).round(5)}")
    print("  (Stats shifted from 0/1 because normalisation used the unfiltered training set.)")


# ─── Main ─────────────────────────────────────────────────────────────────────

CKPT_ROOT   = PROJECT_ROOT / "checkpoints_city9_v2"
RESULTS_ROOT = PROJECT_ROOT / "results_city9_v2"
DEFAULT_SEEDS = (42, 123, 456, 789, 2026)


def _load_or_build(config: dict):
    """Return (payload, fresh_build: bool).

    Cache-first: when the validated v2 cache exists, load the bundle directly
    (return_meta=False hits the cache branch).  Only on a cache miss do a fresh
    validated build with metadata so the validation suite can run.
    """
    cache_dir  = PROJECT_ROOT / config["cache_dir"]
    version    = config.get("dataset_version", "v2")
    cache_file = cache_dir / (
        f"{config['scenario']}_{config.get('tx_set_name','BS0')}_{version}"
        f"_T{config['T']}_N{config['N']}.pkl"
    )
    if cache_file.exists():
        bundle = build_datasets(config, project_root=PROJECT_ROOT)
        return bundle, False
    payload = build_datasets(
        config, project_root=PROJECT_ROOT,
        return_meta=True, validate=True,
    )
    return payload, True


def main() -> None:
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    parser = argparse.ArgumentParser(
        description="City9 v2 — validated preprocessing, matched O1_28 architecture"
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "config_city9_v2.yaml"),
    )
    parser.add_argument("--models", nargs="+", default=["transformer", "lstm", "gru"])
    parser.add_argument("--seeds",  nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--skip-train",  action="store_true")
    parser.add_argument("--skip-validate", action="store_true",
                        help="Skip validation suite on a fresh build (not recommended)")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    config = resolve_paths(config)
    _guard_dirs(config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 65)
    print("City9 v2 — validated preprocessing, matched O1_28 architecture")
    print("=" * 65)
    print(f"Config      : {args.config}")
    print(f"Device      : {device}")
    print(f"Checkpoints : {config['checkpoint_dir']}")
    print(f"Results     : {config['results_dir']}")
    print(f"Cache       : {config['cache_dir']}")
    print(f"Seeds       : {args.seeds}")

    # ── 1. Load validated cache, or build + validate fresh ────────────────────
    print("\n[1] Loading dataset (cache-first; fresh validated build on miss) ...")
    payload, fresh = _load_or_build(config)
    if fresh:
        bundle, all_meta, all_row_groups, positions_xy = payload
        print(f"  train={len(bundle.train)}, val={len(bundle.val)}, test={len(bundle.test)}")
        print(f"  feature_mean: {bundle.feature_mean}")
        print(f"  feature_std:  {bundle.feature_std}")
    else:
        bundle = payload
        print(f"  loaded from validated v2 cache: "
              f"train={len(bundle.train)}, val={len(bundle.val)}, test={len(bundle.test)}")

    # ── 2. Validation suite (fresh builds only; cache already gate-validated) ─
    if fresh and not args.skip_validate:
        print("\n[2] Running validation suite ...")
        print(" Beam-label consistency (all splits × 5 horizons):")
        validate_beam_labels(bundle)
        print(" History/future index alignment + global user disjointness:")
        validate_history_indices(bundle, all_meta, all_row_groups)
        print(" Source-to-feature identity (all splits, all timesteps):")
        validate_features(bundle, all_meta, all_row_groups, positions_xy)
        print(" Validation suite COMPLETE — all invariants satisfied.\n")
    elif fresh:
        print("\n[2] Validation suite SKIPPED (--skip-validate).")
    else:
        print("\n[2] Validation suite SKIPPED (bundle loaded from gate-validated v2 cache).")

    # ── 3. Zero-norm filter (train/val only; test untouched) ──────────────────
    print("[3] Applying zero-norm filter to train and val ...")
    bundle_filtered = filter_zero_norm(bundle)
    report_post_filter_stats(bundle_filtered)

    # ── 4. Train: every architecture × every seed ────────────────────────────
    log_dir = RESULTS_ROOT / "training_logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    if args.skip_train:
        print("\n[4] Training SKIPPED (--skip-train).")
        return

    config.setdefault("beam_label_smoothing", 0.0)   # matched to O1_28
    config.setdefault("warmup_epochs", 0)            # matched to O1_28 config.yaml

    train_loader = create_dataloader(bundle_filtered.train, config["batch_size"], shuffle=True)
    val_loader   = create_dataloader(bundle_filtered.val,   config["batch_size"], shuffle=False)
    test_loader  = create_dataloader(bundle_filtered.test,  config["batch_size"], shuffle=False)

    records: list[dict] = []
    failures:  list[str] = []
    base_ckpt_dir = config["checkpoint_dir"]

    for seed in args.seeds:
        for model_name in args.models:
            run_tag = f"{model_name}_seed{seed}"
            print(f"\n  Training {model_name.upper()} (seed {seed}) ...")
            try:
                set_seed(seed)
                config["seed"] = seed
                # Per-seed checkpoint directory; train_model writes
                # {checkpoint_dir}/{model_name}_best.pt inside it.
                run_ckpt_dir = Path(base_ckpt_dir) / model_name / f"seed_{seed}"
                config["checkpoint_dir"] = str(run_ckpt_dir)

                model = build_model(model_name, config).to(device)
                n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(f"    Parameters: {n_params:,}")
                result = train_model(
                    model, model_name,
                    train_loader, val_loader, test_loader,
                    config, bundle_filtered.channels, bundle_filtered.codebook, device,
                )
                rec = {
                    "arch":          model_name,
                    "seed":          seed,
                    "n_params":      n_params,
                    "best_val_loss": result["best_val_loss"],
                    "top1_acc":      result["top1_acc"],
                    "top3_acc":      result["top3_acc"],
                    "misalignment_rate": result["misalignment_rate"],
                    "avg_spectral_efficiency": result["avg_spectral_efficiency"],
                    "avg_epoch_time_sec": result["avg_epoch_time_sec"],
                    "checkpoint":     result["checkpoint"],
                }
                records.append(rec)
                (log_dir / f"{run_tag}.json").write_text(
                    __import__("json").dumps(rec, indent=2), encoding="utf-8")
                print(f"    done: best_val={rec['best_val_loss']:.5f} "
                      f"top1={rec['top1_acc']*100:.2f}% ckpt={rec['checkpoint']}")
            except Exception as exc:
                failures.append(f"{run_tag}: {exc!r}")
                print(f"    FAILED {run_tag}: {exc!r}")

    if failures:
        (log_dir / "failures.json").write_text(
            __import__("json").dumps(failures, indent=2), encoding="utf-8")
        raise RuntimeError(f"{len(failures)} training run(s) failed: {failures}")

    # ── 5. Promote best-val checkpoint per architecture to the eval location ──
    import shutil as _shutil
    for model_name in args.models:
        runs = [r for r in records if r["arch"] == model_name]
        best = min(runs, key=lambda r: r["best_val_loss"])
        src = Path(best["checkpoint"])
        dst = Path(base_ckpt_dir) / f"{model_name}_best.pt"
        _shutil.copy2(src, dst)
        print(f"  promoted {model_name}: seed {best['seed']} "
              f"(best_val={best['best_val_loss']:.5f}) → {dst}")

    # ── 6. Reactive baseline + result tables ──────────────────────────────────
    print("\n  Reactive baseline ...")
    reactive = reactive_beamforming(
        test_loader, bundle_filtered.bs_xy, bundle_filtered.channels,
        bundle_filtered.codebook, config["num_beams"],
        snr_db=config.get("snr_db", 10.0),
        pos_mean=bundle_filtered.pos_mean,      # frame-corrected geometric mapping
        pos_std=bundle_filtered.pos_std,
    )
    records.append({
        "arch": "reactive", "seed": "",
        "n_params": 0,
        "best_val_loss": float("nan"),
        "top1_acc": reactive.metrics.top1_acc,
        "top3_acc": reactive.metrics.top3_acc,
        "misalignment_rate": reactive.metrics.misalignment_rate,
        "avg_spectral_efficiency": reactive.metrics.avg_spectral_efficiency,
        "avg_epoch_time_sec": 0.0,
        "checkpoint": "N/A",
    })

    results_dir = Path(config["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    summary_path = results_dir / "training_summary_v2.csv"
    pd.DataFrame(records).to_csv(summary_path, index=False)
    comparison_path = results_dir / "comparison_city9_v2.csv"
    pd.DataFrame(records).to_csv(comparison_path, index=False)
    print(f"\nPer-seed logs   → {log_dir}")
    print(f"Training summary → {summary_path}")
    print(f"Results saved    → {comparison_path}")


if __name__ == "__main__":
    main()
