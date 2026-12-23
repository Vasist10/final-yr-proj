# Stage 3 — Zero-Norm Windows in City9 Training: Investigation

## How zero-norm windows enter the training dataset

**Entry point:** `beamforming_fyp/main_city9.py` calls `build_datasets(config)`
in `data/dataset_gen.py`. The pipeline is:

1. `_load_deepmimo_dataset()` loads raw complex channels from DeepMIMO.
   For city_9_sanfrancisco_3p5 (Urban NLOS), 48.4% of users have zero-norm
   channel vectors — these represent physically blocked or inactive positions
   in the DeepMIMO scenario (no line-of-sight path and no NLOS path found by
   the ray tracer at those grid points).

2. `compute_beam_indices(channels, codebook)` in `utils/codebook.py` computes
   `argmax(|conj(h) @ codebook|^2)` over all users **without filtering**.
   For zero-norm channels `h=0`, the inner product is identically zero for
   every beam, so `argmax([0,0,...,0]) = 0` → stored label 0 for all of them.

3. `_build_disjoint_row_splits()` calls `_build_row_trajectories()` which
   builds sliding windows over the artificial city-block row groups created
   by `_get_row_index_groups()` Strategy 3. Zero-norm users are included in
   these rows without filtering. Any window whose future target steps land
   on zero-norm users gets stored label 0 for those steps.

4. The resulting cache `city_9_sanfrancisco_3p5_BS0_T10_N5.pkl` contains
   train/val/test dicts with 50.7% of windows having at least one zero-norm
   future target channel.

**Confirmed:** All 2,707 zero-norm test targets have stored label 0 (100%).
Training has 8,112 / 16,012 windows (50.7%) with at least one zero-norm target.

**Code location:** `data/dataset_gen.py`, lines ~726–735:
```python
codebook = generate_dft_codebook(config["N_ant"], config["num_beams"])
beam_indices = compute_beam_indices(channels, codebook)   # no zero-norm filter
_sanity_check_beams(beam_indices, ...)
```

## Why the models learned to predict stored beam 0 for zero-norm inputs

The input features `[x, y, Δx, Δy]` for windows that land on zero-norm
users are still well-defined (the positions are real grid points). The models
see these inputs during training paired with target beam 0.  After sufficient
training the models learn: "inputs from this region of position space → predict
beam 0."  This is not physically meaningful but is a valid minimisation of the
cross-entropy loss on the training set.

The 97% top-1 accuracy on zero-norm test windows (from the audit) confirms
the models successfully learned this mapping.  It inflates the all-window
top-1 metric but does not reflect useful beamforming prediction.

## Minimum changes required to train on valid windows only

**Goal:** Remove zero-norm windows from train, val and test before training.
Do not change the model architectures, loss functions or evaluation protocol.

### Option A — Filter at cache-build time (recommended)

**File:** `data/dataset_gen.py`  
**Location:** `_finalize_splits()`, after `inputs[train_idx]` etc. are assembled.

Add a validity mask over the channel indices in each split's target windows:

```python
# After splitting indices, before _normalize_features:
def _valid_window_mask(channel_idx: np.ndarray,
                       channels: np.ndarray) -> np.ndarray:
    """Return boolean mask: True if ALL 5 future target channels are non-zero."""
    norms = np.linalg.norm(channels, axis=1)
    # channel_idx shape: (N_windows, N_future)
    return np.all(norms[channel_idx] > 1e-10, axis=1)

train_mask = _valid_window_mask(channel_idx[train_idx], channels)
val_mask   = _valid_window_mask(channel_idx[val_idx],   channels)
test_mask  = _valid_window_mask(channel_idx[test_idx],  channels)

train_idx  = train_idx[train_mask]
val_idx    = val_idx[val_mask]
test_idx   = test_idx[test_mask]
```

This is the cleanest fix: the cache is rebuilt once with only valid windows,
training is unaffected by zero-norm noise, and all downstream scripts
(main_city9.py, city9_equal_budget.py) automatically use the filtered data.

**Side effect:** The cache file must be regenerated (delete the existing
`data/cache_city9/city_9_sanfrancisco_3p5_BS0_T10_N5.pkl` before rerunning
`main_city9.py`). The models must be retrained from scratch on the filtered
data.

**Expected filtered counts (from audit):**
- Train: 16,012 → ~7,900 valid windows (49.3%)
- Val:    5,337 → ~2,693 valid windows (50.5%)
- Test:   5,339 → ~2,632 valid windows (49.3%)

### Option B — Filter at training time only (partial fix)

**File:** `main_city9.py` and/or `training/train.py`  

After `build_datasets()`, apply the mask to `bundle.train` and `bundle.val`
only. Test set retains zero-norm windows for evaluation comparability, but
the models are not trained on them. This avoids a full cache rebuild and
avoids the codebook sign-convention issue (the existing cache stays as-is).

```python
# In main_city9.py after build_datasets():
def filter_valid(ds, channels):
    norms = np.linalg.norm(channels, axis=1)
    ci    = ds.channel_indices.numpy()          # (N, 5)
    mask  = torch.from_numpy(
        np.all(norms[ci] > 1e-10, axis=1)
    )
    return TrajectoryDataset(
        inputs          = ds.inputs[mask].numpy(),
        target_positions= ds.target_positions[mask].numpy(),
        target_beams    = ds.target_beams[mask].numpy(),
        channel_indices = ds.channel_indices[mask].numpy(),
    )

bundle.train = filter_valid(bundle.train, bundle.channels)
bundle.val   = filter_valid(bundle.val,   bundle.channels)
```

Checkpoints and the cache file do NOT need to be regenerated; only retraining
is required.

### Which to do

Option A is preferred for a clean paper-ready experiment.
Option B is quicker if retraining time is a constraint.

**Do not retrain yet** — confirm the codebook sign-convention fix is also
applied to the cache rebuild (or handle it in `compute_beam_indices`) before
regenerating the cache.  The existing checkpoints trained on the current
(sign-reflected, zero-norm-inclusive) cache are incompatible with a
newly filtered cache and must be discarded.

## Summary

| Item | Location | Status |
|---|---|---|
| Zero-norm entry point | `dataset_gen.py` `compute_beam_indices()` call ~line 726 | Identified |
| Zero-norm label = stored beam 0 | Confirmed 100% for test, expected same for train/val | Confirmed |
| Training entry point | `main_city9.py` → `build_datasets()` → `_finalize_splits()` | Identified |
| Checkpoint loading | `training/train.py` `train_model()` saves to `checkpoints_city9/{arch}_best.pt` | Identified |
| Minimum fix (Option A) | Add `_valid_window_mask()` in `_finalize_splits()` before normalisation | Proposed |
| Minimum fix (Option B) | Filter `bundle.train` and `bundle.val` in `main_city9.py` after `build_datasets()` | Proposed |
| Retraining required | Yes for either option | Not done yet |
