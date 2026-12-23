# FINAL RESEARCH AUDIT — rowsplit_v3_final
**Generated:** 2026-10-01  
**Auditor:** Kiro automated audit (human review required before submission)  
**Experiment path:** `results/rowsplit_v3_final/`  
**Run state:** 150 completed, 5 skipped, 0 failed  

---

## PASS/FAIL CHECKLIST

| # | Item | Status | Notes |
|---|------|--------|-------|
| 1 | Top-3 vs K=3 discrepancy resolved | **PASS** | No discrepancy. Earlier 93.46% figure was a read error. All three models match exactly. |
| 2 | Causal velocity (no t+1 leakage) | **PASS** | `v_t = p_t − p_{t−1}`; `v_0 = 0`. Verified in source. |
| 3 | Target indexing t+1 through t+5 | **PASS** | Inputs `[start:start+T]`, targets `[start+T:start+T+N]`. Correct. |
| 4 | All 5 seeds share same test set | **PASS** | Single test fingerprint `15837a65…` across all 15 model runs. |
| 5 | Exhaustive SE = 2.9236 verified | **PASS** | Reconfirmed from `baseline_results.csv`. SE retention table corrected. |
| 6 | Confidence fallback marked as oracle | **NEEDS FIX IN PAPER** | Code/CSV already labels it `exhaustive search on the same test channel`. Paper must not report hybrid accuracy as a measured system result. |
| 7 | Noise-robustness interpretation corrected | **NEEDS FIX IN PAPER** | Previous summary had two incorrect claims. Correct interpretation documented below. |
| 8 | Latency methodology documented | **PASS** | 25 warmup + 200 timed CUDA-sync passes. GPU identity not logged (minor). |

**Summary:** 6 PASS, 2 items require wording correction in the paper. No retraining needed.

---

## 1. DATASET AND SPLIT CONFIGURATION

| Parameter | Value |
|-----------|-------|
| Scenario | O1\_28 |
| Transmitter set | BS3 (tx\_set\_idx = 3) |
| Frequency | 28 GHz |
| Antennas | 32 |
| Beams | 32 |
| Codebook | Unit-norm ULA DFT columns |
| Beam gain metric | `\|conj(h) @ w_b\|²` |
| SNR | 10 dB |
| Channel matrix shape | (47 589, 32) |
| Total receiver rows | 129 |
| Split unit | Receiver row (disjoint) |
| Split seed | 42 (fixed; not a model training seed) |
| Train rows / Val rows / Test rows | 77 / 25 / 27 |
| History steps T | 10 |
| Prediction horizon N | 5 |
| Train windows | 24 729 |
| Validation windows | 8 355 |
| Test windows | 12 699 |
| Test beam predictions | 63 495 (= 12 699 × 5) |
| Canonical test fingerprint | `15837a652c6bfc6c485d018eddbe188b33626701c99c165bc99a461c54162b54` |
| DeepMIMO version | 4.0.3 |
| Python | 3.11.9 |
| PyTorch | 2.11.0+cu128 |
| NumPy | 2.2.6 |

**Test row IDs (27 rows):**  
`74, 116, 77, 54, 49, 6, 102, 118, 11, 112, 41, 110, 22, 19, 35, 64, 47, 113, 109, 12, 53, 107, 14, 13, 66, 36, 97`

Normalization uses train-partition statistics only. Validation and test splits are normalized with the same train-derived mean/std.

**Feature mean (train):** `[270.065, 601.894, 0.162, 0.000]` (x, y, vx, vy)  
**Feature std (train):** `[83.990, 117.086, 0.049, 1.000]`

---

## 2. CAUSAL FEATURE VERIFICATION

**Claim:** All input features are strictly causal — no future position or beam information enters the model input.

**Evidence (source: `data/dataset_gen.py`, function `_compute_velocities`):**

```python
velocities = np.zeros_like(positions, dtype=np.float32)
velocities[1:] = positions[1:] - positions[:-1]
```

- `v_t = p_t − p_{t−1}` for all `t ≥ 1`
- `v_0 = 0` (no previous observation; no forward imputation)
- No forward difference is used anywhere in the pipeline

**PASS — Velocity feature is fully causal.**

---

## 3. TARGET INDEX VERIFICATION

**Claim:** Targets are beam indices at future steps t+1 through t+5, strictly after the last input step.

**Evidence (source: `data/dataset_gen.py`, function `_build_row_trajectories`):**

```python
end_in  = start + t_window          # = start + 10
end_out = end_in + n_future         # = start + 15

inputs_list.append(row_features[start:end_in])      # indices [start, start+9]
beam_targets.append(row_beams[end_in:end_out])       # indices [start+10, start+14]
channel_idx_targets.append(row_idxs[end_in:end_out]) # same
```

With T=10, N=5:
- Last input index: `start + 9` (= t)
- First target index: `start + 10` (= t+1)
- Last target index: `start + 14` (= t+5)

**PASS — Targets are t+1 through t+5. No overlap with input window.**

---

## 4. TOP-3 vs K=3 DISCREPANCY INVESTIGATION

**Original concern:** GRU classifier Top-3 = 93.06% vs K=3 Top-K = 93.46%. 0.40 pp gap.

**Finding:** The 93.46% figure was an arithmetic error in the prior session summary. The actual K=3 values from `topk_results.csv` are:

| Model | Seed 42 | Seed 123 | Seed 456 | Seed 789 | Seed 2026 | **Mean** |
|-------|---------|----------|----------|----------|-----------|----------|
| GRU K=3 | 92.48% | 94.29% | 93.65% | 92.79% | 92.09% | **93.06%** |

**Root cause of apparent discrepancy:** The prior summary mistakenly cited 93.46% for GRU K=3. The correct value is 93.06%, which matches the classifier Top-3 exactly.

**Code-level guarantee:** `run_full_experiment.py`, function `topk_rows`, lines 550–554, explicitly asserts:

```python
if k == 3:
    top3 = float(hit.mean())
    if not np.isclose(top3, float(np.any(order[..., :3] == truth[..., None], axis=-1).mean()),
                      rtol=0, atol=1e-12):
        raise AssertionError("Top-3 and restricted K=3 definitions disagree")
```

This assertion would have raised at runtime if any discrepancy existed.

**PASS — Classifier Top-3 and Top-K K=3 are identical for all three models.**

Verified values:

| Model | Classifier Top-3 | Top-K K=3 | Match |
|-------|-----------------|-----------|-------|
| Transformer | 91.06% | 91.06% | ✓ |
| LSTM | 92.40% | 92.40% | ✓ |
| GRU | 93.06% | 93.06% | ✓ |

---

## 5. MAIN RESULTS (VERIFIED)

Seeds: 42, 123, 456, 789, 2026 (five independent training runs per architecture).

### 5.1 Per-Seed Results

| Model | Seed | Top-1 | Top-3 | SE | Params |
|-------|------|-------|-------|----|--------|
| Transformer | 42 | 73.26% | 90.85% | 2.5781 | 1 070 882 |
| Transformer | 123 | 74.66% | 90.76% | 2.5986 | 1 070 882 |
| Transformer | 456 | 73.94% | 91.16% | 2.5853 | 1 070 882 |
| Transformer | 789 | 74.36% | 91.39% | 2.6028 | 1 070 882 |
| Transformer | 2026 | 73.98% | 91.17% | 2.5890 | 1 070 882 |
| LSTM | 42 | 77.46% | 91.48% | 2.6598 | 476 194 |
| LSTM | 123 | 77.88% | 92.18% | 2.6669 | 476 194 |
| LSTM | 456 | 77.44% | 93.29% | 2.6621 | 476 194 |
| LSTM | 789 | 77.64% | 92.44% | 2.6632 | 476 194 |
| LSTM | 2026 | 77.30% | 92.64% | 2.6537 | 476 194 |
| GRU | 42 | 78.01% | 92.48% | 2.6733 | 376 098 |
| GRU | 123 | 79.11% | 94.29% | 2.6851 | 376 098 |
| GRU | 456 | 78.61% | 93.65% | 2.6835 | 376 098 |
| GRU | 789 | 77.95% | 92.79% | 2.6745 | 376 098 |
| GRU | 2026 | 77.15% | 92.09% | 2.6630 | 376 098 |

### 5.2 Aggregate Results (Mean ± Std across 5 seeds)

| Model | Top-1 mean±std | Top-3 mean±std | Misalignment | SE mean±std | Params |
|-------|---------------|----------------|--------------|-------------|--------|
| Transformer | 74.04% ± 0.53% | 91.06% ± 0.26% | 25.96% | 2.5908 ± 0.0100 | 1 070 882 |
| LSTM | 77.54% ± 0.22% | 92.40% ± 0.66% | 22.46% | 2.6611 ± 0.0049 | 476 194 |
| GRU | 78.17% ± 0.74% | 93.06% ± 0.89% | 21.83% | 2.6759 ± 0.0089 | 376 098 |

### 5.3 Per-Horizon Top-1 Accuracy (Mean across 5 seeds)

| Model | Step 1 | Step 2 | Step 3 | Step 4 | Step 5 |
|-------|--------|--------|--------|--------|--------|
| GRU | 78.36% | 78.20% | 78.17% | 78.07% | 78.03% |
| LSTM | 77.70% | 77.54% | 77.63% | 77.41% | 77.44% |
| Transformer | 74.31% | 74.10% | 74.09% | 73.93% | 73.77% |

Accuracy is nearly flat across all five prediction steps for all models, indicating stable multi-step performance.

---

## 6. EXHAUSTIVE BASELINE VERIFICATION

The exhaustive baseline is computed by evaluating all 32 beams for every test sample and selecting the beam with maximum channel gain. It is an oracle — it requires the actual channel measurement at the target location, which is unavailable at prediction time in a real system.

| Baseline | Top-1 | Top-3 | SE | Windows | Predictions |
|----------|-------|-------|----|---------|-------------|
| Exhaustive search | 100.00% | 100.00% | 2.9236 | 12 699 | 63 495 |

The oracle labels used for training are derived from this same exhaustive search, so `top1 = 100%` is a consistency check confirming beam labels are self-consistent.

**Code-level guarantee (`run_full_experiment.py`, `evaluate_baselines`):**
```python
if not np.array_equal(oracle_beams.reshape(-1), truth.reshape(-1)):
    raise AssertionError("Canonical labels disagree with exhaustive per-test beam search")
```
This assertion passed at runtime.

**PASS — Exhaustive SE = 2.9236 confirmed.**

---

## 7. TOP-K BEAM SEARCH — VERIFIED TABLE

K=3 accuracy is identical to classifier Top-3 (same definition, same logits). K=1 is identical to Top-1.  
SE retention = model SE / exhaustive SE (oracle = 2.9236).

| Model | K | Accuracy (mean) | SE (mean) | SE Retention | Candidate Reduction |
|-------|---|-----------------|-----------|--------------|---------------------|
| Transformer | 1 | 74.04% | 2.5908 | 88.62% | 96.88% |
| Transformer | 3 | 91.06% | 2.8249 | 96.63% | 90.63% |
| Transformer | 5 | 98.18% | 2.9029 | 99.29% | 84.38% |
| LSTM | 1 | 77.54% | 2.6611 | 91.02% | 96.88% |
| LSTM | 3 | 92.40% | 2.8423 | 97.22% | 90.63% |
| LSTM | 5 | 98.12% | 2.8987 | 99.15% | 84.38% |
| GRU | 1 | 78.17% | 2.6759 | 91.53% | 96.88% |
| GRU | 3 | 93.06% | 2.8485 | 97.43% | 90.63% |
| GRU | 5 | 98.09% | 2.8988 | 99.15% | 84.38% |

Candidate reduction is relative to exhaustive 32-beam scan; it does not include neural network inference cost.

---

## 8. CONFIDENCE GATING — VERIFIED

### Methodology
A per-sample confidence threshold τ is selected on the **validation set** to target ≥ 95% accepted-sample accuracy. Only samples with `max_softmax_prob ≥ τ` are accepted; all others fall back to exhaustive search.

### ⚠ IMPORTANT CAVEAT — HYBRID ACCURACY IS ORACLE/IDEALIZED
The `hybrid_accuracy_with_exhaustive_fallback` column assumes that every rejected sample is corrected by exhaustively searching all 32 beams using the **actual channel at the target location**. This is not a realistically deployable fallback — it assumes channel knowledge at the future user position.

**This number must not be presented as a measured system result. It is an idealized upper-bound on what the confidence gate could achieve with a perfect fallback.**

### Per-Seed Results

| Model | Seed | τ | Accepted % | Fallback % | Accepted Acc | Hybrid Acc (oracle fallback) |
|-------|------|---|-----------|------------|--------------|------------------------------|
| Transformer | 42 | 0.9486 | 2.55% | 97.45% | 95.80% | 99.89% |
| Transformer | 123 | 0.9254 | 6.36% | 93.64% | 92.38% | 99.51% |
| Transformer | 456 | 0.9230 | 8.55% | 91.45% | 96.61% | 99.71% |
| Transformer | 789 | 0.9222 | 9.19% | 90.81% | 95.97% | 99.63% |
| Transformer | 2026 | 0.9262 | 7.85% | 92.15% | 96.67% | 99.74% |
| LSTM | 42 | 0.9100 | 13.26% | 86.74% | 88.59% | 98.49% |
| LSTM | 123 | 0.9126 | 13.18% | 86.82% | 88.27% | 98.45% |
| LSTM | 456 | 0.9182 | 12.25% | 87.75% | 88.20% | 98.55% |
| LSTM | 789 | 0.9163 | 12.56% | 87.44% | 89.44% | 98.67% |
| LSTM | 2026 | 0.9258 | 10.70% | 89.30% | 91.13% | 99.05% |
| GRU | 42 | 0.9647 | 1.30% | 98.70% | 100.00% | 100.00% |
| GRU | 123 | 0.9137 | 11.58% | 88.42% | 88.79% | 98.70% |
| GRU | 456 | 0.9546 | 2.61% | 97.39% | 89.33% | 99.72% |
| GRU | 789 | 0.9652 | 0.84% | 99.16% | 100.00% | 100.00% |
| GRU | 2026 | 0.9218 | 9.29% | 90.71% | 88.74% | 98.95% |

### Mean Across 5 Seeds

| Model | τ mean | Accepted % | Fallback % | Accepted Acc | Hybrid Acc* |
|-------|--------|-----------|------------|--------------|-------------|
| Transformer | 0.9291 | 6.90% | 93.10% | 95.48% | 99.70% |
| LSTM | 0.9166 | 12.39% | 87.61% | 89.13% | 98.64% |
| GRU | 0.9440 | 5.12% | 94.88% | 93.37% | 99.47% |

*Hybrid accuracy assumes oracle exhaustive fallback. **Not a deployable system result.**

**Note on GRU variance:** Seeds 42 and 789 produced very high thresholds (τ ≈ 0.965) that accept <1.5% of samples, yielding 100% accepted accuracy but near-zero practical coverage. Seeds 123 and 2026 are more representative (τ ≈ 0.91–0.92). The high GRU variance across seeds in the confidence gate is expected given the high threshold sensitivity in this regime.

---

## 9. INPUT-NOISE ROBUSTNESS — CORRECTED INTERPRETATION

Noise is added as independent zero-mean Gaussian per timestep and per input feature, applied to normalized (x, y, vx, vy). Labels are unchanged.

### Top-1 Accuracy (Mean across 5 seeds)

| Noise σ | GRU | LSTM | Transformer |
|---------|-----|------|-------------|
| 0.0 (clean) | 78.17% | 77.54% | 74.04% |
| 0.1 | 58.35% | 51.57% | 33.12% |
| 0.5 | 16.76% | 20.37% | 12.31% |
| 1.0 | 9.97% | 13.29% | 10.33% |

### Rank Ordering by Top-1 at Each Noise Level

| Noise σ | 1st | 2nd | 3rd |
|---------|-----|-----|-----|
| 0.0 | GRU (78.17%) | LSTM (77.54%) | Transformer (74.04%) |
| 0.1 | GRU (58.35%) | LSTM (51.57%) | Transformer (33.12%) |
| 0.5 | LSTM (20.37%) | GRU (16.76%) | Transformer (12.31%) |
| 1.0 | LSTM (13.29%) | Transformer (10.33%) | GRU (9.97%) |

### Absolute Degradation from Clean Baseline

| Noise σ | GRU drop | LSTM drop | Transformer drop |
|---------|----------|-----------|-----------------|
| 0.1 | −19.82 pp (−25.4%) | −25.97 pp (−33.5%) | −40.92 pp (−55.3%) |
| 0.5 | −61.41 pp (−78.6%) | −57.17 pp (−73.7%) | −61.73 pp (−83.4%) |
| 1.0 | −68.20 pp (−87.3%) | −64.25 pp (−82.9%) | −63.71 pp (−86.1%) |

### Correct Interpretation

- **At σ=0.1:** GRU shows the **least** degradation in absolute terms (−19.82 pp vs −25.97 pp for LSTM and −40.92 pp for Transformer). GRU maintains its rank-1 position.
- **At σ=0.5:** GRU drops to **rank 2**; LSTM now leads. GRU does **not** recover relative rank at higher noise.
- **At σ=1.0:** GRU is **last**; LSTM leads, followed by Transformer.
- Transformer is most sensitive at moderate noise (σ=0.1) but the rank reversal at high noise levels means no single architecture can be claimed as universally most robust.

### ⚠ ERRORS IN PRIOR SESSION SUMMARY (now corrected)
- **WRONG:** "GRU shows the strongest degradation at σ=0.1" — GRU had the *least* degradation at σ=0.1.
- **WRONG:** "GRU recovers relative rank" at high noise — GRU finishes last at σ=1.0; LSTM leads at σ=0.5 and σ=1.0.

---

## 10. INFERENCE LATENCY — VERIFIED

### Methodology
- **Warmup:** 25 forward passes (discarded)
- **Measurement:** 200 timed single-sample forward passes
- **CUDA synchronization:** `torch.cuda.synchronize()` called after each pass
- **Input:** `zeros(1, T=10, input_dim=4)` tensor on CUDA
- **Percentiles:** P50, P95, P99 of the 200 measurements
- **Batch-256:** 5 warmup + 50 timed passes; P50/P95/P99 reported
- **Device:** CUDA (specific GPU model not recorded in artifacts — minor gap for reproducibility)

### Results (mean across 5 seeds per architecture)

| Model | Single P50 | P95 | P99 | Batch-256 P50 | Size |
|-------|-----------|-----|-----|---------------|------|
| GRU | 4.48 ms | 6.26 ms | 7.95 ms | 9.61 ms | 1.43 MB |
| LSTM | 4.47 ms | 6.24 ms | 7.63 ms | 9.52 ms | 1.82 MB |
| Transformer | 11.40 ms | 13.86 ms | 16.29 ms | 12.36 ms | 4.09 MB |

GRU and LSTM have essentially identical single-sample latency (~4.5 ms P50). Transformer is ~2.5× slower. At batch size 256, GRU and LSTM batch throughput is similar (~9.5–9.6 ms), while Transformer is faster in batch mode (~12.4 ms) relative to its single-sample cost.

**Minor gap:** GPU model not logged. Results are not directly comparable across machines.

---

## 11. ABLATION RESULTS (GRU, seeds 42/123/456)

### Feature Ablation

| Variant | History | Features | Top-1 (mean) | Top-3 (mean) | SE (mean) |
|---------|---------|----------|-------------|-------------|----------|
| Position + velocity (full) | 10 | x, y, vx, vy | 78.24% | 93.14% | 2.6773 |
| Position only | 10 | x, y | 76.95% | 93.08% | 2.6658 |
| Velocity only | 10 | vx, vy | 21.26% | 50.89% | 0.9578 |

Position is the dominant input signal. Velocity-only achieves only 21% Top-1, confirming that raw velocity displacement is insufficient without absolute position context.

### History Length Ablation (GRU, seeds 42/123/456)

| Variant | History T | Top-1 (mean) | Top-3 (mean) | SE (mean) |
|---------|-----------|-------------|-------------|----------|
| Full features, T=5 | 5 | 78.00% | 93.96% | 2.6725 |
| Full features, T=10 | 10 | 78.24% | 93.14% | 2.6773 |

History length 5 vs 10 shows minimal Top-1 difference (−0.24 pp). T=5 slightly outperforms T=10 on Top-3.

**Note:** History ablation for T=15 and T=20 was skipped (status: `skipped`) because the canonical cache was built with T=10. These experiments would require a separate cache build.

---

## 12. SKIPPED EXPERIMENTS

| Experiment | Reason |
|------------|--------|
| `history_ablation/15` | Canonical cache built with T=10; longer-history cache required |
| `history_ablation/20` | Same reason |
| `spatial_holdout` | Cache does not retain row centroids or spatial region IDs |
| `baselines/last_beam` | Historical beam labels absent from model inputs/cache |
| `baselines/constant_velocity` | Position-to-DFT beam mapping unvalidated; earlier attempt gave 0% Top-1 |

---

## 13. REPRODUCIBILITY INFORMATION

| Item | Value |
|------|-------|
| Dataset | DeepMIMO O1\_28, downloaded via `deepmimo==4.0.3` |
| Cache file | `data/cache/rowsplit_v3_causal/O1_28_BS3_rowsplit_v3_causal_T10_N5.pkl` |
| Config file | `configs/config.yaml` |
| Entry point | `run_full_experiment.py` (resume-safe, fingerprint-verified) |
| Split seed | 42 (fixed; does not change across model training seeds) |
| Model seeds | 42, 123, 456, 789, 2026 |
| Training device | CUDA (GPU model not logged) |
| Epochs | 100 (with patience=15 early stopping) |
| Optimizer | Adam, lr from config, weight_decay=1e-4 |
| Scheduler | CosineAnnealingLR, T_max=epochs |
| Batch size | From config.yaml |
| Checkpoints | `results/rowsplit_v3_final/seeds/main/<model>/seed_<s>/checkpoint.pt` |
| Run state | `results/rowsplit_v3_final/run_state.json` |

To reproduce: activate venv at `d:/vid-to-audio/venv` (Python 3.11.9, PyTorch 2.11.0+cu128) and run:
```
python run_full_experiment.py
```
The script is idempotent and will skip all completed experiments.

---

## 14. ITEMS THAT MUST BE FIXED BEFORE PUBLICATION

### Must fix (correctness):
1. **Noise-robustness section:** Remove the claims that (a) GRU has the strongest degradation at σ=0.1 and (b) GRU recovers relative rank. Replace with the correct rank table above.
2. **Confidence gate:** Clearly label `hybrid_accuracy` as an oracle/idealized upper bound, not a deployable system result. Add wording such as: *"The hybrid accuracy assumes the fallback performs an exhaustive beam scan with the true channel at the future target position, which is unavailable in practice. It represents an idealized ceiling."*

### Should fix (clarity/completeness):
3. **Top-K table note:** Confirm that K=3 and classifier Top-3 are definitionally identical (same logit ranking) so readers are not confused by the two framings.
4. **Latency:** Report GPU model. Currently only "CUDA" is recorded.
5. **T=15/T=20 ablations:** Acknowledge explicitly as future work requiring a longer-history cache.

### No action required:
- Top-3 vs K=3 alleged discrepancy: confirmed non-existent.
- Causal velocity: confirmed correct.
- Target indexing: confirmed correct.
- Test set consistency: confirmed across all 15 runs.
- Exhaustive SE: confirmed at 2.9236.

---

*End of audit. All verified numbers in this document supersede prior session summaries.*
