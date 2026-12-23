# Final PPT Results — Audit Report

---

## 1. Source Files Found and Used

| Source File | Used For |
|---|---|
| `results2/comparison_v2.csv` | Scenario 1 model comparison (normalised SE) |
| `results2/horizon_accuracy.csv` | Scenario 1 prediction horizon |
| `results_hybrid/confidence/o1_28/confidence_o1_28_transformer.csv` | Scenario 1 confidence gating — Transformer |
| `results_hybrid/confidence/o1_28/confidence_o1_28_lstm.csv` | Scenario 1 confidence gating — LSTM |
| `results_hybrid/confidence/o1_28/confidence_o1_28_gru.csv` | Scenario 1 confidence gating — GRU |
| `results_hybrid/topk/o1_28/topk_comparison_o1_28_transformer.csv` | Scenario 1 Top-K — Transformer |
| `results_hybrid/topk/o1_28/topk_comparison_o1_28_lstm.csv` | Scenario 1 Top-K — LSTM |
| `results_hybrid/topk/o1_28/topk_comparison_o1_28_gru.csv` | Scenario 1 Top-K — GRU |
| `results_city9/comparison_city9.csv` | Scenario 2 model comparison |
| `results_hybrid/confidence/city9/confidence_city9_transformer.csv` | Scenario 2 confidence gating — Transformer |
| `results_hybrid/confidence/city9/confidence_city9_lstm.csv` | Scenario 2 confidence gating — LSTM |
| `results_hybrid/confidence/city9/confidence_city9_gru.csv` | Scenario 2 confidence gating — GRU |
| `results_hybrid/topk/city9/topk_comparison_city9_transformer.csv` | Scenario 2 Top-K — Transformer |
| `results_hybrid/topk/city9/topk_comparison_city9_lstm.csv` | Scenario 2 Top-K — LSTM |
| `results_hybrid/topk/city9/topk_comparison_city9_gru.csv` | Scenario 2 Top-K — GRU |
| `results3/comparison.csv` | Scenario 3 appendix summary |

---

## 2. All Charts Generated

### Scenario 1 — O1_28

| File | Content |
|---|---|
| `scenario1/model_comparison.png` | Grouped bar chart: Top-1, Top-3 accuracy + SE for Transformer / LSTM / GRU |
| `scenario1/horizon_accuracy.png` | Line chart: Top-1 accuracy at prediction steps 1–5 for all 3 models |
| `scenario1/confidence_accuracy.png` | Line chart: Overall accuracy vs confidence threshold τ (0.30–0.90), all 3 models |
| `scenario1/confidence_fallback.png` | Line chart: Accepted % (solid) and Fallback % (dashed) vs τ, all 3 models |
| `scenario1/topk_accuracy.png` | Grouped bar: Top-1 accuracy across 4 strategies × 3 models |
| `scenario1/topk_spectral_efficiency.png` | Grouped bar: Spectral efficiency across 4 strategies × 3 models |
| `scenario1/topk_search_cost.png` | Grouped bar (beams searched) + line overlay (search reduction %) |

### Scenario 2 — City_9 San Francisco

| File | Content |
|---|---|
| `scenario2/model_comparison.png` | Grouped bar chart: Top-1, Top-3 accuracy + SE for Transformer / LSTM / GRU |
| `scenario2/confidence_accuracy.png` | Line chart: Overall accuracy vs τ (0.30–0.90), all 3 models |
| `scenario2/confidence_fallback.png` | Line chart: Accepted % (solid) and Fallback % (dashed) vs τ, all 3 models |
| `scenario2/topk_accuracy.png` | Grouped bar: Top-1 accuracy across 4 strategies × 3 models |
| `scenario2/topk_spectral_efficiency.png` | Grouped bar: Spectral efficiency across 4 strategies × 3 models |
| `scenario2/topk_search_cost.png` | Grouped bar (beams searched) + line overlay (search reduction %) |

### Scenario 3 — O1_28 + O1_3p5 (no charts — appendix table only)

---

## 3. All CSVs Generated

| File | Rows | Description |
|---|---|---|
| `scenario1/model_comparison.csv` | 3 | Top-1, Top-3, SE per model |
| `scenario1/horizon_accuracy.csv` | 5 | Top-1 per step (steps 1–5), all 3 models as columns |
| `scenario1/confidence_results.csv` | 39 | 13 thresholds × 3 models: accepted%, fallback%, proactive acc%, overall acc% |
| `scenario1/topk_results.csv` | 12 | 4 strategies × 3 models: top-1, SE, avg beams, search reduction |
| `scenario2/model_comparison.csv` | 3 | Top-1, Top-3, SE per model |
| `scenario2/confidence_results.csv` | 39 | 13 thresholds × 3 models |
| `scenario2/topk_results.csv` | 12 | 4 strategies × 3 models |
| `scenario3/summary.csv` | 3 | Top-1, Top-3, SE, epoch time, val loss per model |

---

## 4. Experiments Completed

| Experiment | Scenario 1 (O1_28) | Scenario 2 (City_9) | Scenario 3 (O1_28+O1_3p5) |
|---|---|---|---|
| Model comparison | ✅ Complete | ✅ Complete | ✅ Complete (appendix) |
| Prediction horizon (steps 1–5) | ✅ Complete | ❌ Not run | ❌ Not run |
| Confidence-gated switching | ✅ Complete | ✅ Complete | ❌ Not run |
| Top-K / Hybrid beam search | ✅ Complete | ✅ Complete | ❌ Not run |
| Robustness to noise | ❌ Not run | ❌ Not run | ❌ Not run |

---

## 5. Experiments Pending

### Robustness to Positional/Velocity Noise — both scenarios
No script, no result files, no data exist anywhere in the project.
This experiment needs to be designed, implemented, and run before it can appear in the PPT.
Suggested approach: add Gaussian noise to the input position/velocity sequences at varying SNR levels and re-evaluate top-1 accuracy.

### Prediction Horizon — Scenario 2 (City_9)
The evaluation script (`evaluation/horizon_eval.py`) exists but was not run on the City_9 checkpoint.
This is a quick run — no retraining required.
Command when ready:
```
python evaluation/horizon_eval.py --config configs/config_city9.yaml
```

### Full evaluation suite — Scenario 3 (O1_28 + O1_3p5)
Confidence gating and Top-K were not run on the dual-scenario checkpoints.
Not recommended for the main PPT — Scenario 3 is appendix-only.

---

## 6. Files to Use in PPT

### Scenario 1 / O1_28 (Primary results section)

| PPT Slide | File |
|---|---|
| Model performance table/chart | `results_final/scenario1/model_comparison.png` |
| Model performance data | `results_final/scenario1/model_comparison.csv` |
| Horizon stability | `results_final/scenario1/horizon_accuracy.png` |
| Confidence gating — accuracy trade-off | `results_final/scenario1/confidence_accuracy.png` |
| Confidence gating — accepted/fallback | `results_final/scenario1/confidence_fallback.png` |
| Top-K accuracy comparison | `results_final/scenario1/topk_accuracy.png` |
| Top-K spectral efficiency | `results_final/scenario1/topk_spectral_efficiency.png` |
| Top-K beam search cost | `results_final/scenario1/topk_search_cost.png` |
| Speaker notes / full tables | `results_final/scenario1/PPT_SUMMARY.md` |

### Scenario 2 / City_9 (Secondary results section)

| PPT Slide | File |
|---|---|
| Model performance table/chart | `results_final/scenario2/model_comparison.png` |
| Model performance data | `results_final/scenario2/model_comparison.csv` |
| Horizon stability | **NOT AVAILABLE** — pending run |
| Confidence gating — accuracy trade-off | `results_final/scenario2/confidence_accuracy.png` |
| Confidence gating — accepted/fallback | `results_final/scenario2/confidence_fallback.png` |
| Top-K accuracy comparison | `results_final/scenario2/topk_accuracy.png` |
| Top-K spectral efficiency | `results_final/scenario2/topk_spectral_efficiency.png` |
| Top-K beam search cost | `results_final/scenario2/topk_search_cost.png` |
| Speaker notes / full tables | `results_final/scenario2/PPT_SUMMARY.md` |

### Scenario 3 / O1_28 + O1_3p5 (Appendix — one slide only)

| PPT Slide | File |
|---|---|
| Dual-scenario results table | `results_final/scenario3/summary.csv` |
| Appendix notes | `results_final/scenario3/summary.md` |

---

## Notes on Data Integrity

- All numbers in every generated file are read directly from the verified source CSVs. No values were fabricated or estimated.
- Scenario 1 and Scenario 2 are kept completely separate in every chart and CSV. No cross-scenario data was merged.
- City_9 is described throughout as a DeepMIMO ray-traced urban scenario, not measured field data.
- SE values for Scenario 1 are taken from `comparison_v2.csv` (normalised b/s/Hz). The raw `comparison.csv` contained un-normalised values in the 1e-9 range and was not used for charts.
- Top-K search reduction refers to the reduction in the number of candidate beams physically evaluated (pilot transmissions / channel measurements), not a reduction in the neural network's internal 32-class softmax computation.
- Confidence gating is described as an accuracy/fallback trade-off throughout, not as a simple accuracy improvement.
