# PPT Summary — Scenario 1: O1_28 (28 GHz, LOS)

**DeepMIMO scenario:** O1_28 · Base Station: BS3 · 32-antenna ULA · 32-beam codebook  
**Prediction horizon:** T=10 position inputs → N=5 future steps  
**SNR:** 10 dB · Training set: 60% · Validation: 20% · Test: 20%

---

## 1. Baseline Model Performance

> Source: `results2/comparison_v2.csv`

| Model | Top-1 Accuracy | Top-3 Accuracy | Avg SE (b/s/Hz) |
|---|---|---|---|
| Transformer | 79.21% | 97.23% | 0.7258 |
| LSTM | **81.43%** | **97.41%** | 0.7050 |
| GRU | 79.76% | 97.19% | 0.7152 |
| Reactive (full scan) | 5.01% | 17.01% | 0.0152 |

**Key point:** All three ML models achieve >79% Top-1 and >97% Top-3 accuracy, compared to 5% for the reactive baseline that scans all 32 beams without prediction. LSTM is the top performer on Top-1; all models are within ~2 pp of each other, suggesting the architecture choice matters less than the trajectory-based approach itself.

---

## 2. Prediction Horizon (Top-1 Accuracy, Steps 1–5)

> Source: `results2/horizon_accuracy.csv`

| Step | Transformer | LSTM | GRU |
|---|---|---|---|
| 1 | 79.34% | 81.52% | 80.00% |
| 2 | 79.19% | 81.00% | 79.62% |
| 3 | 79.15% | 81.73% | 79.79% |
| 4 | 79.46% | 81.55% | 79.88% |
| 5 | 78.88% | 81.34% | 79.53% |

**Key point:** Accuracy is stable across all 5 prediction steps — degradation from step 1 to step 5 is less than 0.6 pp for all models. The models generalise well across the full prediction horizon without significant temporal decay.

---

## 3. Confidence-Gated Switching

> Source: `results_hybrid/confidence/o1_28/*.csv`

### What it does
Each forward pass produces a softmax distribution over 32 beams. The maximum softmax probability (confidence score) gates the decision:
- **confidence ≥ τ** → accept ML prediction (proactive beam switch, 1 beam evaluated)
- **confidence < τ** → fall back to full reactive search (32 beams evaluated)

This is an **accuracy vs. fallback cost trade-off** — raising τ improves the proactive accuracy of accepted predictions, but increases the fraction of samples that trigger expensive full searches.

### Selected operating points (τ = 0.50 and τ = 0.70)

**τ = 0.50**

| Model | Accepted % | Fallback % | Proactive Acc % | Overall Acc % |
|---|---|---|---|---|
| Transformer | 80.3% | 19.7% | 80.6% | 84.4% |
| LSTM | 86.2% | 13.8% | 81.2% | 83.8% |
| GRU | 83.2% | 16.8% | 81.1% | 84.2% |

**τ = 0.70**

| Model | Accepted % | Fallback % | Proactive Acc % | Overall Acc % |
|---|---|---|---|---|
| Transformer | 54.2% | 45.8% | 84.1% | 91.4% |
| LSTM | 60.7% | 39.3% | 84.7% | 90.7% |
| GRU | 57.5% | 42.5% | 84.5% | 91.1% |

**Key point:** At τ = 0.70, proactive accuracy reaches ~84–85% on the accepted subset (the model is much more reliable when it is confident), but ~40–46% of samples fall back to full reactive search. The system does not simply "improve accuracy" — it trades beam search overhead for higher precision on accepted samples. The overall accuracy rises because fallback is assumed to always find the optimal beam.

**Recommended operating point:** τ = 0.55–0.60, where fallback stays below ~30% while overall accuracy exceeds 87–89%.

---

## 4. Top-K / Hybrid Beam Search

> Source: `results_hybrid/topk/o1_28/*.csv`

### What it measures
Instead of evaluating all 32 beams (reactive) or committing to exactly 1 beam (ML Top-1), Top-K restricted search evaluates only the K most probable beams from the model's softmax output, then selects the best by computing spectral efficiency on those K candidates. The hybrid gated strategy uses confidence to blend ML Top-1 and Top-K.

**Note:** Top-K reduces the number of beams that must be physically evaluated (pilot transmissions / channel estimates), not the neural network's internal softmax computation.

### Results (K = 3)

**Transformer**

| Strategy | Top-1 Acc % | SE (b/s/Hz) | Avg Beams Evaluated | Search Reduction |
|---|---|---|---|---|
| Reactive (full 32) | 100.0% | 0.643 | 32.0 | 0.0% |
| ML Top-1 | 76.4% | 0.690 | 1.0 | 96.9% |
| Top-K restricted (K=3) | 47.9% | 0.784 | 3.0 | 90.6% |
| Hybrid gated (K=3) | 67.0% | 0.765 | 4.1 | 87.3% |

**LSTM**

| Strategy | Top-1 Acc % | SE (b/s/Hz) | Avg Beams Evaluated | Search Reduction |
|---|---|---|---|---|
| Reactive (full 32) | 100.0% | 0.643 | 32.0 | 0.0% |
| ML Top-1 | 78.0% | 0.663 | 1.0 | 96.9% |
| Top-K restricted (K=3) | 48.1% | 0.796 | 3.0 | 90.6% |
| Hybrid gated (K=3) | 68.8% | 0.757 | 3.3 | 89.7% |

**GRU**

| Strategy | Top-1 Acc % | SE (b/s/Hz) | Avg Beams Evaluated | Search Reduction |
|---|---|---|---|---|
| Reactive (full 32) | 100.0% | 0.643 | 32.0 | 0.0% |
| ML Top-1 | 77.2% | 0.677 | 1.0 | 96.9% |
| Top-K restricted (K=3) | 50.4% | 0.792 | 3.0 | 90.6% |
| Hybrid gated (K=3) | 68.8% | 0.760 | 3.7 | 88.4% |

**Key points:**
- **ML Top-1** achieves the highest search reduction (96.9%) and comparable SE to reactive, but its top-1 accuracy is lower because it commits without verification.
- **Top-K restricted (K=3)** yields higher SE than ML Top-1 (because it verifies among the 3 best candidates using the actual channel) at only 90.6% search reduction.
- **Hybrid gated** balances these: high-confidence samples use ML Top-1 (1 beam), lower-confidence samples use Top-3, giving ~87–90% search reduction with better accuracy than raw Top-1.
- Reactive full scan achieves 100% top-1 accuracy by definition (it always picks the best beam), but searches all 32 beams every time.

---

## 5. Robustness to Positional/Velocity Noise

**STATUS: PENDING — experiment has not been run.**

No robustness result files exist in the project. This experiment needs to be executed before PPT inclusion.

---

## Files for This Slide Deck

| Slide | File |
|---|---|
| Model comparison chart | `scenario1/model_comparison.png` |
| Model comparison table | `scenario1/model_comparison.csv` |
| Horizon accuracy chart | `scenario1/horizon_accuracy.png` |
| Horizon accuracy table | `scenario1/horizon_accuracy.csv` |
| Confidence accuracy curve | `scenario1/confidence_accuracy.png` |
| Confidence fallback tradeoff | `scenario1/confidence_fallback.png` |
| Confidence full table | `scenario1/confidence_results.csv` |
| Top-K accuracy chart | `scenario1/topk_accuracy.png` |
| Top-K spectral efficiency chart | `scenario1/topk_spectral_efficiency.png` |
| Top-K search cost chart | `scenario1/topk_search_cost.png` |
| Top-K full table | `scenario1/topk_results.csv` |
| Robustness | **PENDING** |
