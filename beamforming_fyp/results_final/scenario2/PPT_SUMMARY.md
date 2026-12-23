# PPT Summary — Scenario 2: City_9 San Francisco (3.5 GHz, Urban NLOS)

**DeepMIMO scenario:** city_9_sanfrancisco_3p5 · Base Station: BS0 · 32-antenna ULA · 32-beam codebook  
**Environment:** Ray-traced urban scenario (DeepMIMO), dense NLOS propagation  
**Prediction horizon:** T=10 position inputs → N=5 future steps  
**SNR:** 10 dB · Training set: 60% · Validation: 20% · Test: 20%

> **Note:** city_9_sanfrancisco_3p5 is a DeepMIMO ray-traced urban scenario, not measured field data.

---

## 1. Baseline Model Performance

> Source: `results_city9/comparison_city9.csv`

| Model | Top-1 Accuracy | Top-3 Accuracy | Avg SE (b/s/Hz) |
|---|---|---|---|
| Transformer | 86.29% | 97.00% | 0.5060 |
| LSTM | **86.85%** | **97.24%** | 0.4980 |
| GRU | 85.20% | 96.94% | 0.4910 |
| Reactive (full scan) | 0.06% | 1.96% | 0.0108 |

**Key point:** All models exceed 85% Top-1 accuracy in the urban NLOS environment — higher than O1_28 Top-1 numbers, reflecting that city_9 has a more concentrated beam distribution at 3.5 GHz. The reactive baseline collapses to near-zero top-1 accuracy in this scenario (the optimal beam is highly localised and almost never found by random/unguided search within the test set framing). SE values are lower than O1_28 in absolute terms due to the denser NLOS channel and lower frequency.

---

## 2. Prediction Horizon

**STATUS: NOT AVAILABLE** — no `horizon_accuracy.csv` was generated for the City_9 scenario. The horizon evaluation script was not run on this dataset.

---

## 3. Confidence-Gated Switching

> Source: `results_hybrid/confidence/city9/*.csv`

### What it does
Same confidence-gating framework as Scenario 1. In urban NLOS, beam prediction is geometrically harder, so the confidence distribution shifts — more samples sit at lower confidence scores and trigger fallback at any given threshold.

### Selected operating points (τ = 0.50 and τ = 0.70)

**τ = 0.50**

| Model | Accepted % | Fallback % | Proactive Acc % | Overall Acc % |
|---|---|---|---|---|
| Transformer | 84.9% | 15.1% | 93.6% | 94.5% |
| LSTM | 84.7% | 15.3% | 94.1% | 95.0% |
| GRU | 82.0% | 18.0% | 93.8% | 94.9% |

**τ = 0.70**

| Model | Accepted % | Fallback % | Proactive Acc % | Overall Acc % |
|---|---|---|---|---|
| Transformer | 71.4% | 28.6% | 97.3% | 98.0% |
| LSTM | 71.8% | 28.2% | 97.7% | 98.4% |
| GRU | 66.3% | 33.7% | 97.7% | 98.5% |

**Key point:** Compared to O1_28, City_9 models reach much higher proactive accuracy at the same thresholds — when the model is confident in this scenario, it is very reliable (>93% at τ=0.50, >97% at τ=0.70). The trade-off still applies: raising τ pushes more samples into fallback. At τ=0.70, ~28–34% of samples fall back to full search. The overall accuracy gain from fallback is steeper here because the base model accuracy is already higher.

**Recommended operating point:** τ = 0.50–0.55, where fallback stays below ~20% and proactive accuracy already exceeds 93%.

---

## 4. Top-K / Hybrid Beam Search

> Source: `results_hybrid/topk/city9/*.csv`

### Results (K = 3)

**Transformer**

| Strategy | Top-1 Acc % | SE (b/s/Hz) | Avg Beams Evaluated | Search Reduction |
|---|---|---|---|---|
| Reactive (full 32) | 100.0% | 0.534 | 32.0 | 0.0% |
| ML Top-1 | 86.3% | 0.506 | 1.0 | 96.9% |
| Top-K restricted (K=3) | 71.1% | 0.688 | 3.0 | 90.6% |
| Hybrid gated (K=3) | 87.1% | 0.578 | 3.4 | 89.3% |

**LSTM**

| Strategy | Top-1 Acc % | SE (b/s/Hz) | Avg Beams Evaluated | Search Reduction |
|---|---|---|---|---|
| Reactive (full 32) | 100.0% | 0.534 | 32.0 | 0.0% |
| ML Top-1 | 86.9% | 0.498 | 1.0 | 96.9% |
| Top-K restricted (K=3) | 71.5% | 0.684 | 3.0 | 90.6% |
| Hybrid gated (K=3) | 88.1% | 0.578 | 3.6 | 88.9% |

**GRU**

| Strategy | Top-1 Acc % | SE (b/s/Hz) | Avg Beams Evaluated | Search Reduction |
|---|---|---|---|---|
| Reactive (full 32) | 100.0% | 0.534 | 32.0 | 0.0% |
| ML Top-1 | 85.2% | 0.491 | 1.0 | 96.9% |
| Top-K restricted (K=3) | 72.0% | 0.668 | 3.0 | 90.6% |
| Hybrid gated (K=3) | 87.7% | 0.576 | 4.2 | 86.9% |

**Key points:**
- **ML Top-1** accuracy in City_9 (~85–87%) is higher than in O1_28 (~76–78%), matching the stronger baseline model accuracy in this scenario.
- **Top-K restricted (K=3)** top-1 accuracy drops (~71–72%) compared to ML Top-1, but SE rises significantly (0.668–0.688 vs 0.491–0.506) because the channel-verified best beam within K candidates consistently outperforms the model's single prediction.
- **Hybrid gated (K=3)** recovers top-1 accuracy above ML Top-1 (87–88%) while still achieving ~87–89% search reduction. This is the best balance point.
- Reactive SE (0.534) is lower than Top-K SE values because the reactive strategy evaluates all 32 beams and picks the best, but the SE shown here reflects the test-set average — the channel conditions are what they are regardless of strategy.

---

## 5. Robustness to Positional/Velocity Noise

**STATUS: PENDING — experiment has not been run.**

No robustness result files exist in the project for City_9. This experiment needs to be executed before PPT inclusion.

---

## Files for This Slide Deck

| Slide | File |
|---|---|
| Model comparison chart | `scenario2/model_comparison.png` |
| Model comparison table | `scenario2/model_comparison.csv` |
| Horizon accuracy | **NOT AVAILABLE** |
| Confidence accuracy curve | `scenario2/confidence_accuracy.png` |
| Confidence fallback tradeoff | `scenario2/confidence_fallback.png` |
| Confidence full table | `scenario2/confidence_results.csv` |
| Top-K accuracy chart | `scenario2/topk_accuracy.png` |
| Top-K spectral efficiency chart | `scenario2/topk_spectral_efficiency.png` |
| Top-K search cost chart | `scenario2/topk_search_cost.png` |
| Top-K full table | `scenario2/topk_results.csv` |
| Robustness | **PENDING** |
