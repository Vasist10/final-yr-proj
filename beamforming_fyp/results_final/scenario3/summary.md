# Scenario 3 — O1_28 + O1_3p5 (Appendix / Optional)

**DeepMIMO scenarios merged:** O1_28 + O1_3p5 · Base Station: BS3 · 32-beam codebook  
**Config:** Larger Transformer (d_model=256, 8 heads, 4 layers), 150 epochs, batch 128  
**Purpose:** Test whether training on two merged DeepMIMO environments improves generalisation

> This scenario is appendix-only. Do not present alongside Scenario 1 (O1_28) charts.  
> Source: `results3/comparison.csv`

---

## Model Comparison

| Model | Top-1 Accuracy | Top-3 Accuracy | Avg SE (b/s/Hz) | Avg Epoch Time (s) | Best Val Loss |
|---|---|---|---|---|---|
| Transformer | 78.07% | 97.05% | 0.7113 | 14.0 | 0.7926 |
| LSTM | **81.49%** | **97.73%** | 0.7098 | 8.3 | 0.6921 |
| GRU | 80.94% | 97.39% | 0.7154 | 11.2 | 0.7196 |
| Reactive | 5.76% | 17.11% | 0.0167 | — | — |

---

## Observations

- Top-1 accuracy is marginally lower than Scenario 1 for Transformer (78.1% vs 79.2%), approximately equal for LSTM (81.5% vs 81.4%), and slightly higher for GRU (80.9% vs 79.8%).
- The dual-scenario training did not produce a clear, consistent improvement over single-scenario training on the O1_28 test set. Gains and losses are within ~1–2 pp.
- Epoch times are significantly longer (Transformer: 14s vs 4.5s in Scenario 1) due to the larger dataset from merging two scenarios.
- No confidence or Top-K evaluation was run for Scenario 3.

---

## Availability of Results

| Experiment | Status |
|---|---|
| Model comparison | **Available** — `scenario3/summary.csv` |
| Prediction horizon | **Not run** |
| Confidence gating | **Not run** |
| Top-K beam search | **Not run** |
| Robustness | **Not run** |

---

## PPT Usage

Use as a single appendix slide only. Suggested framing:

> "We also trained on two merged DeepMIMO scenarios (O1_28 + O1_3p5) to test cross-environment generalisation. Results were comparable to single-scenario training, with no consistent accuracy benefit, at the cost of significantly longer training time. Full evaluation (confidence gating, Top-K) was not conducted for this configuration."
