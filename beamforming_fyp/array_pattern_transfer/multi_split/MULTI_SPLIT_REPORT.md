# Guarded spatial-split hybrid check

This report compares the GRU-assisted hybrid with the best tracker configuration whose measured probe rate is no greater than the hybrid's rate, separately on each guarded spatial split. Each split has equal weight; target windows are not pooled. No GRU was retrained for the hybrid or noise evaluation. The 2029 and 2030 GRUs were trained on their own guarded training partitions as stride-matched references using the same model seeds (42, 123, 456); the 2026 split reuses its saved v2 logits for those seeds.

Accuracy and spectral-efficiency retention use the same scored test targets. Probe rates are divided by every held-out point processed, including history warm-up and initial segment sweeps. The hybrid is measured only on the targets with saved GRU top-8 predictions.

The included splits are 2026, 2029, and 2030. New split seeds were screened only by stride-10 test-set size before model evaluation; a minimum of 150 scored targets was required. Their stride-10 target counts are 268, 406, and 356, respectively. Other generated seeds below the threshold were excluded on sample-size grounds, before looking at model performance.

## Hybrid versus best equal-budget tracker

Cells show mean across splits ± sample standard deviation across the three split-level values. Accuracy difference is hybrid minus tracker in percentage points. The tracker configuration is selected independently per split using maximum accuracy among settings at or below the hybrid probe rate.

| Stride | Noise σ (dB) | Half | Hybrid acc. (%) | Tracker acc. (%) | Δ acc. (pp) | Hybrid SE ret. (%) | Tracker SE ret. (%) | Hybrid probes / processed point | Tracker probes / processed point | Wins / 3 splits |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 1 | 98.49 ± 0.71 | 97.00 ± 0.87 | 1.49 ± 1.30 | 99.48 ± 0.32 | 99.36 ± 0.16 | 8.11 ± 0.05 | 7.75 ± 0.00 | 2/3 |
| 1 | 0 | 2 | 98.90 ± 0.82 | 97.58 ± 0.23 | 1.31 ± 0.90 | 99.66 ± 0.29 | 99.54 ± 0.12 | 9.16 ± 0.34 | 8.48 ± 0.63 | 3/3 |
| 1 | 1 | 1 | 93.87 ± 0.08 | 93.16 ± 0.87 | 0.71 ± 0.89 | 99.12 ± 0.22 | 99.00 ± 0.13 | 8.11 ± 0.05 | 7.75 ± 0.00 | 2/3 |
| 1 | 1 | 2 | 94.22 ± 0.33 | 93.73 ± 0.40 | 0.49 ± 0.48 | 99.32 ± 0.19 | 99.18 ± 0.05 | 9.16 ± 0.35 | 8.48 ± 0.63 | 3/3 |
| 1 | 3 | 1 | 84.86 ± 0.69 | 84.27 ± 1.34 | 0.59 ± 0.79 | 96.34 ± 0.09 | 96.06 ± 0.36 | 8.11 ± 0.05 | 7.75 ± 0.00 | 2/3 |
| 1 | 3 | 2 | 85.05 ± 0.86 | 84.45 ± 1.20 | 0.60 ± 0.38 | 96.48 ± 0.14 | 96.15 ± 0.28 | 9.15 ± 0.35 | 8.48 ± 0.63 | 3/3 |
| 1 | 6 | 1 | 71.41 ± 1.53 | 70.38 ± 2.37 | 1.03 ± 1.18 | 87.40 ± 0.48 | 86.51 ± 1.11 | 8.12 ± 0.07 | 6.55 ± 1.04 | 2/3 |
| 1 | 6 | 2 | 71.21 ± 1.80 | 70.42 ± 2.35 | 0.80 ± 0.83 | 87.17 ± 0.68 | 86.59 ± 1.06 | 9.15 ± 0.35 | 7.51 ± 1.46 | 2/3 |
| 5 | 0 | 1 | 96.11 ± 3.22 | 88.50 ± 3.81 | 7.60 ± 1.20 | 98.31 ± 1.54 | 94.70 ± 1.95 | 7.03 ± 0.12 | 6.10 ± 0.26 | 3/3 |
| 5 | 0 | 2 | 96.51 ± 2.86 | 89.54 ± 3.70 | 6.97 ± 1.25 | 98.56 ± 1.25 | 95.02 ± 2.13 | 8.40 ± 0.23 | 7.79 ± 0.02 | 3/3 |
| 5 | 1 | 1 | 91.91 ± 2.71 | 85.29 ± 2.98 | 6.62 ± 0.43 | 97.98 ± 1.53 | 94.34 ± 1.70 | 7.03 ± 0.12 | 6.10 ± 0.26 | 3/3 |
| 5 | 1 | 2 | 92.24 ± 2.28 | 86.24 ± 3.11 | 6.00 ± 0.82 | 98.22 ± 1.22 | 94.80 ± 1.98 | 8.39 ± 0.23 | 7.79 ± 0.02 | 3/3 |
| 5 | 3 | 1 | 83.71 ± 2.35 | 78.78 ± 2.66 | 4.93 ± 0.31 | 95.42 ± 1.42 | 91.96 ± 1.62 | 7.03 ± 0.11 | 6.10 ± 0.26 | 3/3 |
| 5 | 3 | 2 | 83.84 ± 2.12 | 79.61 ± 2.51 | 4.24 ± 0.68 | 95.56 ± 1.20 | 92.60 ± 1.47 | 8.39 ± 0.23 | 7.16 ± 1.07 | 3/3 |
| 5 | 6 | 1 | 70.03 ± 2.58 | 67.97 ± 2.98 | 2.06 ± 0.66 | 86.11 ± 1.22 | 83.93 ± 1.57 | 7.06 ± 0.10 | 6.10 ± 0.26 | 3/3 |
| 5 | 6 | 2 | 69.68 ± 2.62 | 67.97 ± 2.98 | 1.71 ± 0.57 | 85.76 ± 1.32 | 83.93 ± 1.57 | 8.40 ± 0.22 | 6.10 ± 0.26 | 3/3 |
| 10 | 0 | 1 | 96.90 ± 2.82 | 87.97 ± 2.44 | 8.93 ± 3.76 | 98.73 ± 1.18 | 94.36 ± 1.07 | 6.60 ± 0.21 | 6.02 ± 0.04 | 3/3 |
| 10 | 0 | 2 | 96.90 ± 2.82 | 89.71 ± 4.41 | 7.19 ± 3.38 | 98.73 ± 1.18 | 95.54 ± 1.94 | 8.19 ± 0.28 | 6.62 ± 1.00 | 3/3 |
| 10 | 1 | 1 | 92.80 ± 2.37 | 84.79 ± 2.47 | 8.01 ± 3.63 | 98.28 ± 1.16 | 93.91 ± 1.23 | 6.60 ± 0.21 | 6.02 ± 0.04 | 3/3 |
| 10 | 1 | 2 | 92.80 ± 2.37 | 86.27 ± 3.46 | 6.53 ± 2.67 | 98.28 ± 1.17 | 95.05 ± 1.49 | 8.19 ± 0.28 | 7.21 ± 1.00 | 3/3 |
| 10 | 3 | 1 | 84.21 ± 2.32 | 76.87 ± 2.75 | 7.33 ± 3.06 | 95.59 ± 1.18 | 90.01 ± 1.83 | 6.60 ± 0.21 | 6.02 ± 0.04 | 3/3 |
| 10 | 3 | 2 | 84.24 ± 2.26 | 79.02 ± 3.86 | 5.22 ± 1.89 | 95.58 ± 1.18 | 91.80 ± 1.92 | 8.19 ± 0.28 | 7.21 ± 1.03 | 3/3 |
| 10 | 6 | 1 | 70.41 ± 2.24 | 65.79 ± 6.02 | 4.62 ± 3.80 | 86.42 ± 0.49 | 82.29 ± 3.07 | 6.60 ± 0.21 | 5.65 ± 0.60 | 3/3 |
| 10 | 6 | 2 | 70.16 ± 2.27 | 66.86 ± 5.73 | 3.30 ± 3.51 | 86.11 ± 0.63 | 83.35 ± 2.71 | 8.19 ± 0.28 | 6.25 ± 1.42 | 3/3 |

## Interpretation limits

The tracker configuration is selected by test accuracy under the hybrid's measured probe budget. This makes the tracker a test-set-tuned, favorable comparator; a confirmatory result should choose tracker settings on validation data and then freeze them before test evaluation. Three spatial splits provide an initial repeatability check, not broad generalization evidence. Measurement noise is synthetic, independent Gaussian dB perturbation on probed beam powers. No finite-pilot channel estimator, uplink position signaling cost, or receiver-chain noise model is included. The hybrid relies on saved GRU lists and cannot be scored at targets without them. These results do not establish journal or conference acceptance, and the paper drafts remain unchanged.

Per-split values and selected tracker settings are in [`hybrid_vs_tracker_multisplit.csv`](hybrid_vs_tracker_multisplit.csv).
