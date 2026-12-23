# Corrected tracker cost and GRU-assisted hybrid

No model training was run. This reanalysis uses the existing v2 logits and the same guarded spatial split. The conference and journal drafts were not edited.

## Corrected tracker cost

Tracker probe cost is divided by all sampled test points on which the tracker operates, including the 10-point history warm-up, points not scored by the GRU, and each segment's initial full sweep. The `without first sweeps` column removes 32 probes per segment while retaining periodic re-sweeps.

| Stride | Half | Re-sweep | Accuracy (%) | Probes / processed point, with first sweeps | Without first sweeps |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | never | 75.60 | 3.168 | 2.983 |
| 1 | 1 | 5 | 97.54 | 8.840 | 8.654 |
| 1 | 1 | 10 | 96.00 | 5.945 | 5.760 |
| 1 | 1 | 20 | 92.97 | 4.503 | 4.318 |
| 1 | 1 | 50 | 86.31 | 3.598 | 3.413 |
| 1 | 2 | never | 79.58 | 5.157 | 4.971 |
| 1 | 2 | 5 | 98.36 | 10.437 | 10.252 |
| 1 | 2 | 10 | 97.08 | 7.742 | 7.557 |
| 1 | 2 | 20 | 94.22 | 6.400 | 6.214 |
| 1 | 2 | 50 | 89.04 | 5.557 | 5.371 |
| 5 | 1 | never | 65.29 | 3.835 | 2.914 |
| 5 | 1 | 5 | 94.02 | 8.941 | 8.019 |
| 5 | 1 | 10 | 84.98 | 5.970 | 5.048 |
| 5 | 1 | 20 | 80.92 | 4.525 | 3.603 |
| 5 | 1 | 50 | 64.06 | 4.048 | 3.126 |
| 5 | 2 | never | 71.80 | 5.778 | 4.856 |
| 5 | 2 | 5 | 95.48 | 10.531 | 9.609 |
| 5 | 2 | 10 | 86.74 | 7.765 | 6.844 |
| 5 | 2 | 20 | 84.44 | 6.420 | 5.498 |
| 5 | 2 | 50 | 70.57 | 5.975 | 5.053 |
| 10 | 1 | never | 61.33 | 4.656 | 2.829 |
| 10 | 1 | 5 | 82.02 | 8.889 | 7.062 |
| 10 | 1 | 10 | 85.22 | 6.024 | 4.196 |
| 10 | 1 | 20 | 71.67 | 5.077 | 3.249 |
| 10 | 1 | 50 | 61.33 | 4.656 | 2.829 |
| 10 | 2 | never | 63.55 | 6.542 | 4.714 |
| 10 | 2 | 5 | 82.02 | 10.483 | 8.655 |
| 10 | 2 | 10 | 85.22 | 7.815 | 5.987 |
| 10 | 2 | 20 | 73.40 | 6.934 | 5.106 |
| 10 | 2 | 50 | 63.55 | 6.542 | 4.714 |

See `accuracy_vs_probe_budget_corrected.svg` for the regenerated mean-accuracy tradeoff. GRU budget K is per scored target; tracker budget is per processed held-out point, as labeled in the figure.

## GRU-assisted hybrid

At each scored target, the hybrid probes the union of the saved GRU top 8 and the current beam plus/minus the selected half-width, then picks the candidate with the largest measured power. During unscored warm-up points it uses only local current-beam neighbors. Each segment starts with a full sweep. No periodic full sweep is used. The saved GRU lists are available only on the existing guarded test targets.

Measurement error is modeled as independent Gaussian noise in dB on each probed beam's power, multiplicative in linear power. The same per-point/per-beam noise realization is shared by tracker, hybrid, and GRU-top-8 comparisons. This is a simplified power-measurement model, not a finite-pilot or receiver-noise simulation.

### Accuracy ± standard deviation

Values below use the no-re-sweep half-width-1 tracker, the approximately 8-probe half-width-2 tracker re-swept every 10 samples, the hybrid at half-widths 1 and 2, and GRU top-8 selection from noisy measurements. Standard deviations are across five measurement-noise draws; hybrid/GRU also span five model seeds.

| Stride | Noise σ (dB) | Tracker h1, never | Tracker h2, N=10 | Hybrid h1 | Hybrid h2 | GRU top-8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 75.60 ± 0.00 | 97.08 ± 0.00 | 99.24 ± 0.00 | 99.84 ± 0.00 | 97.64 ± 0.02 |
| 1 | 1 | 72.92 ± 1.53 | 92.75 ± 0.36 | 93.96 ± 0.23 | 94.42 ± 0.14 | 92.49 ± 0.15 |
| 1 | 3 | 68.25 ± 1.69 | 83.27 ± 0.44 | 84.12 ± 0.29 | 84.23 ± 0.25 | 82.82 ± 0.30 |
| 1 | 6 | 61.80 ± 2.43 | 68.34 ± 0.56 | 69.75 ± 0.41 | 69.35 ± 0.40 | 69.26 ± 0.39 |
| 5 | 0 | 65.29 ± 0.00 | 86.74 ± 0.00 | 93.92 ± 2.96 | 95.15 ± 2.53 | 91.09 ± 2.83 |
| 5 | 1 | 63.92 ± 1.05 | 83.69 ± 0.48 | 89.41 ± 2.54 | 90.39 ± 2.12 | 86.78 ± 2.56 |
| 5 | 3 | 59.85 ± 2.28 | 77.15 ± 0.82 | 81.10 ± 1.79 | 81.51 ± 1.57 | 78.32 ± 1.99 |
| 5 | 6 | 52.25 ± 4.03 | 64.43 ± 1.65 | 67.06 ± 1.85 | 66.67 ± 1.73 | 64.96 ± 1.74 |
| 10 | 0 | 61.33 ± 0.00 | 85.22 ± 0.00 | 96.22 ± 1.68 | 96.22 ± 1.68 | 87.60 ± 1.87 |
| 10 | 1 | 59.01 ± 0.93 | 82.41 ± 1.04 | 91.66 ± 1.69 | 91.66 ± 1.67 | 83.91 ± 1.66 |
| 10 | 3 | 54.58 ± 1.98 | 74.58 ± 2.09 | 81.86 ± 1.66 | 81.97 ± 1.62 | 76.60 ± 1.64 |
| 10 | 6 | 46.26 ± 4.44 | 60.59 ± 1.92 | 68.47 ± 2.62 | 68.13 ± 2.61 | 65.16 ± 2.99 |

Probe costs for the hybrid and noisy tracker settings are in `hybrid_noise_results.csv` and `tracker_noise_results.csv`; both per-processed-point and per-scored-target rates are included. `noise_summary.csv` aggregates each tracker configuration separately.

## Scope

This is one guarded spatial split. The hybrid can only be evaluated where saved GRU predictions exist. Noise is synthetic measurement error. A multi-split result is still needed before this supports a submission claim.
