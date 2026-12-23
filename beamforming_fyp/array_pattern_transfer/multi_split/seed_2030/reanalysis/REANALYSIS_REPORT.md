# Corrected tracker cost and GRU-assisted hybrid

No model training was run. This reanalysis uses the existing v2 logits and the same guarded spatial split. The conference and journal drafts were not edited.

## Corrected tracker cost

Tracker probe cost is divided by all sampled test points on which the tracker operates, including the 10-point history warm-up, points not scored by the GRU, and each segment's initial full sweep. The `without first sweeps` column removes 32 probes per segment while retaining periodic re-sweeps.

| Stride | Half | Re-sweep | Accuracy (%) | Probes / processed point, with first sweeps | Without first sweeps |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | never | 87.33 | 3.200 | 2.979 |
| 1 | 1 | 5 | 97.37 | 8.844 | 8.624 |
| 1 | 1 | 10 | 95.35 | 5.954 | 5.734 |
| 1 | 1 | 20 | 91.65 | 4.499 | 4.279 |
| 1 | 1 | 50 | 86.98 | 3.608 | 3.388 |
| 1 | 2 | never | 89.32 | 5.186 | 4.966 |
| 1 | 2 | 5 | 97.88 | 10.441 | 10.221 |
| 1 | 2 | 10 | 96.09 | 7.750 | 7.530 |
| 1 | 2 | 20 | 92.80 | 6.395 | 6.175 |
| 1 | 2 | 50 | 89.22 | 5.566 | 5.346 |
| 5 | 1 | never | 85.81 | 3.990 | 2.898 |
| 5 | 1 | 5 | 93.32 | 8.964 | 7.872 |
| 5 | 1 | 10 | 87.01 | 6.018 | 4.926 |
| 5 | 1 | 20 | 83.41 | 4.545 | 3.453 |
| 5 | 1 | 50 | 85.81 | 4.111 | 3.018 |
| 5 | 2 | never | 87.99 | 5.922 | 4.829 |
| 5 | 2 | 5 | 93.69 | 10.553 | 9.460 |
| 5 | 2 | 10 | 88.14 | 7.810 | 6.718 |
| 5 | 2 | 20 | 87.24 | 6.439 | 5.346 |
| 5 | 2 | 50 | 87.99 | 6.034 | 4.942 |
| 10 | 1 | never | 88.76 | 4.959 | 2.797 |
| 10 | 1 | 5 | 90.17 | 8.972 | 6.811 |
| 10 | 1 | 10 | 89.89 | 6.058 | 3.896 |
| 10 | 1 | 20 | 88.76 | 5.198 | 3.036 |
| 10 | 1 | 50 | 88.76 | 4.959 | 2.797 |
| 10 | 2 | never | 86.24 | 6.824 | 4.662 |
| 10 | 2 | 5 | 90.17 | 10.560 | 8.399 |
| 10 | 2 | 10 | 89.89 | 7.847 | 5.685 |
| 10 | 2 | 20 | 86.24 | 7.046 | 4.885 |
| 10 | 2 | 50 | 86.24 | 6.824 | 4.662 |

See `accuracy_vs_probe_budget_corrected.svg` for the regenerated mean-accuracy tradeoff. GRU budget K is per scored target; tracker budget is per processed held-out point, as labeled in the figure.

## GRU-assisted hybrid

At each scored target, the hybrid probes the union of the saved GRU top 8 and the current beam plus/minus the selected half-width, then picks the candidate with the largest measured power. During unscored warm-up points it uses only local current-beam neighbors. Each segment starts with a full sweep. No periodic full sweep is used. The saved GRU lists are available only on the existing guarded test targets.

Measurement error is modeled as independent Gaussian noise in dB on each probed beam's power, multiplicative in linear power. The same per-point/per-beam noise realization is shared by tracker, hybrid, and GRU-top-8 comparisons. This is a simplified power-measurement model, not a finite-pilot or receiver-noise simulation.

### Accuracy ± standard deviation

Values below use the no-re-sweep half-width-1 tracker, the approximately 8-probe half-width-2 tracker re-swept every 10 samples, the hybrid at half-widths 1 and 2, and GRU top-8 selection from noisy measurements. Standard deviations are across five measurement-noise draws; hybrid/GRU also span five model seeds.

| Stride | Noise σ (dB) | Tracker h1, never | Tracker h2, N=10 | Hybrid h1 | Hybrid h2 | GRU top-8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 87.33 ± 0.00 | 96.09 ± 0.00 | 98.41 ± 0.09 | 98.51 ± 0.03 | 96.02 ± 0.33 |
| 1 | 1 | 84.06 ± 0.27 | 92.57 ± 0.36 | 93.81 ± 0.22 | 93.83 ± 0.23 | 91.48 ± 0.34 |
| 1 | 3 | 78.51 ± 0.40 | 83.74 ± 0.38 | 84.97 ± 0.18 | 84.97 ± 0.17 | 82.94 ± 0.23 |
| 1 | 6 | 68.87 ± 0.71 | 69.39 ± 0.58 | 71.72 ± 0.18 | 71.34 ± 0.21 | 70.74 ± 0.26 |
| 5 | 0 | 85.81 ± 0.00 | 88.14 ± 0.00 | 94.59 ± 0.34 | 94.59 ± 0.34 | 88.69 ± 0.29 |
| 5 | 1 | 83.14 ± 0.49 | 85.33 ± 0.35 | 91.54 ± 0.45 | 91.54 ± 0.45 | 85.76 ± 0.36 |
| 5 | 3 | 77.21 ± 1.34 | 79.40 ± 1.52 | 84.35 ± 0.54 | 84.35 ± 0.56 | 78.72 ± 0.30 |
| 5 | 6 | 67.79 ± 1.14 | 66.83 ± 2.29 | 71.80 ± 1.50 | 71.38 ± 1.44 | 66.73 ± 1.05 |
| 10 | 0 | 88.76 ± 0.00 | 89.89 ± 0.00 | 94.48 ± 0.14 | 94.48 ± 0.14 | 57.68 ± 1.37 |
| 10 | 1 | 86.18 ± 1.56 | 87.30 ± 1.11 | 91.22 ± 1.16 | 91.22 ± 1.16 | 56.16 ± 1.40 |
| 10 | 3 | 78.20 ± 2.75 | 80.56 ± 1.25 | 84.27 ± 1.86 | 84.27 ± 1.86 | 52.10 ± 1.58 |
| 10 | 6 | 72.58 ± 2.66 | 68.37 ± 3.53 | 72.87 ± 3.20 | 72.60 ± 3.09 | 43.45 ± 1.49 |

Probe costs for the hybrid and noisy tracker settings are in `hybrid_noise_results.csv` and `tracker_noise_results.csv`; both per-processed-point and per-scored-target rates are included. `noise_summary.csv` aggregates each tracker configuration separately.

## Scope

This is one guarded spatial split. The hybrid can only be evaluated where saved GRU predictions exist. Noise is synthetic measurement error. A multi-split result is still needed before this supports a submission claim.
