# Corrected tracker cost and GRU-assisted hybrid

No model training was run. This reanalysis uses the existing v2 logits and the same guarded spatial split. The conference and journal drafts were not edited.

## Corrected tracker cost

Tracker probe cost is divided by all sampled test points on which the tracker operates, including the 10-point history warm-up, points not scored by the GRU, and each segment's initial full sweep. The `without first sweeps` column removes 32 probes per segment while retaining periodic re-sweeps.

| Stride | Half | Re-sweep | Accuracy (%) | Probes / processed point, with first sweeps | Without first sweeps |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | never | 87.23 | 3.174 | 2.982 |
| 1 | 1 | 5 | 97.52 | 8.852 | 8.660 |
| 1 | 1 | 10 | 96.01 | 5.953 | 5.762 |
| 1 | 1 | 20 | 94.56 | 4.514 | 4.323 |
| 1 | 1 | 50 | 89.65 | 3.606 | 3.414 |
| 1 | 2 | never | 90.65 | 5.162 | 4.970 |
| 1 | 2 | 5 | 98.82 | 10.448 | 10.257 |
| 1 | 2 | 10 | 97.84 | 7.749 | 7.558 |
| 1 | 2 | 20 | 96.79 | 6.410 | 6.218 |
| 1 | 2 | 50 | 94.15 | 5.564 | 5.372 |
| 5 | 1 | never | 81.41 | 3.860 | 2.911 |
| 5 | 1 | 5 | 93.64 | 9.002 | 8.053 |
| 5 | 1 | 10 | 89.66 | 6.001 | 5.052 |
| 5 | 1 | 20 | 85.79 | 4.501 | 3.552 |
| 5 | 1 | 50 | 83.60 | 3.961 | 3.012 |
| 5 | 2 | never | 85.59 | 5.801 | 4.852 |
| 5 | 2 | 5 | 96.62 | 10.588 | 9.640 |
| 5 | 2 | 10 | 93.74 | 7.794 | 6.845 |
| 5 | 2 | 20 | 92.54 | 6.397 | 5.448 |
| 5 | 2 | 50 | 87.77 | 5.895 | 4.946 |
| 10 | 1 | never | 79.85 | 4.704 | 2.824 |
| 10 | 1 | 5 | 92.16 | 8.947 | 7.067 |
| 10 | 1 | 10 | 88.81 | 5.974 | 4.093 |
| 10 | 1 | 20 | 79.10 | 4.904 | 3.024 |
| 10 | 1 | 50 | 79.85 | 4.704 | 2.824 |
| 10 | 2 | never | 79.48 | 6.586 | 4.706 |
| 10 | 2 | 5 | 95.15 | 10.537 | 8.657 |
| 10 | 2 | 10 | 94.03 | 7.768 | 5.888 |
| 10 | 2 | 20 | 82.84 | 6.773 | 4.893 |
| 10 | 2 | 50 | 79.48 | 6.586 | 4.706 |

See `accuracy_vs_probe_budget_corrected.svg` for the regenerated mean-accuracy tradeoff. GRU budget K is per scored target; tracker budget is per processed held-out point, as labeled in the figure.

## GRU-assisted hybrid

At each scored target, the hybrid probes the union of the saved GRU top 8 and the current beam plus/minus the selected half-width, then picks the candidate with the largest measured power. During unscored warm-up points it uses only local current-beam neighbors. Each segment starts with a full sweep. No periodic full sweep is used. The saved GRU lists are available only on the existing guarded test targets.

Measurement error is modeled as independent Gaussian noise in dB on each probed beam's power, multiplicative in linear power. The same per-point/per-beam noise realization is shared by tracker, hybrid, and GRU-top-8 comparisons. This is a simplified power-measurement model, not a finite-pilot or receiver-noise simulation.

### Accuracy ± standard deviation

Values below use the no-re-sweep half-width-1 tracker, the approximately 8-probe half-width-2 tracker re-swept every 10 samples, the hybrid at half-widths 1 and 2, and GRU top-8 selection from noisy measurements. Standard deviations are across five measurement-noise draws; hybrid/GRU also span five model seeds.

| Stride | Noise σ (dB) | Tracker h1, never | Tracker h2, N=10 | Hybrid h1 | Hybrid h2 | GRU top-8 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 87.23 ± 0.00 | 97.84 ± 0.00 | 97.83 ± 0.98 | 98.35 ± 0.38 | 95.96 ± 1.23 |
| 1 | 1 | 84.55 ± 0.30 | 94.16 ± 0.19 | 93.84 ± 0.87 | 94.40 ± 0.29 | 92.11 ± 1.13 |
| 1 | 3 | 78.98 ± 0.65 | 85.78 ± 0.57 | 85.48 ± 0.64 | 85.94 ± 0.26 | 84.13 ± 0.90 |
| 1 | 6 | 70.45 ± 1.80 | 73.02 ± 0.26 | 72.76 ± 0.45 | 72.94 ± 0.43 | 72.06 ± 0.76 |
| 5 | 0 | 81.41 ± 0.00 | 93.74 ± 0.00 | 99.80 ± 0.00 | 99.80 ± 0.00 | 89.26 ± 0.22 |
| 5 | 1 | 78.59 ± 0.40 | 89.70 ± 0.23 | 94.79 ± 0.49 | 94.79 ± 0.49 | 84.74 ± 0.44 |
| 5 | 3 | 73.38 ± 0.93 | 82.17 ± 1.01 | 85.67 ± 0.67 | 85.67 ± 0.67 | 76.41 ± 0.84 |
| 5 | 6 | 64.00 ± 2.14 | 69.80 ± 1.10 | 71.22 ± 1.35 | 70.99 ± 1.26 | 64.21 ± 1.17 |
| 10 | 0 | 79.85 ± 0.00 | 94.03 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 93.81 ± 4.06 |
| 10 | 1 | 79.33 ± 4.98 | 89.10 ± 0.89 | 95.52 ± 0.72 | 95.52 ± 0.72 | 89.63 ± 3.89 |
| 10 | 3 | 75.45 ± 5.47 | 81.87 ± 1.90 | 86.49 ± 1.26 | 86.49 ± 1.26 | 80.90 ± 3.82 |
| 10 | 6 | 62.24 ± 6.65 | 66.87 ± 2.38 | 69.90 ± 1.94 | 69.75 ± 1.69 | 65.46 ± 3.64 |

Probe costs for the hybrid and noisy tracker settings are in `hybrid_noise_results.csv` and `tracker_noise_results.csv`; both per-processed-point and per-scored-target rates are included. `noise_summary.csv` aggregates each tracker configuration separately.

## Scope

This is one guarded spatial split. The hybrid can only be evaluated where saved GRU predictions exist. Noise is synthetic measurement error. A multi-split result is still needed before this supports a submission claim.
