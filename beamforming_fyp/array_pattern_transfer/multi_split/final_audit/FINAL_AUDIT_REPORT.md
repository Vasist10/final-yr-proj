# Matched-target hybrid and tracker audit

This audit uses the same scored test targets for each hybrid and its frozen tracker comparator. Probe cost is divided by that shared scored-target count. The reported total includes startup sweeps and maintenance probes on unscored points; startup sweeps, scored-point probes, and unscored non-startup probes are also broken out. Accuracy and SE retention are scored only on the shared targets.

Scored test targets by split at strides 1/5/10 are 2026: 7,810/1,006/268; 2029: 9,978/1,305/406; and 2030: 10,849/1,332/356.

No tracker configuration was selected on test data. For each split, stride, hybrid candidate source, and half-width, the tracker was selected on validation data by maximum accuracy subject to total validation probes per scored target no greater than the hybrid's validation cost. That choice was then frozen for test. Each tracker result appears as `frozen_tracker_for_<method>` in the raw CSV.

Averaged results give each spatial split equal weight. Within each split, GRU rows average that split's model seeds; noisy rows also average five noise realizations. At zero noise, one identical realization is retained to avoid artificial zero-variance replication.

## Noise-free candidate-source comparison

Each cell is mean across three splits ± sample SD across split-level means. Probe cost is total probes per scored target, including startup and unscored maintenance. The three learned/non-learned sources share the same online rule: choose the highest measured-power candidate from source top-8 ∪ current-beam neighborhood.

| Stride | Half | Source | Accuracy (%) | SE retention (%) | Total probes / scored target | Startup probes / target | Probes at scored points / target | Other unscored probes / target |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | GRU top-8 | 98.49 ± 0.71 | 99.48 ± 0.32 | 8.86 ± 0.07 | 0.22 ± 0.02 | 8.39 ± 0.05 | 0.26 ± 0.01 |
| 1 | 1 | Every fourth beam | 89.11 ± 4.11 | 94.90 ± 1.76 | 10.66 ± 0.09 | 0.22 ± 0.02 | 10.19 ± 0.06 | 0.26 ± 0.01 |
| 1 | 1 | Training-frequency top-8 | 91.73 ± 3.35 | 96.74 ± 1.57 | 9.91 ± 0.12 | 0.22 ± 0.02 | 9.43 ± 0.15 | 0.26 ± 0.01 |
| 1 | 1 | 8-NN top-8 | 89.58 ± 0.55 | 95.75 ± 0.54 | 10.47 ± 0.13 | 0.22 ± 0.02 | 9.99 ± 0.10 | 0.26 ± 0.01 |
| 1 | 2 | GRU top-8 | 98.90 ± 0.82 | 99.66 ± 0.29 | 10.02 ± 0.39 | 0.22 ± 0.02 | 9.37 ± 0.37 | 0.43 ± 0.02 |
| 1 | 2 | Every fourth beam | 92.58 ± 4.37 | 96.96 ± 1.84 | 12.45 ± 0.03 | 0.22 ± 0.02 | 11.81 ± 0.05 | 0.43 ± 0.02 |
| 1 | 2 | Training-frequency top-8 | 93.21 ± 3.81 | 97.30 ± 1.73 | 11.29 ± 0.16 | 0.22 ± 0.02 | 10.64 ± 0.20 | 0.43 ± 0.02 |
| 1 | 2 | 8-NN top-8 | 91.70 ± 0.66 | 96.60 ± 0.20 | 12.35 ± 0.13 | 0.22 ± 0.02 | 11.71 ± 0.11 | 0.43 ± 0.02 |
| 1 | 1 | Frozen validation tracker for GRU h1 | 96.59 ± 0.70 | 99.33 ± 0.22 | 8.47 ± 0.06 | 0.22 | 7.77 | 0.48 |
| 1 | 2 | Frozen validation tracker for GRU h2 | 96.90 ± 0.73 | 99.37 ± 0.17 | 8.87 ± 0.69 | 0.22 | 8.14 | 0.51 |
| 5 | 1 | GRU top-8 | 96.11 ± 3.22 | 98.31 ± 1.54 | 12.16 ± 0.33 | 1.71 ± 0.23 | 8.42 ± 0.18 | 2.03 ± 0.18 |
| 5 | 1 | Every fourth beam | 86.85 ± 3.30 | 93.03 ± 1.42 | 13.95 ± 0.47 | 1.71 ± 0.23 | 10.20 ± 0.08 | 2.03 ± 0.18 |
| 5 | 1 | Training-frequency top-8 | 92.39 ± 0.61 | 96.85 ± 0.05 | 13.09 ± 0.40 | 1.71 ± 0.23 | 9.35 ± 0.19 | 2.03 ± 0.18 |
| 5 | 1 | 8-NN top-8 | 84.57 ± 1.18 | 92.48 ± 0.92 | 13.71 ± 0.58 | 1.71 ± 0.23 | 9.97 ± 0.24 | 2.03 ± 0.18 |
| 5 | 2 | GRU top-8 | 96.51 ± 2.86 | 98.56 ± 1.25 | 14.51 ± 0.25 | 1.71 ± 0.23 | 9.42 ± 0.36 | 3.38 ± 0.29 |
| 5 | 2 | Every fourth beam | 90.75 ± 4.66 | 95.70 ± 2.25 | 16.88 ± 0.46 | 1.71 ± 0.23 | 11.79 ± 0.08 | 3.38 ± 0.29 |
| 5 | 2 | Training-frequency top-8 | 93.84 ± 1.61 | 97.49 ± 0.51 | 15.50 ± 0.49 | 1.71 ± 0.23 | 10.41 ± 0.18 | 3.38 ± 0.29 |
| 5 | 2 | 8-NN top-8 | 87.81 ± 1.22 | 94.02 ± 0.94 | 16.60 ± 0.71 | 1.71 ± 0.23 | 11.51 ± 0.33 | 3.38 ± 0.29 |
| 5 | 1 | Frozen validation tracker for GRU h1 | 79.89 ± 11.45 | 88.87 ± 8.04 | 10.18 ± 0.70 | 1.76 | 5.00 | 3.42 |
| 5 | 2 | Frozen validation tracker for GRU h2 | 84.48 ± 11.33 | 91.75 ± 7.56 | 11.92 ± 3.05 | 1.71 | 6.49 | 3.72 |
| 10 | 1 | GRU top-8 | 96.90 ± 2.82 | 98.73 ± 1.18 | 20.59 ± 2.41 | 6.14 ± 1.20 | 8.65 ± 0.39 | 5.79 ± 0.98 |
| 10 | 1 | Every fourth beam | 84.89 ± 13.54 | 92.54 ± 7.68 | 22.16 ± 2.23 | 6.14 ± 1.20 | 10.23 ± 0.14 | 5.79 ± 0.98 |
| 10 | 1 | Training-frequency top-8 | 92.80 ± 2.81 | 97.04 ± 1.07 | 21.14 ± 2.10 | 6.14 ± 1.20 | 9.20 ± 0.18 | 5.79 ± 0.98 |
| 10 | 1 | 8-NN top-8 | 79.51 ± 8.12 | 89.88 ± 4.59 | 22.15 ± 2.42 | 6.14 ± 1.20 | 10.22 ± 0.36 | 5.79 ± 0.98 |
| 10 | 2 | GRU top-8 | 96.90 ± 2.82 | 98.73 ± 1.18 | 25.53 ± 2.79 | 6.14 ± 1.20 | 9.74 ± 0.53 | 9.65 ± 1.63 |
| 10 | 2 | Every fourth beam | 84.39 ± 12.72 | 92.23 ± 7.21 | 27.56 ± 2.72 | 6.14 ± 1.20 | 11.77 ± 0.13 | 9.65 ± 1.63 |
| 10 | 2 | Training-frequency top-8 | 92.63 ± 2.33 | 97.02 ± 1.00 | 25.88 ± 2.67 | 6.14 ± 1.20 | 10.09 ± 0.12 | 9.65 ± 1.63 |
| 10 | 2 | 8-NN top-8 | 79.61 ± 7.74 | 89.76 ± 4.39 | 27.43 ± 3.02 | 6.14 ± 1.20 | 11.64 ± 0.38 | 9.65 ± 1.63 |
| 10 | 1 | Frozen validation tracker for GRU h1 | 74.89 ± 16.04 | 85.99 ± 10.72 | 20.52 ± 3.89 | 6.17 | 5.00 | 9.35 |
| 10 | 2 | Frozen validation tracker for GRU h2 | 81.27 ± 15.84 | 89.81 ± 10.07 | 22.07 ± 3.84 | 6.14 | 6.28 | 9.65 |

## Noise impact for stride 5 and 10

The table below reports accuracy (%) averaged equally across the three splits ± split SD for every candidate source. At each stride/half-width, all sources share the same test targets and local-neighbor update rule; their actual total probe costs are shown above for 0 dB and are available for every noise level in the CSV files.

| Stride | Half | Noise σ (dB) | GRU top-8 | Every fourth | Train-frequency top-8 | 8-NN top-8 |
| 5 | 1 | 0 | 96.11 ± 3.22 | 86.85 ± 3.30 | 92.39 ± 0.61 | 84.57 ± 1.18 |
| 5 | 1 | 1 | 92.21 ± 2.83 | 83.66 ± 4.00 | 89.05 ± 0.32 | 82.09 ± 1.08 |
| 5 | 1 | 3 | 83.89 ± 2.78 | 78.02 ± 3.70 | 81.84 ± 1.22 | 76.32 ± 0.84 |
| 5 | 1 | 6 | 69.81 ± 3.32 | 66.52 ± 3.29 | 68.28 ± 3.42 | 66.34 ± 1.74 |
| 5 | 2 | 0 | 96.51 ± 2.86 | 90.75 ± 4.66 | 93.84 ± 1.61 | 87.81 ± 1.22 |
| 5 | 2 | 1 | 92.57 ± 2.45 | 86.68 ± 4.73 | 90.15 ± 1.25 | 84.89 ± 1.02 |
| 5 | 2 | 3 | 84.06 ± 2.50 | 79.80 ± 4.04 | 82.66 ± 1.62 | 78.79 ± 1.62 |
| 5 | 2 | 6 | 69.67 ± 3.29 | 67.19 ± 3.48 | 69.22 ± 3.54 | 67.49 ± 2.99 |
| 10 | 1 | 0 | 96.90 ± 2.82 | 84.89 ± 13.54 | 92.80 ± 2.81 | 79.51 ± 8.12 |
| 10 | 1 | 1 | 92.78 ± 2.39 | 81.07 ± 14.19 | 88.92 ± 3.31 | 78.24 ± 9.45 |
| 10 | 1 | 3 | 83.74 ± 1.92 | 73.81 ± 9.76 | 80.77 ± 3.68 | 72.68 ± 9.10 |
| 10 | 1 | 6 | 70.49 ± 2.16 | 62.85 ± 7.25 | 67.10 ± 5.20 | 61.24 ± 8.65 |
| 10 | 2 | 0 | 96.90 ± 2.82 | 84.39 ± 12.72 | 92.63 ± 2.33 | 79.61 ± 7.74 |
| 10 | 2 | 1 | 92.83 ± 2.34 | 80.63 ± 13.26 | 88.63 ± 2.83 | 78.02 ± 9.21 |
| 10 | 2 | 3 | 83.80 ± 1.83 | 74.24 ± 10.15 | 81.02 ± 3.69 | 72.50 ± 8.80 |
| 10 | 2 | 6 | 70.40 ± 2.41 | 64.70 ± 8.25 | 68.25 ± 5.09 | 63.00 ± 9.22 |

## Prediction and selection audit

Each saved seed-specific test logit file was loaded from its matching `seed_<seed>` directory. SHA-256 hashes are listed in `prediction_hashes.csv`; within each split/stride the hashes are distinct. The Top-8 inclusion recomputed from each file and that split's target labels was asserted equal to its saved `result.json` metric. Validation logits were separately generated from the checkpoint after checking the checkpoint's seed and stride metadata.

The Top-8 sets themselves also differ between model seeds; exact set agreement and pairwise Jaccard overlap by split/stride are in `top8_seed_diversity.csv`. Thus identical near-perfect hit rates at stride 5/10 on split 2026 do not come from reusing identical prediction files or lists; every seed's Top-8 set still misses the same two stride-5 targets, while all contain the true beam at stride 10.

Beam updates use only measured powers: each segment starts from a 32-beam measured sweep, and subsequent beams are chosen by argmax measured power within the candidate set. True labels are consulted only after selection to score accuracy. `near_perfect_rows.csv` lists every seed/method/half row at or above 99.8% in the noiseless run; `near_perfect_misses.csv` lists every miss in those rows (target index, true beam, selected beam). Zero-miss rows have no corresponding miss records.

## Limits and next validation

The noise model is synthetic independent Gaussian dB perturbation on beam powers, not a finite-pilot or receiver-chain model. The split count is three, and stride-10 sample counts remain limited. A decision about whether the learned list adds value should focus on same-target results and compare the GRU source with the every-fourth, training-frequency, and nearest-neighbor sources at their reported actual costs. The papers remain untouched.

Raw outputs: [`matched_target_hybrid_results.csv`](matched_target_hybrid_results.csv), [`validation_selected_trackers.csv`](validation_selected_trackers.csv), [`prediction_hashes.csv`](prediction_hashes.csv), [`top8_seed_diversity.csv`](top8_seed_diversity.csv), [`near_perfect_rows.csv`](near_perfect_rows.csv), [`near_perfect_misses.csv`](near_perfect_misses.csv).

Equal-split aggregates: [`per_split_method_summary.csv`](per_split_method_summary.csv), [`equal_split_summary.csv`](equal_split_summary.csv).
