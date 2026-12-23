# Matched experiment v2 audit

No retraining was performed. The saved matched_experiment_v2 logits were evaluated against the same guarded test targets. Neither paper draft was modified.

## Test segment lengths

Lengths count sampled test points within a contiguous held-out segment of a receiver row. A scored GRU window requires 10 history points and five future labels, so segments shorter than 15 points have no GRU target window.

| Stride | Segment count | Median points | Maximum points | Segments with scored windows | Without scored windows |
|---:|---:|---:|---:|---:|---:|
| 1 | 51 | 181 | 400 | 51 | 0 |
| 5 | 51 | 37 | 80 | 51 | 0 |
| 10 | 51 | 19 | 40 | 26 | 25 |

## Tracker probe cost

Costs are total tracker probes divided by the number of matched GRU target samples. The with-sweep column includes a 32-beam first sweep at every contiguous test segment. The without-sweep column removes exactly those 32-probe startup charges; periodic re-sweeps remain included. As in the saved tracker code, probes across all test points are counted, including points in segments too short to yield a GRU window.

| Stride | Half-width | Re-sweep period | With segment first sweeps | Without segment first sweeps | Segments |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | never | 3.464 | 3.255 | 51 |
| 1 | 1 | 5 | 9.661 | 9.452 | 51 |
| 1 | 1 | 10 | 6.497 | 6.288 | 51 |
| 1 | 1 | 20 | 4.927 | 4.718 | 51 |
| 1 | 1 | 50 | 3.935 | 3.726 | 51 |
| 1 | 2 | never | 5.633 | 5.424 | 51 |
| 1 | 2 | 5 | 11.403 | 11.194 | 51 |
| 1 | 2 | 10 | 8.458 | 8.249 | 51 |
| 1 | 2 | 20 | 6.996 | 6.787 | 51 |
| 1 | 2 | 50 | 6.072 | 5.864 | 51 |
| 5 | 1 | never | 6.599 | 4.977 | 51 |
| 5 | 1 | 5 | 15.392 | 13.769 | 51 |
| 5 | 1 | 10 | 10.260 | 8.638 | 51 |
| 5 | 1 | 20 | 7.695 | 6.073 | 51 |
| 5 | 1 | 50 | 6.772 | 5.150 | 51 |
| 5 | 2 | never | 9.917 | 8.295 | 51 |
| 5 | 2 | 5 | 18.103 | 16.481 | 51 |
| 5 | 2 | 10 | 13.326 | 11.704 | 51 |
| 5 | 2 | 20 | 10.937 | 9.315 | 51 |
| 5 | 2 | 50 | 10.079 | 8.456 | 51 |
| 10 | 1 | never | 15.235 | 9.146 | 51 |
| 10 | 1 | 5 | 28.978 | 22.888 | 51 |
| 10 | 1 | 10 | 19.347 | 13.257 | 51 |
| 10 | 1 | 20 | 15.884 | 9.795 | 51 |
| 10 | 1 | 50 | 15.235 | 9.146 | 51 |
| 10 | 2 | never | 21.332 | 15.243 | 51 |
| 10 | 2 | 5 | 34.127 | 28.037 | 51 |
| 10 | 2 | 10 | 25.160 | 19.071 | 51 |
| 10 | 2 | 20 | 21.937 | 15.847 | 51 |
| 10 | 2 | 50 | 21.332 | 15.243 | 51 |

## Same-target baseline results

Both baselines rank beam candidates on the exact same first-horizon test targets as the saved GRU logits. Inclusion is the fraction of true channel-optimal labels in the top K. SE retention uses the same channel-informed best-beam-within-shortlist calculation as the GRU audit.

Most frequent beams use counts over unique sampled training points, not overlapping training windows. The nearest-neighbor baseline ranks each beam by distance to its closest training-position exemplar; at K=1 it is ordinary 1-NN lookup. Full K=1..8 values are in `baseline_metrics_k1_to_k8.csv`.

| Stride | Baseline | K | Inclusion (%) | SE retention (%) |
|---:|---|---:|---:|---:|
| 1 | most_frequent_training_beams | 1 | 23.02 | 29.54 |
| 1 | most_frequent_training_beams | 3 | 24.61 | 34.65 |
| 1 | most_frequent_training_beams | 5 | 26.66 | 38.66 |
| 1 | most_frequent_training_beams | 8 | 48.43 | 58.34 |
| 1 | nearest_training_exemplar_per_beam | 1 | 32.05 | 45.99 |
| 1 | nearest_training_exemplar_per_beam | 3 | 62.88 | 73.27 |
| 1 | nearest_training_exemplar_per_beam | 5 | 74.51 | 82.77 |
| 1 | nearest_training_exemplar_per_beam | 8 | 87.41 | 92.80 |
| 5 | most_frequent_training_beams | 1 | 17.20 | 22.52 |
| 5 | most_frequent_training_beams | 3 | 18.59 | 27.98 |
| 5 | most_frequent_training_beams | 5 | 19.18 | 32.10 |
| 5 | most_frequent_training_beams | 8 | 44.23 | 55.64 |
| 5 | nearest_training_exemplar_per_beam | 1 | 24.45 | 37.80 |
| 5 | nearest_training_exemplar_per_beam | 3 | 49.50 | 61.98 |
| 5 | nearest_training_exemplar_per_beam | 5 | 65.41 | 76.51 |
| 5 | nearest_training_exemplar_per_beam | 8 | 83.10 | 90.14 |
| 10 | most_frequent_training_beams | 1 | 9.33 | 12.38 |
| 10 | most_frequent_training_beams | 3 | 11.57 | 20.10 |
| 10 | most_frequent_training_beams | 5 | 12.31 | 25.59 |
| 10 | most_frequent_training_beams | 8 | 39.18 | 53.18 |
| 10 | nearest_training_exemplar_per_beam | 1 | 17.54 | 30.45 |
| 10 | nearest_training_exemplar_per_beam | 3 | 38.06 | 52.15 |
| 10 | nearest_training_exemplar_per_beam | 5 | 59.33 | 70.97 |
| 10 | nearest_training_exemplar_per_beam | 8 | 81.72 | 89.14 |

For comparison, the saved five-seed GRU mean Top-K inclusion was 54.48–95.96% at stride 1, 46.96–89.26% at stride 5, and 49.10–93.81% at stride 10 (K=1 to K=8). Exact seed-by-seed values are in `gru_recomputed_metrics.csv`.

## True-beam rank histograms and integrity checks

`true_beam_rank_histogram_by_stride_seed_tile.csv` contains the full count and within-group fraction at each 1-based rank (1–32), for every stride, seed, and held-out 20 m tile; `tile_x=ALL,tile_y=ALL` gives the seed-wide histogram. The first 8 ranks reproduce the saved K=1..8 inclusion values.

The audit recomputed labels from cached channels and the codebook, checked them against the saved test labels, checked finite 32-logit vectors and descending rankings, verified K=1..8 are prefixes of one sorted list, and reproduced every saved per-seed inclusion metric. All checks passed.

## Files

- `test_segment_lengths.csv` — one row per contiguous test segment.
- `tracker_probe_cost_breakdown.csv` — tracker costs with and without each segment's first sweep.
- `true_beam_rank_histogram_by_stride_seed_tile.csv` — rank histogram counts/fractions at each tile, stride, and seed.
- `baseline_metrics_k1_to_k8.csv` — both baseline curves for all K=1..8.
- `gru_recomputed_metrics.csv` — saved GRU logits rescored on the common targets.
- `integrity_checks.csv` and `audit_manifest.json` — per-run checks and source/definition metadata.
