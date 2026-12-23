# Guarded, stride-matched tracker comparison

## Protocol

Five GRU seeds (42, 123, 456, 789, 2026) were trained separately at each receiver-sampling stride on the v3 causal O1_28 cache. The held-out spatial region uses 20 m tiles and a 5 m nearest-point guard; validation rows are row-disjoint from training. A history/future window is retained only if all 15 sampled points belong to one split. GRU results use the first future output. The tracker is replayed on the same target samples, starts each contiguous test segment with a full 32-beam sweep, tests local neighborhoods of half-width 1 or 2, and performs periodic full re-sweeps. Tracker probe cost includes startup sweeps amortized across evaluated targets.

| Stride | Step spacing | Train windows | Validation windows | Test targets |
|---:|---:|---:|---:|---:|
| 1 | 0.2 m | 26263 | 8209 | 7810 |
| 5 | 1 m | 4088 | 1392 | 1006 |
| 10 | 2 m | 1503 | 566 | 268 |

## Five-seed GRU results

Top-1 inclusion and channel-informed spectral-efficiency retention are reported as mean ± sample standard deviation. The latter chooses the best actual-channel beam from the predicted shortlist, matching the existing idealized metric.

| Stride | K / probes | Inclusion (%) | SE retention (%) |
|---:|---:|---:|---:|
| 1 | 1 | 55.43 ± 0.88 | 67.78 ± 0.84 |
| 1 | 2 | 68.44 ± 0.73 | 77.82 ± 0.61 |
| 1 | 3 | 75.40 ± 0.96 | 82.93 ± 0.91 |
| 1 | 4 | 80.40 ± 0.20 | 86.58 ± 0.24 |
| 1 | 5 | 81.79 ± 0.44 | 87.68 ± 0.43 |
| 1 | 6 | 83.96 ± 0.92 | 89.34 ± 0.66 |
| 1 | 7 | 91.20 ± 1.93 | 95.25 ± 1.79 |
| 1 | 8 | 95.02 ± 1.52 | 97.62 ± 1.06 |
| 5 | 1 | 46.76 ± 1.95 | 59.33 ± 1.59 |
| 5 | 2 | 55.29 ± 0.37 | 66.72 ± 0.73 |
| 5 | 3 | 64.10 ± 0.39 | 72.03 ± 0.25 |
| 5 | 4 | 67.67 ± 1.34 | 74.44 ± 1.09 |
| 5 | 5 | 71.49 ± 0.89 | 77.19 ± 0.95 |
| 5 | 6 | 75.90 ± 0.98 | 81.23 ± 1.04 |
| 5 | 7 | 82.17 ± 1.32 | 87.50 ± 1.09 |
| 5 | 8 | 89.24 ± 0.22 | 91.49 ± 0.18 |
| 10 | 1 | 48.96 ± 4.04 | 60.72 ± 3.25 |
| 10 | 2 | 64.55 ± 0.75 | 71.71 ± 0.58 |
| 10 | 3 | 66.42 ± 1.58 | 72.95 ± 1.32 |
| 10 | 4 | 74.18 ± 1.72 | 81.10 ± 1.59 |
| 10 | 5 | 78.43 ± 2.98 | 84.86 ± 2.89 |
| 10 | 6 | 82.84 ± 3.58 | 87.93 ± 3.35 |
| 10 | 7 | 92.16 ± 4.10 | 94.13 ± 4.19 |
| 10 | 8 | 94.70 ± 4.29 | 95.73 ± 3.86 |

## Interpretation limits

The 20 m tiles were randomly assigned, so results describe transfer to this one guarded spatial holdout and should be repeated with independent tile seeds. The stride-10 test set contains only 268 targets and is exploratory. The tracker is deterministic and uses idealized per-beam gains as if measurements were exact; the GRU is trained on exact cached coordinates and does not yet include position-reporting overhead or noisy-position training. The SE retention calculation is channel-informed, not measured end-to-end throughput.

The main result figure plots Top-1 accuracy against average beam probes per target. Tracker details (half-width and re-sweep period) are available by hovering over each tracker point in the SVG.
