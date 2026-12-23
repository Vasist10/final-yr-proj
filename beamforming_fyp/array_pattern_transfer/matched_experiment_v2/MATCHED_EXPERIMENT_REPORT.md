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
| 1 | 1 | 54.48 ± 1.78 | 66.65 ± 1.52 |
| 1 | 2 | 68.02 ± 1.06 | 77.59 ± 1.11 |
| 1 | 3 | 74.94 ± 1.11 | 82.35 ± 0.97 |
| 1 | 4 | 79.46 ± 0.85 | 85.82 ± 0.78 |
| 1 | 5 | 81.32 ± 0.87 | 87.25 ± 0.75 |
| 1 | 6 | 83.69 ± 0.78 | 88.89 ± 0.62 |
| 1 | 7 | 91.28 ± 0.93 | 95.41 ± 0.79 |
| 1 | 8 | 95.96 ± 1.35 | 98.24 ± 0.81 |
| 5 | 1 | 46.96 ± 1.82 | 59.43 ± 1.22 |
| 5 | 2 | 55.77 ± 0.53 | 66.91 ± 0.94 |
| 5 | 3 | 63.72 ± 0.82 | 71.70 ± 0.63 |
| 5 | 4 | 67.46 ± 0.78 | 74.21 ± 0.76 |
| 5 | 5 | 71.05 ± 0.92 | 76.77 ± 1.01 |
| 5 | 6 | 75.86 ± 0.69 | 81.20 ± 0.63 |
| 5 | 7 | 81.95 ± 1.51 | 87.32 ± 1.28 |
| 5 | 8 | 89.26 ± 0.24 | 91.55 ± 0.19 |
| 10 | 1 | 49.10 ± 3.71 | 61.03 ± 2.86 |
| 10 | 2 | 64.78 ± 0.97 | 71.84 ± 0.74 |
| 10 | 3 | 67.09 ± 2.03 | 73.46 ± 1.71 |
| 10 | 4 | 74.03 ± 1.93 | 80.97 ± 1.99 |
| 10 | 5 | 78.58 ± 3.23 | 85.17 ± 3.11 |
| 10 | 6 | 83.66 ± 3.76 | 88.95 ± 3.63 |
| 10 | 7 | 91.04 ± 4.33 | 93.10 ± 4.11 |
| 10 | 8 | 93.81 ± 4.45 | 94.92 ± 4.00 |

## Interpretation limits

The 20 m tiles were randomly assigned, so results describe transfer to this one guarded spatial holdout and should be repeated with independent tile seeds. The stride-10 test set contains only 268 targets and is exploratory. The tracker is deterministic and uses idealized per-beam gains as if measurements were exact; the GRU is trained on exact cached coordinates and does not yet include position-reporting overhead or noisy-position training. The SE retention calculation is channel-informed, not measured end-to-end throughput.

## Probe-budget crossovers

At stride 1, GRU K=3 reaches 74.94% inclusion with 3 probes per target; the half-width-1 tracker without periodic re-sweeps reaches 87.23% at 3.46 probes. At stride 5, GRU K=8 reaches 89.26% at 8 probes, compared with 85.79% for the half-width-1 tracker re-swept every 20 samples at 7.69 probes; a more frequently re-swept half-width-2 tracker reaches 92.54% at 10.94 probes. At stride 10, GRU K=8 reaches 93.81% at 8 probes; the half-width-1 tracker without re-sweeps reaches 79.85% at 15.24 probes, while a half-width-2 tracker re-swept every 10 samples reaches 94.03% at 25.16 probes.

These comparisons suggest a speed-dependent crossover, but they do not yet support a broad superiority claim. Each stride uses one random spatial split; the stride-10 test set is small. The tracker restarts with a full sweep on each contiguous held-out segment, and probe costs include those restarts. Measurements are idealized. Independent spatial splits, position-noise training/evaluation, and realistic measurement error are needed before preparing a submission.

The main result figure plots Top-1 accuracy against average beam probes per target. Tracker details (half-width and re-sweep period) are available by hovering over each tracker point in the SVG.
