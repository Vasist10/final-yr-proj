# Confirmatory matched-warm-up results

Protocol was locked in `PROTOCOL_v1.md` before the tile splits or method outcomes were evaluated; an amendment dated 13 Dec 2026, made before any tracker or hybrid evaluation, added tracker half-width 2. Each split uses a newly trained stride-specific GRU (three model seeds). The methods share a 10-sample warm-up: one 32-beam startup sweep and nine local three-beam updates. Scoring starts at the saved first-future target after this history.

Primary probe rate is **post-warm-up probes per scored point**. Startup sweep probes and common warm-up probes are shown separately, also amortized per scored target. The re-sweep period for each tracker was selected using validation data under the corresponding hybrid's validation probe budget, then frozen before test.

Paired differences are calculated over the same scored IDs, model seed, and (at 3 dB) noise realization. Entries are mean ± descriptive SD across paired runs, in percentage points; each split is shown separately. They are not confidence intervals.

## Paired accuracy differences

| Tile split | Stride | Noise σ (dB) | Contrast | Paired difference (pp) | Paired runs |
|---:|---:|---:|---|---:|---:|
| 2033 | 1 | 0 | GRU hybrid − matched tracker | +1.26 ± 0.00 | 3 |
| 2033 | 1 | 0 | Training-frequency hybrid − matched tracker | -1.07 ± 0.00 | 3 |
| 2033 | 1 | 0 | GRU hybrid − training-frequency hybrid | +2.34 ± 0.00 | 3 |
| 2033 | 1 | 3 | GRU hybrid − matched tracker | +0.57 ± 0.28 | 15 |
| 2033 | 1 | 3 | Training-frequency hybrid − matched tracker | -0.18 ± 0.11 | 15 |
| 2033 | 1 | 3 | GRU hybrid − training-frequency hybrid | +0.75 ± 0.18 | 15 |
| 2033 | 5 | 0 | GRU hybrid − matched tracker | +0.93 ± 0.00 | 3 |
| 2033 | 5 | 0 | Training-frequency hybrid − matched tracker | +0.08 ± 0.00 | 3 |
| 2033 | 5 | 0 | GRU hybrid − training-frequency hybrid | +0.17 ± 0.00 | 3 |
| 2033 | 5 | 3 | GRU hybrid − matched tracker | +1.14 ± 0.88 | 15 |
| 2033 | 5 | 3 | Training-frequency hybrid − matched tracker | +0.97 ± 0.66 | 15 |
| 2033 | 5 | 3 | GRU hybrid − training-frequency hybrid | -0.06 ± 0.37 | 15 |
| 2033 | 10 | 0 | GRU hybrid − matched tracker | +1.74 ± 0.00 | 3 |
| 2033 | 10 | 0 | Training-frequency hybrid − matched tracker | +1.74 ± 0.00 | 3 |
| 2033 | 10 | 0 | GRU hybrid − training-frequency hybrid | +0.00 ± 0.00 | 3 |
| 2033 | 10 | 3 | GRU hybrid − matched tracker | +3.36 ± 2.07 | 15 |
| 2033 | 10 | 3 | Training-frequency hybrid − matched tracker | +3.39 ± 2.12 | 15 |
| 2033 | 10 | 3 | GRU hybrid − training-frequency hybrid | -0.03 ± 0.11 | 15 |
| 2034 | 1 | 0 | GRU hybrid − matched tracker | +2.21 ± 0.57 | 3 |
| 2034 | 1 | 0 | Training-frequency hybrid − matched tracker | -6.83 ± 0.00 | 3 |
| 2034 | 1 | 0 | GRU hybrid − training-frequency hybrid | +9.04 ± 0.57 | 3 |
| 2034 | 1 | 3 | GRU hybrid − matched tracker | +0.37 ± 0.18 | 15 |
| 2034 | 1 | 3 | Training-frequency hybrid − matched tracker | -3.35 ± 0.27 | 15 |
| 2034 | 1 | 3 | GRU hybrid − training-frequency hybrid | +3.73 ± 0.37 | 15 |
| 2034 | 5 | 0 | GRU hybrid − matched tracker | +8.65 ± 0.70 | 3 |
| 2034 | 5 | 0 | Training-frequency hybrid − matched tracker | -2.01 ± 0.00 | 3 |
| 2034 | 5 | 0 | GRU hybrid − training-frequency hybrid | +8.05 ± 0.70 | 3 |
| 2034 | 5 | 3 | GRU hybrid − matched tracker | +4.29 ± 0.42 | 15 |
| 2034 | 5 | 3 | Training-frequency hybrid − matched tracker | -2.17 ± 0.86 | 15 |
| 2034 | 5 | 3 | GRU hybrid − training-frequency hybrid | +4.73 ± 0.84 | 15 |
| 2034 | 10 | 0 | GRU hybrid − matched tracker | +11.11 ± 0.00 | 3 |
| 2034 | 10 | 0 | Training-frequency hybrid − matched tracker | +3.70 ± 0.00 | 3 |
| 2034 | 10 | 0 | GRU hybrid − training-frequency hybrid | +7.41 ± 0.00 | 3 |
| 2034 | 10 | 3 | GRU hybrid − matched tracker | +10.86 ± 2.44 | 15 |
| 2034 | 10 | 3 | Training-frequency hybrid − matched tracker | +6.05 ± 1.10 | 15 |
| 2034 | 10 | 3 | GRU hybrid − training-frequency hybrid | +4.81 ± 2.19 | 15 |
| 2035 | 1 | 0 | GRU hybrid − matched tracker | +3.25 ± 0.06 | 3 |
| 2035 | 1 | 0 | Training-frequency hybrid − matched tracker | -0.64 ± 0.00 | 3 |
| 2035 | 1 | 0 | GRU hybrid − training-frequency hybrid | +3.91 ± 0.06 | 3 |
| 2035 | 1 | 3 | GRU hybrid − matched tracker | +1.39 ± 0.21 | 15 |
| 2035 | 1 | 3 | Training-frequency hybrid − matched tracker | +0.69 ± 0.14 | 15 |
| 2035 | 1 | 3 | GRU hybrid − training-frequency hybrid | +0.90 ± 0.23 | 15 |
| 2035 | 5 | 0 | GRU hybrid − matched tracker | +3.41 ± 0.37 | 3 |
| 2035 | 5 | 0 | Training-frequency hybrid − matched tracker | -0.53 ± 0.00 | 3 |
| 2035 | 5 | 0 | GRU hybrid − training-frequency hybrid | +3.19 ± 0.37 | 3 |
| 2035 | 5 | 3 | GRU hybrid − matched tracker | +1.89 ± 0.41 | 15 |
| 2035 | 5 | 3 | Training-frequency hybrid − matched tracker | +1.28 ± 0.72 | 15 |
| 2035 | 5 | 3 | GRU hybrid − training-frequency hybrid | +1.12 ± 0.29 | 15 |
| 2035 | 10 | 0 | GRU hybrid − matched tracker | +3.98 ± 0.00 | 3 |
| 2035 | 10 | 0 | Training-frequency hybrid − matched tracker | -1.70 ± 0.00 | 3 |
| 2035 | 10 | 0 | GRU hybrid − training-frequency hybrid | +3.98 ± 0.00 | 3 |
| 2035 | 10 | 3 | GRU hybrid − matched tracker | +2.80 ± 1.97 | 15 |
| 2035 | 10 | 3 | Training-frequency hybrid − matched tracker | -0.11 ± 1.46 | 15 |
| 2035 | 10 | 3 | GRU hybrid − training-frequency hybrid | +1.89 ± 1.02 | 15 |

## Test costs and accuracy by method

Mean ± SD across paired model/noise runs. All accuracy scores use the same post-warm-up scored targets. Probe rates for hybrids and trackers include only scored points after warm-up; startup and warm-up costs are separate.

| Split | Stride | Noise | Method | Accuracy (%) | Post-warm-up probes / point | Startup probes / target | Warm-up probes / target | Tracker N / half-width |
|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 2033 | 1 | 0 | gru_hybrid_h1 | 99.52 ± 0.00 | 8.33 ± 0.01 | 0.23 | 0.19 | — |
| 2033 | 1 | 0 | training_frequency_hybrid_h1 | 97.19 ± 0.00 | 9.47 ± 0.00 | 0.23 | 0.19 | — |
| 2033 | 1 | 0 | tracker_for_gru_budget | 98.26 ± 0.00 | 8.29 ± 0.00 | 0.23 | 0.19 | 8 / 2 |
| 2033 | 1 | 0 | tracker_for_frequency_budget | 98.26 ± 0.00 | 8.29 ± 0.00 | 0.23 | 0.19 | 8 / 2 |
| 2033 | 1 | 3 | gru_hybrid_h1 | 87.62 ± 0.22 | 8.33 ± 0.01 | 0.23 | 0.19 | — |
| 2033 | 1 | 3 | training_frequency_hybrid_h1 | 86.88 ± 0.23 | 9.48 ± 0.00 | 0.23 | 0.19 | — |
| 2033 | 1 | 3 | tracker_for_gru_budget | 87.05 ± 0.22 | 8.29 ± 0.00 | 0.23 | 0.19 | 8 / 2 |
| 2033 | 1 | 3 | tracker_for_frequency_budget | 87.05 ± 0.22 | 8.29 ± 0.00 | 0.23 | 0.19 | 8 / 2 |
| 2033 | 5 | 0 | gru_hybrid_h1 | 97.37 ± 0.00 | 8.46 ± 0.02 | 1.85 | 1.56 | — |
| 2033 | 5 | 0 | training_frequency_hybrid_h1 | 97.20 ± 0.00 | 9.56 ± 0.00 | 1.85 | 1.56 | — |
| 2033 | 5 | 0 | tracker_for_gru_budget | 96.43 ± 0.00 | 6.94 ± 0.00 | 1.85 | 1.56 | 6 / 1 |
| 2033 | 5 | 0 | tracker_for_frequency_budget | 97.11 ± 0.00 | 8.67 ± 0.00 | 1.85 | 1.56 | 6 / 2 |
| 2033 | 5 | 3 | gru_hybrid_h1 | 86.73 ± 1.39 | 8.46 ± 0.02 | 1.85 | 1.56 | — |
| 2033 | 5 | 3 | training_frequency_hybrid_h1 | 86.80 ± 1.55 | 9.56 ± 0.01 | 1.85 | 1.56 | — |
| 2033 | 5 | 3 | tracker_for_gru_budget | 85.59 ± 1.65 | 6.94 ± 0.00 | 1.85 | 1.56 | 6 / 1 |
| 2033 | 5 | 3 | tracker_for_frequency_budget | 85.83 ± 1.51 | 8.67 ± 0.00 | 1.85 | 1.56 | 6 / 2 |
| 2033 | 10 | 0 | gru_hybrid_h1 | 100.00 ± 0.00 | 8.67 ± 0.01 | 6.12 | 5.17 | — |
| 2033 | 10 | 0 | training_frequency_hybrid_h1 | 100.00 ± 0.00 | 9.50 ± 0.00 | 6.12 | 5.17 | — |
| 2033 | 10 | 0 | tracker_for_gru_budget | 98.26 ± 0.00 | 8.29 ± 0.00 | 6.12 | 5.17 | 6 / 2 |
| 2033 | 10 | 0 | tracker_for_frequency_budget | 98.26 ± 0.00 | 8.29 ± 0.00 | 6.12 | 5.17 | 6 / 2 |
| 2033 | 10 | 3 | gru_hybrid_h1 | 90.67 ± 1.76 | 8.68 ± 0.02 | 6.12 | 5.17 | — |
| 2033 | 10 | 3 | training_frequency_hybrid_h1 | 90.70 ± 1.77 | 9.51 ± 0.01 | 6.12 | 5.17 | — |
| 2033 | 10 | 3 | tracker_for_gru_budget | 87.30 ± 2.27 | 8.29 ± 0.00 | 6.12 | 5.17 | 6 / 2 |
| 2033 | 10 | 3 | tracker_for_frequency_budget | 87.30 ± 2.27 | 8.29 ± 0.00 | 6.12 | 5.17 | 6 / 2 |
| 2034 | 1 | 0 | gru_hybrid_h1 | 99.15 ± 0.57 | 8.46 ± 0.00 | 0.26 | 0.22 | — |
| 2034 | 1 | 0 | training_frequency_hybrid_h1 | 90.11 ± 0.00 | 9.34 ± 0.00 | 0.26 | 0.22 | — |
| 2034 | 1 | 0 | tracker_for_gru_budget | 96.94 ± 0.00 | 7.90 ± 0.00 | 0.26 | 0.22 | 9 / 2 |
| 2034 | 1 | 0 | tracker_for_frequency_budget | 96.94 ± 0.00 | 7.90 ± 0.00 | 0.26 | 0.22 | 9 / 2 |
| 2034 | 1 | 3 | gru_hybrid_h1 | 81.90 ± 0.42 | 8.46 ± 0.01 | 0.26 | 0.22 | — |
| 2034 | 1 | 3 | training_frequency_hybrid_h1 | 78.18 ± 0.60 | 9.34 ± 0.00 | 0.26 | 0.22 | — |
| 2034 | 1 | 3 | tracker_for_gru_budget | 81.53 ± 0.37 | 7.90 ± 0.00 | 0.26 | 0.22 | 9 / 2 |
| 2034 | 1 | 3 | tracker_for_frequency_budget | 81.53 ± 0.37 | 7.90 ± 0.00 | 0.26 | 0.22 | 9 / 2 |
| 2034 | 5 | 0 | gru_hybrid_h1 | 98.29 ± 0.70 | 8.30 ± 0.07 | 2.35 | 1.98 | — |
| 2034 | 5 | 0 | training_frequency_hybrid_h1 | 90.24 ± 0.00 | 9.16 ± 0.00 | 2.35 | 1.98 | — |
| 2034 | 5 | 0 | tracker_for_gru_budget | 89.64 ± 0.00 | 7.55 ± 0.00 | 2.35 | 1.98 | 8 / 2 |
| 2034 | 5 | 0 | tracker_for_frequency_budget | 92.25 ± 0.00 | 9.68 ± 0.00 | 2.35 | 1.98 | 4 / 1 |
| 2034 | 5 | 3 | gru_hybrid_h1 | 81.37 ± 0.81 | 8.31 ± 0.06 | 2.35 | 1.98 | — |
| 2034 | 5 | 3 | training_frequency_hybrid_h1 | 76.64 ± 0.54 | 9.13 ± 0.01 | 2.35 | 1.98 | — |
| 2034 | 5 | 3 | tracker_for_gru_budget | 77.08 ± 0.65 | 7.55 ± 0.00 | 2.35 | 1.98 | 8 / 2 |
| 2034 | 5 | 3 | tracker_for_frequency_budget | 78.81 ± 0.72 | 9.68 ± 0.00 | 2.35 | 1.98 | 4 / 1 |
| 2034 | 10 | 0 | gru_hybrid_h1 | 94.44 ± 0.00 | 8.21 ± 0.01 | 7.11 | 6.00 | — |
| 2034 | 10 | 0 | training_frequency_hybrid_h1 | 87.04 ± 0.00 | 8.96 ± 0.00 | 7.11 | 6.00 | — |
| 2034 | 10 | 0 | tracker_for_gru_budget | 83.33 ± 0.00 | 3.00 ± 0.00 | 7.11 | 6.00 | 43 / 1 |
| 2034 | 10 | 0 | tracker_for_frequency_budget | 83.33 ± 0.00 | 3.00 ± 0.00 | 7.11 | 6.00 | 43 / 1 |
| 2034 | 10 | 3 | gru_hybrid_h1 | 80.99 ± 2.12 | 8.23 ± 0.02 | 7.11 | 6.00 | — |
| 2034 | 10 | 3 | training_frequency_hybrid_h1 | 76.17 ± 2.16 | 8.98 ± 0.01 | 7.11 | 6.00 | — |
| 2034 | 10 | 3 | tracker_for_gru_budget | 70.12 ± 1.74 | 3.00 ± 0.00 | 7.11 | 6.00 | 43 / 1 |
| 2034 | 10 | 3 | tracker_for_frequency_budget | 70.12 ± 1.74 | 3.00 ± 0.00 | 7.11 | 6.00 | 43 / 1 |
| 2035 | 1 | 0 | gru_hybrid_h1 | 99.80 ± 0.06 | 8.56 ± 0.01 | 0.25 | 0.21 | — |
| 2035 | 1 | 0 | training_frequency_hybrid_h1 | 95.89 ± 0.00 | 9.78 ± 0.00 | 0.25 | 0.21 | — |
| 2035 | 1 | 0 | tracker_for_gru_budget | 96.55 ± 0.00 | 7.76 ± 0.00 | 0.25 | 0.21 | 6 / 1 |
| 2035 | 1 | 0 | tracker_for_frequency_budget | 96.54 ± 0.00 | 8.70 ± 0.00 | 0.25 | 0.21 | 5 / 1 |
| 2035 | 1 | 3 | gru_hybrid_h1 | 85.20 ± 0.40 | 8.55 ± 0.01 | 0.25 | 0.21 | — |
| 2035 | 1 | 3 | training_frequency_hybrid_h1 | 84.31 ± 0.38 | 9.78 ± 0.00 | 0.25 | 0.21 | — |
| 2035 | 1 | 3 | tracker_for_gru_budget | 83.81 ± 0.28 | 7.76 ± 0.00 | 0.25 | 0.21 | 6 / 1 |
| 2035 | 1 | 3 | tracker_for_frequency_budget | 83.61 ± 0.39 | 8.70 ± 0.00 | 0.25 | 0.21 | 5 / 1 |
| 2035 | 5 | 0 | gru_hybrid_h1 | 99.36 ± 0.37 | 8.49 ± 0.01 | 2.15 | 1.81 | — |
| 2035 | 5 | 0 | training_frequency_hybrid_h1 | 96.17 ± 0.00 | 9.70 ± 0.00 | 2.15 | 1.81 | — |
| 2035 | 5 | 0 | tracker_for_gru_budget | 95.95 ± 0.00 | 6.74 ± 0.00 | 2.15 | 1.81 | 6 / 1 |
| 2035 | 5 | 0 | tracker_for_frequency_budget | 96.70 ± 0.00 | 8.13 ± 0.00 | 2.15 | 1.81 | 5 / 1 |
| 2035 | 5 | 3 | gru_hybrid_h1 | 86.36 ± 1.01 | 8.49 ± 0.01 | 2.15 | 1.81 | — |
| 2035 | 5 | 3 | training_frequency_hybrid_h1 | 85.24 ± 0.92 | 9.69 ± 0.00 | 2.15 | 1.81 | — |
| 2035 | 5 | 3 | tracker_for_gru_budget | 84.47 ± 1.25 | 6.74 ± 0.00 | 2.15 | 1.81 | 6 / 1 |
| 2035 | 5 | 3 | tracker_for_frequency_budget | 83.96 ± 1.29 | 8.13 ± 0.00 | 2.15 | 1.81 | 5 / 1 |
| 2035 | 10 | 0 | gru_hybrid_h1 | 100.00 ± 0.00 | 8.36 ± 0.09 | 5.82 | 4.91 | — |
| 2035 | 10 | 0 | training_frequency_hybrid_h1 | 96.02 ± 0.00 | 9.57 ± 0.00 | 5.82 | 4.91 | — |
| 2035 | 10 | 0 | tracker_for_gru_budget | 96.02 ± 0.00 | 5.64 ± 0.00 | 5.82 | 4.91 | 6 / 1 |
| 2035 | 10 | 0 | tracker_for_frequency_budget | 97.73 ± 0.00 | 8.27 ± 0.00 | 5.82 | 4.91 | 5 / 1 |
| 2035 | 10 | 3 | gru_hybrid_h1 | 87.23 ± 3.35 | 8.36 ± 0.06 | 5.82 | 4.91 | — |
| 2035 | 10 | 3 | training_frequency_hybrid_h1 | 85.34 ± 2.64 | 9.56 ± 0.01 | 5.82 | 4.91 | — |
| 2035 | 10 | 3 | tracker_for_gru_budget | 84.43 ± 3.86 | 5.64 ± 0.00 | 5.82 | 4.91 | 6 / 1 |
| 2035 | 10 | 3 | tracker_for_frequency_budget | 85.45 ± 3.71 | 8.27 ± 0.00 | 5.82 | 4.91 | 5 / 1 |

## Split screen and overlap

All seeds were screened before training with the predeclared minimum of 150 stride-10 scored targets. Tile overlap is reported so the three random partitions are not mistaken for independent geographic sites.

| Tile seed | Stride-10 targets | Eligible |
|---:|---:|:---:|
| 2033 | 230 | yes |
| 2034 | 162 | yes |
| 2035 | 176 | yes |

| Tile seed A | Tile seed B | Shared test tiles | Jaccard |
|---:|---:|---:|---:|
| 2033 | 2034 | 3 | 0.086 |
| 2033 | 2035 | 5 | 0.152 |
| 2034 | 2035 | 2 | 0.056 |

## Limits

This is a single ray-traced O1_28 site with repeated spatial partitions. The 3 dB measurement perturbation is synthetic Gaussian noise on beam powers, not a finite-pilot receiver model. The tracker is matched using validation post-warm-up cost; realized test costs are reported and are not retuned. The paper drafts were not edited.

Raw per-run and paired records: [`test_run_metrics.csv`](test_run_metrics.csv), [`paired_differences.csv`](paired_differences.csv), [`validation_tracker_selection.csv`](validation_tracker_selection.csv), [`test_logit_hashes.csv`](test_logit_hashes.csv).

Summaries: [`paired_difference_summary.csv`](paired_difference_summary.csv), [`method_summary_by_split.csv`](method_summary_by_split.csv), [`split_screening.csv`](split_screening.csv), [`split_tile_overlap.csv`](split_tile_overlap.csv).
