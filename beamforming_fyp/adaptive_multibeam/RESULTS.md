# Pilot results and interpretation

Command used:

```powershell
py -3.11 adaptive_multibeam/run_adaptive_allocation.py --snapshots 100 --target-k 2 3 5
py -3.11 adaptive_multibeam/plot_results.py
```

This gives 500 synthetic snapshots per user count (100 for each of five GRU
seeds). Reported standard deviations are across sampled spatial snapshots,
not confidence intervals over independent deployment scenarios.

| Users | Per-user budget target | Fixed Top-K sum SE | Adaptive sum SE | Full-search oracle | Adaptive retention |
|---:|---:|---:|---:|---:|---:|
| 2 | 2 | 3.813 +/- 0.826 | 3.824 +/- 0.820 | 3.993 +/- 0.662 | 95.45% |
| 2 | 3 | 3.880 +/- 0.781 | 3.902 +/- 0.759 | 3.993 +/- 0.662 | 97.52% |
| 2 | 5 | 3.967 +/- 0.688 | 3.967 +/- 0.688 | 3.993 +/- 0.662 | 99.31% |
| 3 | 3 | 4.378 +/- 0.884 | 4.390 +/- 0.899 | 4.539 +/- 0.780 | 96.47% |
| 3 | 5 | 4.495 +/- 0.809 | 4.495 +/- 0.809 | 4.539 +/- 0.780 | 99.01% |

Rates are in bit/s/Hz. The K=2 setting is only feasible for two users because
the exact allocator requires distinct beams. The adaptive rule's gain over
fixed Top-K is small at budgets 2 and 3, and disappears at K=5 because the
per-user cap uses the entire budget. These pilot results do **not** establish
that adaptive allocation is a strong paper contribution. They identify the
next experiment needed: improve the allocation rule or the predicted utility
signal and test it across independent spatial regions/scenarios.

The SVG comparison chart is `results/adaptive_allocation_comparison.svg`.
