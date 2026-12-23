# Adaptive joint beam allocation

This folder contains an independent experiment package for testing whether a
fixed shared beam-probe budget can be distributed more effectively across
users using calibrated trajectory-conditioned beam scores.

## Method

1. Fit one scalar temperature per GRU seed on its saved validation logits by
   minimizing validation negative log-likelihood.
2. For a snapshot of `U` users and total budget `B = U * target_k`, find the
   lowest-cost ranked prefixes that admit at least one assignment of distinct
   DFT beams.
3. Spend the remaining candidate budget on the user whose next ranked beam has
   the largest calibrated posterior probability.
4. Choose the distinct beam assignment with maximum sum spectral efficiency,
   including cross-user leakage between selected DFT beams.

The comparisons include a fixed Top-K joint allocator with the same total
candidate budget, a score-only assignment on the adaptive candidate sets, and
an exhaustive distinct-beam joint-search oracle.

## Run

From the project root:

```powershell
py -3.11 adaptive_multibeam/run_adaptive_allocation.py --snapshots 100
```

Options include `--users 2 3`, `--target-k 2 3 5`, `--max-k 5`, `--snr-db 10`,
and `--seeds 42 123 456 789 2026`. The project cache and saved prediction
artifacts are read from their existing locations; outputs are written only to
this package's `results/` directory.

Generate the summary SVG with:

```powershell
py -3.11 adaptive_multibeam/plot_results.py
```

## Interpretation limits

The snapshots are random groups of distinct receiver points from the held-out
receiver rows. The source has no synchronized multiuser mobility trace. The
channel is used to score and select beams after candidate probing and by the
full-search oracle, so the results are an optimistic simulation, not an
end-to-end measurement-only scheduler. Candidate count is a proxy for beam
probe cost and excludes feedback, switching, scheduler runtime, and RF
hardware constraints. Exact assignment enumeration is practical only for
small user groups.
