# Array pattern transfer pilot

This is a separate, pre-paper go/no-go experiment. It reconstructs the original
O1_28 positions and row IDs from the saved `rowsplit_v3_causal` cache, checks the
reconstruction against overlapping windows, and runs the supplied NumPy pilot
with an added nearest-training-point distance report.

## Run

From the project root:

```powershell
py -3.11 array_pattern_transfer/export_pilot_data.py
py -3.11 array_pattern_transfer/pilot_checks.py array_pattern_transfer/data/o1_28_rowsplit_v3_pilot.npz
```

The first command writes the verified input NPZ. The second compares the saved
row split with 5 m, 10 m, and 20 m spatial-block holdouts, reports nearest
training-point distances, evaluates 5-NN and last-beam baselines, evaluates
the saved five-seed GRU logits against analytic impaired-array gains, and
simulates a local tracker with periodic full sweeps at receiver strides 1, 5,
and 10. At stride 1 it also exports the matched-target GRU K=1--8 curve.
Only NumPy is required by the pilot script; the exporter reads the existing
project cache with Python's pickle module and NumPy.

## Limits

See [PILOT_RESULTS.md](PILOT_RESULTS.md) for the measured cache spacing and
results. The stride-5/10 GRU comparison is provisional until stride-matched
models are trained. The rough phase/gain/coupling models are screening perturbations only.
They do not model embedded element patterns or full-wave mutual coupling, and
they do not establish a physical antenna result.

Run `py -3.11 array_pattern_transfer/plot_tradeoff.py` after the pilot to create
the exploratory `tracker_gru_tradeoff_row_split_pilot.svg` from saved CSVs.
The conference draft has not been changed to include this unguarded pilot plot.

## Guarded, stride-matched comparison

The next-stage comparison is kept separate from the draft. It uses the v3
causal cache, a 20 m random-tile spatial holdout with a 5 m guard, and
stride-specific GRUs (five seeds each at strides 1, 5, and 10). Coordinate
difference features are zeroed at partition boundaries to prevent crossing a
split. The tracker starts each contiguous held-out segment with a full sweep,
then probes a local neighborhood and optionally re-sweeps periodically.

```powershell
py -3.11 array_pattern_transfer/prepare_matched_windows.py
py -3.11 array_pattern_transfer/train_matched_gru.py
py -3.11 array_pattern_transfer/summarize_matched_experiment.py
```

The corrected datasets, checkpoints, seed-level logits, tracker results,
summary CSV, accuracy-versus-probe-budget SVG, and interpretation notes are in
`matched_experiment_v2/`. See
[`matched_experiment_v2/MATCHED_EXPERIMENT_REPORT.md`](matched_experiment_v2/MATCHED_EXPERIMENT_REPORT.md).
This is still an exploratory result from one spatial split. The stride-10
test set has only 268 targets, the tracker assumes ideal measurements, and
position-reporting cost/noise has not been evaluated in this matched setup.

## Corrected costs, hybrid tracker, and measurement noise

The follow-up uses the saved `matched_experiment_v2` logits without retraining.
Tracker cost is normalized by every processed held-out test point, and the
32-probe initial sweep is included (with an additional column showing the
startup sweep cost removed). A no-retraining hybrid adds each saved GRU top-8
to the current-beam neighborhood at scored targets. It is tested with paired
0/1/3/6 dB Gaussian power-measurement perturbations.

Outputs are in `matched_experiment_v2_reanalysis/`; see
[`REANALYSIS_REPORT.md`](matched_experiment_v2_reanalysis/REANALYSIS_REPORT.md)
and `accuracy_vs_probe_budget_corrected.svg`. The report explicitly limits
these results to the one guarded spatial split and the simplified synthetic
measurement-noise model.

## Multi-split hybrid check

For an initial spatial repeatability check, two additional guarded 20 m tile
splits (seeds 2029 and 2030) were generated, with stride-matched GRUs trained
using model seeds 42, 123, and 456. The original split (2026) was reanalyzed
using those same saved model seeds. The hybrid/noise evaluation itself does not
retrain models. The report compares the hybrid with the strongest tracker
configuration at an equal-or-lower measured probe budget on each split; tracker
configuration selection on test results is optimistic, so validation-only
selection is required for a confirmatory comparison.

See [`multi_split/MULTI_SPLIT_REPORT.md`](multi_split/MULTI_SPLIT_REPORT.md)
and [`multi_split/hybrid_vs_tracker_multisplit.csv`](multi_split/hybrid_vs_tracker_multisplit.csv).
The three splits are preliminary evidence only; noise remains a simplified
Gaussian perturbation of beam-power measurements.

## Matched-budget shortlist audit

`multi_split/final_audit/` is the follow-up audit. It measures tracker and
hybrid costs per the same scored targets, reports startup sweeps separately,
adds every-fourth, training-frequency, and 8-NN shortlist controls, hashes and
checks each seed's saved logits, and lists misses for every noiseless result at
or above 99.8%. Tracker settings are selected on validation data, frozen, and
then evaluated on test. See
[`FINAL_AUDIT_REPORT.md`](multi_split/final_audit/FINAL_AUDIT_REPORT.md).
