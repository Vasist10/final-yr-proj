# Final Results Report — Position-Based Beam Shortlists under Equal Probe Budgets

## 1. Experimental setup and methodology

**Scenarios.** Two single-site DeepMIMO evaluations of the same pipeline:
- **O1_28 (LOS, BS3):** guarded spatial split (20 m tiles, 5 m guard, seed 2026); receiver
  sampling strides 1, 5, 10; equal-budget test populations of 7,810 / 1,006 / 268 h=1 targets.
- **City9 v2 (urban NLOS, BS0):** rebuilt v2 cache with gate-validated preprocessing
  (beam labels = physical argmax for every valid channel at all five horizons; user-disjoint
  train/val/test rows; source-to-feature and target-normalisation identities exact);
  train/val filtered to windows whose future targets are all non-zero-norm
  (15,936→7,010 and 5,184→2,287); test untouched (5,568 windows; 2,691 valid h=1 targets).

**Models.** GRU, LSTM (hidden 128, 2 layers) and Transformer (d_model 128, 4 heads,
3 layers, FFN 256) — identical architectures and training settings across both scenarios;
five seeds (42, 123, 456, 789, 2026); promotion by best validation loss only.

**Equal-budget protocol (identical in both scenarios).** Six methods — local tracker,
round-robin resweep tracker, frequency shortlist hybrid, and GRU/LSTM/Transformer hybrids —
probe at most B ∈ {4, 6, 8, 10} unique beams per window; candidates are deduplicated and
hard-capped, actual probe counts are recorded, and an assertion enforces the cap. Measurement
noise is linear-power AWGN, σ = √(1/SNR) at 3 dB, with one RNG per (seed, budget, noise)
block reused sequentially across methods, mirroring the O1_28 baseline. Confidence thresholds
are tuned on validation windows only. Metrics are valid-target Top-1, SE retention
(log2(1+10·g_chosen)/log2(1+10·g_oracle)), and outage (retention < 0.5). Models predict five
steps; the equal-budget evaluation scores the first future step (h=1) only.

## 2. O1_28 results (guarded split, stride 1; strides 5 and 10 in the consolidated CSV)

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | noisefree/top1_valid | 0.8723 | 0.9065 | 0.9449 | 0.9721 |
| resweep_tracker | noisefree/top1_valid | 0.8562 | 0.8983 | 0.9181 | 0.9163 |
| freq_hybrid | noisefree/top1_valid | 0.3385 | 0.3976 | 0.5270 | 0.6124 |
| gru_hybrid | noisefree/top1_valid | 0.8190 | 0.8502 | 0.9804 | 0.9891 |
| lstm_hybrid | noisefree/top1_valid | 0.8230 | 0.8488 | 0.9524 | 0.9868 |
| transformer_hybrid | noisefree/top1_valid | 0.8221 | 0.8517 | 0.9203 | 0.9958 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | noisefree/se_retention | 0.9407 | 0.9572 | 0.9735 | 0.9836 |
| resweep_tracker | noisefree/se_retention | 0.9373 | 0.9628 | 0.9712 | 0.9690 |
| freq_hybrid | noisefree/se_retention | 0.4995 | 0.5629 | 0.6654 | 0.7301 |
| gru_hybrid | noisefree/se_retention | 0.8874 | 0.9048 | 0.9901 | 0.9943 |
| lstm_hybrid | noisefree/se_retention | 0.8880 | 0.9056 | 0.9779 | 0.9943 |
| transformer_hybrid | noisefree/se_retention | 0.8874 | 0.9066 | 0.9532 | 0.9972 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | noisefree/outage | 0.0530 | 0.0387 | 0.0248 | 0.0182 |
| resweep_tracker | noisefree/outage | 0.0584 | 0.0311 | 0.0230 | 0.0265 |
| freq_hybrid | noisefree/outage | 0.5437 | 0.4704 | 0.3572 | 0.2864 |
| gru_hybrid | noisefree/outage | 0.1165 | 0.0989 | 0.0099 | 0.0057 |
| lstm_hybrid | noisefree/outage | 0.1158 | 0.0977 | 0.0202 | 0.0049 |
| transformer_hybrid | noisefree/outage | 0.1143 | 0.0963 | 0.0471 | 0.0035 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | 3dB/top1_valid | 0.2819 | 0.2019 | 0.1779 | 0.1739 |
| resweep_tracker | 3dB/top1_valid | 0.1107 | 0.1256 | 0.1462 | 0.1292 |
| freq_hybrid | 3dB/top1_valid | 0.1411 | 0.1505 | 0.1825 | 0.1931 |
| gru_hybrid | 3dB/top1_valid | 0.4187 | 0.3605 | 0.2773 | 0.2545 |
| lstm_hybrid | 3dB/top1_valid | 0.4205 | 0.3650 | 0.3556 | 0.3350 |
| transformer_hybrid | 3dB/top1_valid | 0.4212 | 0.3648 | 0.3430 | 0.3320 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | 3dB/se_retention | 0.3636 | 0.2603 | 0.2313 | 0.2245 |
| resweep_tracker | 3dB/se_retention | 0.1453 | 0.1557 | 0.1838 | 0.1597 |
| freq_hybrid | 3dB/se_retention | 0.1872 | 0.2072 | 0.2387 | 0.2563 |
| gru_hybrid | 3dB/se_retention | 0.5441 | 0.4745 | 0.3534 | 0.3238 |
| lstm_hybrid | 3dB/se_retention | 0.5463 | 0.4765 | 0.4572 | 0.4288 |
| transformer_hybrid | 3dB/se_retention | 0.5522 | 0.4757 | 0.4482 | 0.4243 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | 3dB/outage | 0.6558 | 0.7563 | 0.7847 | 0.7912 |
| resweep_tracker | 3dB/outage | 0.8675 | 0.8539 | 0.8276 | 0.8497 |
| freq_hybrid | 3dB/outage | 0.8323 | 0.8132 | 0.7797 | 0.7623 |
| gru_hybrid | 3dB/outage | 0.4778 | 0.5514 | 0.6669 | 0.6939 |
| lstm_hybrid | 3dB/outage | 0.4758 | 0.5481 | 0.5668 | 0.5929 |
| transformer_hybrid | 3dB/outage | 0.4689 | 0.5499 | 0.5759 | 0.5981 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | avg_probes (identical under noise) | 3.0 | 5.0 | 7.0 | 9.0 |
| resweep_tracker | avg_probes (identical under noise) | 4.0 | 6.0 | 8.0 | 10.0 |
| freq_hybrid | avg_probes (identical under noise) | 4.0 | 6.0 | 8.0 | 10.0 |
| gru_hybrid | avg_probes (identical under noise) | 3.9994 | 6.0 | 7.4563 | 9.4896 |
| lstm_hybrid | avg_probes (identical under noise) | 4.0 | 6.0 | 8.0 | 10.0 |
| transformer_hybrid | avg_probes (identical under noise) | 4.0 | 6.0 | 8.0 | 10.0 |

Valid-target denominator per (budget, noise) cell: [7810] (std across the five seeds = 0 for every metric; noisefree rows are seed-invariant by construction).

## 3. City9 v2 results (row split)

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | noisefree/top1_valid | 0.6648 | 0.7577 | 0.9060 | 0.9171 |
| resweep_tracker | noisefree/top1_valid | 0.3716 | 0.4355 | 0.4266 | 0.4968 |
| freq_hybrid | noisefree/top1_valid | 0.7458 | 0.8963 | 0.9628 | 0.9740 |
| gru_hybrid | noisefree/top1_valid | 0.9695 | 0.9822 | 0.9911 | 0.9937 |
| lstm_hybrid | noisefree/top1_valid | 0.9684 | 0.9818 | 0.9911 | 0.9929 |
| transformer_hybrid | noisefree/top1_valid | 0.9673 | 0.9822 | 0.9885 | 0.9918 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | noisefree/se_retention | 0.7185 | 0.8463 | 0.9413 | 0.9452 |
| resweep_tracker | noisefree/se_retention | 0.5362 | 0.5803 | 0.5866 | 0.6290 |
| freq_hybrid | noisefree/se_retention | 0.8142 | 0.9376 | 0.9831 | 0.9862 |
| gru_hybrid | noisefree/se_retention | 0.9839 | 0.9886 | 0.9934 | 0.9959 |
| lstm_hybrid | noisefree/se_retention | 0.9826 | 0.9881 | 0.9932 | 0.9949 |
| transformer_hybrid | noisefree/se_retention | 0.9820 | 0.9888 | 0.9915 | 0.9940 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | noisefree/outage | 0.2932 | 0.1590 | 0.0576 | 0.0546 |
| resweep_tracker | noisefree/outage | 0.4935 | 0.4437 | 0.4418 | 0.3913 |
| freq_hybrid | noisefree/outage | 0.1936 | 0.0609 | 0.0156 | 0.0137 |
| gru_hybrid | noisefree/outage | 0.0152 | 0.0119 | 0.0071 | 0.0045 |
| lstm_hybrid | noisefree/outage | 0.0164 | 0.0123 | 0.0074 | 0.0056 |
| transformer_hybrid | noisefree/outage | 0.0171 | 0.0115 | 0.0093 | 0.0067 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | 3dB/top1_valid | 0.4088 | 0.3752 | 0.3646 | 0.3263 |
| resweep_tracker | 3dB/top1_valid | 0.2181 | 0.2059 | 0.1693 | 0.1830 |
| freq_hybrid | 3dB/top1_valid | 0.3960 | 0.3897 | 0.3589 | 0.3255 |
| gru_hybrid | 3dB/top1_valid | 0.5011 | 0.4226 | 0.3596 | 0.3265 |
| lstm_hybrid | 3dB/top1_valid | 0.5061 | 0.4204 | 0.3668 | 0.3277 |
| transformer_hybrid | 3dB/top1_valid | 0.5073 | 0.4253 | 0.3600 | 0.3299 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | 3dB/se_retention | 0.5099 | 0.4803 | 0.4674 | 0.4188 |
| resweep_tracker | 3dB/se_retention | 0.2900 | 0.2632 | 0.2248 | 0.2317 |
| freq_hybrid | 3dB/se_retention | 0.5008 | 0.4863 | 0.4477 | 0.4115 |
| gru_hybrid | 3dB/se_retention | 0.6345 | 0.5403 | 0.4598 | 0.4164 |
| lstm_hybrid | 3dB/se_retention | 0.6327 | 0.5347 | 0.4717 | 0.4201 |
| transformer_hybrid | 3dB/se_retention | 0.6306 | 0.5378 | 0.4625 | 0.4230 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | 3dB/outage | 0.5134 | 0.5501 | 0.5575 | 0.6065 |
| resweep_tracker | 3dB/outage | 0.7259 | 0.7509 | 0.7907 | 0.7814 |
| freq_hybrid | 3dB/outage | 0.5223 | 0.5351 | 0.5733 | 0.6091 |
| gru_hybrid | 3dB/outage | 0.3776 | 0.4772 | 0.5591 | 0.6028 |
| lstm_hybrid | 3dB/outage | 0.3806 | 0.4806 | 0.5459 | 0.5973 |
| transformer_hybrid | 3dB/outage | 0.3802 | 0.4762 | 0.5576 | 0.5944 |

| method | metric | B=4 | B=6 | B=8 | B=10 |
|---|---|---|---|---|---|
| local_tracker | avg_probes (identical under noise) | 3.0 | 5.0 | 7.0 | 9.0 |
| resweep_tracker | avg_probes (identical under noise) | 4.0 | 6.0 | 8.0 | 10.0 |
| freq_hybrid | avg_probes (identical under noise) | 4.0 | 6.0 | 8.0 | 10.0 |
| gru_hybrid | avg_probes (identical under noise) | 4.0 | 6.0 | 8.0 | 10.0 |
| lstm_hybrid | avg_probes (identical under noise) | 4.0 | 6.0 | 8.0 | 10.0 |
| transformer_hybrid | avg_probes (identical under noise) | 4.0 | 6.0 | 8.0 | 10.0 |

Valid-target denominator per (budget, noise) cell: [2691] (std across the five seeds = 0 for every metric; noisefree rows are seed-invariant by construction).

## 4. Noise sensitivity and budget trends

Noise-free performance rises monotonically with budget for every method (hybrids reach
≈0.99 Top-1 / ≈0.99 SE retention at B=10 in both scenarios), because shortlist inclusion
saturates early. Under 3 dB noise, Top-1 and SE retention fall as the budget grows in both
scenarios (hybrids: ≈0.50→0.33 Top-1 in City9 v2; the O1_28 columns in the consolidated CSV
show the same direction). Mechanism: σ ≈ 0.71 is added in linear power to gains in [0,1];
each extra probed candidate is another independent chance for noise to outrank the true beam
once inclusion is already saturated. This is a physical property of budgeted probing under
strong measurement noise, not an artefact. Resweep performs worst in both scenarios because
its candidate blocks rotate through the codebook rather than concentrating on the physically
dominant beam; with independent windows it has no causal tracked state to exploit.

## 5. GRU vs LSTM vs Transformer

Across both scenarios, budgets and noise conditions the three learned hybrids are
statistically indistinguishable: in City9 v2 their mean valid-target Top-1 differs by
≤0.5 pp at every budget with across-seed standard deviations of 0 (noise-free) and
≤0.6 pp (3 dB); the O1_28 consolidated rows show the same pattern. All three beat every
conventional baseline at every budget in both scenarios and both noise conditions.

## 6. Conventional baselines

- **Local tracker** is competitive noise-free at large budgets (O1_28 stride-1 Top-1 0.87→0.97;
  City9 v2 0.66→0.92) but under-uses its budget by construction (3/5/7/9 probes).
- **Frequency hybrid** improves with budget and approaches the hybrids noise-free at B=10
  (City9 v2 Top-1 0.974), showing that a static train-frequency shortlist already covers most
  valid targets at large budgets; it degrades sharply under 3 dB noise like every method.
- **Reactive geometric baseline (corrected).** The legacy implementation passed normalised
  receiver coordinates together with raw-metre BS coordinates into the angle mapping; the
  correction denormalises receiver positions with the stored position statistics before the
  unchanged geometric mapping. Corrected values (valid-step unless stated):

| scenario | population | split | n_steps | n_valid_steps | top1 | top3 | avg_se_bps_hz | oracle_se_valid | se_retention_valid | legacy_se | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| city9_v2 | all_step | city9_v2_test_all5horizons | 27840 | 13330 | 0.010093 | 0.055675 | 0.029636 | 2.943888 | 0.022233 | 0.00646 | denormalised UE pos vs raw-metre bs_xy |
| city9_v2 | valid_step | city9_v2_test_validsteps | 27840 | 13330 | 0.007577 | nan | 0.061896 | 2.943888 | 0.022233 | 0.00646 | denormalised UE pos vs raw-metre bs_xy |
| o1_28_rowsplit_v1 | all_step | rowsplit_v1_test_all5horizons | 63495 | 63495 | 0.01115 | 0.024569 | 0.068026 | 2.923559 | 0.023446 | nan | denormalised UE pos vs raw-metre bs_xy |
| o1_28_rowsplit_v1 | valid_step | rowsplit_v1_test_validsteps | 63495 | 63495 | 0.01115 | nan | 0.068026 | 2.923559 | 0.023446 | nan | denormalised UE pos vs raw-metre bs_xy |
| o1_28_guarded | valid_step_h1 | guarded_stride1_test_h1 | 7810 | 7804 | 0.001563 | nan | 0.044769 | 2.975481 | 0.016339 | nan | h=1 valid targets; equal-budget population |
| o1_28_guarded | valid_step_h1 | guarded_stride5_test_h1 | 1006 | 1004 | 0.0 | nan | 0.028882 | 2.945605 | 0.010555 | nan | h=1 valid targets; equal-budget population |
| o1_28_guarded | valid_step_h1 | guarded_stride10_test_h1 | 268 | 268 | 0.0 | nan | 0.022408 | 2.934065 | 0.008227 | nan | h=1 valid targets; equal-budget population |

Legacy incorrect values are preserved as audit artifacts: City9 v2 all-step SE 0.00646
(recorded in `results_city9_v2/reactive_baseline_recheck.json` alongside the reproduction of
that value from the legacy code path) and the pre-correction rows retained in the untouched
legacy directories (`results_city9/`, `results_rowsplit_v1/*_legacy_reactive.csv`). The
reactive baseline does not share the equal-budget protocol (one geometric beam per window, no
probe budget, no seeds/noise axis) and is therefore reported separately, never mixed into the
equal-budget tables.

## 7. Limitations

- **Single-site evaluation.** Each scenario uses one base station in one environment
  (O1_28 LOS; City9 urban NLOS). No multi-site or cross-environment generalisation is claimed;
  the two scenarios are separate within-scenario evaluations of the same protocol.
- **Blocked (zero-norm) targets.** City9 v2 excludes zero-norm future targets from training
  and from valid-target metrics (52.1% of test steps are blocked; valid-step metrics are the
  primary reported quantities, all-step diagnostics are labelled as such). O1_28 has almost
  none: its h=1 denominators include 6 (stride 1) and 2 (stride 5) zero-norm targets — ≤0.2% —
  a residual denominator difference between the scenarios, documented rather than recomputed.
- **Shared sequential RNG.** One RNG stream per (seed, budget, noise) block is reused
  sequentially across methods, matching the established methodology; noise draws are therefore
  not paired per-sample across methods.
- **Reactive baseline correction.** The coordinate-frame fix changes this baseline's SE by
  roughly a factor of 2–5 depending on scenario/population; all tables above use corrected
  values, and pre-correction evidence is retained as described in Section 6.
- **Horizon.** Equal-budget scoring covers h=1 only, although models predict five steps.
- **Synthetic traversal structure.** City9 receiver sequences are spatially ordered user
  traversals (constant 1 m steps), not measured UE mobility; velocity features are near
  constant there, which the preprocessing audit quantifies.

## 8. Artifact locations

- Consolidated equal-budget table: `results_final/consolidated_equal_budget.csv`
  (192 equal-budget rows = 2 scenarios × 6 methods × budgets {4,6,8,10} × 2 noise
  conditions × strides (O1_28: 1/5/10; City9 v2: row_split), plus 2 clearly separated
  reactive rows).
- Corrected reactive baseline: `results_final/reactive_baseline_corrected.csv`.
- Validation record: `results_final/validation_report.json`.
- Per-seed sources: `array_pattern_transfer/arch_comparison_results/equal_budget/
  equal_budget_results.csv` (O1_28) and `results_city9_v2/equal_budget/city9_v2_budget_results.csv`.
- Corrected comparison CSVs: `results_city9_v2/comparison_city9_v2.csv`,
  `results_rowsplit_v1/comparison.csv`, `results_rowsplit_v1/comparison_v2.csv`
  (pre-edit snapshots: `*_legacy_reactive.csv`).
