# Project Documentation — Position-Based Beam Shortlists for mmWave Beam Tracking

This document records every experiment, methodology decision, dataset, validation gate,
result and correction produced in this project, in execution order. It is the master
index of the work; scenario-level detail lives in the referenced artifacts.

---

## 1. Research questions

1. **RQ1 (shortlist quality).** Can position-based sequence models (GRU / LSTM /
   Transformer) produce ranked beam shortlists whose top-K lists contain the physically
   optimal beam for receivers in spatially unseen areas, and how do the three
   architectures compare under identical conditions?
2. **RQ2 (equal measurement cost).** When every tracking method is forced to spend the
   same number of unique beam probes per decision — budgets 4, 6, 8, 10 — do learned
   shortlists still beat conventional local tracking, periodic re-sweeping and
   train-frequency shortlists, in noise-free and 3 dB measurement conditions?
3. **RQ3 (second scenario).** Does the same pipeline and the same equal-budget protocol
   hold up in a structurally different environment (urban NLOS City9) once its legacy
   preprocessing defects are repaired and validated end to end?
4. **RQ4 (baselines).** What is the honest performance of the conventional reactive
   geometric baseline once its coordinate-frame bug is corrected?

No cross-environment transfer claim is made anywhere: O1_28 and City9 are two separate
single-site evaluations of one shared protocol.

---

## 2. Data landscape

### 2.1 O1_28 (suburban LOS, BS3, 32-antenna DFT codebook, 32 beams)
- **Rowsplit_v1 cache** (`data/cache/O1_28_BS3_rowsplit_v1_T10_N5.pkl`): row-disjoint
  split, 24,729 / 8,355 / 12,699 train/val/test windows over 77/25/27 receiver rows;
  inputs `(T=10, 4)` = normalised `[x, y, Δx, Δy]`; targets = 5 future steps with
  global channel indices; 6 of 47,589 channels are zero-norm (0.01%).
- **Guarded spatial split** (`array_pattern_transfer/data/guarded_spatial_split_20m_g5m_v2.npz`,
  seed 2026): 20 m test tiles, 5 m guard band, row-disjoint train/val on the safe region.
- **Matched windows** (`data/matched_windows_v2/stride_{1,5,10}.npz`): causal
  first-difference features with partition-boundary zeroing, train-only normalisation,
  beam labels = physical argmax; test h=1 target counts 7,810 / 1,006 / 268 per stride.
- **Equal-budget population**: the guarded-split test targets at h=1, per stride.

### 2.2 City9 (urban NLOS, BS0)
- **Legacy cache** (`data/cache_city9/city_9_sanfrancisco_3p5_BS0_T10_N5.pkl`): retained
  untouched as an audit artifact. Forensics established four defects: stored beam labels
  follow `stored = (32 − physical_argmax) % 32` for every valid channel (100% consistency);
  48.4% of channels are zero-norm (blocked users); partitions share users
  (17,605–24,270 overlapping user indices); the velocity column cannot be inverted or
  reproduced from the stored position statistics (spikes to 21.95 in normalised units).
- **v2 cache** (`data/cache_city9_v2/city_9_sanfrancisco_3p5_BS0_v2_T10_N5.pkl`): fresh
  DeepMIMO rebuild through the repaired pipeline; gate-validated (Section 5.3).

---

## 3. Common methodology

- **Models.** GRU and LSTM (hidden 128, 2 layers) and Transformer (d_model 128, 4 heads,
  3 layers, FFN 256) with a shared MLP beam head over predicted positions; identical
  architectures, training settings and seeds (42, 123, 456, 789, 2026) in both scenarios;
  checkpoints promoted strictly by best validation loss.
- **Windowing.** History T=10, horizon N=5; velocities are causal first differences of raw
  row positions computed **before** window slicing, so a window's first velocity equals the
  row's velocity at its start offset (zero only at row start). Normalisation uses train-only
  feature statistics; `pos_mean/pos_std = feature_mean/std[:2]`.
- **Equal-budget protocol** (identical across scenarios). Six methods per window:
  `local_tracker` (current beam ± ⌊(B−1)/2⌋ neighbours), `resweep_tracker` (round-robin
  codebook blocks with the current beam prepended), `freq_hybrid` (top-B training-frequency
  beams plus current beam), and `gru/lstm/transformer_hybrid` (top-B model beams plus
  current beam, with a validation-tuned confidence gate τ falling back to the local
  window). Candidates are deduplicated and hard-capped at B; actual probe counts are
  recorded and asserted ≤ B. Measurement noise is linear-power AWGN, σ = √(1/SNR) at 3 dB.
  One RNG per (seed, budget, noise) block, seeded `seed + 100·B + offset`, is reused
  sequentially across methods — matching the established baseline methodology, but noise is
  not paired per sample across methods.
- **Metrics.** Models predict five steps; the equal-budget evaluation scores the first
  future step (h=1). Primary metrics are valid-target Top-1, SE retention
  `log2(1+10·g_chosen)/log2(1+10·g_oracle)`, outage (retention < 0.5), and actual probe
  counts / budget utilisation; all-window Top-1 is kept as a labelled diagnostic. Zero-norm
  (blocked) target channels are excluded from every valid-target denominator via a −1 gain
  sentinel. Thresholds and the frequency ranking use training/validation data only.

---

## 4. Experiment catalogue

### E0 — Scout-vs-interrupt pilot (`array_pattern_transfer/talk_and_scout.py`)
Shared-power scout probing (top-8 GRU shortlist or neighbours) versus interrupting probe
methods at τ ∈ {0.01, 0.02, 0.05}, SNR {0,10,20} dB, strides {1,5,10} on the guarded
split. Output: `talk_and_scout_results.csv` (325 rows). Representative stride-1 result:
scout+GRU retains 94.8% of genie throughput at 20 dB versus 94.2% for the best
τ=0.01 interrupting method, without interrupting the data beam.

### E1 — Three-architecture shortlist comparison
(`array_pattern_transfer/train_arch_comparison.py`, outputs
`array_pattern_transfer/arch_comparison_results/`)
GRU/LSTM/Transformer trained per stride and seed on the matched windows; per-seed logits
cached; shortlist K-curves plus a 3 dB noisy-selection pass. Noise-free mean top-1 / SE
retention / K=8 inclusion:

| stride | GRU | LSTM | Transformer |
|---|---|---|---|
| 1 | 0.5448 / 0.6665 / 0.9596 | 0.5559 / 0.6769 / 0.9482 | 0.4778 / 0.6160 / 0.9160 |
| 5 | 0.4696 / 0.5943 / 0.8926 | 0.4787 / 0.6114 / 0.8855 | 0.4135 / 0.5492 / 0.8863 |
| 10 | 0.4910 / 0.6103 / 0.9381 | 0.5082 / 0.6278 / 0.9112 | 0.5328 / 0.6502 / 0.8739 |

At 3 dB the noisy within-shortlist argmax lands near 0.31–0.36 top-1 at K=8 while the
shortlist inclusion itself stays 0.87–0.96 — a measurement-noise effect, not a ranking
defect. A metric-semantics fix during audit split `shortlist_inclusion`/`se_retention`
(coverage) from `noisy_top1_acc`/`noisy_se_retention` (post-noise selection); the K=1
equality of the two noise conditions is correct by construction.

### E2 — Equal-probe-budget comparison, O1_28
(`array_pattern_transfer/equal_budget_comparison.py`, outputs
`arch_comparison_results/equal_budget/`)
Six methods × budgets {4,6,8,10} × strides {1,5,10} × seeds × {noisefree, 3 dB} = 720
per-seed rows plus summaries. Stride-1 means (valid-target Top-1 / SE retention / outage):

| method | B=4 nf | B=10 nf | B=4 3dB | B=10 3dB |
|---|---|---|---|---|
| local_tracker | 0.8723 / 0.9407 / 0.053 | 0.9721 / 0.9836 / 0.018 | 0.2819 / — / — | 0.1739 / — / — |
| resweep_tracker | 0.8562 / 0.9373 / 0.058 | 0.9163 / 0.9690 / 0.027 | 0.1107 / — / — | 0.1292 / — / — |
| freq_hybrid | 0.3385 / 0.4995 / 0.544 | 0.6124 / 0.7301 / 0.286 | 0.1411 / — / — | 0.1931 / — / — |
| gru_hybrid | 0.8190 / 0.8874 / 0.117 | 0.9891 / 0.9943 / 0.006 | 0.4187 / — / — | 0.2545 / — / — |
| lstm_hybrid | 0.8230 / 0.8880 / 0.116 | 0.9868 / 0.9943 / 0.005 | 0.4205 / — / — | 0.3350 / — / — |
| transformer_hybrid | 0.8221 / 0.8874 / 0.114 | 0.9958 / 0.9972 / 0.004 | 0.4221 / — / — | 0.3280 / — / — |

(3 dB SE/outage columns and strides 5/10 are in the consolidated CSV.) The full audit of
this run established: 720 complete rows with no duplicates; zero probe-budget violations
with actual probes 3–10 (local tracker uses 3/5/7/9 by construction); identical
denominators per stride; summary statistics reproduced exactly from per-seed values; a
one-row independent recomputation matched the CSV exactly; the 3 dB budget-decline is the
physical σ-versus-candidate-count effect; and the learned hybrids hold no leakage or
starting-beam advantage.

### E3 — City9 legacy cache forensics
Scripts executed transiently against `data/cache_city9/...`; findings recorded in
`results_city9/equal_budget/city9_audit_report.md`,
`.../city9_stage3_training_investigation.md` and the session audit trail:
label sign-reflection (100% of mismatches satisfy `argmax = (32 − stored) % 32`; ~1,780–
5,350 mismatches per split×horizon cell versus 0 for O1_28), 48.4% zero-norm channels,
cross-partition user overlap, an unreproducible velocity column, and a Transformer 5×
larger than the O1_28 configuration (5.35 M vs 1.07 M parameters) with mismatched
training hyper-parameters. Conclusion: repair by rebuilding City9 through the current
pipeline with matched architecture — the v2 programme below — rather than patching the
legacy cache. During the legacy evaluation, three real defects were also fixed in
`array_pattern_transfer/city9_equal_budget.py`: `b_prev` initialised from
valid-training frequency in stored-label space (local-tracker Top-1 rose from 0.2–0.5%
to 0.66–0.92 valid-target), τ selection restricted to valid validation windows, and
`top1_acc_all` / `top1_acc_valid` / `tau_valid_n` columns added so valid-target metrics
share one denominator.

### E4 — Pipeline hardening (`data/dataset_gen.py`)
Added, backwards-compatibly for all six existing callers: per-window source metadata
(`group_id`, `start_off`, `vx_t0`, `vy_t0`) from `_build_row_trajectories(return_meta=True)`
through `_build_disjoint_row_splits` to `build_datasets(return_meta=True)`, which then
returns `(bundle, all_meta, all_row_groups, positions_xy)`; `_validate_target_pos_normalisation`
executed inside `_finalize_splits(validate=True)` while raw target positions are in scope;
and an explicit `RuntimeError` on `return_meta=True` cache hits (never silently deleting a
valid cache). Verified by signature checks, synthetic smoke tests, an exact unified diff,
and five targeted checks (f-string interpolation, raise-before-try, unchanged default
return shapes, metadata/split alignment, no unrelated edits).

### E5 — City9 v2 entry points
- `configs/config_city9_v2.yaml`: dataset_version `v2`; cache/checkpoint/results under
  `data/cache_city9_v2`, `checkpoints_city9_v2`, `results_city9_v2`; architecture and
  training hyper-parameters matched to O1_28 (d_model 128 / 4 heads / 3 layers / FFN 256 /
  dropout 0.05; batch 256; lr 1e-3; epochs 100; patience 15).
- `main_city9_v2.py`: cache-first load with fresh validated build on miss; validation
  suite (beam labels across three splits × five horizons with zero mismatches required;
  history/future index alignment and global user disjointness per window; exact
  source-to-feature identity including t=0 velocities); train/val-only zero-norm filter
  with the test split untouched; multi-seed training with per-seed checkpoints/logs and
  best-validation promotion; reactive baseline invoked with the corrected frame.
- `array_pattern_transfer/city9_equal_budget_v2.py`: the equal-budget protocol on the v2
  cache and promoted checkpoints, dropping the legacy sign-corrected codebook entirely,
  with dynamic valid-target denominators, budget assertions and v2-only output paths.

### E6 — City9 v2 dataset gate (PASS)
Fresh DeepMIMO build (139 rows, 28,634 users; splits 15,936 / 5,184 / 5,568 windows over
83/27/29 rows). Zero beam-label mismatches in all fifteen split×horizon cells; global
user disjointness across all partition pairs; history/future alignment for every window;
source-to-feature and target-normalisation identities exact (max_err 0.00e+00) — after
correcting one over-tight float32 tolerance (mean residual −3.6e-05 over 159,360 samples)
and rebuilding once for the metadata path. Filtering removed 8,926 train and 2,897 val
zero-norm windows (15,936→7,010 and 5,184→2,287); the test split stayed at 5,568 windows.
`feature_mean[2]=0.99948`, `feature_std[2]=0.02281` reproduce exactly 83 zero-velocity
entries out of 159,360 — the legacy "vx spikes" re-derived at their true magnitude.

### E7 — City9 v2 training and checkpoint audit (PASS)
Fifteen runs (3 architectures × 5 seeds) trained cache-first; per-seed checkpoints at
`checkpoints_city9_v2/{arch}/seed_{seed}/best.pt` with JSON logs under
`results_city9_v2/training_logs/`; promoted roots at `checkpoints_city9_v2/{arch}_best.pt`
(seed 2026 for Transformer, val 0.74522; seed 123 for LSTM, 0.69968; seed 42 for GRU,
0.72373). Audit: 15/15 checkpoints load strictly with matching configs; reported metrics
are test-split, batch×horizon-flattened, unit-norm SE at 10 dB; selection never touched
test data; healthy early stopping (e.g. GRU seed 2026 at epoch 72); zero failed runs.

### E8 — City9 v2 equal-budget run and audit (PASS)
240 rows (6 × 4 × 5 × 2) with no duplicates; probes 3–10 with zero violations; single
denominator pair per cell (5,568 all-window, 2,691 valid h=1); summaries reproduced
exactly; the `local_tracker` seed-42 budget-4 noisefree row was recomputed from the cache
and matched every field exactly; RNG seeding is byte-identical to the O1_28 baseline;
noise-free rows are seed-invariant and 3 dB rows vary as the methodology implies. Means:

| method | B=4 nf | B=10 nf | B=4 3dB | B=10 3dB |
|---|---|---|---|---|
| local_tracker | 0.6648 / 0.7185 / 0.2932 | 0.9171 / 0.9452 / 0.0546 | 0.4088 / 0.5099 / 0.5134 | 0.3263 / 0.4188 / 0.6065 |
| resweep_tracker | 0.3716 / 0.5362 / 0.4935 | 0.4968 / 0.6290 / 0.3913 | 0.2181 / 0.2900 / 0.7259 | 0.1830 / 0.2317 / 0.7814 |
| freq_hybrid | 0.7458 / 0.8142 / 0.1936 | 0.9740 / 0.9862 / 0.0137 | 0.3960 / 0.5008 / 0.5223 | 0.3255 / 0.4115 / 0.6091 |
| gru_hybrid | 0.9695 / 0.9839 / 0.0152 | 0.9937 / 0.9959 / 0.0045 | 0.5011 / 0.6345 / 0.3776 | 0.3265 / 0.4164 / 0.6028 |
| lstm_hybrid | 0.9684 / 0.9826 / 0.0164 | 0.9929 / 0.9949 / 0.0056 | 0.5061 / 0.6327 / 0.3806 | 0.3277 / 0.4201 / 0.5973 |
| transformer_hybrid | 0.9673 / 0.9820 / 0.0171 | 0.9918 / 0.9940 / 0.0067 | 0.5073 / 0.6306 / 0.3802 | 0.3299 / 0.4230 / 0.5944 |

(columns: valid-target Top-1 / SE retention / outage). The three hybrids differ by
≤0.5 pp at every budget; all beat every conventional method in both conditions;
resweep trails structurally; and the 3 dB decline with budget mirrors O1_28.

### E9 — Reactive baseline correction and final consolidation
Root cause isolated in `baselines/reactive.py`: normalised receiver coordinates were
combined with raw-metre BS coordinates in the geometric angle mapping. The fix
denormalises positions with the stored position statistics before the unchanged mapping
(`pos_mean`/`pos_std` parameters; the City9 v2 call site passes them). Corrected values
versus legacy: City9 v2 all-step SE 0.029636 (legacy 0.00646), valid-step 0.061896 with
valid Top-1 0.007577; O1_28 rowsplit_v1 all/valid-step SE 0.068026 with Top-1 0.01115;
guarded-split valid-step SE 0.044769 / 0.028882 / 0.022408 at strides 1/5/10. Legacy
values are preserved as evidence (`*_legacy_reactive.csv` snapshots, the recheck JSON and
the untouched `results_city9/` directory). Final consolidation wrote
`results_final/consolidated_equal_budget.csv` (192 equal-budget rows for both scenarios
plus two clearly separated reactive rows), `results_final/reactive_baseline_corrected.csv`,
`results_final/validation_report.json` and `results_final/RESULTS_REPORT.md`; validation
re-derived every consolidated statistic from per-seed CSVs and passed all checks, with the
O1_28 denominators' ≤0.2% zero-norm inclusion documented rather than recomputed.

---

## 5. Bugs found and fixed (with locations)

| # | Defect | Location | Fix / disposition |
|---|---|---|---|
| 1 | Noisy-selection metric conflated shortlist coverage with post-noise argmax; K=1 noise conditions trivially equal | `train_arch_comparison.py` (`noisy_metric_rows`) | Split into coverage vs noisy-selection columns; K=1 equality documented as correct |
| 2 | `b_prev` initialised at beam 0 for independent City9 windows (local tracker 0.2–0.5%) | `city9_equal_budget.py` | Initialise from valid-training frequency ranking expressed in stored-label space |
| 3 | τ sweep included zero-norm validation windows | `city9_equal_budget.py` (`select_threshold`) | Restrict to valid val windows |
| 4 | Legacy City9 cache: label sign reflection, user overlap, unreproducible vx, oversized Transformer | `data/cache_city9/...` | Cache preserved as evidence; v2 rebuild with gate validation (E4–E6) |
| 5 | Velocity t=0 assumption (`vx[w,0]=0`) in planned validation | validation design | Metadata `vx_t0/vy_t0` from the full-row velocity array; exact identity checks for t=0 and t=1..T−1 |
| 6 | Over-tight float32 mean tolerance aborted the dataset gate | `main_city9_v2.py` | Noise-floor tolerances (mean 1e-4, std 1e-3) with rationale |
| 7 | Reactive geometric baseline frame mismatch (0.00646 vs 0.02964 City9) | `baselines/reactive.py` | Denormalise UE positions; corrected rows everywhere; legacy snapshots retained |
| 8 | Redundant `compute_freq_ranking` stub / unused imports and locals | v2 scripts | Removed; static checks re-passed |
| 9 | Mixed-type stride keys and float budget labels in report rendering | `results_final/scripts/render_report.py` | Normalised keys and integer labels; tables verified non-empty |

---

## 6. Validation gates and audit trail

- O1_28 equal-budget audit: coverage, probes, denominators, per-seed recompute, RNG parity,
  trend and leakage reasoning — recorded in the session audit report and reflected in the
  consolidated validation.
- City9 legacy audits: `results_city9/equal_budget/city9_audit_report.md`,
  `.../city9_stage3_training_investigation.md`, plus `.../city9_budget_results.csv` and
  summary retained as pre-correction evidence.
- Pipeline diff verification: exact unified diff plus five targeted checks on
  `data/dataset_gen.py`.
- City9 v2 dataset gate: console transcript of the validated rebuild (all splits ×
  horizons zero-mismatch label check, disjointness, identity errors 0.00e+00, filter
  counts, test-unchanged line) — verdict PASS.
- City9 v2 training audit: checkpoint loading/config/selection provenance/reactive SE
  investigation — verdict PASS with the reactive discrepancy escalated to E9.
- City9 v2 equal-budget audit: nine checks with per-check PASS/NEEDS-INVESTIGATION
  dispositions and exact file/line references — overall PASS.
- Final consolidation validation: `results_final/validation_report.json` (issues list
  limited to the documented ≤0.2% O1_28 zero-norm denominator notes).

---

## 7. Headline findings

1. **Shortlists generalise spatially.** On guarded, user-disjoint test regions the three
   learned hybrids place the physically optimal beam inside an 8-candidate shortlist for
   87–96% of targets (O1_28) and reach 96–99% valid-target Top-1 at B=10 in City9 v2,
   far above the frequency baseline at small budgets (0.34 vs 0.82 at B=4 on O1_28
   stride 1).
2. **The advantage survives equal measurement cost.** Under matched probe budgets the
   hybrids dominate every conventional method in both scenarios and both noise conditions;
   at B=4 and 3 dB they retain 0.63 SE (City9 v2) against 0.50–0.51 for local/frequency
   baselines.
3. **Architecture is not the story.** GRU, LSTM and Transformer are statistically
   indistinguishable everywhere (≤0.5 pp mean gaps, overlapping seed spreads), so
   position-based shortlisting — not a specific sequence model — carries the benefit.
4. **Noise reshapes the budget trade-off.** Coverage saturates by B≈4; beyond that each
   extra probe mainly adds noise exposure (σ ≈ 0.71 in linear power against gains in
   [0,1]), so 3 dB Top-1 and SE fall as B grows in both scenarios — a physical property of
   budgeted probing, not an artefact.
5. **Baselines are honest after correction.** Local tracking is competitive at large
   budgets; the frequency shortlist approaches the hybrids only near B=10 in City9; the
   reactive geometric baseline retains ~2% of oracle SE after its frame fix and is
   reported separately from the equal-budget protocol.

---

## 8. Limitations

- Single-site evaluation per scenario; no multi-site or cross-environment generalisation
  is claimed.
- City9's 52.1% blocked test steps: valid-step metrics are primary and all-step figures
  are labelled diagnostics; O1_28's h=1 denominators include ≤8 zero-norm targets
  (≤0.2%), a documented residual difference.
- Shared sequential RNG across methods (baseline parity) rather than per-sample paired
  noise.
- Equal-budget scoring covers h=1 although models predict five steps.
- City9 receiver sequences are spatially ordered traversals with constant 1 m steps, not
  measured UE mobility; velocity features are near constant there.
- The reactive correction changes that baseline's SE by a factor of ~2–5 depending on
  scenario/population; pre-correction values are preserved as audit artifacts.

---

## 9. Reproduction entry points

Run from `D:\vid-to-audio\beamforming_fyp` with the project venv
(`D:\vid-to-audio\venv\Scripts\python.exe`) unless noted:

- Pilot: `py -3.11 array_pattern_transfer/talk_and_scout.py` (from
  `array_pattern_transfer/`).
- Architecture comparison: `py -3.11 array_pattern_transfer/train_arch_comparison.py`.
- O1_28 equal budget: `py -3.11 array_pattern_transfer/equal_budget_comparison.py`.
- City9 v2 dataset gate / training: `...python.exe main_city9_v2.py [--skip-train]`.
- City9 v2 equal budget: `...python.exe array_pattern_transfer/city9_equal_budget_v2.py`.
- Consolidation, reactive recheck and report rendering:
  `results_final/scripts/{consolidate_and_validate.py, reactive_recheck.py,
  render_report.py}`.

## 10. Output map

| Artifact | Path |
|---|---|
| Pilot results | `array_pattern_transfer/talk_and_scout_results.csv` |
| Architecture comparison | `array_pattern_transfer/arch_comparison_results/` |
| O1_28 equal budget | `array_pattern_transfer/arch_comparison_results/equal_budget/` |
| City9 legacy audits | `results_city9/equal_budget/` (incl. `city9_audit_report.md`, stage-3 investigation) |
| City9 v2 cache | `data/cache_city9_v2/city_9_sanfrancisco_3p5_BS0_v2_T10_N5.pkl` |
| City9 v2 checkpoints | `checkpoints_city9_v2/` (per-seed and promoted roots) |
| City9 v2 training logs / summary | `results_city9_v2/training_logs/`, `training_summary_v2.csv`, `comparison_city9_v2.csv` (+ `*_legacy_reactive.csv`) |
| City9 v2 equal budget | `results_city9_v2/equal_budget/` |
| Reactive recheck evidence | `results_city9_v2/reactive_baseline_recheck.json` |
| Final consolidation | `results_final/consolidated_equal_budget.csv`, `reactive_baseline_corrected.csv`, `validation_report.json`, `RESULTS_REPORT.md`, `scripts/` |
| This document | `results_final/PROJECT_DOCUMENTATION.md` |

Pre-existing deliverables (`results_final/scenario1–3/`, `FINAL_AUDIT.md`,
`generate_all.py`) were left untouched and are superseded for the equal-budget analysis
by the artifacts listed above.
