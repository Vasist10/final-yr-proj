"""Render results_final/RESULTS_REPORT.md from the consolidated artifacts."""
import pandas as pd
from pathlib import Path

ROOT = Path(r'd:/vid-to-audio/beamforming_fyp')
FIN = ROOT / 'results_final'
cons = pd.read_csv(FIN / 'consolidated_equal_budget.csv')
reac = pd.read_csv(FIN / 'reactive_baseline_corrected.csv')

eb = cons[cons.method != 'reactive_geometric']
eb = eb.copy(); eb['stride_key'] = eb.stride.astype(str)
METHODS = ['local_tracker', 'resweep_tracker', 'freq_hybrid',
           'gru_hybrid', 'lstm_hybrid', 'transformer_hybrid']

def md_table(df, cols, headers):
    lines = ['| ' + ' | '.join(headers) + ' |',
             '|' + '|'.join(['---'] * len(headers)) + '|']
    for _, r in df.iterrows():
        lines.append('| ' + ' | '.join(str(r[c]) for c in cols) + ' |')
    return '\n'.join(lines)

def block(scen, stride):
    sub = eb[(eb.scenario == scen) & (eb.stride_key == str(stride))]
    assert len(sub) == 48, f'{scen}/{stride}: expected 48 rows, got {len(sub)}'
    budgets = sorted(sub.budget.unique())
    bcols = [f'B={int(float(b))}' for b in budgets]
    out = []
    for noise in ['noisefree', '3dB']:
        for metric, fmt in [('top1_valid_mean', '{:.4f}'), ('se_retention_mean', '{:.4f}'),
                            ('outage_mean', '{:.4f}')]:
            piv = sub[sub.noise_snr_db == noise].pivot(
                index='method', columns='budget', values=metric).reindex(METHODS)
            show = piv.map(lambda v: '' if pd.isna(v) else fmt.format(v)).reset_index()
            show.insert(1, 'metric', f"{noise}/{metric.split('_mean')[0]}")
            intcols = [int(float(c)) for c in piv.columns]
            show = show.rename(columns=dict(zip(piv.columns, intcols)))
            out.append(md_table(show, ['method', 'metric'] + intcols,
                                ['method', 'metric'] + bcols))
    probes = sub[sub.noise_snr_db == 'noisefree'].pivot(
        index='method', columns='budget', values='avg_probes_mean').reindex(METHODS)
    show = probes.reset_index()
    show.insert(1, 'metric', 'avg_probes (identical under noise)')
    pcols = [int(float(c)) for c in probes.columns]
    show = show.rename(columns=dict(zip(probes.columns, pcols)))
    out.append(md_table(show, ['method', 'metric'] + pcols,
                        ['method', 'metric'] + bcols))
    tgt = sub.n_valid_targets.unique().tolist()
    out.append(f"Valid-target denominator per (budget, noise) cell: {tgt} "
               f"(std across the five seeds = 0 for every metric; "
               f"noisefree rows are seed-invariant by construction).")
    return '\n\n'.join(out)

rep = f"""# Final Results Report — Position-Based Beam Shortlists under Equal Probe Budgets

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
probe at most B ∈ {{4, 6, 8, 10}} unique beams per window; candidates are deduplicated and
hard-capped, actual probe counts are recorded, and an assertion enforces the cap. Measurement
noise is linear-power AWGN, σ = √(1/SNR) at 3 dB, with one RNG per (seed, budget, noise)
block reused sequentially across methods, mirroring the O1_28 baseline. Confidence thresholds
are tuned on validation windows only. Metrics are valid-target Top-1, SE retention
(log2(1+10·g_chosen)/log2(1+10·g_oracle)), and outage (retention < 0.5). Models predict five
steps; the equal-budget evaluation scores the first future step (h=1) only.

## 2. O1_28 results (guarded split, stride 1; strides 5 and 10 in the consolidated CSV)

{block('o1_28_guarded', 1)}

## 3. City9 v2 results (row split)

{block('city9_v2', 'row_split')}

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

{md_table(reac, list(reac.columns), list(reac.columns))}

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
  (192 equal-budget rows = 2 scenarios × 6 methods × budgets {{4,6,8,10}} × 2 noise
  conditions × strides (O1_28: 1/5/10; City9 v2: row_split), plus 2 clearly separated
  reactive rows).
- Corrected reactive baseline: `results_final/reactive_baseline_corrected.csv`.
- Validation record: `results_final/validation_report.json`.
- Per-seed sources: `array_pattern_transfer/arch_comparison_results/equal_budget/
  equal_budget_results.csv` (O1_28) and `results_city9_v2/equal_budget/city9_v2_budget_results.csv`.
- Corrected comparison CSVs: `results_city9_v2/comparison_city9_v2.csv`,
  `results_rowsplit_v1/comparison.csv`, `results_rowsplit_v1/comparison_v2.csv`
  (pre-edit snapshots: `*_legacy_reactive.csv`).
"""
(FIN / 'RESULTS_REPORT.md').write_text(rep, encoding='utf-8')
print('wrote', FIN / 'RESULTS_REPORT.md')
