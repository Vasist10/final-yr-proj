"""Final correction + consolidation for O1_28 and City9 v2.

1. Recompute the frame-corrected reactive baseline for:
     - City9 v2 cache test split (all-step and valid-step metrics)
     - O1_28 rowsplit_v1 cache test split (all-step and valid-step metrics)
     - O1_28 guarded-split matched windows, per stride (valid h=1 metrics)
2. Preserve legacy comparison CSVs as *_legacy_reactive.csv, then rewrite the
   reactive rows / reactive_se column with corrected values.
3. Build results_final/consolidated_equal_budget.csv unifying both scenarios'
   equal-budget summaries (valid-target metrics), plus a clearly separated
   reactive section.
4. Validate: recompute consolidated stats from per-seed CSVs; dupes/missing;
   probe-budget compliance; denominator consistency.
Read-only everywhere else. No training, no equal-budget rerun.
"""
import sys, json, shutil
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, r'd:/vid-to-audio/beamforming_fyp')
from utils.codebook import geometric_beam_index

ROOT = Path(r'd:/vid-to-audio/beamforming_fyp')
FIN = ROOT / 'results_final'; FIN.mkdir(exist_ok=True)
SNR = 10.0; NB = 32

# ── reactive recomputation (shared) ───────────────────────────────────────────
def reactive_metrics(last_norm, pos_mean, pos_std, bs_xy, channels, codebook,
                     ci, tb):
    pos = last_norm * np.asarray(pos_std) + np.asarray(pos_mean)
    geom = np.array([geometric_beam_index(p, bs_xy, NB) for p in pos], dtype=np.int64)
    H = ci.shape[1]
    steps = ci.reshape(-1); beams = np.repeat(geom, H)
    norms = np.linalg.norm(channels, axis=1)
    valid = norms[steps] > 1e-10
    h = channels[steps].astype(np.complex64)
    gn = np.linalg.norm(h, axis=1, keepdims=True); gn = np.where(gn < 1e-10, 1.0, gn)
    h = h / gn
    gains = np.abs(h.conj() @ codebook) ** 2
    chosen = gains[np.arange(len(beams)), beams]
    se = np.log2(1 + SNR * chosen); oracle = np.log2(1 + SNR * gains.max(axis=1))
    flat_true = tb.reshape(-1)
    off = np.stack([-1, 0, 1])
    cand = (beams[None, :] + off[:, None]) % NB
    top3_all = float(np.mean(np.any(cand == flat_true[None, :], axis=0)))
    return dict(
        n_windows=int(len(geom)), n_steps=int(len(beams)),
        n_valid_steps=int(valid.sum()),
        top1_all=round(float(np.mean(beams == flat_true)), 6),
        top3_all=round(top3_all, 6),
        se_all=round(float(se.mean()), 6),
        top1_valid=round(float(np.mean(beams[valid] == flat_true[valid])), 6),
        se_valid=round(float(se[valid].mean()), 6),
        oracle_se_valid=round(float(oracle[valid].mean()), 6),
        se_retention_valid=round(float(np.mean(se[valid] / oracle[valid])), 6),
    )

def load_split(cache, split):
    sd = cache[split]
    g = lambda k: (sd[k].numpy() if hasattr(sd[k], 'numpy') else np.asarray(sd[k]))
    return g('inputs'), g('target_beams'), g('channel_indices')

react_rows = []

# City9 v2
import pickle as _p
with open(ROOT/'data/cache_city9_v2/city_9_sanfrancisco_3p5_BS0_v2_T10_N5.pkl','rb') as f:
    c9 = _p.load(f)
x, tb, ci = load_split(c9, 'test')
ch, W = np.array(c9['channels']), np.array(c9['codebook'])
bs = np.array(c9['bs_xy']); pm = np.array(c9['pos_mean']); ps = np.array(c9['pos_std'])
c9m = reactive_metrics(x[:, -1, :2], pm, ps, bs, ch, W, ci, tb)
print('city9_v2 corrected reactive:', c9m)
assert abs(c9m['se_all'] - 0.02964) < 5e-4 and abs(c9m['se_valid'] - 0.0619) < 5e-4 \
   and abs(c9m['top1_valid'] - 0.00758) < 5e-4, 'City9 corrected values mismatch audit'
for pop, key_t1, key_se in [('all_step','top1_all','se_all'), ('valid_step','top1_valid','se_valid')]:
    react_rows.append(dict(scenario='city9_v2', population=pop,
        split='city9_v2_test_all5horizons' if pop=='all_step' else 'city9_v2_test_validsteps',
        n_steps=c9m['n_steps'], n_valid_steps=c9m['n_valid_steps'],
        top1=c9m[key_t1], top3=(c9m['top3_all'] if pop=='all_step' else ''),
        avg_se_bps_hz=c9m[key_se],
        oracle_se_valid=c9m['oracle_se_valid'],
        se_retention_valid=c9m['se_retention_valid'],
        legacy_se=0.00646, note='denormalised UE pos vs raw-metre bs_xy'))

# O1_28 rowsplit_v1
with open(ROOT/'data/cache/O1_28_BS3_rowsplit_v1_T10_N5.pkl','rb') as f:
    import pickle as _p2; o1 = _p2.load(f)
x, tb, ci = load_split(o1, 'test')
ch, W = np.array(o1['channels']), np.array(o1['codebook'])
bs = np.array(o1['bs_xy']); pm = np.array(o1['pos_mean']); ps = np.array(o1['pos_std'])
o1m = reactive_metrics(x[:, -1, :2], pm, ps, bs, ch, W, ci, tb)
print('o1_28 rowsplit_v1 corrected reactive:', o1m)
for pop, key_t1, key_se in [('all_step','top1_all','se_all'), ('valid_step','top1_valid','se_valid')]:
    react_rows.append(dict(scenario='o1_28_rowsplit_v1', population=pop,
        split='rowsplit_v1_test_all5horizons' if pop=='all_step' else 'rowsplit_v1_test_validsteps',
        n_steps=o1m['n_steps'], n_valid_steps=o1m['n_valid_steps'],
        top1=o1m[key_t1], top3=(o1m['top3_all'] if pop=='all_step' else ''),
        avg_se_bps_hz=o1m[key_se],
        oracle_se_valid=o1m['oracle_se_valid'],
        se_retention_valid=o1m['se_retention_valid'],
        legacy_se='', note='denormalised UE pos vs raw-metre bs_xy'))

# O1_28 guarded split, per stride (matched_windows_v2)
for s in (1, 5, 10):
    with np.load(ROOT/f'array_pattern_transfer/data/matched_windows_v2/stride_{s}.npz') as d:
        xt, cidx, tbt = d['x_test'], d['cidx_test'], d['beam_test']
        fmv, fsv = d['feature_mean'], d['feature_std']
        chs, Wv = d['channels'], d['codebook']
    m = reactive_metrics(xt[:, -1, :2], fmv[:2], fsv[:2], bs, chs, Wv, cidx, tbt)
    print(f'o1_28 guarded stride={s} reactive:', m)
    react_rows.append(dict(scenario='o1_28_guarded', population='valid_step_h1',
        split=f'guarded_stride{s}_test_h1', n_steps=int(len(cidx)),
        n_valid_steps=int((np.linalg.norm(chs[cidx[:,0]],axis=1)>1e-10).sum()),
        top1=m['top1_valid'], top3='', avg_se_bps_hz=m['se_valid'],
        oracle_se_valid=m['oracle_se_valid'], se_retention_valid=m['se_retention_valid'],
        legacy_se='', note='h=1 valid targets; equal-budget population'))

rdf = pd.DataFrame(react_rows)
rdf.to_csv(FIN/'reactive_baseline_corrected.csv', index=False)
print('wrote', FIN/'reactive_baseline_corrected.csv')

# ── legacy copies + reactive-row replacement ─────────────────────────────────
def backup(p: Path):
    leg = p.with_name(p.stem + '_legacy_reactive.csv')
    if not leg.exists(): shutil.copy2(p, leg)
    return leg

# City9 v2 comparison CSV
p = ROOT/'results_city9_v2/comparison_city9_v2.csv'; leg = backup(p)
df = pd.read_csv(p)
old = df[df.arch == 'reactive']
df.loc[df.arch == 'reactive', ['top1_acc','top3_acc','misalignment_rate',
        'avg_spectral_efficiency']] = [c9m['top1_all'], c9m['top3_all'],
        1 - c9m['top1_all'], c9m['se_all']]
df.to_csv(p, index=False)
print(f'city9_v2 comparison updated (legacy at {leg.name}); old reactive SE={old.avg_spectral_efficiency.tolist()}')

# O1_28 rowsplit_v1 comparison.csv
p = ROOT/'results_rowsplit_v1/comparison.csv'; leg = backup(p)
df = pd.read_csv(p)
old = df[df.model_name == 'reactive']
df.loc[df.model_name == 'reactive', ['top1_acc','top3_acc','misalignment_rate',
        'avg_spectral_efficiency']] = [o1m['top1_all'], o1m['top3_all'],
        1 - o1m['top1_all'], o1m['se_all']]
df.to_csv(p, index=False)
print(f'o1_28 comparison updated (legacy at {leg.name}); old reactive SE={old.avg_spectral_efficiency.tolist()}')

# O1_28 comparison_v2.csv: replace reactive_se column
p = ROOT/'results_rowsplit_v1/comparison_v2.csv'; leg = backup(p)
df = pd.read_csv(p)
old_vals = sorted(df.reactive_se.unique().tolist())
df['reactive_se'] = o1m['se_all']
df.to_csv(p, index=False)
print(f'o1_28 comparison_v2 reactive_se -> {o1m["se_all"]} (legacy values {old_vals} at {leg.name})')

# ── consolidated equal-budget table ───────────────────────────────────────────
eb_o1_dir = ROOT/'array_pattern_transfer/arch_comparison_results/equal_budget'
o1s = pd.read_csv(eb_o1_dir/'equal_budget_summary.csv')
o1r = pd.read_csv(eb_o1_dir/'equal_budget_results.csv')
c9s = pd.read_csv(ROOT/'results_city9_v2/equal_budget/city9_v2_budget_summary.csv')
c9r = pd.read_csv(ROOT/'results_city9_v2/equal_budget/city9_v2_budget_results.csv')

rows = []
o1_targets_by_stride = {int(s): int(n) for s, n in
                        o1r.groupby('stride').n_steps.first().items()}
for _, r in o1s.iterrows():
    rows.append(dict(scenario='o1_28_guarded', stride=int(r.stride), method=r.method,
        budget=int(r.budget), noise_snr_db=r.noise_snr_db, n_seeds=int(r.n_seeds),
        top1_valid_mean=r.top1_mean, top1_valid_std=r.top1_std,
        se_retention_mean=r.se_ret_mean, se_retention_std=r.se_ret_std,
        outage_mean=r.outage_mean, outage_std=r.outage_std,
        avg_probes_mean=r.avg_probes_mean, budget_util_mean=r.budget_util_mean,
        n_valid_targets=o1_targets_by_stride[int(r.stride)],
        metric_note='O1_28 top1 denominator = all h=1 targets (all valid in this scenario)'))
for _, r in c9s.iterrows():
    rows.append(dict(scenario='city9_v2', stride='row_split', method=r.method,
        budget=int(r.budget), noise_snr_db=r.noise_snr_db, n_seeds=int(r.n_seeds),
        top1_valid_mean=r.top1_valid_mean, top1_valid_std=r.top1_valid_std,
        se_retention_mean=r.se_ret_mean, se_retention_std=r.se_ret_std,
        outage_mean=r.outage_mean, outage_std=r.outage_std,
        avg_probes_mean=r.avg_probes_mean, budget_util_mean=r.budget_util_mean,
        n_valid_targets=int(r.n_steps_valid),
        metric_note='City9 v2 top1 denominator = valid h=1 targets (zero-norm excluded)'))

# reactive section, clearly separated (different protocol: one geometric beam
# per window, no probe budget, no seeds/noise axis)
for scen, m, ntgt in [('o1_28_rowsplit_v1', o1m, o1m['n_valid_steps']),
                      ('city9_v2', c9m, c9m['n_valid_steps'])]:
    rows.append(dict(scenario=scen, stride='reactive_protocol', method='reactive_geometric',
        budget='', noise_snr_db='noisefree', n_seeds=1,
        top1_valid_mean=m['top1_valid'], top1_valid_std=0.0,
        se_retention_mean=m['se_retention_valid'], se_retention_std=0.0,
        outage_mean=round(1 - m['se_retention_valid'], 4), outage_std=0.0,
        avg_probes_mean=1.0, budget_util_mean='',
        n_valid_targets=ntgt,
        metric_note='single geometric beam from last position; NOT equal-budget protocol; valid-step metrics'))
cons = pd.DataFrame(rows)
cons.to_csv(FIN/'consolidated_equal_budget.csv', index=False)
print('wrote', FIN/'consolidated_equal_budget.csv', '| rows =', len(cons),
      '| equal-budget rows =', len(cons[cons.method != 'reactive_geometric']),
      '| reactive rows =', int((cons.method=='reactive_geometric').sum()))

# ── validation ────────────────────────────────────────────────────────────────
print('\n=== VALIDATION ===')
issues = []
# per-seed recompute for consolidated equal-budget rows
def check_block(per, summdf, cols, scen):
    for _, r in summdf.iterrows():
        m = (per.method == r.method) & (per.budget == r.budget) & \
            (per.noise_snr_db == r.noise_snr_db)
        if 'stride' in per.columns and pd.notna(r.get('stride')):
            m &= per.stride == r.stride
        sub = per[m]
        if len(sub) != 5: issues.append((scen,'n_seeds',r.method,r.budget,r.noise_snr_db,len(sub)))
        for pc, sc in cols:
            if abs(sub[pc].mean() - r[sc]) > 5e-5:
                issues.append((scen,'mean',r.method,r.budget,r.noise_snr_db,pc))
check_block(o1r, o1s, [('top1_acc','top1_mean'),('se_retention','se_ret_mean'),
                       ('outage_prob','outage_mean'),('avg_probes','avg_probes_mean')], 'o1_28')
check_block(c9r, c9s, [('top1_acc_valid','top1_valid_mean'),('se_retention','se_ret_mean'),
                      ('outage_prob','outage_mean'),('avg_probes','avg_probes_mean')], 'city9_v2')
# duplicates / completeness
key_o1 = o1r[['method','stride','budget','seed','noise_snr_db']]
if key_o1.duplicated().any(): issues.append(('o1_28','dup_rows'))
if len(o1r) != 6*4*3*2*5: issues.append(('o1_28','row_count',len(o1r)))
key_c9 = c9r[['method','budget','seed','noise_snr_db']]
if key_c9.duplicated().any(): issues.append(('city9_v2','dup_rows'))
if len(c9r) != 6*4*2*5: issues.append(('city9_v2','row_count',len(c9r)))
# probe compliance
for tag, per in [('o1_28', o1r), ('city9_v2', c9r)]:
    v = int((per.avg_probes > per.budget + 1e-9).sum())
    if v: issues.append((tag,'probe_violations',v))
    print(f'{tag}: probe violations={v}; avg_probes range '
          f'[{per.avg_probes.min()},{per.avg_probes.max()}]')
# denominators
for tag, per, col in [('o1_28', o1r, 'n_steps'), ('city9_v2', c9r, 'n_steps_valid')]:
    uniq = per.groupby(['stride','budget','noise_snr_db'])[col].nunique() if tag=='o1_28' \
           else per.groupby(['budget','noise_snr_db'])[col].nunique()
    if int(uniq.max()) != 1: issues.append((tag,'denominator_unique'))
    print(f'{tag}: unique {col} per cell = 1; values = {sorted(per[col].unique())}')
# O1_28 h=1 validity cross-check per stride
for s in (1,5,10):
    with np.load(ROOT/f'array_pattern_transfer/data/matched_windows_v2/stride_{s}.npz') as d:
        cidx = d['cidx_test']; chs = d['channels']
    n_valid = int((np.linalg.norm(chs[cidx[:,0]],axis=1)>1e-10).sum())
    n_all = len(cidx)
    n_csv = int(o1r[(o1r.stride==s)&(o1r.budget==4)&(o1r.seed==42)&(o1r.noise_snr_db=='noisefree')].n_steps.iloc[0])
    print(f'o1_28 stride {s}: h1 targets={n_all} valid={n_valid} csv_n_steps={n_csv}')
    if n_valid != n_all:
        issues.append(('o1_28', f'stride{s}_h1_invalid_targets', n_all - n_valid))
# corrected reactive present everywhere
if abs(float(pd.read_csv(ROOT/'results_city9_v2/comparison_city9_v2.csv')
        .query("arch=='reactive'").avg_spectral_efficiency.iloc[0]) - c9m['se_all']) > 5e-5:
    issues.append(('city9_v2','reactive_row_not_corrected'))
if abs(float(pd.read_csv(ROOT/'results_rowsplit_v1/comparison_v2.csv').reactive_se.iloc[0]) - o1m['se_all']) > 5e-5:
    issues.append(('o1_28','reactive_se_not_corrected'))
print('validation issues:', issues if issues else 'NONE')
json.dump({'issues': [str(i) for i in issues],
           'city9_reactive': c9m, 'o1_rowsplit_reactive': o1m},
          open(FIN/'validation_report.json','w'), indent=2)
print('wrote', FIN/'validation_report.json')
