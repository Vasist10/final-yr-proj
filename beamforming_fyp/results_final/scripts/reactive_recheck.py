"""Independent recomputation of the City9 v2 reactive baseline SE.

Reproduces (a) the exact code path that produced the CSV value — last observed
input positions passed to geometric_beam_index in NORMALISED feature units
against a RAW-metre bs_xy — and (b) a frame-corrected variant using
denormalised UE positions. Reports all-step and valid-step SE for both,
plus oracle, without touching any existing output file.
"""
import sys, pickle, json
from pathlib import Path
import numpy as np

sys.path.insert(0, r'd:/vid-to-audio/beamforming_fyp')
from utils.codebook import geometric_beam_index

ROOT = Path(r'd:/vid-to-audio/beamforming_fyp')
with open(ROOT / 'data/cache_city9_v2/city_9_sanfrancisco_3p5_BS0_v2_T10_N5.pkl', 'rb') as f:
    b = pickle.load(f)

def np_(v): return v.numpy() if hasattr(v, 'numpy') else np.array(v)
test = b['test']
x   = np_(test['inputs']); ci = np_(test['channel_indices']); tb = np_(test['target_beams'])
ch = np.array(b['channels']); W = np.array(b['codebook'])
fm = np.array(b['feature_mean']); fs = np.array(b['feature_std'])
bs = np.array(b['bs_xy'])
snr = 10.0
N, H = ci.shape
steps = ci.reshape(-1)
norms = np.linalg.norm(ch, axis=1)
valid = norms[steps] > 1e-10

h_all = ch[steps]
gn = np.linalg.norm(h_all, axis=1, keepdims=True)
gn = np.where(gn < 1e-10, 1.0, gn)
h_all = h_all / gn
gains = np.abs(h_all.conj() @ W) ** 2
oracle_se = np.log2(1 + snr * gains.max(axis=1))

last_norm = x[:, -1, :2]                                  # what the baseline actually uses
last_raw  = last_norm * fs[:2] + fm[:2]                   # frame-corrected positions

def evaluate(pos_matrix, label):
    geom = np.array([geometric_beam_index(p, bs, 32) for p in pos_matrix], dtype=np.int64)
    beams = np.repeat(geom, H)                             # window-major, matches steps order
    chosen_g = gains[np.arange(len(beams)), beams]
    se = np.log2(1 + snr * chosen_g)
    hit_valid = (beams[valid] == tb.reshape(-1)[valid])
    rec = {
        'variant': label,
        'all_step_se_bps_hz':  round(float(se.mean()), 5),
        'valid_step_se_bps_hz': round(float(se[valid].mean()), 5),
        'valid_step_top1':     round(float(hit_valid.mean()), 5),
        'oracle_valid_se_bps_hz': round(float(oracle_se[valid].mean()), 5),
        'se_retention_valid':  round(float((se[valid] / oracle_se[valid]).mean()), 5),
    }
    print(rec)
    return rec

print(f'test windows={N} horizons={H} steps={N*H} valid_steps={int(valid.sum())} '
      f'({valid.mean()*100:.1f}%)')
print(f'bs_xy (raw metres) = {bs}')
print(f'normalised last-pos sample = {last_norm[0]} | denorm = {last_raw[0]}')
recs = [evaluate(last_norm, 'csv_path_normalised_pos_vs_raw_bs'),
        evaluate(last_raw,  'corrected_denormalised_pos_vs_raw_bs')]

out = ROOT / 'results_city9_v2' / 'reactive_baseline_recheck.json'
out.write_text(json.dumps({
    'note': 'CSV value reproduces the normalised-position variant; corrected variant '
            'denormalises UE positions before geometric_beam_index. Original CSV untouched.',
    'snr_db': snr, 'n_windows': int(N), 'n_steps': int(N*H),
    'n_valid_steps': int(valid.sum()), 'records': recs}, indent=2), encoding='utf-8')
print(f'written -> {out}')
