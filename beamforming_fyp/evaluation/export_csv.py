"""
Export O1_28 dataset to flat CSV.
Saves to results_viz/o1_28_dataset.csv

Columns:
  split, x_t0..vy_t9 (40 input features), beam_s1..beam_s5 (5 target beams)
"""
import pickle, time
import numpy as np
import pandas as pd
from pathlib import Path

PKL  = Path("beamforming_fyp/data/cache3/O1_28_BS3_T10_N5.pkl")
OUT  = Path("beamforming_fyp/results_viz/o1_28_dataset.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

print("Loading pickle...")
t0 = time.time()
with open(PKL, "rb") as f:
    data = pickle.load(f)

# Build column names
feat_cols = [f"{feat}_t{t}" for t in range(10) for feat in ["x","y","vx","vy"]]
beam_cols = [f"beam_s{i+1}" for i in range(5)]
cols = ["split"] + feat_cols + beam_cols

frames = []
for split in ["train", "val", "test"]:
    d  = data[split]
    inp = d["inputs"].reshape(len(d["inputs"]), -1)   # (N, 40)
    bms = d["target_beams"]                            # (N, 5)
    sp  = np.full(len(inp), split, dtype=object)
    df  = pd.DataFrame(
        np.column_stack([sp, inp, bms]),
        columns=cols
    )
    frames.append(df)
    print(f"  {split:5s}: {len(df):6d} rows")

df_all = pd.concat(frames, ignore_index=True)

# Fix dtypes
for c in feat_cols: df_all[c] = df_all[c].astype(float).round(6)
for c in beam_cols: df_all[c] = df_all[c].astype(int)

print(f"\nWriting {len(df_all):,} rows × {len(df_all.columns)} columns to CSV...")
df_all.to_csv(OUT, index=False)

size_mb = OUT.stat().st_size / 1024**2
print(f"Done in {time.time()-t0:.1f}s  →  {OUT}  ({size_mb:.1f} MB)")
print(f"Columns: {list(df_all.columns[:6])} ... {list(df_all.columns[-3:])}")
