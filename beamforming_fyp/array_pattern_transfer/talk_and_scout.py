#!/usr/bin/env python3
"""Pilot: can a weak scout beam track while the data beam keeps talking?

Put this file in array_pattern_transfer/ and run:  py -3.11 talk_and_scout_pilot.py
Needs numpy only. Uses the OLD exploratory split (2026), so splits 2033-2035
stay unused for this new idea.

Model (simplified, state it in any write-up):
- One slot per receiver sample. Gains use the unit-norm channel; SNR is the SNR
  a gain of 1 would get. Complex Gaussian noise is added to every pilot.
- Scout: data beam gets 1-a of the power, scout beam gets a. Two pilots with the
  scout phase at 0 and 180 degrees let the receiver separate the two beams.
  The decision made in this slot is used for data from the NEXT slot.
- Interrupting methods: full-power probes, one at a time, each costing a fraction
  tau of the slot; the chosen beam is used in the SAME slot.
- Data rate counts only the data beam's power (conservative for scouting).
"""
import csv
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "data" / "o1_28_rowsplit_v3_pilot.npz"
WINDOWS = HERE / "data" / "matched_windows_v2"
LOGITS = HERE / "matched_experiment_v2"
OUT = HERE / "talk_and_scout_results.csv"

STRIDES = (1, 5, 10)
ALPHAS = (0.05, 0.1, 0.2, 0.3)     # share of power given to the scout
SCOUTS = (1, 4)                    # scout beams tested per slot
TAUS = (0.01, 0.02, 0.05)          # time cost of one interrupting probe
SNRS_DB = (0, 10, 20)


def segments(ids, row, stride):
    cut = (np.diff(ids) != stride) | (np.diff(row[ids]) != 0)
    return np.split(np.arange(len(ids)), np.flatnonzero(cut) + 1)


def noise(rng, var, size):
    return np.sqrt(var / 2) * (rng.standard_normal(size) + 1j * rng.standard_normal(size))


def neighbours(b, n=32):
    return [(b - 1) % n, (b + 1) % n]


def scout_run(C, G, ids, segs, top8, source, a, S, snr, rng):
    var = 1.0 / snr
    rate, hit = 0.0, 0
    for seg in segs:
        first = ids[seg[0]]
        b = int(np.argmax(np.abs(C[first] + noise(rng, var, 32)) ** 2))  # start sweep
        turn = 0
        for k in seg:
            i = ids[k]
            rate += np.log2(1 + snr * (1 - a) * G[i, b])
            hit += b == G[i].argmax()
            if source == "gru":
                cand = list(dict.fromkeys(neighbours(b) + [int(x) for x in top8[k]]))
            elif source == "neighbours":
                cand = neighbours(b)
            else:                                   # every beam in turn
                cand = list(range(32))
            cand = [c for c in cand if c != b]
            picks = [cand[(turn + j) % len(cand)] for j in range(min(S, len(cand)))]
            turn += len(picks)
            data_est, scout_est = [], []
            for s in picks:
                plus = np.sqrt(1 - a) * C[i, b] + np.sqrt(a) * C[i, s] + noise(rng, var, ())
                minus = np.sqrt(1 - a) * C[i, b] - np.sqrt(a) * C[i, s] + noise(rng, var, ())
                data_est.append((plus + minus) / 2)
                scout_est.append((plus - minus) / 2)
            # noise-bias-corrected gain estimates
            gd = abs(np.mean(data_est)) ** 2 / (1 - a) - var / (2 * len(picks) * (1 - a))
            gs = np.abs(np.array(scout_est)) ** 2 / a - var / (2 * a)
            if gs.max() > gd:
                b = picks[int(gs.argmax())]
    return rate, hit


def interrupt_run(C, G, ids, segs, top8, source, period, tau, snr, rng):
    var = 1.0 / snr
    rate, hit, probes = 0.0, 0, 0
    for seg in segs:
        first = ids[seg[0]]
        b = int(np.argmax(np.abs(C[first] + noise(rng, var, 32)) ** 2))
        for n, k in enumerate(seg, 1):
            i = ids[k]
            if period and n % period == 0:
                cand = list(range(32))
            elif source == "gru":
                cand = list(dict.fromkeys([b] + neighbours(b) + [int(x) for x in top8[k]]))
            else:
                cand = [b] + neighbours(b)
            est = np.abs(C[i, cand] + noise(rng, var, len(cand))) ** 2
            b = cand[int(est.argmax())]
            probes += len(cand)
            rate += max(0.0, 1 - tau * len(cand)) * np.log2(1 + snr * G[i, b])
            hit += b == G[i].argmax()
    return rate, hit, probes


def main():
    with np.load(SOURCE) as d:
        h, row, W = d["h"], d["row"].astype(np.int64), d["W"]
    h = h / np.maximum(np.linalg.norm(h, axis=1, keepdims=True), 1e-12)
    C = h.conj() @ W
    G = np.abs(C) ** 2
    rows = []
    for stride in STRIDES:
        with np.load(WINDOWS / f"stride_{stride}.npz") as d:
            ids = d["cidx_test"][:, 0].astype(np.int64)
        segs = segments(ids, row, stride)
        logits = [np.load(p) for p in sorted(LOGITS.glob(f"stride_{stride}/seed_*/logits_t1.npy"))]
        if not logits or any(len(x) != len(ids) for x in logits):
            raise SystemExit(f"stride {stride}: GRU logits missing or wrong length")
        tops = [np.argsort(-x, axis=1, kind="stable")[:, :8] for x in logits]
        for snr_db in SNRS_DB:
            snr = 10 ** (snr_db / 10)
            genie = np.log2(1 + snr * G[ids].max(axis=1)).sum()

            def add(method, runs, **extra):
                r = np.array(runs, dtype=float)
                rows.append(dict(stride=stride, snr_db=snr_db, method=method,
                                 alpha=extra.get("alpha", ""), scouts=extra.get("scouts", ""),
                                 tau=extra.get("tau", ""),
                                 throughput_pct_of_genie=round(100 * r[:, 0].mean() / genie, 2),
                                 best_beam_pct=round(100 * r[:, 1].mean() / len(ids), 2)))

            for a in ALPHAS:
                for S in SCOUTS:
                    for src in ("gru", "neighbours", "all32"):
                        use = tops if src == "gru" else tops[:1]
                        add(f"scout_{src}", [scout_run(C, G, ids, segs, t, src, a, S, snr,
                                                       np.random.default_rng(100 + m))
                                             for m, t in enumerate(use)], alpha=a, scouts=S)
            for tau in TAUS:
                for name, src, period in (("interrupt_gru", "gru", 0),
                                          ("interrupt_neighbours", "nb", 0),
                                          ("interrupt_resweep10", "nb", 10),
                                          ("interrupt_resweep20", "nb", 20)):
                    use = tops if src == "gru" else tops[:1]
                    add(name, [interrupt_run(C, G, ids, segs, t, src, period, tau, snr,
                                             np.random.default_rng(100 + m))
                               for m, t in enumerate(use)], tau=tau)
            print(f"done stride={stride} snr={snr_db} dB", flush=True)

    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

    print("\nBest of each family (picked on this same data, so optimistic)")
    print("stride snr  tau | scout+GRU  scout, no GRU | interrupting (best)")
    for stride in STRIDES:
        for snr_db in SNRS_DB:
            sel = [r for r in rows if r["stride"] == stride and r["snr_db"] == snr_db]
            best = lambda f: max(r["throughput_pct_of_genie"] for r in sel if f(r))
            g = best(lambda r: r["method"] == "scout_gru")
            o = best(lambda r: r["method"] in ("scout_neighbours", "scout_all32"))
            for tau in TAUS:
                t = best(lambda r: r["tau"] == tau)
                print(f"{stride:>6} {snr_db:>3} {tau:>4} | {g:>9.2f}  {o:>13.2f} | {t:>8.2f}")
    print(f"\nFull results: {OUT}")


if __name__ == "__main__":
    main()