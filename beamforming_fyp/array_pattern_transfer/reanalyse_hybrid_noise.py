"""Correct tracker costs and evaluate a GRU-assisted tracker under noise.

Uses only saved stride-matched v2 logits and the existing guarded split. No
training is run and no paper source is edited. Outputs go to a new folder.
Measurement error is i.i.d. Gaussian in dB applied multiplicatively to linear
per-beam power measurements at each sampled receiver point.
"""
from __future__ import annotations

import csv
import argparse
import html
import json
import statistics
from pathlib import Path

import numpy as np

from pilot_checks import gains

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = HERE / "data" / "o1_28_rowsplit_v3_pilot.npz"
SPLIT = HERE / "data" / "guarded_spatial_split_20m_g5m_v2.npz"
WINDOWS = HERE / "data" / "matched_windows_v2"
MATCHED = HERE / "matched_experiment_v2"
AUDIT = HERE / "matched_experiment_v2_audit"
OUT = HERE / "matched_experiment_v2_reanalysis"
STRIDES = (1, 5, 10)
MODEL_SEEDS = (42, 123, 456, 789, 2026)
NOISE_SEEDS = (101, 202, 303, 404, 505)
NOISE_DB = (0.0, 1.0, 3.0, 6.0)
PERIODS = (0, 5, 10, 20, 50)
HALVES = (1, 2)
SNR = 10.0


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def get_segments(row, partition, stride):
    segs = []
    all_test_points = []
    for r in np.unique(row):
        samples = np.flatnonzero(row == r)[::stride]
        ids = samples[partition[samples] == 2]
        all_test_points.extend(map(int, ids))
        cuts = np.flatnonzero(np.diff(ids) != stride) + 1
        segs.extend(seg for seg in np.split(ids, cuts) if len(seg))
    return segs, np.asarray(all_test_points, dtype=np.int64)


def score_selected(chosen, ids, gain, true_beam, target_set):
    hits = 0
    se = oracle_se = 0.0
    n = 0
    for b, i in zip(chosen, ids):
        if int(i) not in target_set:
            continue
        hits += int(b == true_beam[i])
        se += float(np.log2(1 + SNR * gain[i, b]))
        oracle_se += float(np.log2(1 + SNR * gain[i].max()))
        n += 1
    return hits, se, oracle_se, n


def simulate_tracker(segments, measured, gain, true_beam, target_set, half, period):
    n_probe = 0
    hits = 0
    se = oracle_se = 0.0
    n_target = n_point = n_resweep = 0
    for seg in segments:
        b = int(np.argmax(measured[int(seg[0])]))
        n_probe += 32
        n_point += 1
        for step, i0 in enumerate(seg[1:], start=1):
            i = int(i0)
            if period and step % period == 0:
                b = int(np.argmax(measured[i]))
                n_probe += 32
                n_resweep += 1
            else:
                cand = (b + np.arange(-half, half + 1)) % 32
                b = int(cand[np.argmax(measured[i, cand])])
                n_probe += len(cand)
            n_point += 1
            if i in target_set:
                hits += int(b == true_beam[i])
                se += float(np.log2(1 + SNR * gain[i, b]))
                oracle_se += float(np.log2(1 + SNR * gain[i].max()))
                n_target += 1
    if n_target != len(target_set):
        raise AssertionError(f"Tracker scored {n_target}, expected {len(target_set)}")
    return {"accuracy": hits / n_target, "se_retention": se / oracle_se,
            "probes_total": n_probe, "processed_points": n_point,
            "scored_targets": n_target, "periodic_resweeps": n_resweep,
            "probes_per_processed_point": n_probe / n_point,
            "probes_per_scored_target": n_probe / n_target}


def simulate_hybrid(segments, measured, gain, true_beam, target_set, top8_by_id, half):
    n_probe = hits = n_target = n_point = 0
    se = oracle_se = 0.0
    for seg in segments:
        b = int(np.argmax(measured[int(seg[0])]))
        n_probe += 32
        n_point += 1
        for i0 in seg[1:]:
            i = int(i0)
            local = (b + np.arange(-half, half + 1)) % 32
            if i in target_set:
                cand = np.unique(np.concatenate([top8_by_id[i], local]))
            else:
                cand = local
            b = int(cand[np.argmax(measured[i, cand])])
            n_probe += len(cand)
            n_point += 1
            if i in target_set:
                hits += int(b == true_beam[i])
                se += float(np.log2(1 + SNR * gain[i, b]))
                oracle_se += float(np.log2(1 + SNR * gain[i].max()))
                n_target += 1
    if n_target != len(target_set):
        raise AssertionError(f"Hybrid scored {n_target}, expected {len(target_set)}")
    return {"accuracy": hits / n_target, "se_retention": se / oracle_se,
            "probes_total": n_probe, "processed_points": n_point,
            "scored_targets": n_target,
            "probes_per_processed_point": n_probe / n_point,
            "probes_per_scored_target": n_probe / n_target}


def simulate_gru_shortlist(measured, gain, true_beam, target_ids, order, k=8):
    hits, se, oracle_se = 0, 0.0, 0.0
    for j, i0 in enumerate(target_ids):
        i = int(i0)
        cand = order[j, :k]
        chosen = int(cand[np.argmax(measured[i, cand])])
        hits += int(chosen == true_beam[i])
        se += float(np.log2(1 + SNR * gain[i, chosen]))
        oracle_se += float(np.log2(1 + SNR * gain[i].max()))
    return {"accuracy": hits / len(target_ids), "se_retention": se / oracle_se,
            "probes_total": len(target_ids) * k,
            "processed_points": len(target_ids), "scored_targets": len(target_ids),
            "probes_per_processed_point": float(k), "probes_per_scored_target": float(k)}


def svg_tradeoff(gru_rows, tracker_rows, path):
    width, height = 1320, 500
    left, top, pw, ph, gap = 68, 72, 365, 280, 48
    ymin, ymax, xmax = .4, 1.0, 12.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#17202a}.small{font-size:11px}.axis{font-size:12px}.title{font-size:16px;font-weight:bold}.legend{font-size:12px}</style>',
             '<text x="660" y="27" text-anchor="middle" class="title">Top-1 selection accuracy versus probes per processed test point</text>',
             '<text x="660" y="47" text-anchor="middle" class="small">GRU cost is K per scored target; tracker cost is probes per processed held-out point; startup sweeps included</text>']
    colors = {1: "#1261a0", 5: "#b33939", 10: "#187a4b"}
    for pi, stride in enumerate((1, 5, 10)):
        x0 = left + pi * (pw + gap); y0 = top
        xm = lambda x: x0 + x / xmax * pw
        ym = lambda y: y0 + ph - (y-ymin)/(ymax-ymin)*ph
        parts.append(f'<text x="{x0+pw/2}" y="64" text-anchor="middle" class="title">Stride {stride} ({.2*stride:g} m/sample)</text>')
        for yv in (.4,.5,.6,.7,.8,.9,1.0):
            yy=ym(yv); parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#dce2e8"/>')
            parts.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="small">{yv:.0%}</text>')
        for xv in (0,2,4,6,8,10,12):
            xx=xm(xv); parts.append(f'<line x1="{xx:.1f}" y1="{y0+ph}" x2="{xx:.1f}" y2="{y0+ph+4}" stroke="#34495e"/>')
            parts.append(f'<text x="{xx:.1f}" y="{y0+ph+18}" text-anchor="middle" class="small">{xv}</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#34495e"/>')
        pts=[]
        for k in range(1,9):
            rows=[r for r in gru_rows if r["stride"]==stride and r["k"]==k]
            mean=statistics.mean(r["accuracy"] for r in rows); sd=statistics.stdev(r["accuracy"] for r in rows)
            xx,yy=xm(k),ym(mean); lo,hi=ym(max(ymin,mean-sd)),ym(min(ymax,mean+sd))
            color=colors[stride]
            parts.append(f'<line x1="{xx:.1f}" y1="{hi:.1f}" x2="{xx:.1f}" y2="{lo:.1f}" stroke="{color}"/>')
            parts.append(f'<line x1="{xx-4:.1f}" y1="{hi:.1f}" x2="{xx+4:.1f}" y2="{hi:.1f}" stroke="{color}"/><line x1="{xx-4:.1f}" y1="{lo:.1f}" x2="{xx+4:.1f}" y2="{lo:.1f}" stroke="{color}"/>')
            pts.append((xx,yy))
        parts.append('<polyline points="'+' '.join(f'{x:.1f},{y:.1f}' for x,y in pts)+f'" fill="none" stroke="{colors[stride]}" stroke-width="2.5"/>')
        for k,(xx,yy) in enumerate(pts,1):
            parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4" fill="{colors[stride]}" stroke="white"><title>GRU K={k}, {k} probes per scored target</title></circle>')
        for r in tracker_rows:
            if r["stride"]!=stride or r["noise_db"]!=0 or r["method"]!="tracker": continue
            xx=xm(r["probes_per_processed_point"]); yy=ym(r["accuracy"])
            title=html.escape(f"Tracker half={r['half']}, period={r['period']}, cost={r['probes_per_processed_point']:.3f} per processed point, accuracy={r['accuracy']:.3%}")
            shape=(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4" fill="#e39b22" stroke="#7d4e00"><title>{title}</title></circle>' if r["half"]==1 else f'<rect x="{xx-3.5:.1f}" y="{yy-3.5:.1f}" width="7" height="7" fill="#7041a6" stroke="#34145f"><title>{title}</title></rect>')
            parts.append(shape)
    parts += ['<text x="660" y="460" text-anchor="middle" class="axis">Average beam probes per processed held-out test point</text>',
              '<text x="18" y="224" text-anchor="middle" class="axis" transform="rotate(-90 18 224)">Top-1 selection accuracy</text>',
              '<line x1="390" y1="415" x2="420" y2="415" stroke="#1261a0" stroke-width="2.5"/><circle cx="405" cy="415" r="4" fill="#1261a0"/><text x="426" y="419" class="legend">GRU K=1–8</text>',
              '<circle cx="560" cy="415" r="4" fill="#e39b22" stroke="#7d4e00"/><text x="571" y="419" class="legend">Tracker half=1</text>',
              '<rect x="730" y="411" width="8" height="8" fill="#7041a6" stroke="#34145f"/><text x="744" y="419" class="legend">Tracker half=2</text>', '</svg>']
    path.write_text('\n'.join(parts), encoding='utf-8')


def main(split_path: Path = SPLIT, windows_dir: Path = WINDOWS,
         matched_dir: Path = MATCHED, output_dir: Path = OUT,
         model_seeds: tuple[int, ...] = MODEL_SEEDS):
    global SPLIT, WINDOWS, MATCHED, OUT, MODEL_SEEDS
    SPLIT, WINDOWS, MATCHED, OUT, MODEL_SEEDS = split_path, windows_dir, matched_dir, output_dir, model_seeds
    OUT.mkdir(parents=True, exist_ok=True)
    with np.load(SOURCE) as d:
        channels, W = d["h"], d["W"]
        row = d["row"].astype(np.int32)
    with np.load(SPLIT) as d: partition = d["partition"].astype(np.int8)
    true_gain = gains(channels, W)
    true_beam = true_gain.argmax(axis=1)
    tracker_rows=[]; hybrid_rows=[]; gru8_rows=[]; tracker_cost=[]
    for stride in STRIDES:
        segs, points = get_segments(row, partition, stride)
        with np.load(WINDOWS / f"stride_{stride}.npz") as d:
            target_ids=d["cidx_test"][:,0].astype(np.int64)
        target_set=set(map(int,target_ids))
        if not target_set.issubset(set(map(int,points))): raise AssertionError("Scored targets missing from tracker points")
        nseg=len(segs); npoints=len(points); ntargets=len(target_ids)
        if stride==1:
            old=list(csv.DictReader((MATCHED / "tracker_metrics.csv").open(encoding="utf-8")))
        else: old=list(csv.DictReader((MATCHED / "tracker_metrics.csv").open(encoding="utf-8")))
        for r in old:
            if int(r["stride"])!=stride: continue
            total_points=sum(len(s) for s in segs)
            total_probes=float(r["probes_per_sample"])*ntargets
            corrected=total_probes/total_points
            no_first=(total_probes-32*nseg)/total_points
            tracker_cost.append({"stride":stride,"half":int(r["half"]),"period":r["period"],
                                 "segments":nseg,"processed_test_points":npoints,"scored_targets":ntargets,
                                 "old_probes_per_scored_target":float(r["probes_per_sample"]),
                                 "probes_per_processed_point_with_first_sweeps":corrected,
                                 "probes_per_processed_point_without_first_sweeps":no_first,
                                 "accuracy":float(r["top1_inclusion"]),"se_retention":float(r["se_retention"])})
        for noise_db in NOISE_DB:
            for noise_seed in NOISE_SEEDS:
                rng=np.random.default_rng(noise_seed + int(stride*1000) + int(noise_db*100))
                # Per-point/per-beam power errors are shared by tracker, hybrid,
                # and GRU shortlist selectors at this stride/noise replicate.
                err=rng.normal(0.0,noise_db,size=(len(points),32)).astype(np.float32)
                measured=np.empty((len(channels),32),dtype=np.float32)
                measured.fill(0.0)
                measured[points]=true_gain[points]*np.power(10.0,err/10.0)
                for half in HALVES:
                    for period in PERIODS:
                        m=simulate_tracker(segs,measured,true_gain,true_beam,target_set,half,period)
                        tracker_rows.append({"stride":stride,"noise_db":noise_db,"noise_seed":noise_seed,
                                             "method":"tracker","half":half,"period":("never" if period==0 else period),**m})
                # For each saved model seed, rank the same target points and use
                # its predictions only where they exist. During the 10-point
                # history warm-up, the hybrid follows local tracking alone.
                for model_seed in MODEL_SEEDS:
                    logits=np.load(MATCHED/f"stride_{stride}"/f"seed_{model_seed}"/"logits_t1.npy")
                    order=np.argsort(-logits,axis=1,kind="stable")
                    top8_by_id={int(i):order[j,:8] for j,i in enumerate(target_ids)}
                    g8=simulate_gru_shortlist(measured,true_gain,true_beam,target_ids,order,k=8)
                    gru8_rows.append({"stride":stride,"noise_db":noise_db,"noise_seed":noise_seed,
                                      "model_seed":model_seed,"method":"gru_top8_measured",**g8})
                    for half in HALVES:
                        m=simulate_hybrid(segs,measured,true_gain,true_beam,target_set,top8_by_id,half)
                        hybrid_rows.append({"stride":stride,"noise_db":noise_db,"noise_seed":noise_seed,
                                            "model_seed":model_seed,"method":"hybrid_top8_plus_neighbors",
                                            "half":half,**m})
        print(f"completed stride={stride}: {nseg} segments, {npoints} processed points, {ntargets} scored targets",flush=True)
    write_csv(OUT/"tracker_cost_corrected.csv",tracker_cost)
    write_csv(OUT/"tracker_noise_results.csv",tracker_rows)
    write_csv(OUT/"hybrid_noise_results.csv",hybrid_rows)
    write_csv(OUT/"gru_top8_noisy_measurement_results.csv",gru8_rows)

    # No-noise simulations must reproduce the saved oracle-measurement tracker
    # and GRU K=8 inclusion exactly before the noisy results are trusted.
    saved_tracker=list(csv.DictReader((MATCHED/"tracker_metrics.csv").open(encoding="utf-8")))
    for saved in saved_tracker:
        stride=int(saved["stride"]); half=int(saved["half"]); period=str(saved["period"])
        fresh=[r for r in tracker_rows if r["stride"]==stride and r["half"]==half and str(r["period"])==period and r["noise_db"]==0]
        if abs(statistics.mean(r["accuracy"] for r in fresh)-float(saved["top1_inclusion"]))>1e-9:
            raise AssertionError(f"Noiseless tracker replay mismatch: {saved}")
    saved_gru=[]
    for stride in STRIDES:
        for seed in MODEL_SEEDS:
            obj=json.loads((MATCHED/f"stride_{stride}"/f"seed_{seed}"/"result.json").read_text(encoding="utf-8"))
            saved_gru.append((stride,seed,float(obj["metrics"][7]["inclusion"])))
    for stride,seed,value in saved_gru:
        fresh=[r for r in gru8_rows if r["stride"]==stride and r["model_seed"]==seed and r["noise_db"]==0]
        if abs(statistics.mean(r["accuracy"] for r in fresh)-value)>1e-9:
            raise AssertionError(f"Noiseless GRU top-8 replay mismatch: stride={stride}, seed={seed}")

    # Aggregate while preserving tracker setting and hybrid half-width.
    agg=[]
    methods=[("tracker",tracker_rows),("hybrid_top8_plus_neighbors",hybrid_rows),("gru_top8_measured",gru8_rows)]
    for method,rows in methods:
        key_names=["stride","noise_db"]
        if method=="tracker": key_names += ["half","period"]
        elif method=="hybrid_top8_plus_neighbors": key_names += ["half"]
        groups={}
        for r in rows:
            key=tuple(r[k] for k in key_names)
            groups.setdefault(key,[]).append(r)
        for key,subset in groups.items():
            vals_key=dict(zip(key_names,key))
            for field in ("accuracy","se_retention","probes_per_processed_point","probes_per_scored_target"):
                vals=[float(r[field]) for r in subset]
                agg.append({"method":method,**vals_key,"metric":field,
                            "mean":statistics.mean(vals),"sd":statistics.stdev(vals) if len(vals)>1 else 0.0,
                            "n_replicates":len(vals)})
    write_csv(OUT/"noise_summary.csv",agg)
    # Plot the corrected noiseless tradeoff; detailed noisy curves are CSV.
    gru_curve=[]
    for stride in STRIDES:
        for seed in MODEL_SEEDS:
            with np.load(WINDOWS/f"stride_{stride}.npz") as d: n=len(d["beam_test"])
            logits=np.load(MATCHED/f"stride_{stride}"/f"seed_{seed}"/"logits_t1.npy")
            order=np.argsort(-logits,axis=1,kind="stable")
            truth=np.load(WINDOWS/f"stride_{stride}.npz")["beam_test"][:,0]
            for k in range(1,9): gru_curve.append({"stride":stride,"seed":seed,"k":k,"accuracy":float(np.mean(np.any(order[:,:k]==truth[:,None],axis=1)))})
    svg_tradeoff(gru_curve,tracker_rows,OUT/"accuracy_vs_probe_budget_corrected.svg")

    # Human-readable review note with the complete corrected tracker table and
    # a focused approximately 8-probe comparison under measurement noise.
    report=["# Corrected tracker cost and GRU-assisted hybrid", "",
            "No model training was run. This reanalysis uses the existing v2 logits and the same guarded spatial split. The conference and journal drafts were not edited.",
            "", "## Corrected tracker cost", "",
            "Tracker probe cost is divided by all sampled test points on which the tracker operates, including the 10-point history warm-up, points not scored by the GRU, and each segment's initial full sweep. The `without first sweeps` column removes 32 probes per segment while retaining periodic re-sweeps.",
            "", "| Stride | Half | Re-sweep | Accuracy (%) | Probes / processed point, with first sweeps | Without first sweeps |", "|---:|---:|---:|---:|---:|---:|"]
    for r in tracker_cost:
        report.append(f"| {r['stride']} | {r['half']} | {r['period']} | {r['accuracy']*100:.2f} | {r['probes_per_processed_point_with_first_sweeps']:.3f} | {r['probes_per_processed_point_without_first_sweeps']:.3f} |")
    report += ["", "See `accuracy_vs_probe_budget_corrected.svg` for the regenerated mean-accuracy tradeoff. GRU budget K is per scored target; tracker budget is per processed held-out point, as labeled in the figure.",
               "", "## GRU-assisted hybrid", "",
               "At each scored target, the hybrid probes the union of the saved GRU top 8 and the current beam plus/minus the selected half-width, then picks the candidate with the largest measured power. During unscored warm-up points it uses only local current-beam neighbors. Each segment starts with a full sweep. No periodic full sweep is used. The saved GRU lists are available only on the existing guarded test targets.",
               "", "Measurement error is modeled as independent Gaussian noise in dB on each probed beam's power, multiplicative in linear power. The same per-point/per-beam noise realization is shared by tracker, hybrid, and GRU-top-8 comparisons. This is a simplified power-measurement model, not a finite-pilot or receiver-noise simulation.",
               "", "### Accuracy ± standard deviation", "",
               "Values below use the no-re-sweep half-width-1 tracker, the approximately 8-probe half-width-2 tracker re-swept every 10 samples, the hybrid at half-widths 1 and 2, and GRU top-8 selection from noisy measurements. Standard deviations are across five measurement-noise draws; hybrid/GRU also span five model seeds.",
               "", "| Stride | Noise σ (dB) | Tracker h1, never | Tracker h2, N=10 | Hybrid h1 | Hybrid h2 | GRU top-8 |", "|---:|---:|---:|---:|---:|---:|---:|"]
    lookup={}
    for r in agg:
        if r["metric"]!="accuracy": continue
        method=r["method"]
        if method=="tracker":
            if int(r["half"])==1 and str(r["period"])=="never": label="tracker_h1_never"
            elif int(r["half"])==2 and str(r["period"])=="10": label="tracker_h2_n10"
            else: continue
        elif method=="hybrid_top8_plus_neighbors": label=f"hybrid_h{int(r['half'])}"
        else: label="gru_top8"
        lookup[(int(r["stride"]),float(r["noise_db"]),label)]=(float(r["mean"]),float(r["sd"]))
    for stride in STRIDES:
        for noise in NOISE_DB:
            vals=[]
            for label in ("tracker_h1_never","tracker_h2_n10","hybrid_h1","hybrid_h2","gru_top8"):
                mean,sd=lookup[(stride,float(noise),label)]
                vals.append(f"{mean*100:.2f} ± {sd*100:.2f}")
            report.append(f"| {stride} | {noise:g} | " + " | ".join(vals) + " |")
    report += ["", "Probe costs for the hybrid and noisy tracker settings are in `hybrid_noise_results.csv` and `tracker_noise_results.csv`; both per-processed-point and per-scored-target rates are included. `noise_summary.csv` aggregates each tracker configuration separately.",
               "", "## Scope", "",
               "This is one guarded spatial split. The hybrid can only be evaluated where saved GRU predictions exist. Noise is synthetic measurement error. A multi-split result is still needed before this supports a submission claim.", ""]
    (OUT/"REANALYSIS_REPORT.md").write_text("\n".join(report),encoding="utf-8")

    # Compact machine-readable provenance and assumptions.
    manifest={"no_retraining":True,"paper_drafts_edited":False,
              "tracker_corrected_denominator":"all sampled test points on which tracker probes are made, including history points and points not scored by GRU",
              "tracker_first_sweep_cost":"32 probes per contiguous test segment; included/excluded columns are both reported",
              "hybrid":"At scored target samples, measure union(GRU predicted top 8, current beam +/- half-width); during history-only/unscored test points, use local current-beam neighbors; start each segment with a full 32-beam sweep. No periodic full sweeps.",
              "measurement_noise":"i.i.d. Gaussian in dB, multiplicative on linear per-beam power; fresh per receiver point and beam; common realization shared across compared methods per stride/noise seed",
              "noise_db_sigma":list(NOISE_DB),"noise_seeds":list(NOISE_SEEDS),
              "noiseless_replay_checks":"Passed: tracker accuracies reproduce the saved tracker table; GRU top-8 selected-beam accuracy reproduces saved top-8 inclusion for each seed.",
              "spatial_split_count":1,"limitations":["One guarded spatial split only.","Saved GRU outputs exist only for the guarded test targets.","Measurement error is a simplified per-beam power perturbation, not finite-pilot/AWGN receiver simulation."]}
    (OUT/"reanalysis_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"saved reanalysis outputs: {OUT}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-path",type=Path,default=SPLIT)
    parser.add_argument("--windows-dir",type=Path,default=WINDOWS)
    parser.add_argument("--matched-dir",type=Path,default=MATCHED)
    parser.add_argument("--output-dir",type=Path,default=OUT)
    parser.add_argument("--model-seeds",default=",".join(map(str,MODEL_SEEDS)))
    args=parser.parse_args()
    main(args.split_path,args.windows_dir,args.matched_dir,args.output_dir,
         tuple(int(v) for v in args.model_seeds.split(",") if v))
