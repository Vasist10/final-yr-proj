#!/usr/bin/env python3
"""Execute PROTOCOL_v1.md after the new-split GRUs are fully trained."""
from __future__ import annotations
import argparse, csv, hashlib, json, statistics, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
AT = ROOT / "array_pattern_transfer"
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(AT))
from models.gru_model import TrajectoryGRU
from pilot_checks import gains

SPLIT_SEEDS=(2033,2034,2035)
MODEL_SEEDS=(42,123,456)
STRIDES=(1,5,10)
TRACKER_PERIODS=tuple(range(2,51))
TRACKER_HALVES=(1,2)  # Amendment, 13 Dec 2026
NOISE={(0.0):(101,), (3.0):(101,202,303,404,505)}
SOURCE=AT/"data/o1_28_rowsplit_v3_pilot.npz"

def csv_write(path, rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not rows: path.write_text("",encoding="utf-8"); return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)

def segments_for(row, partition, stride, part):
    segs=[]
    for rid in np.unique(row):
        ids=np.flatnonzero(row==rid)[::stride]
        ids=ids[partition[ids]==part]
        cuts=np.flatnonzero(np.diff(ids)!=stride)+1
        segs.extend(s for s in np.split(ids,cuts) if len(s))
    return segs

def infer_val(checkpoint,x,seed,stride):
    state=torch.load(checkpoint,map_location="cpu",weights_only=False)
    if int(state["seed"])!=seed or int(state["stride"])!=stride:
        raise AssertionError(f"checkpoint identity mismatch: {checkpoint}")
    model=TrajectoryGRU(hidden_size=128,num_layers=2,horizon=5,num_beams=32,dropout=.1)
    model.load_state_dict(state["model_state_dict"]);model.eval()
    out=[]
    with torch.no_grad():
        for j in range(0,len(x),512):
            _,logits=model(torch.from_numpy(x[j:j+512]));out.append(logits[:,0,:].numpy())
    return np.concatenate(out) if out else np.empty((0,32),np.float32)

def effective_segments(segments,target_ids,stride):
    target_set=set(map(int,target_ids)); out=[];covered=[]
    for seg in segments:
        # The shared history is 10 points including the initial sweep point.
        scored=[int(i) for i in seg[10:] if int(i) in target_set]
        if not scored: continue
        if len(scored)!=len(set(scored)): raise AssertionError("duplicate targets in segment")
        if any(b-a!=stride for a,b in zip(scored,scored[1:])): raise AssertionError("scored targets are not contiguous")
        out.append((seg[:10],np.asarray(scored,dtype=np.int64)))
        covered.extend(scored)
    if set(covered)!=target_set or len(covered)!=len(target_ids):
        raise AssertionError(f"post-warm-up target mismatch: {len(covered)} of {len(target_ids)}")
    return out

def common_start(warm_ids,measured,half=1):
    # Full sweep initializes state. The following nine samples complete the
    # common ten-point history using the identical local rule for every method.
    b=int(np.argmax(measured[int(warm_ids[0])]))
    warm_probes=0
    for i0 in warm_ids[1:10]:
        i=int(i0);cand=(b+np.arange(-half,half+1))%32
        b=int(cand[np.argmax(measured[i,cand])]);warm_probes+=len(cand)
    return b,warm_probes

def run_hybrid(effective,measured,true_beam,target_set,top8,half=1):
    predictions={};post_probes=0;startup=warm=0;n=0;hits=0
    startup_sweeps=0
    for warm_ids,scored in effective:
        b,w=common_start(warm_ids,measured,half);warm+=w;startup+=32;startup_sweeps+=1
        for i0 in scored:
            i=int(i0);local=(b+np.arange(-half,half+1))%32
            cand=np.unique(np.concatenate((top8[i],local)))
            b=int(cand[np.argmax(measured[i,cand])]);post_probes+=len(cand)
            predictions[i]=b;hits+=int(b==true_beam[i]);n+=1
    if n!=len(target_set):raise AssertionError((n,len(target_set)))
    return {"accuracy":hits/n,"postwarm_probes":post_probes,"scored_targets":n,
            "postwarm_probes_per_point":post_probes/n,"startup_sweeps":startup_sweeps,
            "startup_probes":startup,"startup_probes_per_target":startup/n,
            "warmup_probes":warm,"warmup_probes_per_target":warm/n},predictions

def run_tracker(effective,measured,true_beam,target_set,period,half=1):
    predictions={};post_probes=0;startup=warm=0;n=0;hits=0;sweeps=0
    for warm_ids,scored in effective:
        b,w=common_start(warm_ids,measured,1);warm+=w;startup+=32
        for k,i0 in enumerate(scored,1):
            i=int(i0)
            if k%period==0:
                b=int(np.argmax(measured[i]));cost=32;sweeps+=1
            else:
                cand=(b+np.arange(-half,half+1))%32
                b=int(cand[np.argmax(measured[i,cand])]);cost=len(cand)
            post_probes+=cost;predictions[i]=b
            hits+=int(b==true_beam[i]);n+=1
    if n!=len(target_set):raise AssertionError((n,len(target_set)))
    return {"accuracy":hits/n,"postwarm_probes":post_probes,"scored_targets":n,
            "postwarm_probes_per_point":post_probes/n,"startup_sweeps":len(effective),
            "startup_probes":startup,"startup_probes_per_target":startup/n,
            "warmup_probes":warm,"warmup_probes_per_target":warm/n,
            "periodic_resweeps":sweeps},predictions

def paired_diff(a,b,ids):
    return float(np.mean([int(a[int(i)]==0)-int(b[int(i)]==0) for i in []])) if False else None

def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output-dir",type=Path,default=OUT)
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    with np.load(SOURCE) as d:
        pos=d["pos"][:,:2];h=d["h"];row=d["row"].astype(np.int32);W=d["W"]
    true_gain=gains(h,W).astype(np.float32);true_beam=true_gain.argmax(axis=1).astype(np.int64)
    val_select=[];run_rows=[];diff_rows=[];hash_rows=[];count_rows=[]
    for split_seed in SPLIT_SEEDS:
        split_name=str(split_seed);base=OUT/f"seed_{split_seed}"
        with np.load(OUT/"splits"/f"guarded_spatial_split_20m_g5m_seed{split_seed}.npz") as d:
            partition=d["partition"].astype(np.int8)
        train_orders={};val_orders={};test_orders={};test_ids_by_stride={};val_ids_by_stride={};effective_by={};freq_by={}
        for stride in STRIDES:
            with np.load(base/"windows"/f"stride_{stride}.npz") as d:
                train_ids=np.unique(d["cidx_train"][:,0]).astype(np.int64)
                val_ids=d["cidx_val"][:,0].astype(np.int64)
                test_ids=d["cidx_test"][:,0].astype(np.int64)
                xval=d["x_val"].astype(np.float32)
            if np.any(partition[train_ids]!=0) or np.any(partition[val_ids]!=1) or np.any(partition[test_ids]!=2):
                raise AssertionError("split partition / cached window index mismatch")
            if len(np.unique(val_ids))!=len(val_ids) or len(np.unique(test_ids))!=len(test_ids):
                raise AssertionError("duplicate scored target ID")
            test_ids_by_stride[stride]=test_ids;val_ids_by_stride[stride]=val_ids
            val_segments=effective_segments(segments_for(row,partition,stride,1),val_ids,stride)
            test_segments=effective_segments(segments_for(row,partition,stride,2),test_ids,stride)
            effective_by[stride]=(val_segments,test_segments)
            count_rows.append({"split":split_seed,"stride":stride,"validation_targets":len(val_ids),"test_targets":len(test_ids),
                               "validation_segments":len(val_segments),"test_segments":len(test_segments)})
            freq=np.bincount(true_beam[train_ids],minlength=32)
            freq_by[stride]=np.lexsort((np.arange(32),-freq))[:8]
            val_orders[stride]={};test_orders[stride]={}
            for seed in MODEL_SEEDS:
                run=base/"models"/f"stride_{stride}"/f"seed_{seed}"
                saved=np.load(run/"logits_t1.npy")
                if saved.shape!=(len(test_ids),32):raise AssertionError("test logits shape mismatch")
                meta=json.loads((run/"result.json").read_text(encoding="utf-8"))
                if int(meta["seed"])!=seed or int(meta["stride"])!=stride:raise AssertionError("test result identity mismatch")
                replay=float(np.mean(np.any(np.argsort(-saved,axis=1,kind="stable")[:,:8]==true_beam[test_ids,None],axis=1)))
                if abs(replay-float(meta["metrics"][7]["inclusion"]))>1e-9:raise AssertionError("test saved-metric replay mismatch")
                digest=hashlib.sha256((run/"logits_t1.npy").read_bytes()).hexdigest()
                hash_rows.append({"split":split_seed,"stride":stride,"model_seed":seed,"sha256":digest,"n_targets":len(test_ids)})
                v= infer_val(run/"best.pt",xval,seed,stride)
                val_orders[stride][seed]=np.argsort(-v,axis=1,kind="stable")[:,:8]
                test_orders[stride][seed]=np.argsort(-saved,axis=1,kind="stable")[:,:8]
            if len({r["sha256"] for r in hash_rows if r["split"]==split_seed and r["stride"]==stride})!=len(MODEL_SEEDS):
                raise AssertionError("seed test logits are not distinct")

        # Select one frozen re-sweep period per hybrid budget on validation.
        selected_period={}
        for stride in STRIDES:
            val_segments,_=effective_by[stride];ids=val_ids_by_stride[stride];target=set(map(int,ids))
            measured=true_gain
            hybrid_budgets={"gru_top8":[],"training_frequency_top8":[]}
            for seed in MODEL_SEEDS:
                top={int(i):val_orders[stride][seed][j] for j,i in enumerate(ids)}
                hv,_=run_hybrid(val_segments,measured,true_beam,target,top,1)
                hybrid_budgets["gru_top8"].append(hv["postwarm_probes_per_point"])
            freq={int(i):freq_by[stride] for i in ids}
            fv,_=run_hybrid(val_segments,measured,true_beam,target,freq,1)
            hybrid_budgets["training_frequency_top8"]=[fv["postwarm_probes_per_point"]]
            tracker_validation={}
            for half in TRACKER_HALVES:
                for period in TRACKER_PERIODS:
                    tm,_=run_tracker(val_segments,measured,true_beam,target,period,half)
                    tracker_validation[(period,half)]=tm
            for method,budgets in hybrid_budgets.items():
                budget=float(np.mean(budgets))
                eligible=[(m["accuracy"],-m["postwarm_probes_per_point"],-n,-hw,n,hw,m)
                          for (n,hw),m in tracker_validation.items() if m["postwarm_probes_per_point"]<=budget+1e-12]
                if not eligible:raise AssertionError(f"no tracker period within validation budget {method} {budget}")
                best=max(eligible,key=lambda x:x[:4]);period,hw=best[4],best[5];selected_period[(stride,method)]=(period,hw)
                val_select.append({"split":split_seed,"stride":stride,"hybrid_method":method,
                                   "hybrid_validation_postwarm_cost":budget,"tracker_period_N":period,"tracker_half_width":hw,
                                   "tracker_validation_accuracy":best[0],
                                   "tracker_validation_postwarm_cost":best[6]["postwarm_probes_per_point"],
                                   "tie_rule":"accuracy, then lower cost, then smaller N, then smaller half-width"})

        for stride in STRIDES:
            _,test_segments=effective_by[stride];ids=test_ids_by_stride[stride];target=set(map(int,ids))
            for sigma,noise_seeds in NOISE.items():
                for noise_seed in noise_seeds:
                    rng=np.random.default_rng(900000*split_seed+1000*stride+10*noise_seed)
                    err=rng.normal(0.0,sigma,size=true_gain.shape).astype(np.float32)
                    measured=true_gain*np.power(10.0,err/10.0)
                    for seed in MODEL_SEEDS:
                        gru_map={int(i):test_orders[stride][seed][j] for j,i in enumerate(ids)}
                        freq_map={int(i):freq_by[stride] for i in ids}
                        gm,gpred=run_hybrid(test_segments,measured,true_beam,target,gru_map,1)
                        fm,fpred=run_hybrid(test_segments,measured,true_beam,target,freq_map,1)
                        period_g,half_g=selected_period[(stride,"gru_top8")]
                        period_f,half_f=selected_period[(stride,"training_frequency_top8")]
                        tm_g,tpred_g=run_tracker(test_segments,measured,true_beam,target,period_g,half_g)
                        tm_f,tpred_f=run_tracker(test_segments,measured,true_beam,target,period_f,half_f)
                        for method,m in (("gru_hybrid_h1",gm),("training_frequency_hybrid_h1",fm),
                                         ("tracker_for_gru_budget",tm_g),("tracker_for_frequency_budget",tm_f)):
                            run_rows.append({"split":split_seed,"stride":stride,"noise_db":sigma,"noise_seed":noise_seed,
                                             "model_seed":seed,"method":method,"accuracy":m["accuracy"],
                                             "postwarm_probes_per_point":m["postwarm_probes_per_point"],
                                             "postwarm_probe_total":m["postwarm_probes"],
                                             "startup_sweeps":m["startup_sweeps"],"startup_probes":m["startup_probes"],
                                             "startup_probes_per_target":m["startup_probes_per_target"],
                                             "common_warmup_probes":m["warmup_probes"],
                                             "common_warmup_probes_per_target":m["warmup_probes_per_target"],
                                             "scored_targets":m["scored_targets"],
                                             "tracker_period_N":(period_g if method=="tracker_for_gru_budget" else period_f if method=="tracker_for_frequency_budget" else ""),
                                             "tracker_half_width":(half_g if method=="tracker_for_gru_budget" else half_f if method=="tracker_for_frequency_budget" else "")})
                        hits={name:np.asarray([int(pred[int(i)]==true_beam[int(i)]) for i in ids],dtype=np.int8)
                              for name,pred in (("gru",gpred),("frequency",fpred),("tracker_gru",tpred_g),("tracker_frequency",tpred_f))}
                        for contrast,a,b in (("gru_minus_budget_matched_tracker","gru","tracker_gru"),
                                             ("frequency_minus_budget_matched_tracker","frequency","tracker_frequency"),
                                             ("gru_minus_frequency","gru","frequency")):
                            delta=float(np.mean(hits[a]-hits[b]))
                            diff_rows.append({"split":split_seed,"stride":stride,"noise_db":sigma,"noise_seed":noise_seed,
                                              "model_seed":seed,"contrast":contrast,"paired_accuracy_difference_pp":100*delta,
                                              "targets_paired":len(ids),"gru_tracker_period_N":period_g,
                                              "frequency_tracker_period_N":period_f,
                                              "gru_tracker_half_width":half_g,"frequency_tracker_half_width":half_f})
            print(f"completed split={split_seed} stride={stride} val/test targets={len(val_ids_by_stride[stride])}/{len(test_ids_by_stride[stride])}",flush=True)

    csv_write(out/"target_counts.csv",count_rows)
    csv_write(out/"validation_tracker_selection.csv",val_select)
    csv_write(out/"test_run_metrics.csv",run_rows)
    csv_write(out/"paired_differences.csv",diff_rows)
    csv_write(out/"test_logit_hashes.csv",hash_rows)
    manifest={"protocol":"PROTOCOL_v1.md","amendment":"13 Dec 2026: tracker half-width 1 or 2","tracker_half_widths":list(TRACKER_HALVES),"protocol_locked_before_runs":True,"paper_drafts_edited":False,
              "split_seeds":list(SPLIT_SEEDS),"model_seeds":list(MODEL_SEEDS),"noise_sigma_db":list(NOISE),
              "common_history_points":10,"startup_full_sweep_beams":32,"warmup_local_updates":9,
              "scored_targets":"all shared cidx_*[:,0] IDs after the common ten-point history, once each",
              "tracker_validation":"N and half-width chosen per hybrid budget and split/stride using validation accuracy with postwarm-up cost <= hybrid, frozen before test",
              "paired_differences":"same split/stride/scored IDs/noise draw/model seed; contrasts in paired_differences.csv",
              "selection_uses_true_label":False}
    (out/"run_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(f"saved confirmatory results: {out}",flush=True)

if __name__=="__main__": main()
