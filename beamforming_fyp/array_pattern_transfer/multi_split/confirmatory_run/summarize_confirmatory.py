from __future__ import annotations
import csv, json, statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent

def read(name):
    with (ROOT/name).open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def write(name,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)
def mean_sd(values):return statistics.mean(values),statistics.stdev(values) if len(values)>1 else 0.

diffs=read("paired_differences.csv");runs=read("test_run_metrics.csv");selection=read("validation_tracker_selection.csv")
paired=[]
for split in (2033,2034,2035):
 for stride in (1,5,10):
  for sigma in (0.,3.):
   for contrast in ("gru_minus_budget_matched_tracker","frequency_minus_budget_matched_tracker","gru_minus_frequency"):
    vals=[float(r["paired_accuracy_difference_pp"]) for r in diffs if int(r["split"])==split and int(r["stride"])==stride and float(r["noise_db"])==sigma and r["contrast"]==contrast]
    m,s=mean_sd(vals)
    paired.append({"split":split,"stride":stride,"noise_db":sigma,"contrast":contrast,
                   "mean_paired_difference_pp":m,"sd_across_paired_runs_pp":s,"paired_runs":len(vals)})
write("paired_difference_summary.csv",paired)

metrics=[]
for split in (2033,2034,2035):
 for stride in (1,5,10):
  for sigma in (0.,3.):
   for method in ("gru_hybrid_h1","training_frequency_hybrid_h1","tracker_for_gru_budget","tracker_for_frequency_budget"):
    vals=[r for r in runs if int(r["split"])==split and int(r["stride"])==stride and float(r["noise_db"])==sigma and r["method"]==method]
    if not vals:continue
    row={"split":split,"stride":stride,"noise_db":sigma,"method":method,"paired_runs":len(vals),"targets_per_run":int(vals[0]["scored_targets"])}
    for field in ("accuracy","postwarm_probes_per_point","startup_probes_per_target","common_warmup_probes_per_target"):
     m,s=mean_sd([float(v[field]) for v in vals]);row[field+"_mean"]=m;row[field+"_sd"]=s
    metrics.append(row)
write("method_summary_by_split.csv",metrics)

counts=read("target_counts.csv")
screen=[]
tile_sets={}
for seed in (2033,2034,2035):
    folder=ROOT/"splits"
    manifest=json.loads((folder/f"guarded_spatial_split_20m_g5m_seed{seed}.json").read_text(encoding="utf-8"))
    with np.load(folder/f"guarded_spatial_split_20m_g5m_seed{seed}.npz") as d:
        tile=d["tile_xy"];part=d["partition"]
        tile_sets[seed]={tuple(map(int,x)) for x in tile[part==2]}
    target_counts={int(r["stride"]):int(r["test_targets"]) for r in counts if int(r["split"])==seed}
    screen.append({"tile_seed":seed,"eligible_stride10_targets":target_counts[10],"threshold":150,
                   "eligible":target_counts[10]>=150,"stride1_targets":target_counts[1],"stride5_targets":target_counts[5],
                   "heldout_tiles":manifest["tile_counts"]["test"]})
write("split_screening.csv",screen)
overlap=[]
for i,a in enumerate((2033,2034,2035)):
 for b in (2033,2034,2035)[i+1:]:
  overlap.append({"tile_seed_a":a,"tile_seed_b":b,"test_tile_intersection":len(tile_sets[a]&tile_sets[b]),
                  "test_tile_union":len(tile_sets[a]|tile_sets[b]),"jaccard":len(tile_sets[a]&tile_sets[b])/len(tile_sets[a]|tile_sets[b])})
write("split_tile_overlap.csv",overlap)

# Protocol integrity checks: all methods share counts and overhead components.
for r in runs:
    assert int(r["scored_targets"]) in [int(x["test_targets"]) for x in counts if int(x["split"])==int(r["split"]) and int(x["stride"])==int(r["stride"])]
assert all(x["eligible"] for x in screen)
for split in (2033,2034,2035):
 for stride in (1,5,10):
    hashes=[r["sha256"] for r in read("test_logit_hashes.csv") if int(r["split"])==split and int(r["stride"])==stride]
    assert len(hashes)==3 and len(set(hashes))==3

labels={"gru_minus_budget_matched_tracker":"GRU hybrid − matched tracker",
        "frequency_minus_budget_matched_tracker":"Training-frequency hybrid − matched tracker",
        "gru_minus_frequency":"GRU hybrid − training-frequency hybrid"}
lines=["# Confirmatory matched-warm-up results","",
"Protocol was locked in `PROTOCOL_v1.md` before the tile splits or method outcomes were evaluated; an amendment dated 13 Dec 2026, made before any tracker or hybrid evaluation, added tracker half-width 2. Each split uses a newly trained stride-specific GRU (three model seeds). The methods share a 10-sample warm-up: one 32-beam startup sweep and nine local three-beam updates. Scoring starts at the saved first-future target after this history.","",
"Primary probe rate is **post-warm-up probes per scored point**. Startup sweep probes and common warm-up probes are shown separately, also amortized per scored target. The re-sweep period for each tracker was selected using validation data under the corresponding hybrid's validation probe budget, then frozen before test.","",
"Paired differences are calculated over the same scored IDs, model seed, and (at 3 dB) noise realization. Entries are mean ± descriptive SD across paired runs, in percentage points; each split is shown separately. They are not confidence intervals.","",
"## Paired accuracy differences","",
"| Tile split | Stride | Noise σ (dB) | Contrast | Paired difference (pp) | Paired runs |",
"|---:|---:|---:|---|---:|---:|"]
for r in paired:
    lines.append(f"| {r['split']} | {r['stride']} | {r['noise_db']:g} | {labels[r['contrast']]} | {r['mean_paired_difference_pp']:+.2f} ± {r['sd_across_paired_runs_pp']:.2f} | {r['paired_runs']} |")
lines += ["","## Test costs and accuracy by method","",
"Mean ± SD across paired model/noise runs. All accuracy scores use the same post-warm-up scored targets. Probe rates for hybrids and trackers include only scored points after warm-up; startup and warm-up costs are separate.","",
"| Split | Stride | Noise | Method | Accuracy (%) | Post-warm-up probes / point | Startup probes / target | Warm-up probes / target | Tracker N / half-width |",
"|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
for r in metrics:
    n="—"
    if r["method"].startswith("tracker_"):
        sr=[x for x in selection if int(x["split"])==int(r["split"]) and int(x["stride"])==int(r["stride"]) and
            ((r["method"]=="tracker_for_gru_budget" and x["hybrid_method"]=="gru_top8") or
             (r["method"]=="tracker_for_frequency_budget" and x["hybrid_method"]=="training_frequency_top8"))]
        n=f'{sr[0]["tracker_period_N"]} / {sr[0]["tracker_half_width"]}'
    lines.append(f"| {r['split']} | {r['stride']} | {float(r['noise_db']):g} | {r['method']} | {100*float(r['accuracy_mean']):.2f} ± {100*float(r['accuracy_sd']):.2f} | {float(r['postwarm_probes_per_point_mean']):.2f} ± {float(r['postwarm_probes_per_point_sd']):.2f} | {float(r['startup_probes_per_target_mean']):.2f} | {float(r['common_warmup_probes_per_target_mean']):.2f} | {n} |")
lines += ["","## Split screen and overlap","","All seeds were screened before training with the predeclared minimum of 150 stride-10 scored targets. Tile overlap is reported so the three random partitions are not mistaken for independent geographic sites.","","| Tile seed | Stride-10 targets | Eligible |","|---:|---:|:---:|"]
for r in screen:lines.append(f"| {r['tile_seed']} | {r['eligible_stride10_targets']} | yes |")
lines += ["","| Tile seed A | Tile seed B | Shared test tiles | Jaccard |","|---:|---:|---:|---:|"]
for r in overlap:lines.append(f"| {r['tile_seed_a']} | {r['tile_seed_b']} | {r['test_tile_intersection']} | {r['jaccard']:.3f} |")
lines += ["","## Limits","","This is a single ray-traced O1_28 site with repeated spatial partitions. The 3 dB measurement perturbation is synthetic Gaussian noise on beam powers, not a finite-pilot receiver model. The tracker is matched using validation post-warm-up cost; realized test costs are reported and are not retuned. The paper drafts were not edited.","",
"Raw per-run and paired records: [`test_run_metrics.csv`](test_run_metrics.csv), [`paired_differences.csv`](paired_differences.csv), [`validation_tracker_selection.csv`](validation_tracker_selection.csv), [`test_logit_hashes.csv`](test_logit_hashes.csv).","",
"Summaries: [`paired_difference_summary.csv`](paired_difference_summary.csv), [`method_summary_by_split.csv`](method_summary_by_split.csv), [`split_screening.csv`](split_screening.csv), [`split_tile_overlap.csv`](split_tile_overlap.csv)."]
(ROOT/"CONFIRMATORY_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print("Wrote confirmatory paired-difference report")
