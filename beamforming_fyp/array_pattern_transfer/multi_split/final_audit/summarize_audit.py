from __future__ import annotations
import csv, statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def read(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))

def write(name, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/name).open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");w.writeheader();w.writerows(rows)

def avg(x): return statistics.mean(x)
def sd(x): return statistics.stdev(x) if len(x)>1 else 0.

raw=read("matched_target_hybrid_results.csv")
selected=read("validation_selected_trackers.csv")
for r in raw:
    total=float(r["probes_total"])
    parts=float(r["startup_probes"])+float(r["scored_point_probes"])+float(r["unscored_nonstartup_probes"])
    assert total==parts, (r["split"],r["stride"],r["method"],total,parts)
    assert abs(total/int(r["scored_targets"])-float(r["probes_per_scored_target"]))<1e-10
for split in ("2026","2029","2030"):
 for stride in (1,5,10):
    counts={int(r["scored_targets"]) for r in raw if r["split"]==split and int(r["stride"])==stride}
    assert len(counts)==1, (split,stride,counts)
hashes=read("prediction_hashes.csv")
diversity=read("top8_seed_diversity.csv")
for split in ("2026","2029","2030"):
 for stride in (1,5,10):
    hs=[r["sha256"] for r in hashes if r["split"]==split and int(r["stride"])==stride]
    assert len(set(hs))==len(hs), (split,stride)
near=read("near_perfect_rows.csv"); misses=read("near_perfect_misses.csv")
assert sum(int(r["miss_count"]) for r in near)==len(misses)
split_rows=[]
for split in ("2026","2029","2030"):
  for stride in (1,5,10):
    for sigma in (0.,1.,3.,6.):
      for method in ("gru_top8","every_fourth","train_frequency_top8","nearest_neighbor_top8"):
        for half in (1,2):
          vals=[r for r in raw if r["split"]==split and int(r["stride"])==stride and float(r["noise_db"])==sigma and r["method"]==method and int(r["half"])==half and (sigma!=0 or int(r["noise_seed"])==101)]
          if not vals: continue
          metric_fields=("accuracy","se_retention","probes_per_scored_target","startup_probes_per_scored_target","scored_point_probes_per_target","unscored_nonstartup_probes_per_target")
          out={"split":split,"stride":stride,"noise_db":sigma,"method":method,"half":half,"targets":int(vals[0]["scored_targets"]),"replicates":len(vals)}
          for fld in metric_fields:
            a=[float(r[fld]) for r in vals]
            out[fld+"_mean"]=avg(a);out[fld+"_sd"]=sd(a)
          split_rows.append(out)
write("per_split_method_summary.csv",split_rows)

# Spatial splits are the independent aggregation units; don't pool points or
# model/noise replicates across unequal test-set sizes.
cross=[]
keys=sorted({(r["stride"],r["noise_db"],r["method"],r["half"]) for r in split_rows})
for stride,sigma,method,half in keys:
  vals=[r for r in split_rows if (r["stride"],r["noise_db"],r["method"],r["half"])==(stride,sigma,method,half)]
  out={"stride":stride,"noise_db":sigma,"method":method,"half":half,"n_splits":len(vals)}
  for fld in ("accuracy","se_retention","probes_per_scored_target","startup_probes_per_scored_target","scored_point_probes_per_target","unscored_nonstartup_probes_per_target"):
    a=[float(r[fld+"_mean"]) for r in vals];out[fld+"_split_mean"]=avg(a);out[fld+"_split_sd"]=sd(a)
  cross.append(out)
write("equal_split_summary.csv",cross)

lines=["# Matched-target hybrid and tracker audit","",
"This audit uses the same scored test targets for each hybrid and its frozen tracker comparator. Probe cost is divided by that shared scored-target count. The reported total includes startup sweeps and maintenance probes on unscored points; startup sweeps, scored-point probes, and unscored non-startup probes are also broken out. Accuracy and SE retention are scored only on the shared targets.","",
"Scored test targets by split at strides 1/5/10 are 2026: 7,810/1,006/268; 2029: 9,978/1,305/406; and 2030: 10,849/1,332/356.","",
"No tracker configuration was selected on test data. For each split, stride, hybrid candidate source, and half-width, the tracker was selected on validation data by maximum accuracy subject to total validation probes per scored target no greater than the hybrid's validation cost. That choice was then frozen for test. Each tracker result appears as `frozen_tracker_for_<method>` in the raw CSV.","",
"Averaged results give each spatial split equal weight. Within each split, GRU rows average that split's model seeds; noisy rows also average five noise realizations. At zero noise, one identical realization is retained to avoid artificial zero-variance replication.","",
"## Noise-free candidate-source comparison","",
"Each cell is mean across three splits ± sample SD across split-level means. Probe cost is total probes per scored target, including startup and unscored maintenance. The three learned/non-learned sources share the same online rule: choose the highest measured-power candidate from source top-8 ∪ current-beam neighborhood.","",
"| Stride | Half | Source | Accuracy (%) | SE retention (%) | Total probes / scored target | Startup probes / target | Probes at scored points / target | Other unscored probes / target |","|---:|---:|---|---:|---:|---:|---:|---:|---:|"]
labels={"gru_top8":"GRU top-8","every_fourth":"Every fourth beam","train_frequency_top8":"Training-frequency top-8","nearest_neighbor_top8":"8-NN top-8"}
for stride in (1,5,10):
 for half in (1,2):
  for method in ("gru_top8","every_fourth","train_frequency_top8","nearest_neighbor_top8"):
   vals=[r for r in split_rows if int(r["stride"])==stride and float(r["noise_db"])==0 and int(r["half"])==half and r["method"]==method]
   if not vals: continue
   def m(field,scale=1):
    a=[float(r[field+"_mean"])*scale for r in vals]
    return f"{avg(a):.2f} ± {sd(a):.2f}"
   lines.append(f"| {stride} | {half} | {labels[method]} | {m('accuracy',100)} | {m('se_retention',100)} | {m('probes_per_scored_target')} | {m('startup_probes_per_scored_target')} | {m('scored_point_probes_per_target')} | {m('unscored_nonstartup_probes_per_target')} |")
 # Show each tracker configuration frozen for its corresponding GRU budget.
 for h in (1,2):
  rr=[]
  for sel in selected:
   if int(sel["stride"])!=stride or sel["hybrid_method"]!="gru_top8" or int(sel["half"])!=h: continue
   period=str(sel["selected_tracker_period"])
   for row0 in raw:
    if (int(row0["stride"])==stride and float(row0["noise_db"])==0 and int(row0["noise_seed"])==101
        and row0["split"]==sel["split"] and row0["method"]=="frozen_tracker_for_gru_top8"
        and str(row0.get("period"))==period and int(row0["half"])==int(sel["selected_tracker_half"])):
     rr.append(row0)
  if not rr: continue
  lines.append(f"| {stride} | {h} | Frozen validation tracker for GRU h{h} | {avg(float(r['accuracy']) for r in rr)*100:.2f} ± {sd([float(r['accuracy'])*100 for r in rr]):.2f} | {avg(float(r['se_retention']) for r in rr)*100:.2f} ± {sd([float(r['se_retention'])*100 for r in rr]):.2f} | {avg(float(r['probes_per_scored_target']) for r in rr):.2f} ± {sd([float(r['probes_per_scored_target']) for r in rr]):.2f} | {avg(float(r['startup_probes_per_scored_target']) for r in rr):.2f} | {avg(float(r['scored_point_probes_per_target']) for r in rr):.2f} | {avg(float(r['unscored_nonstartup_probes_per_target']) for r in rr):.2f} |")
lines += ["","## Noise impact for stride 5 and 10","","The table below reports accuracy (%) averaged equally across the three splits ± split SD for every candidate source. At each stride/half-width, all sources share the same test targets and local-neighbor update rule; their actual total probe costs are shown above for 0 dB and are available for every noise level in the CSV files.","","| Stride | Half | Noise σ (dB) | GRU top-8 | Every fourth | Train-frequency top-8 | 8-NN top-8 |"]
for stride in (5,10):
 for half in (1,2):
  for sigma in (0.,1.,3.,6.):
   pair=[]
   for method in ("gru_top8","every_fourth","train_frequency_top8","nearest_neighbor_top8"):
    vals=[r for r in split_rows if int(r["stride"])==stride and float(r["noise_db"])==sigma and int(r["half"])==half and r["method"]==method]
    a=[float(r["accuracy_mean"])*100 for r in vals];pair.append(f"{avg(a):.2f} ± {sd(a):.2f}")
   lines.append(f"| {stride} | {half} | {sigma:g} | " + " | ".join(pair) + " |")

lines += ["","## Prediction and selection audit","",
"Each saved seed-specific test logit file was loaded from its matching `seed_<seed>` directory. SHA-256 hashes are listed in `prediction_hashes.csv`; within each split/stride the hashes are distinct. The Top-8 inclusion recomputed from each file and that split's target labels was asserted equal to its saved `result.json` metric. Validation logits were separately generated from the checkpoint after checking the checkpoint's seed and stride metadata.","",
"The Top-8 sets themselves also differ between model seeds; exact set agreement and pairwise Jaccard overlap by split/stride are in `top8_seed_diversity.csv`. Thus identical near-perfect hit rates at stride 5/10 on split 2026 do not come from reusing identical prediction files or lists; every seed's Top-8 set still misses the same two stride-5 targets, while all contain the true beam at stride 10.","",
"Beam updates use only measured powers: each segment starts from a 32-beam measured sweep, and subsequent beams are chosen by argmax measured power within the candidate set. True labels are consulted only after selection to score accuracy. `near_perfect_rows.csv` lists every seed/method/half row at or above 99.8% in the noiseless run; `near_perfect_misses.csv` lists every miss in those rows (target index, true beam, selected beam). Zero-miss rows have no corresponding miss records.","",
"## Limits and next validation","",
"The noise model is synthetic independent Gaussian dB perturbation on beam powers, not a finite-pilot or receiver-chain model. The split count is three, and stride-10 sample counts remain limited. A decision about whether the learned list adds value should focus on same-target results and compare the GRU source with the every-fourth, training-frequency, and nearest-neighbor sources at their reported actual costs. The papers remain untouched.","",
"Raw outputs: [`matched_target_hybrid_results.csv`](matched_target_hybrid_results.csv), [`validation_selected_trackers.csv`](validation_selected_trackers.csv), [`prediction_hashes.csv`](prediction_hashes.csv), [`top8_seed_diversity.csv`](top8_seed_diversity.csv), [`near_perfect_rows.csv`](near_perfect_rows.csv), [`near_perfect_misses.csv`](near_perfect_misses.csv).","",
"Equal-split aggregates: [`per_split_method_summary.csv`](per_split_method_summary.csv), [`equal_split_summary.csv`](equal_split_summary.csv)."]
(ROOT/"FINAL_AUDIT_REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
print(f"Wrote report with {len(split_rows)} per-split method summaries")
