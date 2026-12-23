"""Rebuild O1_28 aggregate CSVs from a completed audited raw run."""
import csv
import importlib.util
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "arch_comparison_results/equal_budget_repeated_noise_paired_audited/equal_budget_results.csv"
OUT = RAW.parent
spec = importlib.util.spec_from_file_location("audited_eval", HERE / "equal_budget_comparison_audited.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

with RAW.open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
methods = ["local_tracker", "resweep_tracker", "freq_hybrid"] + [f"{a}_hybrid" for a in module.ARCHS]
seeds = tuple(module.SEEDS)
strides = tuple(module.STRIDES)
budgets = tuple(module.BUDGETS)
noise_conditions = (("noisefree", None), ("3dB", 3))
summary = []
for method in methods:
    for stride in strides:
        for budget in budgets:
            for noise_label, _ in noise_conditions:
                subset = [r for r in rows if r["method"] == method and int(r["stride"]) == stride
                          and int(r["budget"]) == budget and r["noise_snr_db"] == noise_label]
                if not subset:
                    continue
                learned = method.endswith("_hybrid") and method != "freq_hybrid"
                ms = {}
                for metric in ("top1_acc", "se_retention", "outage_prob"):
                    if noise_label == "noisefree":
                        by_seed = {int(seed): [float(r[metric]) for r in subset if int(r["seed"]) == int(seed)] for seed in seeds}
                        seed_means = [float(np.mean(v)) for v in by_seed.values() if v]
                        mean = float(np.mean(seed_means))
                        between = float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0
                        within = 0.0
                    elif learned:
                        by_seed = {int(seed): [float(r[metric]) for r in subset if int(r["seed"]) == int(seed)] for seed in seeds}
                        seed_means = [float(np.mean(v)) for v in by_seed.values() if v]
                        within_vars = [float(np.var(v, ddof=1)) for v in by_seed.values() if len(v) > 1]
                        mean = float(np.mean(seed_means))
                        between = float(np.std(seed_means, ddof=1)) if len(seed_means) > 1 else 0.0
                        within = float(np.sqrt(np.mean(within_vars))) if within_vars else 0.0
                    else:
                        reps = {int(r["noise_replicate"]): float(r[metric]) for r in subset}
                        vals = list(reps.values())
                        mean = float(np.mean(vals))
                        between = 0.0
                        within = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                    ms[metric] = (mean, between, within)
                summary.append({
                    "method": method, "stride": stride, "budget": budget, "noise_snr_db": noise_label,
                    "n_seeds": len({int(r["seed"]) for r in subset}),
                    "n_noise_replicates": len({int(r["noise_replicate"]) for r in subset}) if noise_label != "noisefree" else 1,
                    "top1_mean": round(ms["top1_acc"][0], 8), "top1_seed_sd": round(ms["top1_acc"][1], 8), "top1_noise_sd": round(ms["top1_acc"][2], 8),
                    "se_ret_mean": round(ms["se_retention"][0], 8), "se_ret_seed_sd": round(ms["se_retention"][1], 8), "se_ret_noise_sd": round(ms["se_retention"][2], 8),
                    "avg_probes_mean": round(float(np.mean([float(r["avg_probes_steady"]) for r in subset])), 4),
                    "avg_probes_total_mean": round(float(np.mean([float(r["avg_probes_including_startup"]) for r in subset])), 4),
                    "startup_probes_mean": round(float(np.mean([float(r["startup_probe_total"]) for r in subset])), 2),
                    "n_segments_mean": round(float(np.mean([float(r["n_segments"]) for r in subset])), 2),
                    "outage_mean": round(ms["outage_prob"][0], 8), "outage_seed_sd": round(ms["outage_prob"][1], 8), "outage_noise_sd": round(ms["outage_prob"][2], 8),
                    "budget_util_mean": round(float(np.mean([float(r["budget_util"]) for r in subset])), 4),
                    "tau_mean": round(float(np.mean([float(r["tau"]) for r in subset])), 4),
                })
fields = list(summary[0])
module._write_csv(OUT / "equal_budget_summary.csv", summary, fields)
module._write_csv(OUT / "equal_budget_curves.csv", summary, fields)
module._print_summary(summary, methods, strides, budgets)
print(f"Rebuilt summary from {len(rows)} raw rows in {RAW}")
