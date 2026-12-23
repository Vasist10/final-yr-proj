#!/usr/bin/env python3
"""Summarize guarded-split tracker/hybrid comparisons without target pooling."""
from __future__ import annotations

import csv
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLITS = {
    "2026": ROOT.parent / "matched_experiment_v2_reanalysis",
    "2029": ROOT / "seed_2029" / "reanalysis",
    "2030": ROOT / "seed_2030" / "reanalysis",
}
OUT_CSV = ROOT / "hybrid_vs_tracker_multisplit.csv"
OUT_MD = ROOT / "MULTI_SPLIT_REPORT.md"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def key_noise(row: dict[str, str]) -> tuple[int, float]:
    return int(row["stride"]), float(row["noise_db"])


def summarize_one_split(split: str, folder: Path) -> list[dict[str, object]]:
    table = read_csv(folder / "noise_summary.csv")
    rows: list[dict[str, object]] = []
    by_noise: dict[tuple[int, float], list[dict[str, str]]] = {}
    for row in table:
        by_noise.setdefault(key_noise(row), []).append(row)

    for (stride, noise), entries in sorted(by_noise.items()):
        def metric(row: dict[str, str], name: str) -> float | None:
            return f(row, "mean") if row["metric"] == name else None

        tracker_rows = [r for r in entries if r["method"] == "tracker"]
        for hybrid_method in ("hybrid_top8_plus_neighbors",):
            for half in (1, 2):
                h = [r for r in entries if r["method"] == hybrid_method and int(r["half"]) == half]
                if not h:
                    continue
                hm = {r["metric"]: f(r, "mean") for r in h}
                budget = hm["probes_per_processed_point"]
                candidates = []
                for r in tracker_rows:
                    tm = r["metric"]
                    if tm not in {"accuracy", "se_retention", "probes_per_processed_point"}:
                        continue
                    ident = (int(r["half"]), str(r["period"]))
                    agg = {}
                    for x in tracker_rows:
                        if (int(x["half"]), str(x["period"])) == ident:
                            agg[x["metric"]] = f(x, "mean")
                    if agg.get("probes_per_processed_point", float("inf")) <= budget + 1e-9:
                        candidates.append((agg.get("accuracy", 0.0), agg.get("se_retention", 0.0), agg["probes_per_processed_point"], ident))
                best = max(candidates, key=lambda x: (x[0], x[1], -x[2])) if candidates else (float("nan"), float("nan"), float("nan"), (0, "none"))
                rows.append({
                    "split": split, "stride": stride, "noise_db": noise,
                    "hybrid_half": half,
                    "hybrid_accuracy": hm["accuracy"],
                    "hybrid_accuracy_sd": next(f(r, "sd") for r in h if r["metric"] == "accuracy"),
                    "hybrid_se_retention": hm["se_retention"],
                    "hybrid_probes_per_processed_point": budget,
                    "best_tracker_accuracy_at_equal_or_lower_budget": best[0],
                    "best_tracker_se_retention_at_equal_or_lower_budget": best[1],
                    "best_tracker_probes_per_processed_point": best[2],
                    "best_tracker_half": best[3][0],
                    "best_tracker_period": best[3][1],
                    "hybrid_minus_tracker_accuracy_pp": 100 * (hm["accuracy"] - best[0]),
                })
    return rows


def main() -> None:
    all_rows: list[dict[str, object]] = []
    for split, folder in SPLITS.items():
        if not (folder / "noise_summary.csv").exists():
            raise FileNotFoundError(folder / "noise_summary.csv")
        all_rows.extend(summarize_one_split(split, folder))
    fields = list(all_rows[0])
    with OUT_CSV.open("w", newline="", encoding="utf-8") as fobj:
        writer = csv.DictWriter(fobj, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)

    # Average spatial splits equally. The same three model seeds were used on
    # each split; the original 2026 file is filtered to those seeds by its
    # reanalysis run, while reported split-level summary rows remain the unit.
    groups: dict[tuple[int, float, int], list[dict[str, object]]] = {}
    for r in all_rows:
        groups.setdefault((int(r["stride"]), float(r["noise_db"]), int(r["hybrid_half"])), []).append(r)
    lines = [
        "# Guarded spatial-split hybrid check",
        "",
        "This report compares the GRU-assisted hybrid with the best tracker configuration whose measured probe rate is no greater than the hybrid's rate, separately on each guarded spatial split. Each split has equal weight; target windows are not pooled. No GRU was retrained for the hybrid or noise evaluation. The 2029 and 2030 GRUs were trained on their own guarded training partitions as stride-matched references using the same model seeds (42, 123, 456); the 2026 split reuses its saved v2 logits for those seeds.",
        "",
        "Accuracy and spectral-efficiency retention use the same scored test targets. Probe rates are divided by every held-out point processed, including history warm-up and initial segment sweeps. The hybrid is measured only on the targets with saved GRU top-8 predictions.",
        "",
        "The included splits are 2026, 2029, and 2030. New split seeds were screened only by stride-10 test-set size before model evaluation; a minimum of 150 scored targets was required. Their stride-10 target counts are 268, 406, and 356, respectively. Other generated seeds below the threshold were excluded on sample-size grounds, before looking at model performance.",
        "",
        "## Hybrid versus best equal-budget tracker",
        "",
        "Cells show mean across splits ± sample standard deviation across the three split-level values. Accuracy difference is hybrid minus tracker in percentage points. The tracker configuration is selected independently per split using maximum accuracy among settings at or below the hybrid probe rate.",
        "",
        "| Stride | Noise σ (dB) | Half | Hybrid acc. (%) | Tracker acc. (%) | Δ acc. (pp) | Hybrid SE ret. (%) | Tracker SE ret. (%) | Hybrid probes / processed point | Tracker probes / processed point | Wins / 3 splits |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for (stride, noise, half), rows in sorted(groups.items()):
        def avg_sd(field: str) -> tuple[float, float]:
            as_fraction = ("accuracy" in field and not field.endswith("_pp")) or "se_retention" in field
            vals = [float(x[field]) * (100 if as_fraction else 1) for x in rows]
            return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)
        ha, hasd = avg_sd("hybrid_accuracy")
        ta, tasd = avg_sd("best_tracker_accuracy_at_equal_or_lower_budget")
        da, dasd = avg_sd("hybrid_minus_tracker_accuracy_pp")
        hse, hsesd = avg_sd("hybrid_se_retention")
        tse, tsesd = avg_sd("best_tracker_se_retention_at_equal_or_lower_budget")
        hp, hpsd = avg_sd("hybrid_probes_per_processed_point")
        tp, tpsd = avg_sd("best_tracker_probes_per_processed_point")
        wins = sum(float(x["hybrid_minus_tracker_accuracy_pp"]) > 0 for x in rows)
        lines.append(f"| {stride} | {noise:g} | {half} | {ha:.2f} ± {hasd:.2f} | {ta:.2f} ± {tasd:.2f} | {da:.2f} ± {dasd:.2f} | {hse:.2f} ± {hsesd:.2f} | {tse:.2f} ± {tsesd:.2f} | {hp:.2f} ± {hpsd:.2f} | {tp:.2f} ± {tpsd:.2f} | {wins}/3 |")
    lines += [
        "",
        "## Interpretation limits",
        "",
        "The tracker configuration is selected by test accuracy under the hybrid's measured probe budget. This makes the tracker a test-set-tuned, favorable comparator; a confirmatory result should choose tracker settings on validation data and then freeze them before test evaluation. Three spatial splits provide an initial repeatability check, not broad generalization evidence. Measurement noise is synthetic, independent Gaussian dB perturbation on probed beam powers. No finite-pilot channel estimator, uplink position signaling cost, or receiver-chain noise model is included. The hybrid relies on saved GRU lists and cannot be scored at targets without them. These results do not establish journal or conference acceptance, and the paper drafts remain unchanged.",
        "",
        f"Per-split values and selected tracker settings are in [`{OUT_CSV.name}`]({OUT_CSV.name}).",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_CSV} and {OUT_MD}; {len(all_rows)} per-split comparisons")


if __name__ == "__main__":
    main()
