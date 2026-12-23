"""Aggregate completed matched runs and draw a self-contained SVG figure."""
from __future__ import annotations

import csv
import html
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "matched_experiment_v2"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean_sd(values):
    return statistics.mean(values), statistics.stdev(values)


def make_plot(gru_rows, tracker_rows):
    W, H = 1320, 500
    left, top, pw, ph, gap = 68, 72, 365, 280, 48
    ymin, ymax, xmax = 0.40, 1.00, 36.0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#17202a}.small{font-size:11px}.axis{font-size:12px}.title{font-size:16px;font-weight:bold}.legend{font-size:12px}</style>',
             '<text x="660" y="27" text-anchor="middle" class="title">Top-1 beam selection accuracy versus average beam probes per target</text>',
             '<text x="660" y="47" text-anchor="middle" class="small">GRU error bars: sample standard deviation across five seeds. Tracker points: one deterministic guarded test replay.</text>']
    colors = {1: "#1261a0", 5: "#b33939", 10: "#187a4b"}
    for pi, stride in enumerate((1, 5, 10)):
        x0 = left + pi * (pw + gap)
        y0 = top
        xmap = lambda x: x0 + (x / xmax) * pw
        ymap = lambda y: y0 + ph - ((y - ymin) / (ymax - ymin)) * ph
        parts.append(f'<text x="{x0+pw/2}" y="66" text-anchor="middle" class="title">Stride {stride} ({(stride*0.2):g} m/sample)</text>')
        for yv in (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            yy = ymap(yv)
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+pw}" y2="{yy:.1f}" stroke="#dce2e8"/>')
            parts.append(f'<text x="{x0-8}" y="{yy+4:.1f}" text-anchor="end" class="small">{yv:.0%}</text>')
        for xv in (0, 5, 10, 15, 20, 25, 30, 35):
            xx = xmap(xv)
            parts.append(f'<line x1="{xx:.1f}" y1="{y0+ph}" x2="{xx:.1f}" y2="{y0+ph+4}" stroke="#34495e"/>')
            parts.append(f'<text x="{xx:.1f}" y="{y0+ph+18}" text-anchor="middle" class="small">{xv}</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#34495e"/>')
        for k in range(1, 9):
            rows = [r for r in gru_rows if int(r["stride"]) == stride and int(r["k"]) == k]
            m = statistics.mean(float(r["inclusion"]) for r in rows)
            sd = statistics.stdev(float(r["inclusion"]) for r in rows)
            xx, yy = xmap(k), ymap(m)
            ylo, yhi = ymap(max(ymin, m-sd)), ymap(min(ymax, m+sd))
            color = colors[stride]
            parts.append(f'<line x1="{xx:.1f}" y1="{yhi:.1f}" x2="{xx:.1f}" y2="{ylo:.1f}" stroke="{color}" stroke-width="1.2"/>')
            parts.append(f'<line x1="{xx-4:.1f}" y1="{yhi:.1f}" x2="{xx+4:.1f}" y2="{yhi:.1f}" stroke="{color}"/>')
            parts.append(f'<line x1="{xx-4:.1f}" y1="{ylo:.1f}" x2="{xx+4:.1f}" y2="{ylo:.1f}" stroke="{color}"/>')
        points = []
        for k in range(1, 9):
            rows = [r for r in gru_rows if int(r["stride"]) == stride and int(r["k"]) == k]
            m = statistics.mean(float(r["inclusion"]) for r in rows)
            points.append((xmap(k), ymap(m)))
        parts.append('<polyline points="' + ' '.join(f'{x:.1f},{y:.1f}' for x,y in points) + f'" fill="none" stroke="{colors[stride]}" stroke-width="2.5"/>')
        for k, (xx, yy) in enumerate(points, 1):
            parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4" fill="{colors[stride]}" stroke="white" stroke-width="1"><title>GRU K={k}, cost={k} probes/sample</title></circle>')
        for r in tracker_rows:
            if int(r["stride"]) != stride:
                continue
            xx = xmap(float(r["probes_per_sample"]))
            yy = ymap(float(r["top1_inclusion"]))
            title = html.escape(f"Tracker half={r['half']}, resweep={r['period']}, cost={float(r['probes_per_sample']):.2f}, accuracy={float(r['top1_inclusion']):.3f}")
            if int(r["half"]) == 1:
                shape = f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4" fill="#e39b22" stroke="#7d4e00" stroke-width="1"><title>{title}</title></circle>'
            else:
                shape = f'<rect x="{xx-3.5:.1f}" y="{yy-3.5:.1f}" width="7" height="7" fill="#7041a6" stroke="#34145f" stroke-width="1"><title>{title}</title></rect>'
            parts.append(shape)
    parts.append('<text x="660" y="460" text-anchor="middle" class="axis">Average beam measurements per evaluated target sample</text>')
    parts.append('<text x="18" y="224" text-anchor="middle" class="axis" transform="rotate(-90 18 224)">Top-1 selection accuracy</text>')
    # Shared legend
    ly = 415
    parts += [f'<line x1="390" y1="{ly}" x2="420" y2="{ly}" stroke="#1261a0" stroke-width="2.5"/><circle cx="405" cy="{ly}" r="4" fill="#1261a0"/><text x="426" y="{ly+4}" class="legend">GRU K=1–8</text>',
              f'<circle cx="560" cy="{ly}" r="4" fill="#e39b22" stroke="#7d4e00"/><text x="571" y="{ly+4}" class="legend">Tracker half=1</text>',
              f'<rect x="730" y="{ly-4}" width="8" height="8" fill="#7041a6" stroke="#34145f"/><text x="744" y="{ly+4}" class="legend">Tracker half=2</text>',
              '</svg>']
    path = OUT / "accuracy_vs_probe_budget_guarded.svg"
    path.write_text('\n'.join(parts), encoding="utf-8")
    return path


def main():
    gru = read_csv(OUT / "gru_seed_metrics.csv")
    tracker = read_csv(OUT / "tracker_metrics.csv")
    summary = []
    for stride in (1, 5, 10):
        for k in range(1, 9):
            rows = [r for r in gru if int(r["stride"]) == stride and int(r["k"]) == k]
            inc, incsd = mean_sd([float(r["inclusion"]) for r in rows])
            se, sesd = mean_sd([float(r["se_retention"]) for r in rows])
            summary.append({"stride": stride, "method": "GRU", "k": k,
                            "period": "", "probes_per_sample": k,
                            "top1_inclusion_mean": inc, "top1_inclusion_sd": incsd,
                            "se_retention_mean": se, "se_retention_sd": sesd,
                            "n_test_targets": int(rows[0]["n_test_targets"])})
        for r in tracker:
            if int(r["stride"]) == stride:
                summary.append({"stride": stride, "method": "tracker", "k": "",
                                "half": r["half"], "period": r["period"],
                                "probes_per_sample": float(r["probes_per_sample"]),
                                "top1_inclusion_mean": float(r["top1_inclusion"]),
                                "top1_inclusion_sd": 0.0,
                                "se_retention_mean": float(r["se_retention"]),
                                "se_retention_sd": 0.0,
                                "n_test_targets": int(r["n_targets"])})
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = sorted({k for r in summary for k in r})
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(summary)
    fig = make_plot(gru, tracker)
    manifest = json.loads((HERE / "guarded_spatial_split_20m_g5m_v2.json").read_text(encoding="utf-8"))
    report = ["# Guarded, stride-matched tracker comparison", "",
              "## Protocol", "",
              "Five GRU seeds (42, 123, 456, 789, 2026) were trained separately at each receiver-sampling stride on the v3 causal O1_28 cache. The held-out spatial region uses 20 m tiles and a 5 m nearest-point guard; validation rows are row-disjoint from training. A history/future window is retained only if all 15 sampled points belong to one split. GRU results use the first future output. The tracker is replayed on the same target samples, starts each contiguous test segment with a full 32-beam sweep, tests local neighborhoods of half-width 1 or 2, and performs periodic full re-sweeps. Tracker probe cost includes startup sweeps amortized across evaluated targets.", "",
              "| Stride | Step spacing | Train windows | Validation windows | Test targets |", "|---:|---:|---:|---:|---:|"]
    counts = manifest["window_counts_history10_future5_by_stride"]
    for stride in (1, 5, 10):
        c = counts[str(stride)]
        report.append(f"| {stride} | {0.2*stride:g} m | {c['train']} | {c['val']} | {c['test']} |")
    report += ["", "## Five-seed GRU results", "", "Top-1 inclusion and channel-informed spectral-efficiency retention are reported as mean ± sample standard deviation. The latter chooses the best actual-channel beam from the predicted shortlist, matching the existing idealized metric.", "",
               "| Stride | K / probes | Inclusion (%) | SE retention (%) |", "|---:|---:|---:|---:|"]
    for r in summary:
        if r["method"] == "GRU":
            report.append(f"| {r['stride']} | {r['k']} | {r['top1_inclusion_mean']*100:.2f} ± {r['top1_inclusion_sd']*100:.2f} | {r['se_retention_mean']*100:.2f} ± {r['se_retention_sd']*100:.2f} |")
    report += ["", "## Interpretation limits", "",
               "The 20 m tiles were randomly assigned, so results describe transfer to this one guarded spatial holdout and should be repeated with independent tile seeds. The stride-10 test set contains only 268 targets and is exploratory. The tracker is deterministic and uses idealized per-beam gains as if measurements were exact; the GRU is trained on exact cached coordinates and does not yet include position-reporting overhead or noisy-position training. The SE retention calculation is channel-informed, not measured end-to-end throughput.",
               "", "## Probe-budget crossovers", "",
               "At stride 1, GRU K=3 reaches 74.94% inclusion with 3 probes per target; the half-width-1 tracker without periodic re-sweeps reaches 87.23% at 3.46 probes. At stride 5, GRU K=8 reaches 89.26% at 8 probes, compared with 85.79% for the half-width-1 tracker re-swept every 20 samples at 7.69 probes; a more frequently re-swept half-width-2 tracker reaches 92.54% at 10.94 probes. At stride 10, GRU K=8 reaches 93.81% at 8 probes; the half-width-1 tracker without re-sweeps reaches 79.85% at 15.24 probes, while a half-width-2 tracker re-swept every 10 samples reaches 94.03% at 25.16 probes.",
               "", "These comparisons suggest a speed-dependent crossover, but they do not yet support a broad superiority claim. Each stride uses one random spatial split; the stride-10 test set is small. The tracker restarts with a full sweep on each contiguous held-out segment, and probe costs include those restarts. Measurements are idealized. Independent spatial splits, position-noise training/evaluation, and realistic measurement error are needed before preparing a submission.",
               "", "The main result figure plots Top-1 accuracy against average beam probes per target. Tracker details (half-width and re-sweep period) are available by hovering over each tracker point in the SVG.", ""]
    (OUT / "MATCHED_EXPERIMENT_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {OUT / 'summary.csv'}")
    print(f"Wrote {fig}")
    print(f"Wrote {OUT / 'MATCHED_EXPERIMENT_REPORT.md'}")


if __name__ == "__main__":
    main()
