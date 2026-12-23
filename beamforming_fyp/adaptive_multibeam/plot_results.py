"""Write an SVG comparison chart using only the Python standard library."""
from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
with (HERE / "results/summary.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

methods = ["fixed_joint", "adaptive_joint", "full_codebook_joint_oracle"]
labels = ["Fixed Top-K", "Adaptive", "Full search"]
colors = ["#6c8ebf", "#d98c3f", "#4c956c"]
panels = [(2, 2), (2, 3), (3, 3), (3, 5)]
width, height = 920, 660
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">']
svg.append('<rect width="100%" height="100%" fill="white"/>')
svg.append('<text x="460" y="30" text-anchor="middle" font-family="Arial" font-size="20" font-weight="bold">Adaptive shortlist allocation: matched-budget snapshots</text>')
chart_max = 6.5
for panel_index, (users, k) in enumerate(panels):
    col, row = panel_index % 2, panel_index // 2
    x0, y0 = 68 + col * 438, 72 + row * 286
    plot_x, plot_y, plot_w, plot_h = x0 + 48, y0 + 25, 350, 198
    title = f"{users} users, total budget {users} x {k}"
    svg.append(f'<text x="{x0 + 218}" y="{y0 + 10}" text-anchor="middle" font-family="Arial" font-size="14" font-weight="bold">{title}</text>')
    for tick in range(0, 7):
        val = tick
        yy = plot_y + plot_h - val / chart_max * plot_h
        svg.append(f'<line x1="{plot_x}" y1="{yy:.1f}" x2="{plot_x + plot_w}" y2="{yy:.1f}" stroke="#dddddd"/>')
        svg.append(f'<text x="{plot_x - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="Arial" font-size="10">{val}</text>')
    svg.append(f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{plot_y + plot_h}" stroke="#333"/>')
    svg.append(f'<line x1="{plot_x}" y1="{plot_y + plot_h}" x2="{plot_x + plot_w}" y2="{plot_y + plot_h}" stroke="#333"/>')
    panel_rows = [r for r in rows if int(r["users"]) == users and int(r["target_k"]) == k]
    bar_w, gap = 58, 42
    total_bars = 3 * bar_w + 2 * gap
    start_x = plot_x + (plot_w - total_bars) / 2
    for method_index, method in enumerate(methods):
        r = next(r for r in panel_rows if r["method"] == method)
        mean = float(r["mean_sum_se"])
        std = float(r["std_sum_se"])
        bx = start_x + method_index * (bar_w + gap)
        bh = mean / chart_max * plot_h
        by = plot_y + plot_h - bh
        svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" fill="{colors[method_index]}" stroke="#333"/>')
        cy0 = plot_y + plot_h - min(chart_max, mean + std) / chart_max * plot_h
        cy1 = plot_y + plot_h - max(0, mean - std) / chart_max * plot_h
        cx = bx + bar_w / 2
        svg.append(f'<line x1="{cx}" y1="{cy0:.1f}" x2="{cx}" y2="{cy1:.1f}" stroke="#222" stroke-width="1.5"/>')
        svg.append(f'<line x1="{cx - 6}" y1="{cy0:.1f}" x2="{cx + 6}" y2="{cy0:.1f}" stroke="#222"/>')
        svg.append(f'<line x1="{cx - 6}" y1="{cy1:.1f}" x2="{cx + 6}" y2="{cy1:.1f}" stroke="#222"/>')
        svg.append(f'<text x="{cx}" y="{by - 5:.1f}" text-anchor="middle" font-family="Arial" font-size="10">{mean:.2f}</text>')
        svg.append(f'<text x="{cx}" y="{plot_y + plot_h + 17}" text-anchor="middle" font-family="Arial" font-size="10">{labels[method_index]}</text>')
    svg.append(f'<text transform="translate({x0 + 10},{plot_y + plot_h / 2}) rotate(-90)" text-anchor="middle" font-family="Arial" font-size="10">Sum spectral efficiency (bit/s/Hz)</text>')
svg.append('<text x="460" y="648" text-anchor="middle" font-family="Arial" font-size="10">Bars: mean across 500 sampled points; whiskers: snapshot standard deviation</text>')
svg.append('</svg>')
(HERE / "results/adaptive_allocation_comparison.svg").write_text("\n".join(svg), encoding="utf-8")
print(f"Wrote {HERE / 'results/adaptive_allocation_comparison.svg'}")
