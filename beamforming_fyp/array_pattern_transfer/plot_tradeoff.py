"""Create an SVG of the stride-1 matched-target pilot without dependencies."""
from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    gru = load_csv(HERE / "gru_k_curve_t1.csv")
    tracker = [r for r in load_csv(HERE / "tracker_sweep_results.csv")
               if int(r["stride"]) == 1]

    width, height = 1120, 490
    panel_w, panel_h = 500, 350
    lefts, top = (70, 610), 75
    xmin, xmax = 0.5, 11.0
    panels = [
        ("Top-1 beam accuracy (%)", "top1_inclusion", "top1", "top1_inclusion_seed_std", 75, 100),
        ("SE retention (%)", "se_retention", "se_retention", "se_retention_seed_std", 90, 100),
    ]
    period_colors = {"never": "#555555", "5": "#d94841", "10": "#e58b25",
                     "20": "#8064a2", "50": "#198c74"}

    def xmap(x: float, x0: float) -> float:
        return x0 + (x - xmin) / (xmax - xmin) * panel_w

    def ymap(y: float, ymin: float, ymax: float) -> float:
        return top + panel_h - (y - ymin) / (ymax - ymin) * panel_h

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Arial,sans-serif;fill:#222}.tick{font-size:12px}.title{font-size:16px;font-weight:bold}.note{font-size:12px}.anno{font-size:9px}</style>',
             '<text x="560" y="27" text-anchor="middle" class="title">Stride-1 matched-target pilot (unguarded row split)</text>',
             '<text x="560" y="48" text-anchor="middle" class="note">Targets match the v3 GRU first forecast step; tracker probes include startup and history warm-up</text>']

    for panel_i, (ylabel, gru_key, tracker_key, std_key, ymin, ymax) in enumerate(panels):
        x0 = lefts[panel_i]
        y0 = top
        parts.append(f'<text x="{x0 + panel_w/2}" y="62" text-anchor="middle" class="title">{ylabel}</text>')
        for tick in range(1, 12):
            xx = xmap(tick, x0)
            parts.append(f'<line x1="{xx:.1f}" y1="{y0}" x2="{xx:.1f}" y2="{y0+panel_h}" stroke="#ddd"/>')
            parts.append(f'<text x="{xx:.1f}" y="{y0+panel_h+20}" text-anchor="middle" class="tick">{tick}</text>')
        step = 5 if ymax - ymin > 12 else 2
        for tick in range(ymin, ymax + 1, step):
            yy = ymap(tick, ymin, ymax)
            parts.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+panel_w}" y2="{yy:.1f}" stroke="#ddd"/>')
            parts.append(f'<text x="{x0-9}" y="{yy+4:.1f}" text-anchor="end" class="tick">{tick}</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" fill="none" stroke="#333"/>')
        parts.append(f'<text x="{x0+panel_w/2}" y="{y0+panel_h+43}" text-anchor="middle" class="tick">Beam measurements per evaluated sample</text>')
        parts.append(f'<text x="{x0-48}" y="{y0+panel_h/2}" text-anchor="middle" class="tick" transform="rotate(-90 {x0-48} {y0+panel_h/2})">{ylabel}</text>')

        # The GRU points are shown with five-seed standard-deviation bars.
        points = []
        for r in gru:
            xx = xmap(float(r["measurements_per_target"]), x0)
            yy_val = 100 * float(r[gru_key])
            yy = ymap(yy_val, ymin, ymax)
            sd = 100 * float(r[std_key])
            ylo, yhi = ymap(yy_val - sd, ymin, ymax), ymap(yy_val + sd, ymin, ymax)
            parts.append(f'<line x1="{xx:.1f}" y1="{ylo:.1f}" x2="{xx:.1f}" y2="{yhi:.1f}" stroke="#276fbf" stroke-width="1.3"/>')
            parts.append(f'<line x1="{xx-4:.1f}" y1="{ylo:.1f}" x2="{xx+4:.1f}" y2="{ylo:.1f}" stroke="#276fbf"/>')
            parts.append(f'<line x1="{xx-4:.1f}" y1="{yhi:.1f}" x2="{xx+4:.1f}" y2="{yhi:.1f}" stroke="#276fbf"/>')
            points.append(f"{xx:.1f},{yy:.1f}")
        parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="#276fbf" stroke-width="2"/>')
        for r in gru:
            xx = xmap(float(r["measurements_per_target"]), x0)
            yy = ymap(100 * float(r[gru_key]), ymin, ymax)
            parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4" fill="#276fbf"/>')

        # Tracker symbol denotes local neighborhood size; color denotes sweep period.
        for r in tracker:
            xx = xmap(float(r["measurements_per_target"]), x0)
            yy = ymap(100 * float(r[tracker_key]), ymin, ymax)
            period = r["resweep_period"]
            color = period_colors.get(period, "#222")
            half = int(r["half"])
            if half == 1:
                parts.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="4.4" fill="{color}" stroke="white" stroke-width=".7"/>')
            else:
                parts.append(f'<path d="M {xx:.1f} {yy-5:.1f} L {xx-5:.0f} {yy+4:.1f} L {xx+5:.0f} {yy+4:.1f} Z" fill="{color}" stroke="white" stroke-width=".7"/>')
            label = "no sweep" if period == "never" else f"N{period}"
            parts.append(f'<text x="{xx+5:.1f}" y="{yy-5:.1f}" class="anno">{label}</text>')

    parts.extend([
        '<line x1="290" y1="468" x2="325" y2="468" stroke="#276fbf" stroke-width="2"/><circle cx="307" cy="468" r="4" fill="#276fbf"/><text x="331" y="472" class="tick">GRU, K=1–8</text>',
        '<circle cx="455" cy="468" r="4.4" fill="#555"/><text x="465" y="472" class="tick">Tracker half=1</text>',
        '<path d="M 605 463 L 600 473 L 610 473 Z" fill="#555"/><text x="615" y="472" class="tick">Tracker half=2</text>',
        '<text x="810" y="472" class="tick">Tracker color labels resweep period N</text>',
        '</svg>'
    ])
    out = HERE / "tracker_gru_tradeoff_row_split_pilot.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
