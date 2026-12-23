"""
generate_all.py
Produces all presentation-ready CSVs and charts for results_final/
Uses ONLY verified existing result files — no fabricated data.
Scenarios are kept completely separate.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── colour palette (consistent across all charts) ──────────────────────────
PAL = {
    "transformer": "#2563EB",   # blue
    "lstm":        "#16A34A",   # green
    "gru":         "#DC2626",   # red
    "reactive":    "#9CA3AF",   # grey
}
MODEL_ORDER   = ["transformer", "lstm", "gru"]
MODEL_LABELS  = {"transformer": "Transformer", "lstm": "LSTM", "gru": "GRU",
                 "reactive": "Reactive (full 32)"}
STRATEGY_ORDER = ["reactive_full", "ml_top1", "topk_restricted_k3", "hybrid_gated_k3"]
STRATEGY_LABELS = {
    "reactive_full":      "Reactive\n(full 32)",
    "ml_top1":            "ML Top-1",
    "topk_restricted_k3": "Top-K\nrestricted (K=3)",
    "hybrid_gated_k3":    "Hybrid\ngated (K=3)",
}
STRATEGY_COLORS = {
    "reactive_full":      "#9CA3AF",
    "ml_top1":            "#2563EB",
    "topk_restricted_k3": "#D97706",
    "hybrid_gated_k3":    "#7C3AED",
}

ROOT    = os.path.dirname(__file__)
BASE    = os.path.join(ROOT, "..")   # beamforming_fyp/
S1_OUT  = os.path.join(ROOT, "scenario1")
S2_OUT  = os.path.join(ROOT, "scenario2")
S3_OUT  = os.path.join(ROOT, "scenario3")

def savefig(fig, path, dpi=150):
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  [PNG] {os.path.relpath(path, ROOT)}")

def savecsv(df, path):
    df.to_csv(path, index=False)
    print(f"  [CSV] {os.path.relpath(path, ROOT)}")

# ═══════════════════════════════════════════════════════════════════════════
# SCENARIO 1 — O1_28
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SCENARIO 1 — O1_28")
print("="*60)

# ── 1. Model Comparison ─────────────────────────────────────────────────────
print("\n[1] Model Comparison")
raw = pd.read_csv(os.path.join(BASE, "results2", "comparison_v2.csv"))

# keep only the 3 ML models; drop reactive from the comparison table
s1_comp = raw[raw["model_name"].isin(["transformer", "lstm", "gru"])].copy()
s1_comp = s1_comp.rename(columns={
    "model_name": "Model",
    "top1_acc":   "Top-1 Accuracy",
    "top3_acc":   "Top-3 Accuracy",
    "avg_se":     "Avg Spectral Efficiency (b/s/Hz)",
})
s1_comp["Model"] = s1_comp["Model"].map(MODEL_LABELS)

# round for presentation
for col in ["Top-1 Accuracy", "Top-3 Accuracy"]:
    s1_comp[col] = (s1_comp[col] * 100).round(2)
s1_comp["Avg Spectral Efficiency (b/s/Hz)"] = s1_comp["Avg Spectral Efficiency (b/s/Hz)"].round(4)

out_path = os.path.join(S1_OUT, "model_comparison.csv")
savecsv(s1_comp[["Model", "Top-1 Accuracy", "Top-3 Accuracy",
                  "Avg Spectral Efficiency (b/s/Hz)"]], out_path)

# chart
x   = np.arange(3)
w   = 0.28
models = ["transformer", "lstm", "gru"]
top1   = [float(raw.loc[raw.model_name == m, "top1_acc"].values[0]) * 100 for m in models]
top3   = [float(raw.loc[raw.model_name == m, "top3_acc"].values[0]) * 100 for m in models]
se_val = [float(raw.loc[raw.model_name == m, "avg_se"].values[0]) for m in models]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Scenario 1 — O1_28: Model Comparison", fontsize=14, fontweight="bold")

# Left: Top-1 / Top-3 accuracy
ax = axes[0]
b1 = ax.bar(x - w/2, top1, width=w, color=[PAL[m] for m in models],
            label="Top-1", alpha=0.85, edgecolor="white", linewidth=0.8)
b2 = ax.bar(x + w/2, top3, width=w, color=[PAL[m] for m in models],
            label="Top-3", alpha=0.45, edgecolor="white", linewidth=0.8, hatch="//")
ax.set_xticks(x)
ax.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=11)
ax.set_ylabel("Accuracy (%)", fontsize=11)
ax.set_title("Top-1 and Top-3 Accuracy", fontsize=12)
ax.set_ylim(0, 105)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
for bar, v in zip(b1, top1):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.6, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=9, fontweight="bold")
for bar, v in zip(b2, top3):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.6, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=9)
# legend patches
import matplotlib.patches as mpatches
handles = [mpatches.Patch(color=PAL[m], label=MODEL_LABELS[m]) for m in models]
handles += [mpatches.Patch(facecolor="grey", alpha=0.85, label="Top-1"),
            mpatches.Patch(facecolor="grey", alpha=0.45, hatch="//", label="Top-3")]
ax.legend(handles=handles, fontsize=9, ncol=2)
ax.grid(axis="y", alpha=0.3)

# Right: Spectral efficiency
ax2 = axes[1]
bars = ax2.bar([MODEL_LABELS[m] for m in models], se_val,
               color=[PAL[m] for m in models], alpha=0.85, edgecolor="white", linewidth=0.8)
ax2.set_ylabel("Spectral Efficiency (b/s/Hz)", fontsize=11)
ax2.set_title("Average Spectral Efficiency", fontsize=12)
ax2.set_ylim(0, max(se_val) * 1.18)
for bar, v in zip(bars, se_val):
    ax2.text(bar.get_x() + bar.get_width()/2, v + 0.003, f"{v:.4f}",
             ha="center", va="bottom", fontsize=10, fontweight="bold")
ax2.grid(axis="y", alpha=0.3)

fig.tight_layout()
savefig(fig, os.path.join(S1_OUT, "model_comparison.png"))

# ── 2. Prediction Horizon ───────────────────────────────────────────────────
print("\n[2] Prediction Horizon")
hor_raw = pd.read_csv(os.path.join(BASE, "results2", "horizon_accuracy.csv"))
hor_ml  = hor_raw[hor_raw["model_name"].isin(["transformer", "lstm", "gru"])].copy()

# output CSV
hor_out = hor_ml.pivot(index="step", columns="model_name", values="top1_acc").reset_index()
hor_out.columns.name = None
hor_out = hor_out.rename(columns={"step": "Prediction Step",
                                   "transformer": "Transformer Top-1",
                                   "lstm": "LSTM Top-1",
                                   "gru": "GRU Top-1"})
for c in ["Transformer Top-1", "LSTM Top-1", "GRU Top-1"]:
    hor_out[c] = (hor_out[c] * 100).round(2)
savecsv(hor_out, os.path.join(S1_OUT, "horizon_accuracy.csv"))

# chart
fig, ax = plt.subplots(figsize=(9, 5))
steps = sorted(hor_ml["step"].unique())
for m in ["transformer", "lstm", "gru"]:
    sub = hor_ml[hor_ml["model_name"] == m].sort_values("step")
    ax.plot(sub["step"], sub["top1_acc"] * 100, marker="o", linewidth=2,
            color=PAL[m], label=MODEL_LABELS[m], markersize=7)
ax.set_xlabel("Prediction Horizon (steps ahead)", fontsize=11)
ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11)
ax.set_title("Scenario 1 — O1_28: Top-1 Accuracy vs Prediction Horizon", fontsize=13, fontweight="bold")
ax.set_xticks(steps)
ax.set_ylim(70, 90)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
fig.tight_layout()
savefig(fig, os.path.join(S1_OUT, "horizon_accuracy.png"))

# ── 3. Confidence Gating ────────────────────────────────────────────────────
print("\n[3] Confidence-Gated Switching")
CONF_DIR_S1 = os.path.join(BASE, "results_hybrid", "confidence", "o1_28")

conf_frames = {}
for m in ["transformer", "lstm", "gru"]:
    fp = os.path.join(CONF_DIR_S1, f"confidence_o1_28_{m}.csv")
    conf_frames[m] = pd.read_csv(fp)

# Build combined CSV with best model highlighted (use LSTM as "best" — highest top1)
conf_out_rows = []
for m in ["transformer", "lstm", "gru"]:
    df = conf_frames[m].copy()
    df.insert(0, "model", MODEL_LABELS[m])
    conf_out_rows.append(df)
conf_out = pd.concat(conf_out_rows, ignore_index=True)
conf_out.columns = ["Model", "Threshold", "Accepted %",
                     "Fallback %", "Proactive Accuracy %", "Overall Accuracy %"]
savecsv(conf_out, os.path.join(S1_OUT, "confidence_results.csv"))

# Chart A: Overall accuracy vs threshold
fig, ax = plt.subplots(figsize=(10, 5))
for m in ["transformer", "lstm", "gru"]:
    df = conf_frames[m]
    ax.plot(df["threshold"], df["overall_accuracy"], marker="o", linewidth=2,
            color=PAL[m], label=MODEL_LABELS[m], markersize=6)
ax.set_xlabel("Confidence Threshold (τ)", fontsize=11)
ax.set_ylabel("Overall Accuracy (%)", fontsize=11)
ax.set_title("Scenario 1 — O1_28: Confidence Gating — Overall Accuracy vs Threshold",
             fontsize=12, fontweight="bold")
ax.set_xticks(conf_frames["transformer"]["threshold"])
ax.set_xticklabels([f"{v:.2f}" for v in conf_frames["transformer"]["threshold"]], rotation=45)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
ax.annotate("Higher threshold → more fallbacks,\nbut higher proactive accuracy",
            xy=(0.72, 91), fontsize=9, color="#555555",
            bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="#aaa"))
fig.tight_layout()
savefig(fig, os.path.join(S1_OUT, "confidence_accuracy.png"))

# Chart B: Accepted% vs Fallback% trade-off
fig, ax = plt.subplots(figsize=(10, 5))
for m in ["transformer", "lstm", "gru"]:
    df = conf_frames[m]
    ax.plot(df["threshold"], df["accepted_percentage"], marker="o", linewidth=2,
            color=PAL[m], linestyle="-", label=f"{MODEL_LABELS[m]} — Accepted", markersize=5)
    ax.plot(df["threshold"], df["fallback_percentage"], marker="s", linewidth=2,
            color=PAL[m], linestyle="--", label=f"{MODEL_LABELS[m]} — Fallback", markersize=5,
            alpha=0.6)
ax.set_xlabel("Confidence Threshold (τ)", fontsize=11)
ax.set_ylabel("Percentage of Samples (%)", fontsize=11)
ax.set_title("Scenario 1 — O1_28: Accepted vs Fallback Rate vs Threshold",
             fontsize=12, fontweight="bold")
ax.set_xticks(conf_frames["transformer"]["threshold"])
ax.set_xticklabels([f"{v:.2f}" for v in conf_frames["transformer"]["threshold"]], rotation=45)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.3)
fig.tight_layout()
savefig(fig, os.path.join(S1_OUT, "confidence_fallback.png"))

# ── 4. Top-K / Hybrid Beam Search ─────────────────────────────────────────
print("\n[4] Top-K / Hybrid Beam Search")
TOPK_DIR_S1 = os.path.join(BASE, "results_hybrid", "topk", "o1_28")

topk_frames = {}
for m in ["transformer", "lstm", "gru"]:
    fp = os.path.join(TOPK_DIR_S1, f"topk_comparison_o1_28_{m}.csv")
    topk_frames[m] = pd.read_csv(fp)

# For the combined result table, use the "best" model (LSTM — highest overall top1)
# BUT produce a table showing all 3 models side-by-side for the same 4 strategies
topk_rows = []
for m in ["transformer", "lstm", "gru"]:
    df = topk_frames[m].copy()
    df.insert(0, "Model", MODEL_LABELS[m])
    topk_rows.append(df)
topk_out = pd.concat(topk_rows, ignore_index=True)
topk_out.columns = ["Model", "Strategy", "Top-1 Accuracy (%)", "Spectral Efficiency (b/s/Hz)",
                     "Avg Beams Searched", "Search Reduction (%)"]
topk_out["Strategy"] = topk_out["Strategy"].map(STRATEGY_LABELS).str.replace("\n", " ")
savecsv(topk_out, os.path.join(S1_OUT, "topk_results.csv"))

# For charts: use all 3 models grouped by strategy
strategies = STRATEGY_ORDER
x  = np.arange(len(strategies))
bw = 0.22

# Chart A: Top-1 Accuracy
fig, ax = plt.subplots(figsize=(12, 6))
for i, m in enumerate(["transformer", "lstm", "gru"]):
    df = topk_frames[m].set_index("strategy")
    vals = [df.loc[s, "top1_accuracy"] for s in strategies]
    bars = ax.bar(x + (i - 1) * bw, vals, width=bw, color=PAL[m],
                  label=MODEL_LABELS[m], alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.5, f"{v:.1f}",
                ha="center", va="bottom", fontsize=8, rotation=0)
ax.set_xticks(x)
ax.set_xticklabels([STRATEGY_LABELS[s].replace("\n", " ") for s in strategies], fontsize=10)
ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11)
ax.set_title("Scenario 1 — O1_28: Top-K Strategy — Top-1 Accuracy", fontsize=13, fontweight="bold")
ax.set_ylim(0, 115)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
savefig(fig, os.path.join(S1_OUT, "topk_accuracy.png"))

# Chart B: Spectral Efficiency
fig, ax = plt.subplots(figsize=(12, 6))
for i, m in enumerate(["transformer", "lstm", "gru"]):
    df = topk_frames[m].set_index("strategy")
    vals = [df.loc[s, "spectral_eff"] for s in strategies]
    bars = ax.bar(x + (i - 1) * bw, vals, width=bw, color=PAL[m],
                  label=MODEL_LABELS[m], alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.003, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([STRATEGY_LABELS[s].replace("\n", " ") for s in strategies], fontsize=10)
ax.set_ylabel("Spectral Efficiency (b/s/Hz)", fontsize=11)
ax.set_title("Scenario 1 — O1_28: Top-K Strategy — Spectral Efficiency", fontsize=13, fontweight="bold")
ax.set_ylim(0, max(topk_frames["transformer"]["spectral_eff"].max(),
                    topk_frames["lstm"]["spectral_eff"].max(),
                    topk_frames["gru"]["spectral_eff"].max()) * 1.2)
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
savefig(fig, os.path.join(S1_OUT, "topk_spectral_efficiency.png"))

# Chart C: Avg Beams Searched + Search Reduction
fig, ax1 = plt.subplots(figsize=(12, 6))
ax2 = ax1.twinx()
for i, m in enumerate(["transformer", "lstm", "gru"]):
    df = topk_frames[m].set_index("strategy")
    beams = [df.loc[s, "avg_beams_searched"] for s in strategies]
    ax1.bar(x + (i - 1) * bw, beams, width=bw, color=PAL[m],
            label=MODEL_LABELS[m], alpha=0.85, edgecolor="white")
# search reduction — use LSTM as representative line
df_lstm = topk_frames["lstm"].set_index("strategy")
reductions = [df_lstm.loc[s, "search_reduction"] for s in strategies]
ax2.plot(x, reductions, color="#F59E0B", marker="D", linewidth=2.5,
         markersize=8, label="Search Reduction % (LSTM)", zorder=5)
for xi, r in zip(x, reductions):
    ax2.text(xi, r + 1.2, f"{r:.1f}%", ha="center", va="bottom",
             fontsize=9, color="#B45309", fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels([STRATEGY_LABELS[s].replace("\n", " ") for s in strategies], fontsize=10)
ax1.set_ylabel("Avg Beams Searched", fontsize=11)
ax2.set_ylabel("Search Reduction (%)", fontsize=11, color="#B45309")
ax2.tick_params(axis="y", labelcolor="#B45309")
ax1.set_title("Scenario 1 — O1_28: Top-K Strategy — Beam Search Cost", fontsize=13, fontweight="bold")
ax1.set_ylim(0, 45)
ax2.set_ylim(-5, 115)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc="upper left")
ax1.grid(axis="y", alpha=0.3)
fig.tight_layout()
savefig(fig, os.path.join(S1_OUT, "topk_search_cost.png"))

# ── 5. Robustness (not run) ─────────────────────────────────────────────────
print("\n[5] Robustness — NOT RUN (no data files found)")

# ═══════════════════════════════════════════════════════════════════════════
# SCENARIO 2 — CITY_9 SAN FRANCISCO
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SCENARIO 2 — CITY_9 SAN FRANCISCO")
print("="*60)

# ── 1. Model Comparison ─────────────────────────────────────────────────────
print("\n[1] Model Comparison")
city_raw = pd.read_csv(os.path.join(BASE, "results_city9", "comparison_city9.csv"))

s2_comp = city_raw[city_raw["model_name"].isin(["transformer", "lstm", "gru"])].copy()
s2_comp = s2_comp.rename(columns={
    "model_name":              "Model",
    "top1_acc":                "Top-1 Accuracy",
    "top3_acc":                "Top-3 Accuracy",
    "avg_spectral_efficiency": "Avg Spectral Efficiency (b/s/Hz)",
})
s2_comp["Model"] = s2_comp["Model"].map(MODEL_LABELS)
for col in ["Top-1 Accuracy", "Top-3 Accuracy"]:
    s2_comp[col] = (s2_comp[col] * 100).round(2)
s2_comp["Avg Spectral Efficiency (b/s/Hz)"] = \
    s2_comp["Avg Spectral Efficiency (b/s/Hz)"].round(4)
savecsv(s2_comp[["Model", "Top-1 Accuracy", "Top-3 Accuracy",
                  "Avg Spectral Efficiency (b/s/Hz)"]],
        os.path.join(S2_OUT, "model_comparison.csv"))

# chart
models = ["transformer", "lstm", "gru"]
x3 = np.arange(len(models))   # length-3 x axis for model bars
top1_c = [float(city_raw.loc[city_raw.model_name == m, "top1_acc"].values[0]) * 100 for m in models]
top3_c = [float(city_raw.loc[city_raw.model_name == m, "top3_acc"].values[0]) * 100 for m in models]
se_c   = [float(city_raw.loc[city_raw.model_name == m, "avg_spectral_efficiency"].values[0]) for m in models]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Scenario 2 — City_9 San Francisco: Model Comparison",
             fontsize=14, fontweight="bold")

ax = axes[0]
b1 = ax.bar(x3 - w/2, top1_c, width=w, color=[PAL[m] for m in models],
            label="Top-1", alpha=0.85, edgecolor="white")
b2 = ax.bar(x3 + w/2, top3_c, width=w, color=[PAL[m] for m in models],
            label="Top-3", alpha=0.45, edgecolor="white", hatch="//")
ax.set_xticks(x3)
ax.set_xticklabels([MODEL_LABELS[m] for m in models], fontsize=11)
ax.set_ylabel("Accuracy (%)", fontsize=11)
ax.set_title("Top-1 and Top-3 Accuracy", fontsize=12)
ax.set_ylim(0, 105)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
for bar, v in zip(b1, top1_c):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.6, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=9, fontweight="bold")
for bar, v in zip(b2, top3_c):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.6, f"{v:.1f}%",
            ha="center", va="bottom", fontsize=9)
handles2 = [mpatches.Patch(color=PAL[m], label=MODEL_LABELS[m]) for m in models]
handles2 += [mpatches.Patch(facecolor="grey", alpha=0.85, label="Top-1"),
             mpatches.Patch(facecolor="grey", alpha=0.45, hatch="//", label="Top-3")]
ax.legend(handles=handles2, fontsize=9, ncol=2)
ax.grid(axis="y", alpha=0.3)

ax2 = axes[1]
bars = ax2.bar([MODEL_LABELS[m] for m in models], se_c,
               color=[PAL[m] for m in models], alpha=0.85, edgecolor="white")
ax2.set_ylabel("Spectral Efficiency (b/s/Hz)", fontsize=11)
ax2.set_title("Average Spectral Efficiency", fontsize=12)
ax2.set_ylim(0, max(se_c) * 1.2)
for bar, v in zip(bars, se_c):
    ax2.text(bar.get_x() + bar.get_width()/2, v + 0.003, f"{v:.4f}",
             ha="center", va="bottom", fontsize=10, fontweight="bold")
ax2.grid(axis="y", alpha=0.3)
fig.tight_layout()
savefig(fig, os.path.join(S2_OUT, "model_comparison.png"))

# ── 2. Horizon (not available for city9) ────────────────────────────────────
print("\n[2] Horizon — NOT AVAILABLE for City_9 (no horizon_accuracy file found)")

# ── 3. Confidence Gating ────────────────────────────────────────────────────
print("\n[3] Confidence-Gated Switching")
CONF_DIR_S2 = os.path.join(BASE, "results_hybrid", "confidence", "city9")

conf_frames2 = {}
for m in ["transformer", "lstm", "gru"]:
    fp = os.path.join(CONF_DIR_S2, f"confidence_city9_{m}.csv")
    conf_frames2[m] = pd.read_csv(fp)

conf_out2_rows = []
for m in ["transformer", "lstm", "gru"]:
    df = conf_frames2[m].copy()
    df.insert(0, "model", MODEL_LABELS[m])
    conf_out2_rows.append(df)
conf_out2 = pd.concat(conf_out2_rows, ignore_index=True)
conf_out2.columns = ["Model", "Threshold", "Accepted %",
                      "Fallback %", "Proactive Accuracy %", "Overall Accuracy %"]
savecsv(conf_out2, os.path.join(S2_OUT, "confidence_results.csv"))

fig, ax = plt.subplots(figsize=(10, 5))
for m in ["transformer", "lstm", "gru"]:
    df = conf_frames2[m]
    ax.plot(df["threshold"], df["overall_accuracy"], marker="o", linewidth=2,
            color=PAL[m], label=MODEL_LABELS[m], markersize=6)
ax.set_xlabel("Confidence Threshold (τ)", fontsize=11)
ax.set_ylabel("Overall Accuracy (%)", fontsize=11)
ax.set_title("Scenario 2 — City_9 SF: Confidence Gating — Overall Accuracy vs Threshold",
             fontsize=12, fontweight="bold")
ax.set_xticks(conf_frames2["transformer"]["threshold"])
ax.set_xticklabels([f"{v:.2f}" for v in conf_frames2["transformer"]["threshold"]], rotation=45)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
fig.tight_layout()
savefig(fig, os.path.join(S2_OUT, "confidence_accuracy.png"))

fig, ax = plt.subplots(figsize=(10, 5))
for m in ["transformer", "lstm", "gru"]:
    df = conf_frames2[m]
    ax.plot(df["threshold"], df["accepted_percentage"], marker="o", linewidth=2,
            color=PAL[m], linestyle="-",
            label=f"{MODEL_LABELS[m]} — Accepted", markersize=5)
    ax.plot(df["threshold"], df["fallback_percentage"], marker="s", linewidth=2,
            color=PAL[m], linestyle="--",
            label=f"{MODEL_LABELS[m]} — Fallback", markersize=5, alpha=0.6)
ax.set_xlabel("Confidence Threshold (τ)", fontsize=11)
ax.set_ylabel("Percentage of Samples (%)", fontsize=11)
ax.set_title("Scenario 2 — City_9 SF: Accepted vs Fallback Rate vs Threshold",
             fontsize=12, fontweight="bold")
ax.set_xticks(conf_frames2["transformer"]["threshold"])
ax.set_xticklabels([f"{v:.2f}" for v in conf_frames2["transformer"]["threshold"]], rotation=45)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax.legend(fontsize=8, ncol=2)
ax.grid(alpha=0.3)
fig.tight_layout()
savefig(fig, os.path.join(S2_OUT, "confidence_fallback.png"))

# ── 4. Top-K ────────────────────────────────────────────────────────────────
print("\n[4] Top-K / Hybrid Beam Search")
TOPK_DIR_S2 = os.path.join(BASE, "results_hybrid", "topk", "city9")

topk_frames2 = {}
for m in ["transformer", "lstm", "gru"]:
    fp = os.path.join(TOPK_DIR_S2, f"topk_comparison_city9_{m}.csv")
    topk_frames2[m] = pd.read_csv(fp)

topk_rows2 = []
for m in ["transformer", "lstm", "gru"]:
    df = topk_frames2[m].copy()
    df.insert(0, "Model", MODEL_LABELS[m])
    topk_rows2.append(df)
topk_out2 = pd.concat(topk_rows2, ignore_index=True)
topk_out2.columns = ["Model", "Strategy", "Top-1 Accuracy (%)", "Spectral Efficiency (b/s/Hz)",
                      "Avg Beams Searched", "Search Reduction (%)"]
topk_out2["Strategy"] = topk_out2["Strategy"].map(STRATEGY_LABELS).str.replace("\n", " ")
savecsv(topk_out2, os.path.join(S2_OUT, "topk_results.csv"))

# Chart A: Top-1
fig, ax = plt.subplots(figsize=(12, 6))
for i, m in enumerate(["transformer", "lstm", "gru"]):
    df = topk_frames2[m].set_index("strategy")
    vals = [df.loc[s, "top1_accuracy"] for s in strategies]
    bars = ax.bar(x + (i - 1) * bw, vals, width=bw, color=PAL[m],
                  label=MODEL_LABELS[m], alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.5, f"{v:.1f}",
                ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([STRATEGY_LABELS[s].replace("\n", " ") for s in strategies], fontsize=10)
ax.set_ylabel("Top-1 Accuracy (%)", fontsize=11)
ax.set_title("Scenario 2 — City_9 SF: Top-K Strategy — Top-1 Accuracy",
             fontsize=13, fontweight="bold")
ax.set_ylim(0, 115)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
savefig(fig, os.path.join(S2_OUT, "topk_accuracy.png"))

# Chart B: Spectral Efficiency
fig, ax = plt.subplots(figsize=(12, 6))
for i, m in enumerate(["transformer", "lstm", "gru"]):
    df = topk_frames2[m].set_index("strategy")
    vals = [df.loc[s, "spectral_eff"] for s in strategies]
    bars = ax.bar(x + (i - 1) * bw, vals, width=bw, color=PAL[m],
                  label=MODEL_LABELS[m], alpha=0.85, edgecolor="white")
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.003, f"{v:.3f}",
                ha="center", va="bottom", fontsize=8)
ax.set_xticks(x)
ax.set_xticklabels([STRATEGY_LABELS[s].replace("\n", " ") for s in strategies], fontsize=10)
ax.set_ylabel("Spectral Efficiency (b/s/Hz)", fontsize=11)
ax.set_title("Scenario 2 — City_9 SF: Top-K Strategy — Spectral Efficiency",
             fontsize=13, fontweight="bold")
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
savefig(fig, os.path.join(S2_OUT, "topk_spectral_efficiency.png"))

# Chart C: Search Cost
fig, ax1 = plt.subplots(figsize=(12, 6))
ax2 = ax1.twinx()
for i, m in enumerate(["transformer", "lstm", "gru"]):
    df = topk_frames2[m].set_index("strategy")
    beams = [df.loc[s, "avg_beams_searched"] for s in strategies]
    ax1.bar(x + (i - 1) * bw, beams, width=bw, color=PAL[m],
            label=MODEL_LABELS[m], alpha=0.85, edgecolor="white")
df_lstm2 = topk_frames2["lstm"].set_index("strategy")
reductions2 = [df_lstm2.loc[s, "search_reduction"] for s in strategies]
ax2.plot(x, reductions2, color="#F59E0B", marker="D", linewidth=2.5,
         markersize=8, label="Search Reduction % (LSTM)", zorder=5)
for xi, r in zip(x, reductions2):
    ax2.text(xi, r + 1.2, f"{r:.1f}%", ha="center", va="bottom",
             fontsize=9, color="#B45309", fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels([STRATEGY_LABELS[s].replace("\n", " ") for s in strategies], fontsize=10)
ax1.set_ylabel("Avg Beams Searched", fontsize=11)
ax2.set_ylabel("Search Reduction (%)", fontsize=11, color="#B45309")
ax2.tick_params(axis="y", labelcolor="#B45309")
ax1.set_title("Scenario 2 — City_9 SF: Top-K Strategy — Beam Search Cost",
              fontsize=13, fontweight="bold")
ax1.set_ylim(0, 45)
ax2.set_ylim(-5, 115)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=10, loc="upper left")
ax1.grid(axis="y", alpha=0.3)
fig.tight_layout()
savefig(fig, os.path.join(S2_OUT, "topk_search_cost.png"))

print("\n[5] Robustness — NOT AVAILABLE for City_9 (no data files found)")

# ═══════════════════════════════════════════════════════════════════════════
# SCENARIO 3 — O1_28 + O1_3p5  (appendix only)
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SCENARIO 3 — O1_28 + O1_3p5 (Appendix)")
print("="*60)

s3_raw = pd.read_csv(os.path.join(BASE, "results3", "comparison.csv"))
s3_out = s3_raw[s3_raw["model_name"].isin(["transformer", "lstm", "gru"])].copy()
s3_out = s3_out.rename(columns={
    "model_name":              "Model",
    "top1_acc":                "Top-1 Accuracy",
    "top3_acc":                "Top-3 Accuracy",
    "avg_spectral_efficiency": "Avg Spectral Efficiency (b/s/Hz)",
    "avg_epoch_time_sec":      "Avg Epoch Time (s)",
    "best_val_loss":           "Best Val Loss",
})
s3_out["Model"] = s3_out["Model"].map(MODEL_LABELS)
for col in ["Top-1 Accuracy", "Top-3 Accuracy"]:
    s3_out[col] = (s3_out[col] * 100).round(2)
s3_out["Avg Spectral Efficiency (b/s/Hz)"] = \
    s3_out["Avg Spectral Efficiency (b/s/Hz)"].round(4)
s3_out["Avg Epoch Time (s)"] = s3_out["Avg Epoch Time (s)"].round(1)
s3_out["Best Val Loss"] = s3_out["Best Val Loss"].round(4)

savecsv(s3_out[["Model", "Top-1 Accuracy", "Top-3 Accuracy",
                 "Avg Spectral Efficiency (b/s/Hz)", "Avg Epoch Time (s)", "Best Val Loss"]],
        os.path.join(S3_OUT, "summary.csv"))

print("\nAll files generated successfully.")
print("\n" + "="*60)
print("DONE")
print("="*60)
