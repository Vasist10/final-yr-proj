"""
demo/beam_demo.py

Animated beam tracking demo for city_9_sanfrancisco_3p5.

Shows Transformer, LSTM and Reactive beamforming side-by-side on a
top-down 2D map with beam cone overlays, a real-time beam index plot,
an accuracy scoreboard, and a text info box.

Run from D:\\vid-to-audio:
    $env:PYTHONIOENCODING="utf-8"
    python beamforming_fyp/demo/beam_demo.py

Saves:  results_viz/beam_demo.mp4  (or beam_demo.gif if ffmpeg unavailable)
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

_HERE    = Path(__file__).resolve().parent   # demo/
_PROJECT = _HERE.parent                      # beamforming_fyp/
_WS      = _PROJECT.parent

for p in [str(_PROJECT), str(_WS)]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.gridspec import GridSpec

from data.dataset_gen import TrajectoryDataset
from models.transformer_model import TrajectoryTransformer
from models.lstm_model import TrajectoryLSTM
from utils.codebook import geometric_beam_index


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_cache(folder: Path) -> dict:
    pkls = list(folder.glob("*.pkl"))
    if not pkls:
        raise FileNotFoundError(f"No .pkl in {folder}")
    with open(pkls[0], "rb") as f:
        return pickle.load(f)


def load_model(ckpt_path: Path, device: torch.device):
    state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg   = state["config"]
    name  = ckpt_path.stem.replace("_best", "")
    common = {"horizon": cfg["N"], "num_beams": cfg["num_beams"]}
    if name == "transformer":
        m = TrajectoryTransformer(
            d_model=cfg["d_model"], nhead=cfg["nhead"],
            num_layers=cfg["num_layers"], dim_feedforward=cfg["dim_feedforward"],
            dropout=cfg.get("dropout", 0.1), **common,
        )
    else:
        m = TrajectoryLSTM(hidden_size=cfg["hidden_size"], **common)
    m.load_state_dict(state["model_state_dict"])
    m.to(device).eval()
    return m, cfg


def beam_angle_center(beam_idx: int, num_beams: int) -> float:
    """Map beam index to center angle in degrees (0=East, CCW)."""
    return (beam_idx / num_beams) * 360.0


def draw_beam_cone(ax, origin, angle_deg, cone_half_deg, length, color, alpha, zorder=2):
    """Draw a filled wedge representing a beam cone."""
    wedge = mpatches.Wedge(
        center=origin,
        r=length,
        theta1=angle_deg - cone_half_deg,
        theta2=angle_deg + cone_half_deg,
        color=color,
        alpha=alpha,
        zorder=zorder,
    )
    ax.add_patch(wedge)
    return wedge


# ---------------------------------------------------------------------------
# Trajectory selection
# ---------------------------------------------------------------------------

@torch.no_grad()
def select_trajectories(
    test_ds: TrajectoryDataset,
    transformer: torch.nn.Module,
    lstm: torch.nn.Module,
    bs_xy: np.ndarray,
    num_beams: int,
    device: torch.device,
    n_scan: int = 500,
) -> list[int]:
    """
    Find 3 representative trajectories:
      [0] Transformer correct, reactive wrong
      [1] Both ML models correct
      [2] Near a beam switching point
    """
    from torch.utils.data import DataLoader

    indices = list(range(min(n_scan, len(test_ds))))
    loader  = DataLoader(
        torch.utils.data.Subset(test_ds, indices),
        batch_size=1, shuffle=False,
    )

    results = []
    for i, batch in enumerate(loader):
        inp   = batch["input"].to(device)
        true  = batch["target_beam"][0].numpy()        # (N,)
        cur_xy = batch["input"][0, -1, :2].numpy()

        with torch.autocast(device_type=device.type) if device.type == "cuda" \
                else torch.no_grad():
            _, tf_logits = transformer(inp)
            _, ls_logits = lstm(inp)

        tf_pred = tf_logits[0].argmax(-1).cpu().numpy()  # (N,)
        ls_pred = ls_logits[0].argmax(-1).cpu().numpy()
        re_pred = np.full_like(true,
            geometric_beam_index(cur_xy[None], bs_xy, num_beams)[0])

        tf_ok  = int(np.mean(tf_pred == true) > 0.6)
        ls_ok  = int(np.mean(ls_pred == true) > 0.6)
        re_ok  = int(np.mean(re_pred == true) > 0.6)
        switches = int(np.sum(np.diff(true) != 0))

        results.append({
            "idx": indices[i],
            "tf_ok": tf_ok, "ls_ok": ls_ok, "re_ok": re_ok,
            "switches": switches,
        })

    # Trajectory 0: TF correct, reactive wrong
    t0_candidates = [r for r in results if r["tf_ok"] and not r["re_ok"]]
    t0 = t0_candidates[0]["idx"] if t0_candidates else results[0]["idx"]

    # Trajectory 1: both ML correct
    t1_candidates = [r for r in results if r["tf_ok"] and r["ls_ok"]]
    t1 = t1_candidates[1]["idx"] if len(t1_candidates) > 1 else results[1]["idx"]

    # Trajectory 2: beam switching point
    t2_candidates = sorted(results, key=lambda r: r["switches"], reverse=True)
    t2 = t2_candidates[0]["idx"]

    selected = list(dict.fromkeys([t0, t1, t2]))  # deduplicate, preserve order
    while len(selected) < 3:
        for r in results:
            if r["idx"] not in selected:
                selected.append(r["idx"])
                break
    return selected[:3]


# ---------------------------------------------------------------------------
# Animation
# ---------------------------------------------------------------------------

def build_animation(
    test_ds:     TrajectoryDataset,
    transformer: torch.nn.Module,
    lstm:        torch.nn.Module,
    train_positions: np.ndarray,
    bs_xy:       np.ndarray,
    codebook:    np.ndarray,
    traj_indices: list[int],
    device:      torch.device,
    num_beams:   int = 32,
) -> FuncAnimation:

    T_in       = test_ds[0]["input"].shape[0]       # 10
    N_out      = test_ds[0]["target_beam"].shape[0]  # 5
    cone_half  = (360.0 / num_beams) / 2            # 5.625 degrees

    # Pre-compute predictions for all selected trajectories
    all_preds = []
    for idx in traj_indices:
        sample    = test_ds[idx]
        inp       = sample["input"].unsqueeze(0).to(device)
        true_beam = sample["target_beam"].numpy()
        cur_xy    = sample["input"][-1, :2].numpy()

        with torch.no_grad():
            if device.type == "cuda":
                with torch.autocast(device_type="cuda"):
                    _, tf_l = transformer(inp)
                    _, ls_l = lstm(inp)
            else:
                _, tf_l = transformer(inp)
                _, ls_l = lstm(inp)

        tf_pred = tf_l[0].argmax(-1).cpu().numpy()
        ls_pred = ls_l[0].argmax(-1).cpu().numpy()
        re_pred = np.full(N_out,
            geometric_beam_index(cur_xy[None], bs_xy, num_beams)[0])

        past_xy = sample["input"][:, :2].numpy()
        fut_xy  = sample["target_pos"].numpy()

        all_preds.append({
            "past_xy":  past_xy,
            "fut_xy":   fut_xy,
            "cur_xy":   cur_xy,
            "true":     true_beam,
            "tf_pred":  tf_pred,
            "ls_pred":  ls_pred,
            "re_pred":  re_pred,
        })

    # ---- Fix 1: auto-fit map to trajectory bounds with 20% padding ----
    all_traj_xy = np.concatenate(
        [p["past_xy"] for p in all_preds] +
        [p["fut_xy"]  for p in all_preds],
        axis=0,
    )
    x_min, x_max = all_traj_xy[:, 0].min(), all_traj_xy[:, 0].max()
    y_min, y_max = all_traj_xy[:, 1].min(), all_traj_xy[:, 1].max()
    x_pad = max((x_max - x_min) * 0.20, 10.0)
    y_pad = max((y_max - y_min) * 0.20, 10.0)
    xlim  = (x_min - x_pad, x_max + x_pad)
    ylim  = (y_min - y_pad, y_max + y_pad)

    # Cone radius = 30% of map width
    map_width  = xlim[1] - xlim[0]
    cone_len   = map_width * 0.30

    # BS position tuple (actual coordinates from dataset)
    bs_pos = (float(bs_xy[0]), float(bs_xy[1]))

    # ---- Figure layout ----
    fig = plt.figure(figsize=(16, 8))
    fig.patch.set_facecolor("#1a1a2e")

    gs      = GridSpec(3, 5, figure=fig, hspace=0.5, wspace=0.35)
    ax_map  = fig.add_subplot(gs[:, :3])
    ax_beam = fig.add_subplot(gs[0, 3:])
    ax_bar  = fig.add_subplot(gs[1, 3:])
    ax_text = fig.add_subplot(gs[2, 3:])

    for ax in [ax_map, ax_beam, ax_bar, ax_text]:
        ax.set_facecolor("#16213e")
        ax.tick_params(colors="white")
        for spine in ax.spines.values():
            spine.set_edgecolor("#444")

    # ---- Fix 3: background users — training positions, alpha=0.05 ----
    ax_map.scatter(
        train_positions[:, 0], train_positions[:, 1],
        s=1, color="gray", alpha=0.05, zorder=0,
    )

    # ---- Fix 2: BS triangle at actual bs_pos ----
    ax_map.scatter(*bs_pos, s=200, marker="^", color="white",
                   zorder=10, label="Base Station")

    ax_map.set_xlabel("X (m)", color="white")
    ax_map.set_ylabel("Y (m)", color="white")
    ax_map.set_title("Top-Down Map", color="white", fontsize=10)
    ax_map.set_xlim(xlim)
    ax_map.set_ylim(ylim)

    # Dynamic map elements (initialised empty)
    past_line,   = ax_map.plot([], [], "w-", alpha=0.4, lw=1.5, zorder=3)
    cur_dot      = ax_map.scatter([], [], s=120, color="white",  zorder=8)
    tf_fut_dots  = ax_map.scatter([], [], s=50,  color="blue",   zorder=7, label="TF future")
    ls_fut_dots  = ax_map.scatter([], [], s=50,  color="orange", zorder=7, label="LSTM future", marker="s")

    ax_map.legend(loc="upper right", fontsize=8,
                  facecolor="#16213e", labelcolor="white")

    # Cone patches (re-drawn each frame)
    cone_patches: list = []

    # ---- Beam index time series ----
    HIST = 20
    beam_hist = {k: np.full(HIST, np.nan) for k in ["true", "tf", "ls", "re"]}

    ax_beam.set_xlim(0, HIST - 1)
    ax_beam.set_ylim(-1, num_beams)
    ax_beam.set_xlabel("Timestep",     color="white", fontsize=8)
    ax_beam.set_ylabel("Beam Index",   color="white", fontsize=8)
    ax_beam.set_title("Beam Index",    color="white", fontsize=9)
    ax_beam.set_yticks([0, 8, 16, 24, 31])

    bline_true, = ax_beam.plot([], [], "g-",  lw=2, label="True")
    bline_tf,   = ax_beam.plot([], [], "b-",  lw=1.5, label="Transformer")
    bline_ls,   = ax_beam.plot([], [], color="orange", lw=1.5, label="LSTM")
    bline_re,   = ax_beam.plot([], [], "r--", lw=1.2, label="Reactive")
    ax_beam.legend(fontsize=7, facecolor="#16213e", labelcolor="white",
                   loc="upper right")

    # ---- Accuracy bar chart ----
    bar_names  = ["Transformer", "LSTM", "Reactive"]
    bar_colors = ["blue", "orange", "red"]
    acc_counts = {"tf": [0, 0], "ls": [0, 0], "re": [0, 0]}  # [correct, total]

    bars = ax_bar.bar(bar_names, [0, 0, 0], color=bar_colors, alpha=0.7)
    ax_bar.set_ylim(0, 100)
    ax_bar.set_ylabel("Accuracy (%)", color="white", fontsize=8)
    ax_bar.set_title("Running Accuracy", color="white", fontsize=9)
    ax_bar.tick_params(axis="x", labelsize=8, colors="white")

    acc_texts = [
        ax_bar.text(i, 5, "0%", ha="center", va="bottom",
                    color="white", fontsize=8)
        for i in range(3)
    ]

    # ---- Info text ----
    ax_text.axis("off")
    info_txt = ax_text.text(
        0.05, 0.95, "", transform=ax_text.transAxes,
        va="top", ha="left", color="white", fontsize=9,
        fontfamily="monospace",
    )

    # ---- Titles ----
    fig.text(0.5, 1.00,
             "Adaptive Beamforming — Proactive ML vs Reactive",
             ha="center", va="top", fontsize=13, color="white", fontweight="bold")
    fig.text(0.5, 0.97,
             "Scenario: city_9_sanfrancisco_3p5  |  BS antennas: 32  |  Codebook: DFT 32 beams",
             ha="center", va="top", fontsize=9, color="#aaaaaa")
    step_counter = fig.text(0.5, 0.94, "", ha="center", fontsize=9, color="#cccccc")

    fig.patch.set_facecolor("#1a1a2e")

    # ---- Build flat frame list: (traj_idx, step_within_traj) ----
    frame_list: list[tuple[int, int]] = []
    for ti in range(len(all_preds)):
        for step in range(N_out):
            frame_list.append((ti, step))

    total_frames = len(frame_list)

    def update(frame_num: int):
        nonlocal cone_patches

        traj_i, step = frame_list[frame_num]
        pdata = all_preds[traj_i]

        true_b = int(pdata["true"][step])
        tf_b   = int(pdata["tf_pred"][step])
        ls_b   = int(pdata["ls_pred"][step])
        re_b   = int(pdata["re_pred"][step])

        # Current position at this future step
        cur_xy = pdata["fut_xy"][step]
        past_xy = pdata["past_xy"]

        # ---- Update map ----
        past_line.set_data(past_xy[:, 0], past_xy[:, 1])
        cur_dot.set_offsets(cur_xy[None])
        tf_fut_dots.set_offsets(pdata["fut_xy"])
        ls_fut_dots.set_offsets(pdata["fut_xy"])

        # Remove old cones
        for p in cone_patches:
            p.remove()
        cone_patches.clear()

        # Fix 2: draw cones from actual BS position, radius = 30% map width
        for beam_idx, color, alpha in [
            (true_b, "green",  0.25),
            (tf_b,   "blue",   0.30),
            (ls_b,   "orange", 0.30),
            (re_b,   "red",    0.20),
        ]:
            center_angle = (beam_idx / num_beams) * 360.0
            wedge = mpatches.Wedge(
                center=bs_pos,
                r=cone_len,
                theta1=center_angle - cone_half,
                theta2=center_angle + cone_half,
                color=color,
                alpha=alpha,
                zorder=2,
            )
            ax_map.add_patch(wedge)
            cone_patches.append(wedge)

        # ---- Beam history ----
        for key in beam_hist:
            beam_hist[key] = np.roll(beam_hist[key], -1)
        beam_hist["true"][-1] = true_b
        beam_hist["tf"][-1]   = tf_b
        beam_hist["ls"][-1]   = ls_b
        beam_hist["re"][-1]   = re_b

        xs = np.arange(HIST)
        bline_true.set_data(xs, beam_hist["true"])
        bline_tf.set_data(xs,   beam_hist["tf"])
        bline_ls.set_data(xs,   beam_hist["ls"])
        bline_re.set_data(xs,   beam_hist["re"])

        # ---- Accuracy bars ----
        acc_counts["tf"][1] += 1; acc_counts["tf"][0] += int(tf_b == true_b)
        acc_counts["ls"][1] += 1; acc_counts["ls"][0] += int(ls_b == true_b)
        acc_counts["re"][1] += 1; acc_counts["re"][0] += int(re_b == true_b)

        for i, key in enumerate(["tf", "ls", "re"]):
            c, t = acc_counts[key]
            pct = 100.0 * c / max(t, 1)
            bars[i].set_height(pct)
            bars[i].set_color("limegreen" if pct >= 50 else "tomato")
            acc_texts[i].set_text(f"{pct:.0f}%")
            acc_texts[i].set_y(pct + 1)

        # ---- Info text ----
        tf_sym = "✓" if tf_b == true_b else "✗"
        ls_sym = "✓" if ls_b == true_b else "✗"
        re_sym = "✓" if re_b == true_b else "✗"
        info_str = (
            f"Step:         {step+1} / {N_out}\n"
            f"True beam:    {true_b:2d}\n"
            f"Transformer:  {tf_b:2d}  {tf_sym}\n"
            f"LSTM:         {ls_b:2d}  {ls_sym}\n"
            f"Reactive:     {re_b:2d}  {re_sym}\n"
        )
        info_txt.set_text(info_str)

        step_counter.set_text(
            f"Step: {frame_num+1} / {total_frames}  |  "
            f"Trajectory: {traj_i+1} / {len(all_preds)}"
        )

        return (past_line, cur_dot, tf_fut_dots, ls_fut_dots,
                bline_true, bline_tf, bline_ls, bline_re,
                *bars, *acc_texts, info_txt, step_counter, *cone_patches)

    anim = FuncAnimation(
        fig, update, frames=total_frames,
        interval=200, blit=False, repeat=False,
    )
    return anim, fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    device      = _device()
    results_viz = _PROJECT / "results_viz"
    results_viz.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")

    # Load data
    print("Loading city_9 cache …")
    data       = load_cache(_PROJECT / "data" / "cache_city9")
    test_ds    = TrajectoryDataset(**data["test"])
    codebook   = data["codebook"]
    bs_xy      = data["bs_xy"]
    num_beams  = codebook.shape[1]

    # Fix 3: background = training set first-step positions only
    train_positions = data["train"]["inputs"][:, 0, :2]   # (N_train, 2)

    # Load models
    print("Loading checkpoints …")
    try:
        transformer, _ = load_model(
            _PROJECT / "checkpoints_city9" / "transformer_best.pt", device
        )
        print("  Transformer loaded")
    except Exception as e:
        print(f"  ERROR loading transformer: {e}"); return

    try:
        lstm, _ = load_model(
            _PROJECT / "checkpoints_city9" / "lstm_best.pt", device
        )
        print("  LSTM loaded")
    except Exception as e:
        print(f"  ERROR loading LSTM: {e}"); return

    # Select representative trajectories
    print("Selecting representative trajectories …")
    traj_indices = select_trajectories(
        test_ds, transformer, lstm, bs_xy, num_beams, device, n_scan=300
    )
    print(f"  Selected indices: {traj_indices}")

    # Build animation
    print("Building animation …")
    anim, fig = build_animation(
        test_ds, transformer, lstm,
        train_positions, bs_xy, codebook,
        traj_indices, device, num_beams,
    )

    # Save
    mp4_path = results_viz / "beam_demo.mp4"
    gif_path = results_viz / "beam_demo.gif"

    try:
        writer = FFMpegWriter(fps=10, metadata={"title": "Beam Demo"}, bitrate=1800)
        anim.save(str(mp4_path), writer=writer)
        print(f"Saved → {mp4_path}")
    except Exception as e:
        print(f"ffmpeg unavailable ({e}), saving as GIF instead …")
        try:
            writer = PillowWriter(fps=5)
            anim.save(str(gif_path), writer=writer)
            print(f"Saved → {gif_path}")
        except Exception as e2:
            print(f"GIF save also failed: {e2}")

    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
