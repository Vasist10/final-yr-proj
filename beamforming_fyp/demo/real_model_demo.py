# HOW TO RUN:
# 1. pip install flask flask-cors
# 2. cd D:\vid-to-audio
# 3. python beamforming_fyp/demo/real_model_demo.py
# 4. Open http://localhost:5000 in browser
# 5. Select a trajectory and press Play

"""
demo/real_model_demo.py

Flask backend that runs REAL model inference using trained checkpoints
from checkpoints_city9/ and serves predictions to a browser frontend.

Endpoints:
  GET /                       → serve real_model_frontend.html
  GET /api/trajectories       → list 10 diverse test trajectories
  GET /api/trajectory/<id>    → full trajectory with all model predictions
  GET /api/codebook           → beam center angles for visualization
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup — must come before any project imports
# ---------------------------------------------------------------------------
_HERE    = Path(__file__).resolve().parent   # demo/
_PROJECT = _HERE.parent                      # beamforming_fyp/
_WS      = _PROJECT.parent                  # D:/vid-to-audio/

for p in [str(_PROJECT), str(_WS)]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# ---------------------------------------------------------------------------
# Check Flask
# ---------------------------------------------------------------------------
try:
    from flask import Flask, jsonify, send_file, abort
    from flask_cors import CORS
except ImportError:
    print("\nFlask is not installed.")
    print("Run:  pip install flask flask-cors")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
import numpy as np
import torch

from data.dataset_gen import TrajectoryDataset
from models.transformer_model import TrajectoryTransformer
from models.lstm_model import TrajectoryLSTM
from models.gru_model import TrajectoryGRU
from utils.codebook import geometric_beam_index, generate_dft_codebook

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
CKPT_DIR   = _PROJECT / "checkpoints_city9"
CACHE_DIR  = _PROJECT / "data" / "cache_city9"
FRONTEND   = _HERE / "real_model_frontend.html"
NUM_BEAMS  = 32
T_IN       = 10   # input window length
N_OUT      = 5    # prediction horizon

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def find_pkl(folder: Path) -> Path:
    pkls = list(folder.glob("*.pkl"))
    if not pkls:
        raise FileNotFoundError(
            f"No cache found in {folder}.\n"
            f"Run: python beamforming_fyp/main_city9.py  to build it."
        )
    return pkls[0]


def load_cache() -> dict:
    pkl = find_pkl(CACHE_DIR)
    print(f"  Loading cache: {pkl.name}")
    with open(pkl, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(name: str, cfg: dict) -> torch.nn.Module | None:
    ckpt_path = CKPT_DIR / f"{name}_best.pt"
    if not ckpt_path.exists():
        print(f"  WARNING: {ckpt_path} not found — {name} will be skipped.")
        return None
    try:
        state = torch.load(str(ckpt_path), map_location=device, weights_only=False)
        saved_cfg = state["config"]
        common = {"horizon": saved_cfg["N"], "num_beams": saved_cfg["num_beams"]}
        if name == "transformer":
            m = TrajectoryTransformer(
                d_model=saved_cfg["d_model"], nhead=saved_cfg["nhead"],
                num_layers=saved_cfg["num_layers"],
                dim_feedforward=saved_cfg["dim_feedforward"],
                dropout=saved_cfg.get("dropout", 0.1), **common,
            )
        elif name == "lstm":
            m = TrajectoryLSTM(hidden_size=saved_cfg["hidden_size"], **common)
        else:
            m = TrajectoryGRU(hidden_size=saved_cfg["hidden_size"], **common)
        m.load_state_dict(state["model_state_dict"])
        m.to(device).eval()
        print(f"  Loaded {name} from {ckpt_path.name}")
        return m
    except Exception as e:
        print(f"  ERROR loading {name}: {e}")
        return None


# ---------------------------------------------------------------------------
# Trajectory selection
# ---------------------------------------------------------------------------

def select_diverse_trajectories(
    test_ds: TrajectoryDataset,
    models: dict,
    bs_xy: np.ndarray,
    n_scan: int = 400,
) -> list[int]:
    """
    Scan test set and pick 10 diverse trajectories:
      3 × Transformer correct + Reactive fails
      3 × All models correct
      2 × Beam switches mid-trajectory (|beam_diff| > 5)
      2 × Random
    """
    scan = min(n_scan, len(test_ds))
    results = []

    for i in range(scan):
        sample = test_ds[i]
        inp    = sample["input"]
        true   = sample["target_beam"].numpy()
        cur_xy = inp[-1, :2].numpy()

        # Reactive prediction
        re_pred = int(geometric_beam_index(cur_xy[None], bs_xy, NUM_BEAMS)[0])
        re_ok   = float(np.mean(re_pred == true))

        # ML predictions
        ml_ok = {}
        inp_t = inp.unsqueeze(0).to(device)
        for mname, model in models.items():
            if model is None:
                ml_ok[mname] = 0.0
                continue
            try:
                with torch.no_grad():
                    if device.type == "cuda":
                        with torch.autocast(device_type="cuda"):
                            _, logits = model(inp_t)
                    else:
                        _, logits = model(inp_t)
                pred = logits[0].argmax(-1).cpu().numpy()
                ml_ok[mname] = float(np.mean(pred == true))
            except Exception:
                ml_ok[mname] = 0.0

        switches = int(np.sum(np.abs(np.diff(true)) > 5))

        results.append({
            "idx": i,
            "tf_ok":   ml_ok.get("transformer", 0),
            "ls_ok":   ml_ok.get("lstm", 0),
            "gr_ok":   ml_ok.get("gru", 0),
            "re_ok":   re_ok,
            "switches": switches,
        })

    selected = []

    # 3 × TF correct, reactive wrong
    for r in results:
        if len([x for x in selected if x["cat"] == "tf_wins"]) >= 3:
            break
        if r["tf_ok"] > 0.7 and r["re_ok"] < 0.3:
            selected.append({**r, "cat": "tf_wins"})

    # 3 × all correct
    for r in results:
        if len([x for x in selected if x["cat"] == "all_correct"]) >= 3:
            break
        if r["idx"] not in [s["idx"] for s in selected]:
            if r["tf_ok"] > 0.7 and r["ls_ok"] > 0.7 and r["gr_ok"] > 0.7:
                selected.append({**r, "cat": "all_correct"})

    # 2 × beam switches
    beam_switch = sorted(
        [r for r in results if r["idx"] not in [s["idx"] for s in selected]],
        key=lambda x: x["switches"], reverse=True,
    )
    for r in beam_switch[:2]:
        selected.append({**r, "cat": "beam_switch"})

    # Fill up to 10 with randoms
    used = {s["idx"] for s in selected}
    for r in results:
        if len(selected) >= 10:
            break
        if r["idx"] not in used:
            selected.append({**r, "cat": "random"})
            used.add(r["idx"])

    return [s["idx"] for s in selected[:10]]


# ---------------------------------------------------------------------------
# Inference: slide window over full trajectory
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_inference_on_trajectory(
    full_inputs: np.ndarray,   # (L, 4)  full sequence of (x, y, vx, vy)
    full_beams:  np.ndarray,   # (L,)    ground truth beam per step
    models:      dict,
    bs_xy:       np.ndarray,
) -> dict:
    """
    Slide a T=10 window over the full trajectory.
    For each position t, run model forward and take prediction at step N=5
    as the predicted beam for time t.
    For first T steps, pad with the first position.
    """
    L = len(full_inputs)
    predictions = {name: [] for name in models}
    predictions["reactive"] = []

    for t in range(L):
        # Build input window: pad left with first position if needed
        if t < T_IN:
            pad    = np.tile(full_inputs[0:1], (T_IN - t, 1))
            window = np.concatenate([pad, full_inputs[:t + 1]], axis=0)[-T_IN:]
        else:
            window = full_inputs[t - T_IN + 1: t + 1]

        inp_t = torch.from_numpy(window.astype(np.float32)).unsqueeze(0).to(device)
        cur_xy = window[-1, :2]

        # Reactive
        re_beam = int(geometric_beam_index(cur_xy[None], bs_xy, NUM_BEAMS)[0])
        predictions["reactive"].append(re_beam)

        # ML models
        for mname, model in models.items():
            if model is None:
                # fallback: reactive
                predictions[mname].append(re_beam)
                continue
            try:
                if device.type == "cuda":
                    with torch.autocast(device_type="cuda"):
                        _, logits = model(inp_t)
                else:
                    _, logits = model(inp_t)
                # Take prediction at step N-1 (index 4, the furthest horizon)
                pred = int(logits[0, N_OUT - 1].argmax(-1).cpu())
                predictions[mname].append(pred)
            except Exception:
                predictions[mname].append(re_beam)

    # Accuracy per model
    accuracy = {}
    for mname, preds in predictions.items():
        correct = sum(1 for p, g in zip(preds, full_beams) if p == g)
        accuracy[mname] = round(correct / max(len(preds), 1), 4)

    return {"predictions": predictions, "accuracy": accuracy}


# ---------------------------------------------------------------------------
# App globals (populated at startup)
# ---------------------------------------------------------------------------

app = Flask(__name__)
CORS(app)

_cache         = None
_test_ds       = None
_models        = {}
_bs_xy         = None
_codebook      = None
_traj_indices  = []
_traj_metadata = []


# ---------------------------------------------------------------------------
# Flask routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    if FRONTEND.exists():
        return send_file(str(FRONTEND))
    # Minimal fallback if frontend HTML missing
    return (
        "<h2 style='font-family:sans-serif;padding:40px'>"
        "real_model_frontend.html not found in demo/ folder.</h2>"
        "<p style='padding:0 40px'>Backend is running. "
        "See /api/trajectories for data.</p>"
    ), 200


@app.route("/api/trajectories")
def api_trajectories():
    out = []
    for meta in _traj_metadata:
        out.append({
            "id":              meta["id"],
            "length":          meta["length"],
            "num_beam_switches": meta["num_beam_switches"],
            "start_pos":       meta["start_pos"],
            "end_pos":         meta["end_pos"],
            "category":        meta["category"],
        })
    return jsonify(out)


@app.route("/api/trajectory/<int:traj_id>")
def api_trajectory(traj_id: int):
    if traj_id < 0 or traj_id >= len(_traj_indices):
        abort(404)

    ds_idx  = _traj_indices[traj_id]
    sample  = _test_ds[ds_idx]

    # Full input sequence: (T_IN, 4)
    full_inputs = sample["input"].numpy()          # normalised (x,y,vx,vy)
    full_beams  = sample["target_beam"].numpy()    # (N_OUT,)

    # For inference we need a longer sequence — use input as context
    result = run_inference_on_trajectory(
        full_inputs, full_beams, _models, _bs_xy
    )

    # Positions: un-normalise approximately using dataset stats from cache
    pos_mean = _cache.get("pos_mean", np.array([0.0, 0.0]))
    pos_std  = _cache.get("pos_std",  np.array([1.0, 1.0]))
    if pos_std is None: pos_std = np.array([1.0, 1.0])
    if pos_mean is None: pos_mean = np.array([0.0, 0.0])

    positions = (full_inputs[:, :2] * pos_std + pos_mean).tolist()

    return jsonify({
        "id":          traj_id,
        "positions":   positions,
        "true_beams":  full_beams.tolist(),
        "predictions": result["predictions"],
        "accuracy":    result["accuracy"],
        "bs_position": _bs_xy.tolist(),
    })


@app.route("/api/codebook")
def api_codebook():
    angles = [(i / NUM_BEAMS) * 360.0 for i in range(NUM_BEAMS)]
    return jsonify({"beam_angles": angles})


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

def startup():
    global _cache, _test_ds, _models, _bs_xy, _codebook
    global _traj_indices, _traj_metadata

    print("\n" + "="*60)
    print("Real Model Demo — city_9_sanfrancisco_3p5")
    print("="*60)
    print(f"Device: {device}")

    # Load cache
    print("\nLoading dataset cache …")
    try:
        _cache   = load_cache()
    except FileNotFoundError as e:
        print(f"\nERROR: {e}"); sys.exit(1)

    _test_ds  = TrajectoryDataset(**_cache["test"])
    _bs_xy    = _cache["bs_xy"]
    _codebook = _cache.get("codebook", generate_dft_codebook(32, NUM_BEAMS))
    print(f"  Test samples: {len(_test_ds)}")

    # Load models
    print("\nLoading checkpoints from checkpoints_city9/ …")
    _models = {
        "transformer": load_model("transformer", {}),
        "lstm":        load_model("lstm",        {}),
        "gru":         load_model("gru",         {}),
    }
    loaded = [k for k, v in _models.items() if v is not None]
    print(f"  Loaded: {', '.join(loaded)}")

    # Select diverse trajectories
    print("\nSelecting 10 diverse test trajectories …")
    _traj_indices = select_diverse_trajectories(
        _test_ds, _models, _bs_xy, n_scan=300
    )
    print(f"  Selected indices: {_traj_indices}")

    # Build metadata
    category_labels = [
        "TF wins", "TF wins", "TF wins",
        "All correct", "All correct", "All correct",
        "Beam switch", "Beam switch",
        "Random", "Random",
    ]
    for i, ds_idx in enumerate(_traj_indices):
        sample = _test_ds[ds_idx]
        beams  = sample["target_beam"].numpy()
        pos    = sample["input"][:, :2].numpy()

        pos_mean = _cache.get("pos_mean", np.array([0.0, 0.0]))
        pos_std  = _cache.get("pos_std",  np.array([1.0, 1.0]))
        if pos_std is None:  pos_std  = np.array([1.0, 1.0])
        if pos_mean is None: pos_mean = np.array([0.0, 0.0])

        start = (pos[0]  * pos_std + pos_mean).tolist()
        end   = (pos[-1] * pos_std + pos_mean).tolist()

        _traj_metadata.append({
            "id":               i,
            "ds_idx":           ds_idx,
            "length":           len(beams),
            "num_beam_switches": int(np.sum(np.abs(np.diff(beams)) > 0)),
            "start_pos":        start,
            "end_pos":          end,
            "category":         category_labels[i] if i < len(category_labels) else "random",
        })

    print("\n" + "="*60)
    print("Real model demo running at http://localhost:5000")
    print(f"Loaded: {', '.join(loaded)}")
    print(f"Dataset: city_9_sanfrancisco_3p5 | Test trajectories: {len(_traj_indices)}")
    print("Open http://localhost:5000 in your browser")
    print("="*60 + "\n")


if __name__ == "__main__":
    startup()
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
