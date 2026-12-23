"""
demo/app.py  —  Beamforming FYP  —  Unified Demo Backend

HOW TO RUN
----------
  cd D:\\vid-to-audio
  pip install flask flask-cors
  python beamforming_fyp/demo/app.py

Then open  http://localhost:5000  in Chrome / Edge.

Endpoints
---------
  GET  /                              → serve the guided demo
  GET  /advanced                      → serve the advanced dashboard
  GET  /api/scenarios                 → list of available scenarios
  GET  /api/scenario/<id>/trajectories → 10 diverse test trajectories
  GET  /api/scenario/<id>/trajectory/<tid> → full data + predictions
  GET  /api/scenario/<id>/sample/<idx> → inference for one held-out sample
  POST /api/scenario/<id>/predict      → inference for a user-drawn path
  GET  /api/scenario/<id>/results     → static experiment results (from CSVs)
  GET  /api/scenario/<id>/confidence  → confidence-gating sweep data
  GET  /api/scenario/<id>/topk        → top-k beam search results
  GET  /api/scenario/<id>/horizon     → horizon accuracy (scenario 1 only)
"""

from __future__ import annotations
import os, sys, pickle, csv
from pathlib import Path

_HERE    = Path(__file__).resolve().parent
_PROJECT = _HERE.parent
_WS      = _PROJECT.parent

for p in [str(_PROJECT), str(_WS)]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

try:
    from flask import Flask, jsonify, send_file, abort
    from flask_cors import CORS
except ImportError:
    print("\nFlask not installed. Run:  pip install flask flask-cors"); sys.exit(1)

import numpy as np
import torch

from data.dataset_gen import TrajectoryDataset
from models.transformer_model import TrajectoryTransformer
from models.lstm_model         import TrajectoryLSTM
from models.gru_model          import TrajectoryGRU
from utils.codebook            import geometric_beam_index, generate_dft_codebook

# ──────────────────────────────────────────────────────────────────────────────
# SCENARIO REGISTRY
# ──────────────────────────────────────────────────────────────────────────────
SCENARIOS = {
    "o1_28": {
        "id":          "o1_28",
        "label":       "O1_28  —  28 GHz LOS",
        "description": "DeepMIMO O1_28 scenario · Base Station BS3 · 32-antenna ULA",
        "freq":        "28 GHz",
        "env":         "LOS (Line-of-Sight)",
        "ckpt_dir":    _PROJECT / "checkpoints_rowsplit_v1",
        "cache_dir":   _PROJECT / "data" / "cache" / "rowsplit_v3_causal",
        "results_dir": _PROJECT / "results_final" / "scenario1",
    },
    "city9": {
        "id":          "city9",
        "label":       "City_9 San Francisco  —  3.5 GHz NLOS",
        "description": "DeepMIMO city_9_sanfrancisco_3p5 · Base Station BS0 · 32-antenna ULA",
        "freq":        "3.5 GHz",
        "env":         "Urban NLOS (ray-traced)",
        "ckpt_dir":    _PROJECT / "checkpoints_city9",
        "cache_dir":   _PROJECT / "data" / "cache_city9",
        "results_dir": _PROJECT / "results_final" / "scenario2",
    },
}

NUM_BEAMS = 32
T_IN      = 10
N_OUT     = 5
device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ──────────────────────────────────────────────────────────────────────────────
# RUNTIME STATE  (populated at startup per scenario)
# ──────────────────────────────────────────────────────────────────────────────
STATE: dict[str, dict] = {}   # keyed by scenario id


# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def find_pkl(folder: Path) -> Path:
    if not folder.is_dir():
        raise FileNotFoundError(f"Cache folder does not exist: {folder}")
    pkls = list(folder.glob("*.pkl"))
    if not pkls:
        raise FileNotFoundError(f"No .pkl cache in {folder}")
    # A directory may contain several cache versions. Prefer the most recently
    # updated one, and make that choice visible in the startup log.
    return max(pkls, key=lambda path: path.stat().st_mtime)


def load_model_ckpt(name: str, ckpt_dir: Path) -> torch.nn.Module | None:
    path = ckpt_dir / f"{name}_best.pt"
    if not path.exists():
        print(f"  skip {name} — {path} not found")
        return None
    try:
        state = torch.load(str(path), map_location=device, weights_only=False)
        cfg   = state["config"]
        common = {"horizon": cfg["N"], "num_beams": cfg["num_beams"]}
        if name == "transformer":
            m = TrajectoryTransformer(
                d_model=cfg["d_model"], nhead=cfg["nhead"],
                num_layers=cfg["num_layers"],
                dim_feedforward=cfg["dim_feedforward"],
                dropout=cfg.get("dropout", 0.1), **common)
        elif name == "lstm":
            m = TrajectoryLSTM(hidden_size=cfg["hidden_size"], **common)
        else:
            m = TrajectoryGRU(hidden_size=cfg["hidden_size"], **common)
        m.load_state_dict(state["model_state_dict"])
        m.to(device).eval()
        print(f"  ✓ {name}")
        return m
    except Exception as e:
        print(f"  ✗ {name}: {e}"); return None


def read_csv_as_dicts(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def coerce(d: dict) -> dict:
    """Convert all numeric strings in a CSV-read dict to float."""
    out = {}
    for k, v in d.items():
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            out[k] = v
    return out


# ──────────────────────────────────────────────────────────────────────────────
# TRAJECTORY SELECTION
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def select_trajectories(test_ds, models: dict, bs_xy: np.ndarray,
                        pos_mean: np.ndarray, pos_std: np.ndarray,
                        n_scan: int = 300) -> list[dict]:
    results = []
    for i in range(min(n_scan, len(test_ds))):
        sample = test_ds[i]
        inp    = sample["input"]
        true   = sample["target_beam"].numpy()
        # Inputs are standardised; geometry helpers expect world coordinates.
        cur_xy = inp[-1, :2].numpy() * pos_std + pos_mean

        re_b  = int(geometric_beam_index(cur_xy[None], bs_xy, NUM_BEAMS)[0])
        re_ok = float(np.mean(np.full_like(true, re_b) == true))

        ml_ok = {}
        inp_t = inp.unsqueeze(0).to(device)
        for mn, m in models.items():
            if m is None: ml_ok[mn] = 0.0; continue
            try:
                _, logits = m(inp_t)
                pred = logits[0].argmax(-1).cpu().numpy()
                ml_ok[mn] = float(np.mean(pred == true))
            except: ml_ok[mn] = 0.0

        results.append({
            "idx": i,
            "tf_ok": ml_ok.get("transformer", 0),
            "ls_ok": ml_ok.get("lstm", 0),
            "gr_ok": ml_ok.get("gru", 0),
            "re_ok": re_ok,
            "switches": int(np.sum(np.abs(np.diff(true)) > 0)),
        })

    selected, used = [], set()

    def pick(cond, cat, n):
        for r in results:
            if len([s for s in selected if s["cat"] == cat]) >= n: break
            if r["idx"] in used: continue
            if cond(r): selected.append({**r, "cat": cat}); used.add(r["idx"])

    pick(lambda r: r["tf_ok"] > 0.7 and r["re_ok"] < 0.3,            "ML beats Reactive", 3)
    pick(lambda r: r["tf_ok"] > 0.7 and r["ls_ok"] > 0.7 and r["gr_ok"] > 0.7, "All Models Correct", 3)
    # beam-switch heavy
    for r in sorted(results, key=lambda x: x["switches"], reverse=True):
        if len([s for s in selected if s["cat"] == "Beam Switching"]) >= 2: break
        if r["idx"] not in used:
            selected.append({**r, "cat": "Beam Switching"}); used.add(r["idx"])
    # fill up to 10
    for r in results:
        if len(selected) >= 10: break
        if r["idx"] not in used:
            selected.append({**r, "cat": "General"}); used.add(r["idx"])

    return selected[:10]


# ──────────────────────────────────────────────────────────────────────────────
# SCENARIO INIT
# ──────────────────────────────────────────────────────────────────────────────

def init_scenario(sid: str) -> bool:
    cfg = SCENARIOS[sid]
    print(f"\n{'='*55}\nInit scenario: {cfg['label']}\n{'='*55}")
    try:
        pkl      = find_pkl(cfg["cache_dir"])
        print(f"  cache: {pkl.name}")
        with open(pkl, "rb") as f:
            cache = pickle.load(f)
    except FileNotFoundError as e:
        print(f"  ERROR: {e}"); return False

    test_ds  = TrajectoryDataset(**cache["test"])
    bs_xy    = cache["bs_xy"]
    codebook = cache.get("codebook", generate_dft_codebook(32, NUM_BEAMS))
    pos_mean = cache.get("pos_mean", np.zeros(2))
    pos_std  = cache.get("pos_std",  np.ones(2))
    if pos_mean is None: pos_mean = np.zeros(2)
    if pos_std  is None: pos_std  = np.ones(2)

    print(f"  test samples: {len(test_ds)}")

    models = {mn: load_model_ckpt(mn, cfg["ckpt_dir"])
              for mn in ["transformer", "lstm", "gru"]}

    print("  selecting trajectories …")
    traj_meta = select_trajectories(
        test_ds, models, bs_xy, pos_mean, pos_std, n_scan=300)

    STATE[sid] = {
        "cache": cache, "test_ds": test_ds, "bs_xy": bs_xy,
        "codebook": codebook, "pos_mean": pos_mean, "pos_std": pos_std,
        "models": models, "traj_meta": traj_meta,
    }
    print(f"  ready — {len(traj_meta)} trajectories")
    return True


# ──────────────────────────────────────────────────────────────────────────────
# FLASK APP
# ──────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app)
FRONTEND        = _HERE / "index.html"
SIMPLE_FRONTEND = _HERE / "simple_demo1.html"


@app.route("/")
def index():
    if SIMPLE_FRONTEND.exists():
        return send_file(str(SIMPLE_FRONTEND))
    return "<h2 style='font-family:sans-serif;padding:40px'>simple_demo.html not found.</h2>", 200


@app.route("/advanced")
def advanced():
    if FRONTEND.exists():
        return send_file(str(FRONTEND))
    return "<h2 style='font-family:sans-serif;padding:40px'>index.html not found.</h2>", 200


@app.route("/api/scenarios")
def api_scenarios():
    out = []
    for sid, cfg in SCENARIOS.items():
        ready = sid in STATE
        out.append({
            "id":          sid,
            "label":       cfg["label"],
            "description": cfg["description"],
            "freq":        cfg["freq"],
            "env":         cfg["env"],
            "ready":       ready,
            "num_trajs":   len(STATE[sid]["traj_meta"]) if ready else 0,
        })
    return jsonify(out)


@app.route("/api/scenario/<sid>/trajectories")
def api_trajectories(sid: str):
    if sid not in STATE: abort(404)
    st = STATE[sid]
    out = []
    for i, m in enumerate(st["traj_meta"]):
        sample   = st["test_ds"][m["idx"]]
        beams    = sample["target_beam"].numpy()
        inp_raw  = sample["input"][:, :2].numpy()
        start    = (inp_raw[0]  * st["pos_std"] + st["pos_mean"]).tolist()
        end      = (inp_raw[-1] * st["pos_std"] + st["pos_mean"]).tolist()
        out.append({
            "id": i, "switches": m["switches"],
            "category": m["cat"],
            "start": start, "end": end,
        })
    return jsonify(out)


@app.route("/api/scenario/<sid>/trajectory/<int:tid>")
def api_trajectory(sid: str, tid: int):
    if sid not in STATE: abort(404)
    st   = STATE[sid]
    meta = st["traj_meta"]
    if tid < 0 or tid >= len(meta): abort(404)

    # Each dataset item contains 10 observed positions and 5 future labels.
    # Keep this route aligned to the five-step forecast so every beam and
    # position shown by the advanced UI refers to the same future step.
    sample_data = infer_test_sample(sid, meta[tid]["idx"])

    return jsonify({
        "id":          tid,
        "category":    meta[tid]["cat"],
        "positions":   sample_data["future_pos"],
        "history":     sample_data["hist_pos"],
        "true_beams":  sample_data["true_beams"],
        "predictions": sample_data["predictions"],
        "confidences": sample_data["confidences"],
        "accuracy":    sample_data["accuracy"],
        "bs_position": st["bs_xy"].tolist(),
    })



# ──────────────────────────────────────────────────────────────────────────────
# MODE 1 — DEEPMIMO TEST TRAJECTORY INFERENCE
# ──────────────────────────────────────────────────────────────────────────────
# These endpoints use an actual sample from the existing test split.
# The input tensor (10,4) is taken DIRECTLY from the cache — no resampling,
# no recomputation, identical to the offline evaluation pipeline.
# The ground-truth beams are cache["test"]["target_beams"][idx] which were
# produced by compute_beam_indices() (channel-optimal), NOT geometric_beam_index.
# Reactive holds the geometric beam at the last observed world position for
# all five future steps. This is defined here in physical coordinates (metres).

@torch.no_grad()
def infer_test_sample(sid: str, ds_idx: int) -> dict:
    """Run all models on a single test sample from the DeepMIMO dataset.

    Returns a dict ready to be JSON-serialised by the API endpoints.
    The ground-truth beams are the cached channel-optimal labels — identical
    to the labels used during training and offline evaluation.
    """
    st      = STATE[sid]
    sample  = st["test_ds"][ds_idx]
    models  = st["models"]
    bs_xy   = st["bs_xy"]
    pos_std = st["pos_std"]
    pos_mean= st["pos_mean"]

    inp_norm = sample["input"].numpy()        # (T=10, 4) — already normalised
    tgt_beams= sample["target_beam"].numpy()  # (N=5,)  — channel-optimal labels
    tgt_pos_n= sample["target_pos"].numpy()   # (N=5, 2) — normalised future pos
    tgt_pos_w= (tgt_pos_n * pos_std + pos_mean).tolist()   # world metres

    hist_pos_w = (inp_norm[:, :2] * pos_std + pos_mean).tolist()   # (10,2) world

    # ── ML models: full horizon inference in one forward pass ─────────────
    # inp_t: (1, 10, 4). logits: (1, 5, 32).  All N=5 steps in one call.
    inp_t = torch.from_numpy(inp_norm.astype(np.float32)).unsqueeze(0).to(device)

    ml_preds  = {}   # model_name → [int]*5
    ml_confs  = {}   # model_name → [float]*5 (max softmax per step)
    ml_topk   = {}   # model_name → [[int]*3]*5 (top-3 beam indices per step)

    for mn in ["transformer", "lstm", "gru"]:
        m = models.get(mn)
        if m is None:
            # No checkpoint — show the reactive reference with zero confidence.
            fallback = [int(geometric_beam_index(
                np.asarray([hist_pos_w[-1]], dtype=np.float32), bs_xy, NUM_BEAMS)[0])] * N_OUT
            ml_preds[mn] = fallback
            ml_confs[mn] = [0.0] * N_OUT
            ml_topk[mn]  = [[b] * 3 for b in fallback]
            continue

        try:
            _, logits = m(inp_t)               # (1, N_OUT=5, num_beams=32)
            probs = torch.softmax(logits[0], dim=-1)   # (5, 32)
            ml_preds[mn] = probs.argmax(-1).cpu().numpy().tolist()
            ml_confs[mn] = probs.max(-1).values.cpu().numpy().tolist()
            ml_topk[mn] = probs.topk(3, dim=-1).indices.cpu().numpy().tolist()
        except Exception as exc:
            print(f"  inference failed for {sid}/{mn}: {exc}")
            fallback = int(geometric_beam_index(
                np.asarray([hist_pos_w[-1]], dtype=np.float32), bs_xy, NUM_BEAMS)[0])
            ml_preds[mn] = [fallback] * N_OUT
            ml_confs[mn] = [0.0] * N_OUT
            ml_topk[mn] = [[fallback] * 3 for _ in range(N_OUT)]

    # ── Reactive reference: geometry from the last observed WORLD position ──
    # geometric_beam_index expects metres. The model inputs are normalised, so
    # using inp_norm here directly would silently produce the wrong direction.
    last_world_xy = hist_pos_w[-1]
    re_beam = int(geometric_beam_index(
        np.asarray(last_world_xy, dtype=np.float32).reshape(1, 2),
        bs_xy, NUM_BEAMS)[0])
    re_preds = [re_beam] * N_OUT   # reactive gives same beam for all steps
    re_confs = [1.0] * N_OUT

    ml_preds["reactive"] = re_preds
    ml_confs["reactive"] = re_confs
    ml_topk["reactive"]  = [[re_beam] * 3] * N_OUT

    # ── Per-model accuracy on this sample (N=5 future beams) ─────────────
    true_list = tgt_beams.tolist()
    accuracy = {
        mn: round(sum(p == g for p, g in zip(ml_preds[mn], true_list)) / N_OUT, 4)
        for mn in ml_preds
    }

    # ── Confidence-gating decision per step (τ = 0.50 default) ───────────
    TAU = 0.50
    gating = {}
    for mn in ["transformer", "lstm", "gru"]:
        decisions = []
        for conf, pred in zip(ml_confs[mn], ml_preds[mn]):
            if conf >= TAU:
                decisions.append({"decision": "PROACTIVE", "beam": pred, "conf": round(conf, 4)})
            else:
                decisions.append({"decision": "FALLBACK", "beam": re_beam, "conf": round(conf, 4)})
        gating[mn] = decisions

    return {
        "ds_idx":       ds_idx,
        "true_beams":   true_list,            # [int]*5  — channel-optimal labels
        "hist_pos":     hist_pos_w,           # [[x,y]]*10 — world metres
        "future_pos":   tgt_pos_w,            # [[x,y]]*5  — world metres
        "bs_position":  bs_xy.tolist(),
        "predictions":  ml_preds,            # {model: [int]*5}
        "confidences":  ml_confs,            # {model: [float]*5}
        "top3_beams":   ml_topk,             # {model: [[int,int,int]]*5}
        "accuracy":     accuracy,            # {model: float 0-1}
        "gating":       gating,              # {model: [{decision,beam,conf}]*5}
        "conf_tau":     TAU,
        "reactive_beam": re_beam,
        "n_input":      T_IN,
        "n_future":     N_OUT,
        "evaluation_note": "Ground truth is the cached channel-optimal beam label. The reactive baseline holds the geometric beam at the last observed world position for all five future steps.",
    }


@app.route("/api/scenario/<sid>/sample/<int:ds_idx>")
def api_sample(sid: str, ds_idx: int):
    """Return inference on test sample #ds_idx from the DeepMIMO test set.

    ds_idx is the direct index into test_ds (0 … len(test_ds)-1).
    The ground-truth beams are the channel-optimal labels stored in the cache.
    """
    if sid not in STATE: abort(404)
    st = STATE[sid]
    if ds_idx < 0 or ds_idx >= len(st["test_ds"]):
        abort(400, f"ds_idx {ds_idx} out of range 0..{len(st['test_ds'])-1}")
    return jsonify(infer_test_sample(sid, ds_idx))


@app.route("/api/scenario/<sid>/sample/random")
def api_sample_random(sid: str):
    """Return inference on a randomly chosen test sample."""
    if sid not in STATE: abort(404)
    st = STATE[sid]
    rng = np.random.default_rng()
    ds_idx = int(rng.integers(0, len(st["test_ds"])))
    return jsonify(infer_test_sample(sid, ds_idx))


@app.route("/api/scenario/<sid>/test_size")
def api_test_size(sid: str):
    """Return the number of samples in the test set."""
    if sid not in STATE: abort(404)
    return jsonify({"size": len(STATE[sid]["test_ds"])})


@app.route("/api/scenario/<sid>/results")
def api_results(sid: str):
    if sid not in SCENARIOS: abort(404)
    rdir = SCENARIOS[sid]["results_dir"]
    rows = [coerce(r) for r in read_csv_as_dicts(rdir / "model_comparison.csv")]
    return jsonify({"model_comparison": rows})


@app.route("/api/scenario/<sid>/confidence")
def api_confidence(sid: str):
    if sid not in SCENARIOS: abort(404)
    rdir  = SCENARIOS[sid]["results_dir"]
    rows  = [coerce(r) for r in read_csv_as_dicts(rdir / "confidence_results.csv")]
    return jsonify({"confidence": rows})


@app.route("/api/scenario/<sid>/topk")
def api_topk(sid: str):
    if sid not in SCENARIOS: abort(404)
    rdir = SCENARIOS[sid]["results_dir"]
    rows = [coerce(r) for r in read_csv_as_dicts(rdir / "topk_results.csv")]
    return jsonify({"topk": rows})


@app.route("/api/scenario/<sid>/horizon")
def api_horizon(sid: str):
    if sid not in SCENARIOS: abort(404)
    rdir = SCENARIOS[sid]["results_dir"]
    path = rdir / "horizon_accuracy.csv"
    if not path.exists():
        return jsonify({"horizon": [], "available": False})
    rows = [coerce(r) for r in read_csv_as_dicts(path)]
    return jsonify({"horizon": rows, "available": True})


# ──────────────────────────────────────────────────────────────────────────────
# PREDICT — screen-coordinate path → beam predictions
# ──────────────────────────────────────────────────────────────────────────────
# User draws a freehand path (2+ points). We:
#   1. Map screen coords → world metres
#   2. Resample the final part of the path at the median training step size
#   3. Normalise (x,y,vx,vy) using the exact training statistics
#   4. Feed to model, get N_OUT predictions for the NEXT steps ahead
#   5. Extrapolate N_OUT future positions and provide geometric references.
#      A drawn path has no channel data, so those references are not labels
#      against which model correctness can be measured.

@app.route("/api/scenario/<sid>/predict", methods=["POST"])
def api_predict(sid: str):
    if sid not in STATE:
        abort(404, "Scenario not loaded")

    from flask import request
    body = request.get_json(force=True)

    if not isinstance(body, dict):
        abort(400, "Request body must be a JSON object")
    screen_pts = body.get("points", [])   # [[sx,sy], ...]  2 or more points
    screen_w   = body.get("canvas_width",  1200)
    screen_h   = body.get("canvas_height",  700)

    if not isinstance(screen_pts, list) or len(screen_pts) < 2:
        abort(400, "Need at least 2 points to define a direction")
    try:
        screen_pts = np.asarray(screen_pts, dtype=np.float64)
        screen_w, screen_h = float(screen_w), float(screen_h)
    except (TypeError, ValueError):
        abort(400, "Points and canvas dimensions must be numeric")
    if (screen_pts.ndim != 2 or screen_pts.shape[1] != 2
            or not np.isfinite(screen_pts).all()
            or not np.isfinite([screen_w, screen_h]).all()
            or screen_w <= 0 or screen_h <= 0):
        abort(400, "Provide finite [x, y] points and positive canvas dimensions")

    st     = STATE[sid]
    models = st["models"]
    bs_xy  = st["bs_xy"]          # world metres (2,)
    cache  = st["cache"]
    pos_mean = st["pos_mean"]     # (2,)  x,y mean in world metres
    pos_std  = st["pos_std"]      # (2,)  x,y std  in world metres

    # ── World bounds from training data ──────────────────────────────────
    train_raw  = cache["train"]["inputs"]    # (N, T_IN, 4) normalised
    flat_norm  = train_raw[:, :, :2].reshape(-1, 2)
    wx_min = float(flat_norm[:,0].min() * pos_std[0] + pos_mean[0])
    wx_max = float(flat_norm[:,0].max() * pos_std[0] + pos_mean[0])
    wy_min = float(flat_norm[:,1].min() * pos_std[1] + pos_mean[1])
    wy_max = float(flat_norm[:,1].max() * pos_std[1] + pos_mean[1])
    pad_x = (wx_max - wx_min) * 0.03
    pad_y = (wy_max - wy_min) * 0.03
    wx_min -= pad_x; wx_max += pad_x
    wy_min -= pad_y; wy_max += pad_y

    def s2w(sx, sy):
        wx = wx_min + (sx / screen_w) * (wx_max - wx_min)
        wy = wy_max - (sy / screen_h) * (wy_max - wy_min)   # Y-flip
        return float(wx), float(wy)

    # ── Use exact feature statistics stored in the cache ─────────────────
    # The v3 cache normalises ALL four features with their own mean and std:
    #   inp[:,k] = (world_val_k - feature_mean[k]) / feature_std[k]
    # So to go from world → normalised:
    #   norm_vx = (vx_world - feature_mean[2]) / feature_std[2]
    feature_mean_arr = np.array(cache.get("feature_mean", [pos_mean[0], pos_mean[1], 0.0, 0.0]))
    feature_std_arr  = np.array(cache.get("feature_std",  [pos_std[0],  pos_std[1],  1.0, 1.0]))

    vel_mean_x = float(feature_mean_arr[2])   # ~0.162 m/step in v3
    vel_std_x  = float(feature_std_arr[2])    # ~0.049 m/step in v3
    vel_mean_y = float(feature_mean_arr[3])   # 0.0
    vel_std_y  = float(feature_std_arr[3])    # 1.0

    # Typical training step size: median world-space distance between adjacent
    # observed points. Keeping the model input spacing near this value avoids
    # feeding large, screen-scale velocities to a model trained on small steps.
    delta_world = np.diff(train_raw[:, :, :2], axis=1) * pos_std[None, None, :]
    step_lengths = np.linalg.norm(delta_world.reshape(-1, 2), axis=1)
    nonzero_steps = step_lengths[step_lengths > 1e-6]
    typical_step_m = float(np.median(nonzero_steps)) if nonzero_steps.size else 0.0

    # ── Convert screen clicks to world path ───────────────────────────────
    raw_world = [s2w(p[0], p[1]) for p in screen_pts]

    # ── Build total path length for resampling ────────────────────────────
    dists = [0.0]
    for i in range(1, len(raw_world)):
        dx = raw_world[i][0] - raw_world[i-1][0]
        dy = raw_world[i][1] - raw_world[i-1][1]
        dists.append(dists[-1] + np.sqrt(dx*dx + dy*dy))
    total_len = dists[-1]

    # ── Resample the latest input window at training-like spacing ──────────
    # If the gesture is longer than the model's history window, use its final
    # section. Short gestures are kept intact and clearly remain approximate.
    window_len = typical_step_m * (T_IN - 1)
    start_dist = max(0.0, total_len - window_len)
    equal_dists = np.linspace(start_dist, total_len, T_IN)

    def interp_path(d):
        """Linearly interpolate world position at arc-length d."""
        if d <= 0:       return raw_world[0]
        if d >= total_len: return raw_world[-1]
        for i in range(1, len(dists)):
            if dists[i] - dists[i-1] <= 1e-12:
                continue
            if dists[i] >= d:
                t = (d - dists[i-1]) / (dists[i] - dists[i-1])
                x = raw_world[i-1][0] + t * (raw_world[i][0] - raw_world[i-1][0])
                y = raw_world[i-1][1] + t * (raw_world[i][1] - raw_world[i-1][1])
                return (x, y)
        return raw_world[-1]

    world_pts = [interp_path(d) for d in equal_dists]   # T_IN world positions

    # ── Normalise + compute causal velocity feature ───────────────────────
    # Matches dataset_gen.py exactly:
    #   vx[0] = 0  (no previous observation)
    #   vx[i] = world_pts[i][0] - world_pts[i-1][0]  (backward difference)
    #   inp[i] = (world_val[i] - feature_mean) / feature_std  per channel
    inp_seq = np.zeros((T_IN, 4), dtype=np.float32)
    for i, (wx, wy) in enumerate(world_pts):
        nx = (wx - float(feature_mean_arr[0])) / float(feature_std_arr[0])
        ny = (wy - float(feature_mean_arr[1])) / float(feature_std_arr[1])
        if i == 0:
            nvx = (0.0 - vel_mean_x) / vel_std_x
            nvy = (0.0 - vel_mean_y) / vel_std_y
        else:
            vx_world = world_pts[i][0] - world_pts[i-1][0]
            vy_world = world_pts[i][1] - world_pts[i-1][1]
            nvx = (vx_world - vel_mean_x) / vel_std_x
            nvy = (vy_world - vel_mean_y) / vel_std_y
        inp_seq[i] = [nx, ny, nvx, nvy]

    # ── True beams at the T_IN resampled positions (what reactive sees) ───
    world_np   = np.array(world_pts, dtype=np.float32)
    input_beams = geometric_beam_index(world_np, bs_xy, NUM_BEAMS).tolist()
    reactive_beam = int(input_beams[-1])

    # ── Extrapolate N_OUT future positions (constant velocity) ────────────
    last_wx, last_wy = world_pts[-1]
    if len(world_pts) >= 2:
        step_wx = (world_pts[-1][0] - world_pts[-2][0])
        step_wy = (world_pts[-1][1] - world_pts[-2][1])
    else:
        step_wx, step_wy = typical_step_m, 0.0

    future_pts = [(last_wx + step_wx * (i+1), last_wy + step_wy * (i+1))
                  for i in range(N_OUT)]
    future_np  = np.array(future_pts, dtype=np.float32)
    future_beams = geometric_beam_index(future_np, bs_xy, NUM_BEAMS).tolist()

    # ── Model inference: full T_IN window → predict N_OUT future beams ────
    inp_t = torch.from_numpy(inp_seq).unsqueeze(0).to(device)
    preds_all = {}
    confs_all = {}

    for mn in ["transformer", "lstm", "gru", "reactive"]:
        if mn == "reactive":
            # Reactive holds the last observed beam across the horizon. This
            # makes its no-motion-prediction assumption visible to the user.
            preds_all["reactive"] = [reactive_beam] * N_OUT
            confs_all["reactive"] = [1.0] * N_OUT
            continue

        m = models.get(mn)
        if m is None:
            # Never substitute ground truth for a missing model: that would
            # leak the answer and falsely report perfect accuracy.
            preds_all[mn] = [reactive_beam] * N_OUT
            confs_all[mn] = [0.0] * N_OUT
            continue

        try:
            with torch.no_grad():
                _, logits = m(inp_t)
            # logits: (1, N_OUT, num_beams)
            probs  = torch.softmax(logits[0], -1)       # (N_OUT, num_beams)
            pred_b = probs.argmax(-1).cpu().numpy().tolist()
            conf   = probs.max(-1).values.cpu().numpy().tolist()
            preds_all[mn] = pred_b
            confs_all[mn] = conf
        except Exception:
            preds_all[mn] = [reactive_beam] * N_OUT
            confs_all[mn] = [0.0] * N_OUT

    return jsonify({
        "reference_beams": future_beams,     # Geometry-only references, not ground truth
        "input_beams":   input_beams,        # T_IN input position beams (for display)
        "predictions":   preds_all,          # N_OUT predictions per model
        "confidences":   confs_all,
        "score_available": False,
        "world_pts":     [list(p) for p in world_pts],   # resampled input path
        "future_pts":    [list(p) for p in future_pts],  # extrapolated future positions
        "world_bs":      bs_xy.tolist(),
        "world_bounds":  {"wx_min": wx_min, "wx_max": wx_max,
                          "wy_min": wy_min, "wy_max": wy_max},
        "step_m":        typical_step_m,
        "explanation":  "Models predict five future beam labels from the drawn path. Amber beams are geometry-only references; drawn paths have no channel-derived labels, so model correctness cannot be scored.",
        "sample_index":  "draw",             # signals frontend this is interactive mode
        "evaluation_note": "Drawn paths have no channel-derived ground truth. Geometric beams are references only and cannot be used to score model correctness.",
        "hist_pos":      [list(p) for p in world_pts],   # alias for recalcScreenPositions
        "future_pos":    [list(p) for p in future_pts],  # alias for recalcScreenPositions
        "bs_position":   bs_xy.tolist(),                 # alias for recalcScreenPositions
    })


# ──────────────────────────────────────────────────────────────────────────────
# STARTUP
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"\nDevice: {device}")
    for sid in SCENARIOS:
        init_scenario(sid)

    print("\n" + "="*55)
    print("  Demo ready at  http://localhost:5000")
    print("="*55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
