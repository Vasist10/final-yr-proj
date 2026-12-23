"""Simulate shortlist-constrained multiuser DFT-beam allocation.

This is a synthetic spatial-snapshot evaluation built from the existing
receiver-row-disjoint test windows. It is not a time-synchronized mobility or
hardware experiment. Each snapshot draws distinct test channel indices and
uses a single-stream-per-user, equal-power, single-cell downlink model.

Example (run from beamforming_fyp):
    py -3.11 evaluation/multibeam_joint_allocation.py --users 2 3 --snapshots 300
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_SEEDS = (42, 123, 456, 789, 2026)


def normalize_channels(h: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(h, axis=-1, keepdims=True)
    return h / np.maximum(norms, 1e-12)


@lru_cache(maxsize=16)
def full_injective_assignments(n_users: int, n_beams: int) -> np.ndarray:
    return np.asarray(list(itertools.permutations(range(n_beams), n_users)), dtype=np.int64)


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    return np.argsort(-scores, axis=-1, kind="stable")[..., :k]


def utility(gains: np.ndarray, assignment: tuple[int, ...], snr_linear: float) -> float:
    """Equal-power sum spectral efficiency with inter-user beam leakage."""
    users = gains.shape[0]
    selected = gains[np.arange(users), np.asarray(assignment)]
    total_power = 1.0
    stream_power = total_power / users
    noise = total_power / snr_linear
    interference = gains[:, assignment].sum(axis=1) - selected
    sinr = stream_power * selected / (noise + stream_power * interference)
    return float(np.log2(1.0 + sinr).sum())


def best_injective_assignment(
    gains: np.ndarray,
    choices: np.ndarray,
    snr_linear: float,
    objective_scores: np.ndarray | None = None,
) -> tuple[tuple[int, ...], float]:
    """Exact small-user assignment; each user gets a distinct DFT beam."""
    n_users = gains.shape[0]
    full_codebook = all(
        len(choices[u]) == gains.shape[1]
        and np.array_equal(choices[u], np.arange(gains.shape[1]))
        for u in range(n_users)
    )
    assignments = (
        full_injective_assignments(n_users, gains.shape[1])
        if full_codebook
        else np.asarray([
            candidate for candidate in itertools.product(*(choices[u].tolist() for u in range(n_users)))
            if len(set(candidate)) == n_users
        ], dtype=np.int64)
    )
    if not len(assignments):
        raise ValueError("Candidate sets cannot provide distinct beams to every user")
    if objective_scores is not None:
        values = objective_scores[np.arange(n_users)[None, :], assignments].sum(axis=1)
    else:
        users = np.arange(n_users)
        # Cross-user leakage at each receiver for every candidate assignment.
        received = gains[users[:, None, None], assignments[None, :, :]]
        desired = received.transpose(1, 0, 2)[:, users, users]
        leakage = received.sum(axis=2).T - desired
        power, noise = 1.0 / n_users, 1.0 / snr_linear
        values = np.log2(1.0 + power * desired / (noise + power * leakage)).sum(axis=1)
    best = int(np.argmax(values))
    return tuple(int(x) for x in assignments[best]), float(values[best])


def greedy_rank_assignment(scores: np.ndarray, candidates: np.ndarray) -> tuple[int, ...]:
    """Confidence-ordered unique-beam baseline using only predicted scores."""
    order = np.argsort(-scores.max(axis=1), kind="stable")
    assigned = [-1] * len(order)
    used: set[int] = set()
    for user in order:
        for beam in candidates[user]:
            beam = int(beam)
            if beam not in used:
                assigned[user] = beam
                used.add(beam)
                break
    if any(x < 0 for x in assigned):
        raise ValueError("Could not construct a collision-free ranked assignment")
    return tuple(assigned)


def evaluate_snapshot(
    logits: np.ndarray,
    channels: np.ndarray,
    codebook: np.ndarray,
    k: int,
    snr_linear: float,
) -> dict[str, float]:
    """Compare list-constrained, score-matched, and full-codebook allocations."""
    scores = logits - logits.max(axis=1, keepdims=True)
    candidates = top_indices(scores, k)
    h = normalize_channels(channels)
    gains = np.abs(np.conjugate(h) @ codebook) ** 2

    joint_choice, joint_sumrate = best_injective_assignment(
        gains, candidates, snr_linear
    )
    score_choice, _ = best_injective_assignment(
        gains, candidates, snr_linear, objective_scores=scores
    )
    score_sumrate = utility(gains, score_choice, snr_linear)
    rank_choice = greedy_rank_assignment(scores, candidates)
    oracle_choices = np.broadcast_to(
        np.arange(codebook.shape[1], dtype=np.int64),
        (len(channels), codebook.shape[1]),
    )
    _, oracle_sumrate = best_injective_assignment(gains, oracle_choices, snr_linear)
    # Independent best beam is included as a reference even when users collide.
    independent = np.argmax(gains, axis=1)
    independent_sumrate = utility(gains, tuple(independent.tolist()), snr_linear)
    return {
        "joint_shortlist_sum_se": joint_sumrate,
        "score_assignment_sum_se": score_sumrate,
        "rank_greedy_sum_se": utility(gains, rank_choice, snr_linear),
        "independent_top1_sum_se": independent_sumrate,
        "full_codebook_joint_sum_se": oracle_sumrate,
        "joint_shortlist_retention_pct": 100.0 * joint_sumrate / oracle_sumrate,
        "rank_top1_collision": float(len(set(independent.tolist())) < len(independent)),
    }


def evaluate_seed(
    cache: dict,
    pred_path: Path,
    seed: int,
    user_counts: list[int],
    snapshots: int,
    shortlist_sizes: list[int],
    snr_db: float,
) -> pd.DataFrame:
    saved = np.load(pred_path)
    logits = saved["logits"].reshape(-1, saved["logits"].shape[-1])
    cidx = saved["channel_indices"].reshape(-1).astype(np.int64)
    channels = cache["channels"]
    codebook = cache["codebook"]
    # Keep one prediction per physical receiver index. This avoids counting
    # repeated appearances of the same point in overlapping windows.
    unique, first = np.unique(cidx, return_index=True)
    rng = np.random.default_rng(20261212 + seed)
    snr_linear = 10.0 ** (snr_db / 10.0)
    rows: list[dict[str, float | int | str]] = []
    for n_users in user_counts:
        n_draws = min(snapshots, max(1, len(unique) // n_users))
        sampled = rng.choice(unique, size=(n_draws, n_users), replace=False)
        index_map = {int(v): int(i) for v, i in zip(unique, first)}
        flat_idx = np.asarray([[index_map[int(v)] for v in group] for group in sampled])
        for k in shortlist_sizes:
            if k < n_users:
                continue
            for group, pred_ids in zip(sampled, flat_idx):
                outcomes = evaluate_snapshot(
                    logits[pred_ids], channels[group], codebook, k, snr_linear
                )
                rows.append({
                    "model": "GRU", "seed": seed, "users": n_users,
                    "shortlist_k": k, **outcomes,
                })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--users", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--shortlists", type=int, nargs="+", default=[2, 3, 5])
    parser.add_argument("--snapshots", type=int, default=300)
    parser.add_argument("--snr-db", type=float, default=10.0)
    args = parser.parse_args()
    project = args.project.resolve()
    cache_path = project / "data/cache/rowsplit_v2_final/O1_28_BS3_rowsplit_v2_final_T10_N5.pkl"
    result_root = project / "results/rowsplit_v2_final/seeds/main/gru"
    with cache_path.open("rb") as f:
        cache = pickle.load(f)
    frames = []
    for seed in args.seeds:
        pred = result_root / f"seed_{seed}/predictions.npz"
        frames.append(evaluate_seed(
            cache, pred, seed, args.users, args.snapshots,
            args.shortlists, args.snr_db,
        ))
    results = pd.concat(frames, ignore_index=True)
    out_dir = project / "results/rowsplit_v2_final/multibeam_joint_allocation"
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "snapshot_results.csv", index=False)
    metrics = [
        "joint_shortlist_sum_se", "score_assignment_sum_se", "rank_greedy_sum_se",
        "independent_top1_sum_se", "full_codebook_joint_sum_se",
        "joint_shortlist_retention_pct", "rank_top1_collision",
    ]
    summary = results.groupby(["users", "shortlist_k"], as_index=False)[metrics].agg(["mean", "std"])
    summary.to_csv(out_dir / "summary.csv")
    metadata = {
        "scenario": "O1_28 BS3 DeepMIMO ray-traced channels",
        "snapshot_protocol": "random draws of distinct receiver indices from the receiver-row-disjoint test set; not timestamped or measured concurrent mobility",
        "users": args.users, "shortlist_sizes": args.shortlists,
        "snapshots_per_seed_user_count": args.snapshots, "seeds": args.seeds,
        "snr_db": args.snr_db, "equal_power_per_user": True,
        "distinct_dft_beams_per_snapshot": True,
        "objective": "sum spectral efficiency with cross-user beam leakage",
        "outputs": ["snapshot_results.csv", "summary.csv"],
    }
    (out_dir / "protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Saved {len(results)} rows to {out_dir}")


if __name__ == "__main__":
    main()
