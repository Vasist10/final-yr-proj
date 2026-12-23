"""Validation-calibrated adaptive beam-list budgeting and joint allocation.

The method calibrates GRU logits on validation outputs, starts with the
shortest Top-K prefixes that permit a distinct beam for every user, and spends
the remaining shared candidate budget on the largest posterior-mass gains.
The scheduler then selects the distinct beam tuple with maximum channel-based
sum spectral efficiency inside those candidate sets.

The supplied channel data are ray-traced held-out receiver points. Snapshots
are synthetic spatial groups, not synchronized mobility observations or
hardware measurements. Target channels are used only by the evaluation
allocator/oracle to emulate measuring candidate beams.

Run from this directory or the project root:
    py -3.11 adaptive_multibeam/run_adaptive_allocation.py --snapshots 100
"""
from __future__ import annotations

import argparse
import itertools
import json
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
CACHE = PROJECT / "data/cache/rowsplit_v2_final/O1_28_BS3_rowsplit_v2_final_T10_N5.pkl"
ARTIFACTS = PROJECT / "results/rowsplit_v2_final/seeds/main/gru"
OUTPUT = Path(__file__).resolve().parent / "results"
SEEDS = (42, 123, 456, 789, 2026)


def stable_softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Select a scalar temperature by minimum validation negative log loss."""
    z = np.asarray(logits, dtype=np.float64).reshape(-1, logits.shape[-1])
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    candidates = np.geomspace(0.15, 8.0, 401)
    best_t, best_nll = 1.0, np.inf
    for temp in candidates:
        p = stable_softmax(z, float(temp))
        nll = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-15)).mean()
        if nll < best_nll:
            best_t, best_nll = float(temp), float(nll)
    return best_t, float(best_nll)


def ranked_beams(probabilities: np.ndarray) -> np.ndarray:
    return np.argsort(-probabilities, axis=-1, kind="stable")


def has_distinct_assignment(prefixes: list[np.ndarray]) -> bool:
    for assignment in itertools.product(*(x.tolist() for x in prefixes)):
        if len(set(assignment)) == len(prefixes):
            return True
    return False


def adaptive_prefix_lengths(
    probabilities: np.ndarray, total_budget: int, max_k: int
) -> np.ndarray:
    """Build feasible Top-K prefixes, then allocate slots by marginal mass.

    The starting allocation uses the fewest possible candidates (then the
    greatest captured posterior mass) that allows a distinct beam assignment.
    Remaining slots are given to the user whose next ranked beam has the
    largest calibrated probability. The total never exceeds ``total_budget``.
    """
    users, beams = probabilities.shape
    if total_budget < users:
        raise ValueError("The shared candidate budget must allow one candidate per user")
    k_limit = min(int(max_k), beams)
    if users > beams:
        raise ValueError("Cannot assign distinct beams when users exceed codebook size")
    order = ranked_beams(probabilities)
    best_base: np.ndarray | None = None
    best_mass = -np.inf
    for cost in range(users, min(total_budget, users * k_limit) + 1):
        for ks in itertools.product(range(1, k_limit + 1), repeat=users):
            if sum(ks) != cost:
                continue
            prefixes = [order[u, :ks[u]] for u in range(users)]
            if not has_distinct_assignment(prefixes):
                continue
            captured = sum(float(probabilities[u, order[u, :ks[u]]].sum()) for u in range(users))
            if captured > best_mass:
                best_base, best_mass = np.asarray(ks, dtype=np.int64), captured
        if best_base is not None:
            break
    if best_base is None:
        raise ValueError("No collision-free shortlist fits the supplied budget")

    ks = best_base.copy()
    while int(ks.sum()) < total_budget:
        eligible = [u for u in range(users) if ks[u] < k_limit]
        if not eligible:
            break
        # Greedy marginal improvement in expected target-beam coverage.
        chosen = max(eligible, key=lambda u: probabilities[u, order[u, ks[u]]])
        ks[chosen] += 1
    return ks


def enumerate_assignments(prefixes: list[np.ndarray]) -> np.ndarray:
    assignments = [a for a in itertools.product(*(p.tolist() for p in prefixes))
                   if len(set(a)) == len(prefixes)]
    if not assignments:
        raise ValueError("No distinct assignment exists for these candidate sets")
    return np.asarray(assignments, dtype=np.int64)


@lru_cache(maxsize=16)
def full_assignments(n_users: int, n_beams: int) -> np.ndarray:
    return np.asarray(list(itertools.permutations(range(n_beams), n_users)), dtype=np.int64)


def rates_for_assignments(
    gains: np.ndarray, assignments: np.ndarray, snr_linear: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-user and sum rates for equal-power DFT-beam assignments."""
    users = np.arange(gains.shape[0])
    # Shape: (users, assignments, streams)
    received = gains[users[:, None, None], assignments[None, :, :]]
    desired = received.transpose(1, 0, 2)[:, users, users]
    leakage = received.sum(axis=2).T - desired
    stream_power = 1.0 / gains.shape[0]
    noise_power = 1.0 / snr_linear
    sinr = stream_power * desired / (noise_power + stream_power * leakage)
    user_rates = np.log2(1.0 + sinr)
    return user_rates, user_rates.sum(axis=1)


def select_joint(
    gains: np.ndarray,
    choices: list[np.ndarray],
    snr_linear: float,
    score_probs: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    assignments = enumerate_assignments(choices)
    if score_probs is None:
        user_rates, sum_rates = rates_for_assignments(gains, assignments, snr_linear)
        idx = int(np.argmax(sum_rates))
    else:
        score = score_probs[np.arange(len(choices))[None, :], assignments].sum(axis=1)
        user_rates_all, _ = rates_for_assignments(gains, assignments, snr_linear)
        idx = int(np.argmax(score))
        user_rates, sum_rates = user_rates_all, user_rates_all.sum(axis=1)
    return assignments[idx], float(sum_rates[idx]), float(user_rates[idx].min())


def evaluate_one(
    logits: np.ndarray,
    channels: np.ndarray,
    codebook: np.ndarray,
    temperature: float,
    target_k: int,
    max_k: int,
    snr_db: float,
) -> list[dict[str, float | int | str]]:
    users, n_beams = logits.shape
    probabilities = stable_softmax(logits, temperature)
    order = ranked_beams(probabilities)
    budget = min(users * target_k, users * max_k)
    adaptive_ks = adaptive_prefix_lengths(probabilities, budget, max_k)
    adaptive_choices = [order[u, :adaptive_ks[u]] for u in range(users)]
    fixed_choices = [order[u, :target_k] for u in range(users)]
    full_choices = [np.arange(n_beams, dtype=np.int64) for _ in range(users)]

    h = channels / np.maximum(np.linalg.norm(channels, axis=1, keepdims=True), 1e-12)
    gains = np.abs(np.conjugate(h) @ codebook) ** 2
    snr_linear = 10.0 ** (snr_db / 10.0)
    methods = []
    for name, choices in (("adaptive_joint", adaptive_choices), ("fixed_joint", fixed_choices)):
        assignment, sum_rate, min_rate = select_joint(gains, choices, snr_linear)
        methods.append({
            "method": name, "sum_se": sum_rate, "min_user_se": min_rate,
            "candidate_probes": int(sum(len(c) for c in choices)),
            "per_user_k": ";".join(str(len(c)) for c in choices),
        })

    _, score_sum, score_min = select_joint(
        gains, adaptive_choices, snr_linear, score_probs=probabilities
    )
    methods.append({
        "method": "score_only_adaptive_candidates", "sum_se": score_sum,
        "min_user_se": score_min, "candidate_probes": int(sum(adaptive_ks)),
        "per_user_k": ";".join(str(int(k)) for k in adaptive_ks),
    })
    full_asgn = full_assignments(users, n_beams)
    user_rates, sum_rates = rates_for_assignments(gains, full_asgn, snr_linear)
    oracle_idx = int(np.argmax(sum_rates))
    methods.append({
        "method": "full_codebook_joint_oracle", "sum_se": float(sum_rates[oracle_idx]),
        "min_user_se": float(user_rates[oracle_idx].min()),
        "candidate_probes": users * n_beams,
        "per_user_k": ";".join([str(n_beams)] * users),
    })
    oracle = float(sum_rates[oracle_idx])
    for row in methods:
        row["retention_pct"] = 100.0 * float(row["sum_se"]) / max(oracle, 1e-12)
        row["budget"] = budget
    return methods


def unique_point_predictions(saved: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    logits = saved["logits"].reshape(-1, saved["logits"].shape[-1])
    cidx = saved["channel_indices"].reshape(-1).astype(np.int64)
    unique, first = np.unique(cidx, return_index=True)
    return logits[first], unique


def run_seed(
    cache: dict,
    seed: int,
    users_counts: Iterable[int],
    snapshots: int,
    target_ks: Iterable[int],
    max_k: int,
    snr_db: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    seed_dir = ARTIFACTS / f"seed_{seed}"
    with np.load(seed_dir / "validation_predictions.npz") as val:
        temp, val_nll = fit_temperature(val["logits"], val["truth"])
    with np.load(seed_dir / "predictions.npz") as test:
        logits, point_ids = unique_point_predictions(test)
    rng = np.random.default_rng(20261212 + seed)
    records: list[dict[str, float | int | str]] = []
    for n_users in users_counts:
        draws = min(snapshots, len(point_ids) // n_users)
        sampled = rng.choice(point_ids, size=(draws, n_users), replace=False)
        point_to_logit = {int(point): i for i, point in enumerate(point_ids)}
        for group_id, ids in enumerate(sampled):
            logit_ids = [point_to_logit[int(x)] for x in ids]
            group_logits = logits[logit_ids]
            group_channels = cache["channels"][ids]
            for k in target_ks:
                if k < n_users or k > max_k:
                    continue
                for method_result in evaluate_one(
                    group_logits, group_channels, cache["codebook"], temp,
                    k, max_k, snr_db,
                ):
                    records.append({
                        "seed": seed, "snapshot": group_id, "users": n_users,
                        "target_k": k, "temperature": temp, **method_result,
                    })
    return pd.DataFrame(records), {"seed": seed, "temperature": temp, "validation_nll": val_nll}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots", type=int, default=100,
                        help="unique spatial snapshots per seed and user count")
    parser.add_argument("--users", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--target-k", type=int, nargs="+", default=[3, 5],
                        help="total budget is users times target-k")
    parser.add_argument("--max-k", type=int, default=5)
    parser.add_argument("--snr-db", type=float, default=10.0)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    if not CACHE.exists():
        raise FileNotFoundError(f"Expected project cache: {CACHE}")
    with CACHE.open("rb") as f:
        cache = pickle.load(f)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    frames, calibration = [], []
    for seed in args.seeds:
        frame, cal = run_seed(
            cache, seed, args.users, args.snapshots, args.target_k,
            args.max_k, args.snr_db,
        )
        frames.append(frame)
        calibration.append(cal)
    result = pd.concat(frames, ignore_index=True)
    result.to_csv(OUTPUT / "snapshot_results.csv", index=False)
    summary = result.groupby(["users", "target_k", "method"], as_index=False).agg(
        n_snapshots=("sum_se", "size"),
        mean_sum_se=("sum_se", "mean"), std_sum_se=("sum_se", "std"),
        mean_min_user_se=("min_user_se", "mean"), std_min_user_se=("min_user_se", "std"),
        mean_candidates=("candidate_probes", "mean"), std_candidates=("candidate_probes", "std"),
        mean_retention_pct=("retention_pct", "mean"), std_retention_pct=("retention_pct", "std"),
    )
    summary.to_csv(OUTPUT / "summary.csv", index=False)
    protocol = {
        "method": "validation-temperature-calibrated, conflict-feasible, shared-budget adaptive shortlist; exact joint sum-SE assignment",
        "baseline": "fixed per-user Top-K joint assignment, score-only assignment on adaptive candidates, exhaustive distinct-beam joint oracle",
        "calibration": "one scalar temperature selected by minimum validation negative log-likelihood per GRU seed",
        "adaptive_rule": "find minimum-cost Top-K prefixes that admit distinct beams, then greedily allocate remaining slots to the largest next-beam posterior mass",
        "objective": "equal-power sum spectral efficiency with cross-user DFT-beam leakage",
        "scenario": "DeepMIMO v4.0.3 O1_28 BS3, receiver-row-disjoint test points",
        "snapshots_per_seed_and_user_count": args.snapshots,
        "users": args.users, "total_budget_multipliers": args.target_k,
        "max_candidates_per_user": args.max_k, "snr_db": args.snr_db,
        "seeds": args.seeds, "calibration_by_seed": calibration,
        "limitations": [
            "synthetic spatial receiver groups, not timestamped simultaneous-user traces",
            "target channels are used to choose among probed candidates and in the exhaustive oracle",
            "candidate count is a proxy for probe cost and excludes training, feedback, switching, and scheduler compute",
            "exact combinatorial assignment is intended for small user groups",
        ],
        "files": ["snapshot_results.csv", "summary.csv", "protocol.json"],
    }
    (OUTPUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"Saved {len(result)} method rows to {OUTPUT}")


if __name__ == "__main__":
    main()
