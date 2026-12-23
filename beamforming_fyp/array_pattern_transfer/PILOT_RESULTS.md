# Pilot results: spatial leakage and array mismatch

This is a screening experiment on the same `rowsplit_v3_causal` DeepMIMO
O1_28 BS3 cache and five-seed GRU outputs used for the current paper. It is not
a full-wave antenna simulation, a measurement, or a novelty result.

## Cache geometry and split

The verified cache contains 47,589 receiver positions across 129 rows. Adjacent
within-row spacing is median 0.2000 m (10th percentile 0.1000 m, 90th
percentile 0.2000 m; range 0.1000–0.2004 m). Thus the commonly cited 20 cm
spacing is representative of this cache, although not every adjacent step is
exactly 20 cm.

In the saved row-disjoint split, each test position is still close to training
positions: nearest-training-point distance is median 2.2 m (p10 1.1 m, p90
5.8 m, maximum 8.8 m). Row-disjoint therefore does not mean spatially
independent. The 5 m tile split also has close cross-boundary neighbors
(median 1.6 m, p10 0.4 m). The 10 m and 20 m tile splits increase the medians
to 3.2 m and 5.8 m, respectively, but do not impose a guard band, so edge
neighbors remain possible.

## Strong persistence baseline

On the saved row test set, reusing the last observed ideal beam and including
its nearest beam-index neighbors gives Top-1/3/5 inclusion of 91.78%, 96.47%,
and 97.53%. Its Top-1/3/5 channel-informed spectral-efficiency retention is
98.16%, 99.38%, and 99.67%. This baseline requires one ideal beam label at the
end of the history, so its measurement cost must be stated; it is nevertheless
a strong persistence reference for future comparisons. Replaying the saved v3
GRU logits gives 78.15%/93.07%/98.09% inclusion and 91.52%/97.43%/99.15%
retention at K=1/3/5 (means across seeds). The paper's stored evaluation
aggregates are 78.17%/93.06%/98.09% and 91.53%/97.43%/99.15%, respectively.
The tiny replay-vs-summary differences (at most 0.02 percentage points) amount
to a few predictions per seed; regenerate prediction arrays and summaries
from one evaluation pass before submission.
The pilot's position-extrapolation plus 5-NN baseline is substantially weaker
(61.94% Top-1 inclusion); it does not match the GRU.

The earlier 77.97% Top-1 figure came from `rowsplit_v2_final` artifacts and
was inadvertently paired with the v3 paper in the first pilot. The v2 and v3
caches have identical channel arrays, codebook, row IDs, target beam labels,
and channel indices, but their input windows differ in the horizontal
coordinate-difference feature by up to 0.20 m. V3 is explicitly documented as
using causal coordinate differences, so the v3 replay is the appropriate
comparison to the current paper.

## Impaired-array go/no-go screen

The same five saved GRU logit sets were kept fixed and evaluated against
target-channel gains under synthetic changes to the DFT weights. Values below
are mean ± sample standard deviation across seeds; retention is normalized to
the exhaustive search under the same modified weights.

| Synthetic codebook change | Top-1 / Top-3 / Top-5 inclusion | Top-1 / Top-3 / Top-5 SE retention |
| --- | --- | --- |
| Ideal DFT | 78.15±0.74 / 93.07±0.89 / 98.09±0.07% | 91.52±0.31 / 97.43±0.41 / 99.15±0.02% |
| 3-bit phase quantization | 78.05±0.60 / 93.00±0.88 / 98.13±0.07% | 91.32±0.30 / 97.41±0.40 / 99.16±0.02% |
| 2-bit phase quantization | 77.47±0.63 / 92.57±0.87 / 98.02±0.08% | 90.79±0.31 / 97.17±0.41 / 99.06±0.03% |
| 10° phase / 1 dB RMS element errors | 78.28±0.70 / 93.06±0.88 / 98.08±0.07% | 91.60±0.29 / 97.45±0.40 / 99.15±0.02% |
| Toy −15 dB nearest-neighbor coupling | 78.25±0.72 / 93.14±0.88 / 98.11±0.07% | 91.56±0.30 / 97.45±0.40 / 99.15±0.02% |
| Combined 3-bit + errors + coupling | 78.46±0.58 / 93.19±0.87 / 98.19±0.07% | 91.66±0.27 / 97.50±0.39 / 99.17±0.02% |

The ideal-array best-beam label changes by 2.1%, 4.4%, 1.1%, 0.4%, and 2.8%
in those five impairment cases, respectively. Despite the modest Top-1 effect,
Top-5 retention remains between 99.06% and 99.17%. This does not support a
strong recovery problem under these particular analytic perturbations: the
screen is a **no-go for claiming pattern-transfer value from this toy model
alone**. It does not rule out more consequential changes from realistic
embedded element patterns or full-wave simulated arrays.

## Measurement-budgeted beam tracker

The periodic re-sweep tracker was evaluated on the same v3 stride-1 target
indices as the GRU's first forecast step: 12,699 samples. Each row begins with
a full 32-beam sweep, uses local neighborhoods of half-width 1 (3 beams) or 2
(5 beams), and optionally repeats a full sweep every N tracker updates. Probe
counts include the initialization and all updates during the 10-sample history
warm-up; scores include only targets with a valid 10-sample history and
five-step label horizon. GRU points are the first of its five forecast steps.

The stride-1 matched-target GRU curve for K=1...8 is saved in
`gru_k_curve_t1.csv`; the tracker measurements are saved in
`tracker_sweep_results.csv`. The exploratory two-panel chart is
`tracker_gru_tradeoff_row_split_pilot.svg`. GRU error bars show five-seed
standard deviation. Tracker points are single deterministic test-set results.

Representative stride-1 tracker points are:

| Half-width | Re-sweep N | Measurements per target | Top-1 accuracy | SE retention |
| ---: | ---: | ---: | ---: | ---: |
| 1 | Never | 3.13 | 88.76% | 95.52% |
| 1 | 20 | 4.56 | 92.23% | 97.52% |
| 1 | 10 | 6.04 | 95.38% | 98.97% |
| 1 | 5 | 9.02 | 97.53% | 99.59% |
| 2 | Never | 5.16 | 89.98% | 95.83% |
| 2 | 20 | 6.50 | 93.63% | 97.98% |
| 2 | 10 | 7.88 | 96.32% | 99.23% |
| 2 | 5 | 10.66 | 98.30% | 99.81% |

On these targets, the stride-1 GRU curve is above most tracker points at
comparable costs. For example, GRU K=3 gives 93.04% inclusion and 97.43% SE
retention at three beam candidates, while the no-resweep half-width-1 tracker
uses 3.13 probes and gives 88.76%/95.52%. Frequent sweeps improve tracking but
raise its cost. At the higher-cost half-width-2, N=5 point, retention exceeds
GRU K=8 but costs 10.66 probes versus 8 and has lower accuracy. This is an
encouraging row-split pilot, not the final claim: the test set is not guarded
spatially and position-report uplink cost is absent.

Stride 5 and 10 tracker runs use hypothetical decimated histories and have no
stride-matched GRU yet. They must not be used to compare against the existing
stride-1 network. Retrain at those strides, score identical target indices,
and repeat on guarded spatial holdouts before claiming a communications
contribution. The local candidate gains are also assumed to be measured
perfectly.

## Spatial block diagnostic (not a learned-model evaluation)

For completeness, the script also evaluates only the simple lookup and
last-beam baselines on spatial-block splits. The existing GRU was trained on
the row split and is not evaluated on these blocks, since doing so would leak
nearby training locations. Use these diagnostics to design guarded spatial
splits, then retrain before reporting a learned-model result.

| Tile width | Test windows | Nearest train distance, median (p10) | 5-NN Top-1/3/5 inclusion | Last-beam Top-1/3/5 inclusion |
| --- | ---: | ---: | --- | --- |
| 5 m | 8,895 | 1.6 m (0.4 m) | 76.79 / 93.38 / 93.94% | 89.91 / 95.65 / 97.33% |
| 10 m | 7,278 | 3.2 m (0.7 m) | 62.92 / 90.82 / 92.07% | 88.57 / 97.07 / 98.50% |
| 20 m | 7,518 | 5.8 m (1.4 m) | 58.98 / 88.47 / 90.91% | 89.78 / 95.61 / 97.37% |

The held-out row split already shows the last-beam local tracker outperforming
the position-only 5-NN baseline by a wide margin. Spatial tile results remain
diagnostic only: they use simple baselines, have no guard band, and do not
evaluate a learned model trained on a matching split.

## Decision and next experiment

Do not invest in the path-direction predictor or an openEMS array on the
strength of this pilot. The more promising software-only question is when
position-based shortlisting improves on a beam tracker at the same measurement
budget. The tracker is stable across these sampled strides but does not match
GRU Top-3 retention at stride 1; this is preliminary because the stride-5/10
GRU comparison is not training-matched. The next experiment should train GRUs
on stride-matched histories and evaluate both methods on guarded spatial
holdouts, counting the tracker's initialization sweep and probe measurements.
Only then decide whether a communications conference paper has a defensible
result beyond the current same-scenario model comparison.

All array mismatch here is synthetic: the toy coupling is a fixed nearest-
neighbor matrix and the phase/gain errors are one random realization. No
embedded element pattern or inter-element geometry was modeled. The retained
scores also assume the target channel is known to select the best beam in the
shortlist, as in the original idealized metric.
