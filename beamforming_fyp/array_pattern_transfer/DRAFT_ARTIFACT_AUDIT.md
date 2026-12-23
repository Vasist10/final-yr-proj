# Draft data-provenance audit

Audited on 2026-12-12. The open conference draft is
`O1_28_topk_conference_paper.tex`.

## Open conference draft: v3 provenance

The conference source sets `\graphicspath{{results/rowsplit_v3_final/plots/}}`.
Its three embedded plots resolve to the v3 directory, and
`generate_2_comp_charts.py` explicitly reads only from
`results/rowsplit_v3_final/`:

| Paper content | Source artifact |
| --- | --- |
| Top-K comparison table and seed-level table | `results/rowsplit_v3_final/topk/topk_results.csv` and per-seed `result.json` files |
| Forecast-horizon table | Five v3 per-seed `horizon.csv` files |
| Model size / CUDA timing table | `results/rowsplit_v3_final/latency/latency_results.csv` and saved parameter counts |
| Top-K plot (`2_comp_topk.png`) | v3 Top-K aggregate CSV |
| Forecast-horizon plot (`2_comp_horizon.png`) | v3 per-seed horizon CSV files |
| Resource plot (`2_comp_cost_p99.png`) | v3 latency results CSV |

Conclusion: **the tables and figures currently embedded in the open conference
draft use v3 artifacts.** That draft does not currently contain a position-noise
figure or tracker comparison. The Top-K results independently replayed from
saved logits differ from the summary JSON by at most 0.02 percentage points;
regenerate those paired artifacts together before submission.

## Separate journal draft: stale v2 provenance

`O1_28_journal_paper.tex` is a different draft. Its graphics path explicitly
points to `results/rowsplit_v2_final/plots/`, and its text reports the v2 GRU
values (77.98%, 92.91%, 98.05%). Do not copy its charts or tables into the v3
conference paper without regenerating them. The two caches have the same
channels, codebook, row assignments, target labels, and target channel indices,
but differ in the horizontal coordinate-difference input feature (up to
0.20 m); v3 uses the audited causal feature construction.

## Noise-unit interpretation

The v3 noise evaluator takes sigma in raw coordinate units and divides by the
training feature standard deviations before perturbing normalized inputs. Thus
`sigma=0.1` represents independent 0.1 m position noise and 0.1 m per receiver
index step on the coordinate-difference features. It is not 0.1 normalized
units. The v2 journal plot uses a separate meter-based noise experiment. The
two noise curves must not be mixed. Neither experiment retrains the model with
noise augmentation; both are test-time perturbation checks.

## Paper readiness

The v3 result provenance is now clear, but the current conference draft is not
ready for submission as a communications contribution. The new paid-tracker
comparison is only a row-split pilot, with a stride-1 GRU. It still needs
stride-matched training, guarded spatial holdouts, a fair position-noise and
training-with-noise comparison, and accounting for position-report signaling.
Acceptance cannot be predicted without a chosen venue and its call for papers;
the present experiment set is not yet enough to claim acceptance readiness.
