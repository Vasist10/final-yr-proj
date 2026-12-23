# Confirmatory tile-split protocol (locked before evaluation)

**Status:** protocol fixed before generating or evaluating the new splits. The conference and journal LaTeX drafts are out of scope and must not be edited.

## Question and estimand

On receiver samples in previously unseen guarded spatial tiles, does the learned Top-8 shortlist improve a local beam tracker over a training-frequency Top-8 shortlist, at a comparable post-warm-up measurement budget? Compare both hybrids with a periodic re-sweeping tracker. The primary outcomes are Top-1 selected-beam accuracy and actual beam measurements per scored receiver point. Spectral-efficiency retention is not a primary endpoint for this run.

The paired unit is one scored receiver sample in one held-out segment. For each split, stride, noise draw, and GRU training seed, all methods use the same scored sample IDs and the same per-point/per-beam measurement-noise realization. Report paired accuracy differences in percentage points within each split for 0 dB and 3 dB noise:

1. GRU hybrid minus its validation-budget-matched tracker.
2. Training-frequency hybrid minus its validation-budget-matched tracker.
3. GRU hybrid minus training-frequency hybrid.

For each split, first calculate each paired difference for each model-seed/noise-seed run, then report the mean and descriptive standard deviation over those paired runs. At 0 dB, duplicated noise-seed draws are collapsed; training seeds remain separate. Do not pool receiver points or spatial splits to manufacture a smaller uncertainty estimate.

## New spatial splits and eligibility

- Generate guarded spatial splits with 20 m test tiles and a 5 m exclusion band, using new tile seeds **2033, 2034, and 2035**.
- A split is eligible only if its stride-10 test set contains at least **150 scored targets** (`cidx_test[:,0]` count). Check this count before training or inspecting any method performance. If a seed fails, replace it with the next integer seed, starting at 2036, until three eligible splits are obtained; record every screened seed and the count.
- The three qualifying test splits are fixed before model training. Report target counts by stride and pairwise overlap in held-out tile IDs. These are repeated random spatial partitions of one ray-traced site, not independent sites.
- Train one stride-specific GRU on each split's training partition. Use model seeds **42, 123, and 456** on every split. The model architecture, features, loss, optimizer, epoch limit, checkpoint rule, and all other training settings remain those in the saved matched-experiment pipeline. No test data enter training or tracker selection.

## Common startup and warm-up

Use the existing 10-sample history length and stride-matched windows. For each contiguous held-out test segment:

1. At the first sampled point, perform a 32-beam measured sweep. This establishes the initial beam and is reported as **startup cost**, not included in post-warm-up probes per point.
2. At each of the next **nine** sampled points, every method follows the same common warm-up rule: measure the current beam and its two circular neighbors (three beams total), then choose the maximum measured-power beam. These nine updates complete a common ten-sample history. Report their probe count separately as **warm-up cost**.
3. Begin scoring at the first target with a saved GRU prediction after this ten-sample history. Score only target IDs available to all methods (`cidx_test[:,0]`); stop at the final such target in each segment. Every scored ID must appear exactly once per method.

Report startup sweeps and warm-up probes both as totals and amortized per scored target. Also report their sum separately from the **post-warm-up probes per scored point**, which is the budget used to match the tracker. This avoids folding common initialization cost into one method's algorithmic budget.

## Compared methods

All three methods use measured powers to select among candidates; true labels are consulted only after selection to score accuracy.

1. **GRU hybrid, h=1:** at each scored target, probe the union of that model seed's predicted Top-8 beams and the current beam plus/minus one circular neighbor. Select the highest measured-power candidate.
2. **Training-frequency hybrid, h=1:** identical update rule, replacing the GRU Top-8 with the eight most frequent beam labels among unique training target points for that split/stride. Resolve ties by ascending beam index. No validation/test labels enter this list.
3. **Periodic re-sweeping tracker:** during scored points, probe either all 32 beams on the configured periodic sweep step or the current beam and its two neighbors. Search periods **N=2 through 50 inclusive**. At a sweep, select the maximum measured-power beam; at other steps, select the best local neighbor.

The two hybrids and tracker begin scored operation from the same beam state produced by the common startup and warm-up on each paired measurement realization. No true label initializes or updates the tracker state.

## Validation selection and frozen test protocol

For each split and stride, estimate each hybrid's **post-warm-up** validation probe rate over the shared validation target IDs and GRU model seeds. For each hybrid separately, choose the periodic tracker period N on validation data by maximizing validation Top-1 accuracy subject to tracker validation probes per scored point being no greater than that hybrid's validation rate. If several periods tie, choose the lowest probe rate, then the smaller N. Freeze that period before evaluating test data. Do not change N based on test accuracy or test cost. Report the selected N and the realized test probe rate beside each result; do not retune if test rates differ from validation rates.

## Measurement noise and paired execution

- Evaluate **0 dB** (unperturbed power) and **3 dB standard deviation**.
- At 3 dB, multiply each beam's true linear gain at each sampled point by `10**(epsilon_db/10)`, where epsilon is independent zero-mean Gaussian noise in dB.
- Use noise seeds **101, 202, 303, 404, and 505**. For a given split/stride/noise seed, use one shared noise tensor for both hybrids and the tracker, for every GRU training seed. At 0 dB, retain one copy of the identical realization.
- This is a paired, simplified beam-power measurement perturbation. Do not describe it as a finite-pilot receiver simulation or hardware measurement.

## Required checks and reporting

- Assert identical scored target IDs and counts for all methods; assert all are after the shared warm-up.
- Assert validation tracker choice satisfies the hybrid's validation probe budget and remains frozen on test.
- Save seed-specific test-logit hashes and verify saved metric replay against each `result.json` before hybrid evaluation.
- Assert all beam updates use only measured-power argmax within the candidate set; labels are used only for post-selection accuracy scoring.
- Save per-split counts, validation-selected N values, post-warm-up and startup/warm-up probe costs, each method's accuracy by seed/noise draw, and paired differences for the three contrasts above.
- Do not modify either paper draft or make an acceptance/novelty claim from this experiment alone.

## Amendment, 13 Dec 2026

Made before any tracker or hybrid evaluation on splits 2033–2035, with GRU test
metrics not inspected. The re-sweeping tracker may use half-width 1 or 2.
Half-width and period N (2–50) are both chosen on validation data, maximizing
Top-1 accuracy within the hybrid's post-warm-up probe budget, then frozen for
test. Ties go to the lowest probe rate, then the smaller N, then the smaller
half-width. This replaces the half-width-1-only tracker above.
