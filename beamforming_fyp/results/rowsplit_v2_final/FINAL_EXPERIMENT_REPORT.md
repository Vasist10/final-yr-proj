# Final Experiment Report

## Dataset and split

Scenario: O1_28; transmitter set: BS3; antennas/beams: 32/32.
History/horizon: 10/5; split by complete receiver rows; split seed 42.
Windows: train 24729, validation 8355, test 12699; test beam predictions 63495.
Leakage checks: split row IDs are disjoint; dataset builder splits rows before windows; normalization statistics come from training inputs only.

## Main results

```text
      model  n_seeds  top1_mean  top1_std  top3_mean  top3_std  misalignment_mean  misalignment_std  se_mean   se_std  se_retention_mean  se_retention_std  mean_circular_beam_index_error_mean  mean_circular_beam_index_error_std  median_circular_beam_index_error_mean  median_circular_beam_index_error_std  parameter_count_mean  parameter_count_std  training_seconds_mean  training_seconds_std
transformer        5   0.739973  0.007895   0.909980  0.002624           0.260027          0.007895 2.589578 0.011625           0.885762          0.003976                             0.804309                            0.008399                                    0.0                                   0.0             1070882.0                  0.0             305.033217              2.262610
       lstm        5   0.775387  0.002958   0.922466  0.003609           0.224613          0.002958 2.661783 0.004745           0.910460          0.001623                             0.760967                            0.006587                                    0.0                                   0.0              476194.0                  0.0             215.628714             15.926953
        gru        5   0.779819  0.006455   0.929062  0.007162           0.220181          0.006455 2.674129 0.007063           0.914683          0.002416                             0.743230                            0.010230                                    0.0                                   0.0              376098.0                  0.0             216.458419             30.714940
```

## Per-horizon accuracy

```text
      model  step  top1_mean  top1_std  top3_mean  top3_std
        gru     1   0.781825  0.005953   0.928892  0.007528
        gru     2   0.780124  0.006244   0.928640  0.007135
        gru     3   0.779841  0.006330   0.928640  0.007123
        gru     4   0.778770  0.006612   0.928467  0.007759
        gru     5   0.778534  0.007255   0.930672  0.006527
       lstm     1   0.776282  0.002429   0.921962  0.002953
       lstm     2   0.775557  0.003237   0.921836  0.003115
       lstm     3   0.775872  0.002775   0.923096  0.004246
       lstm     4   0.774801  0.003069   0.922640  0.003886
       lstm     5   0.774423  0.003600   0.922797  0.004060
transformer     1   0.742310  0.007688   0.908812  0.002774
transformer     2   0.741287  0.007814   0.909079  0.003053
transformer     3   0.739838  0.007502   0.909977  0.003088
transformer     4   0.738720  0.008253   0.910607  0.002915
transformer     5   0.737712  0.008348   0.911426  0.002830
```

## Exhaustive baseline

```text
         baseline  top1  top3       se  windows  horizons  beam_predictions
exhaustive_search   1.0   1.0 2.923559    12699         5             63495
```

## Top-K, confidence, robustness, and latency outputs

Top-K mean and standard deviation across seeds:

```text
      model  k  accuracy_mean  accuracy_std  se_mean   se_std  search_reduction_mean  search_reduction_std  se_retention_mean  se_retention_std
        gru  1       0.779819      0.006455 2.674129 0.007063                0.96875                   0.0           0.914683          0.002416
        gru  3       0.929062      0.007162 2.846935 0.010590                0.90625                   0.0           0.973791          0.003622
        gru  5       0.980490      0.001942 2.898218 0.002003                0.84375                   0.0           0.991332          0.000685
       lstm  1       0.775387      0.002958 2.661783 0.004745                0.96875                   0.0           0.910460          0.001623
       lstm  3       0.922466      0.003609 2.841078 0.003944                0.90625                   0.0           0.971787          0.001349
       lstm  5       0.980931      0.000621 2.899631 0.000797                0.84375                   0.0           0.991815          0.000273
transformer  1       0.739973      0.007895 2.589578 0.011625                0.96875                   0.0           0.885762          0.003976
transformer  3       0.909980      0.002624 2.821370 0.005449                0.90625                   0.0           0.965046          0.001864
transformer  5       0.978518      0.002894 2.899138 0.002993                0.84375                   0.0           0.991647          0.001024
```

Validation-selected confidence gate averaged across seeds:

```text
      model  threshold  test_accepted_percentage  test_fallback_percentage  test_accepted_accuracy  hybrid_accuracy_with_exhaustive_fallback  hybrid_se  average_beams_searched  search_reduction
        gru   0.953635                  3.525947                 96.474053                0.910339                                  0.995959   2.918157               30.906956          0.034158
       lstm   0.917104                 12.595007                 87.404993                0.888382                                  0.985823   2.907386               28.095548          0.122014
transformer   0.929109                  6.116387                 93.883613                0.954323                                  0.997055   2.921311               30.103920          0.059253
```

Input-noise robustness mean and standard deviation:

```text
      model  noise_std_m  top1_mean  top1_std  top3_mean  top3_std  se_mean   se_std
        gru          0.0   0.779819  0.006455   0.929062  0.007162 2.674129 0.007063
        gru          0.1   0.598687  0.043346   0.875272  0.028537 2.241383 0.120132
        gru          0.5   0.228843  0.084991   0.454915  0.128506 1.047812 0.313334
        gru          1.0   0.148991  0.061861   0.315121  0.101739 0.728957 0.253921
       lstm          0.0   0.775387  0.002958   0.922466  0.003609 2.661783 0.004745
       lstm          0.1   0.507479  0.048440   0.794699  0.028309 1.986565 0.137407
       lstm          0.5   0.200828  0.056943   0.426745  0.087472 0.946182 0.216185
       lstm          1.0   0.133122  0.036404   0.297334  0.067125 0.670607 0.156341
transformer          0.0   0.739973  0.007895   0.909980  0.002624 2.589578 0.011625
transformer          0.1   0.363414  0.050196   0.683430  0.063028 1.562024 0.149958
transformer          0.5   0.133582  0.016400   0.311048  0.050711 0.694424 0.087832
transformer          1.0   0.090458  0.022983   0.220074  0.050575 0.488489 0.118991
```

Latency and model size averaged across seeds:

```text
      model  single_sample_p50_ms  single_sample_p95_ms  single_sample_p99_ms  batch256_p50_ms  parameter_count  model_size_mb
        gru               2.01252              4.418363              4.844133          6.92817         376098.0       1.434700
       lstm               1.25057              4.836960              5.400551          9.04861         476194.0       1.816536
transformer               3.18236              4.722500              5.751246          6.99262        1070882.0       4.085091
```

Each row uses the canonical test fingerprint recorded in `manifests/split_manifest.json`. Confidence thresholds are selected on validation data; the hybrid's fallback is exhaustive search.

## Calibration

Test-set expected calibration error is included in `main/main_results.csv`; the reliability diagram is in `plots/reliability_diagram.png`.
Circular beam-index distance is also reported. Physical angular error is omitted because this setup does not establish a validated mapping from the DFT beam index to azimuth angle.

## Ablations

```text
     experiment  history_length     features     top1     top3       se
   features/vxy              10       [2, 3] 0.220836 0.530514 0.964585
    features/xy              10       [0, 1] 0.769352 0.933396 2.665831
features/xy_vxy              10 [0, 1, 2, 3] 0.783353 0.923191 2.674666
     history/10              10 [0, 1, 2, 3] 0.783353 0.923191 2.674666
      history/5               5 [0, 1, 2, 3] 0.783463 0.938972 2.680454
```

The 15- and 20-step history jobs are explicitly skipped because the versioned canonical windows store only 10 history samples.

## Status and limitations

The master ledger records every experiment as completed, running, failed, or skipped. Spatial holdout is skipped because the current canonical cache does not retain spatial region IDs. Last-beam and constant-velocity baselines are skipped because the canonical artifacts lack historical beam labels and the geometric-to-codebook mapping has not been validated. Confidence thresholds are selected on validation data; exhaustive fallback is labeled separately.
Run-state totals at report generation: completed: 150, skipped: 5.

## Reproducibility

Seeds: 42, 123, 456, 789, 2026.
Command: `python run_full_experiment.py` from `D:\vid-to-audio\beamforming_fyp`.
Python: 3.11.9; PyTorch: 2.11.0+cu128; device: cuda.
Artifacts are written under `results/rowsplit_v2_final/`; checkpoints are saved after each epoch and resume on restart.