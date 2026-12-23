# Final Experiment Report

## Dataset and split

Scenario: O1_28; transmitter set: BS3; antennas/beams: 32/32.
History/horizon: 10/5; split by complete receiver rows; split seed 42.
Windows: train 24729, validation 8355, test 12699; test beam predictions 63495.
Leakage checks: split row IDs are disjoint; dataset builder splits rows before windows; normalization statistics come from training inputs only.

## Main results

```text
      model  n_seeds  top1_mean  top1_std  top3_mean  top3_std  misalignment_mean  misalignment_std  se_mean   se_std  se_retention_mean  se_retention_std  mean_circular_beam_index_error_mean  mean_circular_beam_index_error_std  median_circular_beam_index_error_mean  median_circular_beam_index_error_std  parameter_count_mean  parameter_count_std  training_seconds_mean  training_seconds_std
transformer        5   0.740411  0.005269   0.910645  0.002587           0.259589          0.005269 2.590767 0.009976           0.886169          0.003412                             0.801276                            0.011934                                    0.0                                   0.0             1070882.0                  0.0             924.131803             15.552398
       lstm        5   0.775447  0.002221   0.924044  0.006596           0.224553          0.002221 2.661123 0.004889           0.910234          0.001672                             0.758283                            0.004144                                    0.0                                   0.0              476194.0                  0.0             605.757157             16.205047
        gru        5   0.781655  0.007383   0.930628  0.008949           0.218345          0.007383 2.675875 0.008906           0.915280          0.003046                             0.744553                            0.011280                                    0.0                                   0.0              376098.0                  0.0             543.642776             43.676293
```

## Per-horizon accuracy

```text
      model  step  top1_mean  top1_std  top3_mean  top3_std
        gru     1   0.783558  0.006810   0.930420  0.009286
        gru     2   0.782014  0.007358   0.930357  0.009156
        gru     3   0.781747  0.007211   0.930435  0.008437
        gru     4   0.780660  0.007481   0.930971  0.008714
        gru     5   0.780298  0.008125   0.930955  0.009282
       lstm     1   0.777006  0.001815   0.924152  0.006123
       lstm     2   0.775400  0.002464   0.923679  0.006237
       lstm     3   0.776313  0.003004   0.924608  0.007240
       lstm     4   0.774108  0.002654   0.923774  0.006647
       lstm     5   0.774407  0.002566   0.924010  0.006999
transformer     1   0.743066  0.005996   0.910969  0.002595
transformer     2   0.741003  0.004707   0.910402  0.002651
transformer     3   0.740909  0.005700   0.910702  0.002641
transformer     4   0.739350  0.005593   0.910686  0.002654
transformer     5   0.737727  0.004939   0.910465  0.002555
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
        gru  1       0.781655      0.007383 2.675875 0.008906                0.96875                   0.0           0.915280          0.003046
        gru  3       0.930628      0.008949 2.848468 0.011947                0.90625                   0.0           0.974315          0.004086
        gru  5       0.980921      0.000703 2.898792 0.000675                0.84375                   0.0           0.991528          0.000231
       lstm  1       0.775447      0.002221 2.661123 0.004889                0.96875                   0.0           0.910234          0.001672
       lstm  3       0.924044      0.006596 2.842259 0.006212                0.90625                   0.0           0.972191          0.002125
       lstm  5       0.981167      0.001651 2.898700 0.002005                0.84375                   0.0           0.991497          0.000686
transformer  1       0.740411      0.005269 2.590767 0.009976                0.96875                   0.0           0.886169          0.003412
transformer  3       0.910645      0.002587 2.824891 0.003510                0.90625                   0.0           0.966251          0.001201
transformer  5       0.981759      0.004223 2.902901 0.004701                0.84375                   0.0           0.992934          0.001608
```

Validation-selected confidence gate averaged across seeds:

```text
      model  threshold  test_accepted_percentage  test_fallback_percentage  test_accepted_accuracy  hybrid_accuracy_with_exhaustive_fallback  hybrid_se  average_beams_searched  search_reduction
        gru   0.944000                  5.125758                 94.874242                0.933730                                  0.994755   2.916287               30.411015          0.049656
       lstm   0.916576                 12.390267                 87.609733                0.891257                                  0.986440   2.907738               28.159017          0.120031
transformer   0.929068                  6.898181                 93.101819                0.954845                                  0.996973   2.921034               29.861564          0.066826
```

Input-noise robustness mean and standard deviation:

```text
      model  noise_std_coordinate_units  top1_mean  top1_std  top3_mean  top3_std  se_mean   se_std
        gru                         0.0   0.781655  0.007383   0.930628  0.008949 2.675875 0.008906
        gru                         0.1   0.583504  0.035832   0.870302  0.023154 2.205289 0.096451
        gru                         0.5   0.167585  0.056439   0.366057  0.092912 0.829897 0.225882
        gru                         1.0   0.099661  0.033929   0.234853  0.057894 0.538159 0.143636
       lstm                         0.0   0.775447  0.002221   0.924044  0.006596 2.661123 0.004889
       lstm                         0.1   0.515688  0.035647   0.801250  0.015901 2.011027 0.096656
       lstm                         0.5   0.203707  0.053082   0.433996  0.082886 0.963502 0.204327
       lstm                         1.0   0.132851  0.035011   0.301142  0.059774 0.669249 0.145133
transformer                         0.0   0.740411  0.005269   0.910645  0.002587 2.590767 0.009976
transformer                         0.1   0.331191  0.087395   0.658291  0.106953 1.468159 0.282505
transformer                         0.5   0.123106  0.036988   0.289535  0.066593 0.646689 0.163166
transformer                         1.0   0.103274  0.029231   0.228752  0.046296 0.524260 0.124955
```

Latency and model size averaged across seeds:

```text
      model  single_sample_p50_ms  single_sample_p95_ms  single_sample_p99_ms  batch256_p50_ms  parameter_count  model_size_mb
        gru               4.47777              6.261946              7.952499          9.61112         376098.0       1.434700
       lstm               4.47062              6.243723              7.632382          9.51659         476194.0       1.816536
transformer              11.39582             13.857813             16.287628         12.35689        1070882.0       4.085091
```

Each row uses the canonical test fingerprint recorded in `manifests/split_manifest.json`. Confidence thresholds are selected on validation data; the hybrid's fallback is exhaustive search.

## Calibration

Test-set expected calibration error is included in `main/main_results.csv`; the reliability diagram is in `plots/reliability_diagram.png`.
Circular beam-index distance is also reported. Physical angular error is omitted because this setup does not establish a validated mapping from the DFT beam index to azimuth angle.

## Ablations

```text
     experiment  seed  history_length     features     top1     top3       se
    features/xy    42              10       [0, 1] 0.769352 0.933396 2.665831
    features/xy   123              10       [0, 1] 0.775557 0.929617 2.672213
    features/xy   456              10       [0, 1] 0.763855 0.929711 2.659746
   features/vxy    42              10       [2, 3] 0.212552 0.465690 0.957804
   features/vxy   123              10       [2, 3] 0.212552 0.530514 0.957804
   features/vxy   456              10       [2, 3] 0.212552 0.530514 0.957804
features/xy_vxy    42              10 [0, 1, 2, 3] 0.780077 0.924813 2.673347
features/xy_vxy   123              10 [0, 1, 2, 3] 0.791070 0.942893 2.685078
features/xy_vxy   456              10 [0, 1, 2, 3] 0.786093 0.936546 2.683506
      history/5    42               5 [0, 1, 2, 3] 0.785400 0.940578 2.672573
      history/5   123               5 [0, 1, 2, 3] 0.776849 0.938231 2.672210
      history/5   456               5 [0, 1, 2, 3] 0.777510 0.936011 2.672654
     history/10    42              10 [0, 1, 2, 3] 0.780077 0.924813 2.673347
     history/10   123              10 [0, 1, 2, 3] 0.791070 0.942893 2.685078
     history/10   456              10 [0, 1, 2, 3] 0.786093 0.936546 2.683506
```

The 15- and 20-step history jobs are explicitly skipped because the versioned canonical windows store only 10 history samples.

## Status and limitations

The master ledger records every experiment as completed, running, failed, or skipped. Spatial holdout is skipped because the current canonical cache does not retain spatial region IDs. Last-beam and constant-velocity baselines are skipped because the canonical artifacts lack historical beam labels and the geometric-to-codebook mapping has not been validated. Confidence thresholds are selected on validation data; exhaustive fallback is labeled separately.
Run-state totals at report generation: completed: 261, skipped: 5.

## Reproducibility

Seeds: 42, 123, 456, 789, 2026.
Command: `python run_full_experiment.py` from `D:\vid-to-audio\beamforming_fyp`.
Python: 3.11.9; PyTorch: 2.11.0+cu128; device: cuda.
Artifacts are written under `results/rowsplit_v3_final/`; checkpoints are saved after each epoch and resume on restart.