# Parkinson's EEG motor-severity prediction and explanation stability — report (full_1bc25b03)

## 1. Execution status (completed vs pending)

| stage                | state    | detail                                                                   |
|:---------------------|:---------|:-------------------------------------------------------------------------|
| bootstrap_refits     | complete | {'jobs_run': 1, 'partial_filter': None, 'seconds': 35.6}                 |
| explain              | complete | {'expected': 450, 'first_missing': [], 'missing': 0}                     |
| figures              | complete | {'n_figures': 10}                                                        |
| freeze_protocol      | complete | {}                                                                       |
| ica_sensitivity      | complete | {'n_ica': 111, 'n_shared': 111, 'n_standard': 113, 'status': 'complete'} |
| permute_explanations | complete | {'completed': 100, 'intended': 100}                                      |
| permute_prediction   | complete | {'completed': 1000, 'intended': 1000}                                    |
| predict              | complete | {'expected': 600, 'first_missing': [], 'missing': 0}                     |
| rashomon             | complete | {'expected': 450, 'first_missing': [], 'missing': 0}                     |
| splits               | complete | {'N': 113, 'outer_folds': 5, 'repeats': 10}                              |
| stability            | complete | {'jobs_run': 1, 'partial_filter': None, 'seconds': 2651.5}               |

`implemented`: yes · `tested_synthetic`: see HANDOFF.md · `executed_real`: see status table

## 2. Dataset, target and exclusions

- target: `updrs_part_iii` (MDS-UPDRS-III); definition: MDS-UPDRS Part III total as provided in participants.tsv (one row per participant; the dataset has no sessions and one rest recording per participant). Verified equal to the sum of the 33 Part III items in sourcedata/clinical_data/full_UPDRS_data.tsv for 97/99 participants with complete items (2 differ by +1/+2; provided total used unchanged). Medication state at assessment: NOT documented (unknown). Timing relative to EEG: not stated explicitly; the longitudinal file separates eeg_date from follow-up visits, and follow-up scores are never used.
- inventoried 144, PD 116, included pre-QC 113; exclusions: {'missing_target': 3, 'not_PD': 28}
- missing covariates among included: {'age_years': 0, 'disease_duration_years': 0, 'sex': 0}
- QC: 113 passed, 0 excluded; reasons: {}

## 3. Leakage protections implemented

Participant-level splits only (one supervised row per person); imputation, missing indicators, variance filter, scalers and target standardisation fitted inside every training subset; MLP early stopping uses a separate stopping subset of the fitting participants; candidate membership uses inner-CV losses of outer-training participants only; permutation tests rebuild strata, splits, tuning and models under the shuffled target (see tests/).

## 4. Predictive performance (held-out participants)

| feature_matrix   | model_class     |    MAE |   MAE_ci_low |   MAE_ci_high |   MAE_mean_baseline |   MAE_median_baseline |   skill_vs_mean |   skill_mean_ci_low |   skill_mean_ci_high |   skill_vs_median |   spearman_mean |   r2_mean |   n_participants |
|:-----------------|:----------------|-------:|-------------:|--------------:|--------------------:|----------------------:|----------------:|--------------------:|---------------------:|------------------:|----------------:|----------:|-----------------:|
| band             | elastic_net     |  9.604 |        8.324 |        10.897 |              10.164 |                10.090 |           0.055 |               0.002 |                0.103 |             0.048 |           0.318 |     0.090 |              113 |
| band             | mlp             |  9.502 |        8.271 |        10.842 |              10.164 |                10.090 |           0.065 |              -0.004 |                0.129 |             0.058 |           0.336 |     0.091 |              113 |
| band             | tree            | 10.612 |        9.488 |        11.790 |              10.164 |                10.090 |          -0.044 |              -0.129 |                0.033 |            -0.052 |           0.170 |    -0.101 |              113 |
| channel          | elastic_net     |  9.853 |        8.628 |        11.096 |              10.164 |                10.090 |           0.031 |              -0.031 |                0.086 |             0.024 |           0.306 |     0.051 |              113 |
| channel          | mlp             | 10.157 |        9.002 |        11.403 |              10.164 |                10.090 |           0.001 |              -0.090 |                0.084 |            -0.007 |           0.292 |    -0.014 |              113 |
| channel          | tree            | 10.740 |        9.774 |        11.816 |              10.164 |                10.090 |          -0.057 |              -0.171 |                0.039 |            -0.064 |           0.252 |    -0.171 |              113 |
| channel_cov      | elastic_net     |  9.277 |        8.163 |        10.598 |              10.164 |                10.090 |           0.087 |              -0.006 |                0.164 |             0.081 |           0.414 |     0.121 |              113 |
| covariates       | covariate_ridge |  9.260 |        8.042 |        10.604 |              10.164 |                10.090 |           0.089 |               0.015 |                0.158 |             0.082 |           0.397 |     0.125 |              113 |
| covariates       | elastic_net     |  9.267 |        8.032 |        10.654 |              10.164 |                10.090 |           0.088 |               0.007 |                0.157 |             0.082 |           0.390 |     0.124 |              113 |
| region           | elastic_net     |  9.544 |        8.339 |        10.728 |              10.164 |                10.090 |           0.061 |              -0.004 |                0.119 |             0.054 |           0.359 |     0.106 |              113 |
| region           | mlp             |  9.702 |        8.511 |        10.900 |              10.164 |                10.090 |           0.045 |              -0.030 |                0.116 |             0.039 |           0.329 |     0.068 |              113 |
| region           | tree            | 10.748 |        9.584 |        11.974 |              10.164 |                10.090 |          -0.057 |              -0.156 |                0.021 |            -0.065 |           0.171 |    -0.160 |              113 |

**No EEG model is distinguishable from the training-mean baseline (95% conditional CI includes 0 skill). Explanations below must not be interpreted as signal-bearing.**

### Instrument-range violations of held-out predictions (not clipped)

| feature_matrix   | model_class     |   n_predictions |   n_below_min |   n_above_max |   frac_out_of_range |   n_participants_ever_out |   min_prediction |   max_prediction |
|:-----------------|:----------------|----------------:|--------------:|--------------:|--------------------:|--------------------------:|-----------------:|-----------------:|
| band             | elastic_net     |            1130 |             0 |             0 |               0.000 |                         0 |           14.631 |           38.343 |
| band             | mlp             |            1130 |             0 |             0 |               0.000 |                         0 |            5.290 |           45.017 |
| band             | tree            |            1130 |             0 |             0 |               0.000 |                         0 |            8.375 |           44.800 |
| channel          | elastic_net     |            1130 |             1 |             0 |               0.001 |                         1 |           -3.441 |           42.285 |
| channel          | mlp             |            1130 |             2 |             0 |               0.002 |                         1 |           -0.310 |           49.467 |
| channel          | tree            |            1130 |             0 |             0 |               0.000 |                         0 |            5.800 |           48.833 |
| channel_cov      | elastic_net     |            1130 |             1 |             0 |               0.001 |                         1 |          -16.259 |           46.986 |
| covariates       | covariate_ridge |            1130 |             0 |             0 |               0.000 |                         0 |           13.858 |           49.012 |
| covariates       | elastic_net     |            1130 |             0 |             0 |               0.000 |                         0 |           13.859 |           49.010 |
| region           | elastic_net     |            1130 |             0 |             0 |               0.000 |                         0 |            9.180 |           37.984 |
| region           | mlp             |            1130 |             0 |             0 |               0.000 |                         0 |            1.455 |           42.810 |
| region           | tree            |            1130 |             0 |             0 |               0.000 |                         0 |            9.111 |           48.000 |

### Matched incremental value of EEG over covariates (Elastic Net)

|   mean_diff |   ci_low |   ci_high |   n | comparison                                                          | experiment_id   |
|------------:|---------:|----------:|----:|:--------------------------------------------------------------------|:----------------|
|      -0.010 |   -0.398 |     0.378 | 113 | MAE(cov-only EN) - MAE(cov+channel EN); positive favours adding EEG | core            |

## 5. H1 participant-label permutation test

T_observed = 0.0635; completed permutations 1000 of 1000; p = 0.003996003996003996. Scope: {'classes': ['elastic_net', 'tree'], 'matrices': ['channel', 'region', 'band']}, repeats 1, baseline best_constant (amendment).

## 6. Sampled Rashomon sets (cross-validation-screened; not exhaustive)

| feature_matrix   | model_class   | regime   |   epsilon |   attempted |   failed |   retained |   accept_att |   distinct_oof |
|:-----------------|:--------------|:---------|----------:|------------:|---------:|-----------:|-------------:|---------------:|
| band             | elastic_net   | boot     |     0.050 |     100.000 |        0 |     38.000 |        0.380 |         38.000 |
| band             | elastic_net   | full     |     0.050 |     356.000 |        0 |    156.000 |        0.438 |        106.500 |
| band             | mlp           | boot     |     0.050 |     100.000 |        0 |      9.000 |        0.090 |          9.000 |
| band             | mlp           | full     |     0.050 |     360.000 |        0 |     28.000 |        0.078 |         28.000 |
| band             | tree          | boot     |     0.050 |     100.000 |        0 |      5.000 |        0.050 |          5.000 |
| band             | tree          | full     |     0.050 |     660.000 |        0 |     17.500 |        0.027 |         16.500 |
| channel          | elastic_net   | boot     |     0.050 |     100.000 |        0 |     23.500 |        0.235 |         23.500 |
| channel          | elastic_net   | full     |     0.050 |     356.000 |        0 |     42.000 |        0.118 |         42.000 |
| channel          | mlp           | boot     |     0.050 |     100.000 |        0 |      4.500 |        0.045 |          4.500 |
| channel          | mlp           | full     |     0.050 |     360.000 |        0 |      6.000 |        0.017 |          6.000 |
| channel          | tree          | boot     |     0.050 |     100.000 |        0 |      3.500 |        0.035 |          3.500 |
| channel          | tree          | full     |     0.050 |     660.000 |        0 |      8.000 |        0.012 |          8.000 |
| region           | elastic_net   | boot     |     0.050 |     100.000 |        0 |     19.500 |        0.195 |         19.500 |
| region           | elastic_net   | full     |     0.050 |     356.000 |        0 |     67.500 |        0.190 |         67.000 |
| region           | mlp           | boot     |     0.050 |     100.000 |        0 |      5.500 |        0.055 |          5.500 |
| region           | mlp           | full     |     0.050 |     360.000 |        0 |     11.500 |        0.032 |         11.500 |
| region           | tree          | boot     |     0.050 |     100.000 |        0 |      4.000 |        0.040 |          4.000 |
| region           | tree          | full     |     0.050 |     660.000 |        0 |     12.000 |        0.018 |         11.000 |

Weak-signal gate: 93 of 450 partitions flagged `null_like` (best inner-CV skill < 0.05).

## 7. Grouped explanation stability (H2/H3)

| feature_matrix   | model_class   | level   |   d |   k |   J_obs |   J_adj |   J_adj_iqr_lo |   J_adj_iqr_hi |   spearman |   range_norm |   valid_pair_frac |   n_core |
|:-----------------|:--------------|:--------|----:|----:|--------:|--------:|---------------:|---------------:|-----------:|-------------:|------------------:|---------:|
| band             | elastic_net   | band    |   6 |   2 |   0.477 |   0.519 |          0.396 |          0.641 |      0.672 |        0.062 |             1.000 |    0.000 |
| band             | mlp           | band    |   6 |   2 |   0.364 |   0.160 |          0.103 |          0.213 |      0.267 |        0.229 |             1.000 |    0.000 |
| band             | tree          | band    |   6 |   2 |   0.398 |   0.391 |          0.222 |          0.543 |      0.473 |        0.121 |             1.000 |    0.000 |
| channel          | elastic_net   | band    |   6 |   2 |   0.598 |   0.555 |          0.454 |          0.649 |      0.728 |        0.037 |             1.000 |    1.000 |
| channel          | elastic_net   | channel |  60 |  10 |   0.375 |   0.372 |          0.327 |          0.427 |      0.495 |        0.003 |             1.000 |    0.000 |
| channel          | elastic_net   | region  |   5 |   1 |   0.410 |   0.403 |          0.264 |          0.707 |      0.648 |        0.052 |             1.000 |    0.000 |
| channel          | mlp           | band    |   6 |   2 |   0.321 |   0.136 |          0.034 |          0.212 |      0.238 |        0.171 |             1.000 |    0.000 |
| channel          | mlp           | channel |  60 |  10 |   0.100 |   0.005 |         -0.005 |          0.016 |      0.020 |        0.059 |             1.000 |    0.000 |
| channel          | mlp           | region  |   5 |   1 |   0.167 |  -0.009 |         -0.106 |          0.098 |      0.038 |        0.187 |             1.000 |    0.000 |
| channel          | tree          | band    |   6 |   2 |   0.625 |   0.555 |          0.353 |          0.800 |      0.500 |        0.086 |             1.000 |    1.000 |
| channel          | tree          | channel |  60 |  10 |   0.330 |   0.318 |          0.164 |          0.486 |      0.370 |        0.000 |             1.000 |    0.000 |
| channel          | tree          | region  |   5 |   1 |   0.384 |   0.242 |          0.114 |          0.648 |      0.354 |        0.138 |             1.000 |    0.000 |
| region           | elastic_net   | atomic  |  60 |  10 |   0.405 |   0.386 |          0.357 |          0.411 |      0.493 |        0.003 |             1.000 |    0.000 |
| region           | elastic_net   | band    |   6 |   2 |   0.621 |   0.564 |          0.432 |          0.696 |      0.759 |        0.050 |             1.000 |    1.000 |
| region           | elastic_net   | region  |   5 |   1 |   0.507 |   0.467 |          0.359 |          0.677 |      0.683 |        0.082 |             1.000 |    1.000 |
| region           | mlp           | atomic  |  60 |  10 |   0.116 |   0.023 |          0.013 |          0.040 |      0.041 |        0.076 |             1.000 |    0.000 |
| region           | mlp           | band    |   6 |   2 |   0.329 |   0.114 |          0.048 |          0.171 |      0.219 |        0.191 |             1.000 |    0.500 |
| region           | mlp           | region  |   5 |   1 |   0.222 |   0.029 |         -0.018 |          0.148 |      0.026 |        0.234 |             1.000 |    0.000 |
| region           | tree          | atomic  |  60 |  10 |   0.240 |   0.248 |          0.165 |          0.470 |      0.253 |        0.000 |             1.000 |    0.000 |
| region           | tree          | band    |   6 |   2 |   0.526 |   0.470 |          0.276 |          0.583 |      0.546 |        0.105 |             1.000 |    1.000 |
| region           | tree          | region  |   5 |   1 |   0.364 |   0.251 |          0.162 |          0.477 |      0.367 |        0.135 |             1.000 |    0.000 |

Medians/IQRs are descriptive distributions over outer partitions (not independent replicates). Group counts differ by level, so raw overlap is shown beside the chance-adjusted value.

### Conditional evaluation-participant bootstrap (frozen sets, donors and groups; not full model-search uncertainty)

| metric                       |   estimate |   ci_low |   ci_high |   n_draws | interval_type                                                            |
|:-----------------------------|-----------:|---------:|----------:|----------:|:-------------------------------------------------------------------------|
| J_adj_channel                |      0.005 |   -0.000 |     0.012 |      2000 | conditional evaluation-participant bootstrap (frozen sets/donors/groups) |
| spearman_channel             |      0.020 |    0.008 |     0.030 |      2000 | conditional evaluation-participant bootstrap (frozen sets/donors/groups) |
| n_core_channel               |      0.000 |    0.000 |     0.000 |      2000 | conditional evaluation-participant bootstrap (frozen sets/donors/groups) |
| J_adj_region                 |     -0.006 |   -0.026 |     0.066 |      2000 | conditional evaluation-participant bootstrap (frozen sets/donors/groups) |
| spearman_region              |      0.038 |   -0.007 |     0.100 |      2000 | conditional evaluation-participant bootstrap (frozen sets/donors/groups) |
| n_core_region                |      0.000 |    0.000 |     0.000 |      2000 | conditional evaluation-participant bootstrap (frozen sets/donors/groups) |
| J_adj_band                   |      0.144 |    0.060 |     0.153 |      2000 | conditional evaluation-participant bootstrap (frozen sets/donors/groups) |
| spearman_band                |      0.238 |    0.120 |     0.276 |      2000 | conditional evaluation-participant bootstrap (frozen sets/donors/groups) |
| n_core_band                  |      0.000 |    0.000 |     1.000 |      2000 | conditional evaluation-participant bootstrap (frozen sets/donors/groups) |
| H3_Jadj_region_minus_channel |     -0.010 |   -0.034 |     0.059 |      2000 | conditional evaluation-participant bootstrap (frozen sets/donors/groups) |
| H3_Jadj_band_minus_channel   |      0.139 |    0.053 |     0.147 |      2000 | conditional evaluation-participant bootstrap (frozen sets/donors/groups) |

### Shuffled-label reference

| level   | feature_matrix   | model_class   | metric                  |   real_median |   null_median |   null_q05 |   null_q95 |   n_null_permutations |   n_intended |   undefined_null_rate |
|:--------|:-----------------|:--------------|:------------------------|--------------:|--------------:|-----------:|-----------:|----------------------:|-------------:|----------------------:|
| band    | channel          | elastic_net   | J_adj                   |         0.565 |         0.605 |      0.436 |      0.817 |                   100 |          100 |                 0.054 |
| band    | channel          | elastic_net   | range_width_norm_median |         0.036 |         0.020 |      0.004 |      0.057 |                   100 |          100 |                 0.000 |
| band    | channel          | elastic_net   | n_core                  |         1.000 |         0.000 |      0.000 |      0.000 |                   100 |          100 |                 0.000 |
| channel | channel          | elastic_net   | J_adj                   |         0.376 |         0.458 |      0.352 |      0.620 |                   100 |          100 |                 0.032 |
| channel | channel          | elastic_net   | range_width_norm_median |         0.003 |         0.001 |      0.000 |      0.009 |                   100 |          100 |                 0.000 |
| channel | channel          | elastic_net   | n_core                  |         0.000 |         0.000 |      0.000 |      0.000 |                   100 |          100 |                 0.000 |
| region  | channel          | elastic_net   | J_adj                   |         0.511 |         0.695 |      0.396 |      0.891 |                   100 |          100 |                 0.056 |
| region  | channel          | elastic_net   | range_width_norm_median |         0.052 |         0.023 |      0.005 |      0.085 |                   100 |          100 |                 0.000 |
| region  | channel          | elastic_net   | n_core                  |         1.000 |         0.000 |      0.000 |      0.000 |                   100 |          100 |                 0.000 |

Completed null shuffles per cell: 100 of 100 intended. Noise may also yield trivially stable all-zero explanations; see `undefined_null_rate`.

### Supplementary: primary 5-seed MLP ensemble (explained on its own; excluded from all set statistics)

| feature_matrix   | explanation_level   | group_id   |   n_partitions |   median_importance |   min_importance |   max_importance |   frac_partitions_important |
|:-----------------|:--------------------|:-----------|---------------:|--------------------:|-----------------:|-----------------:|----------------------------:|
| band             | band                | alpha      |             50 |               0.342 |           -0.522 |            3.700 |                       0.680 |
| band             | band                | delta      |             50 |              -0.039 |           -0.948 |            0.443 |                       0.240 |
| band             | band                | gamma      |             50 |               0.185 |           -0.793 |            0.909 |                       0.580 |
| band             | band                | high_beta  |             50 |               0.049 |           -0.724 |            0.599 |                       0.340 |
| band             | band                | low_beta   |             50 |               0.160 |           -0.711 |            0.714 |                       0.600 |
| band             | band                | theta      |             50 |               0.638 |           -0.392 |            1.700 |                       0.840 |
| channel          | band                | alpha      |             50 |               0.342 |           -1.363 |            4.003 |                       0.620 |
| channel          | band                | delta      |             50 |              -0.025 |           -1.559 |            0.833 |                       0.420 |
| channel          | band                | gamma      |             50 |               0.160 |           -1.094 |            1.247 |                       0.460 |
| channel          | band                | high_beta  |             50 |              -0.046 |           -0.750 |            0.965 |                       0.320 |
| channel          | band                | low_beta   |             50 |              -0.038 |           -0.901 |            1.045 |                       0.360 |
| channel          | band                | theta      |             50 |               0.537 |           -0.994 |            1.675 |                       0.800 |
| channel          | region              | central    |             50 |              -0.171 |           -0.759 |            1.081 |                       0.300 |
| channel          | region              | frontal    |             50 |              -0.009 |           -1.410 |            1.075 |                       0.380 |
| channel          | region              | occipital  |             50 |               0.057 |           -0.637 |            0.873 |                       0.380 |
| channel          | region              | parietal   |             50 |               0.154 |           -0.906 |            2.203 |                       0.500 |
| channel          | region              | temporal   |             50 |               0.242 |           -0.970 |            1.388 |                       0.560 |
| region           | band                | alpha      |             50 |               0.187 |           -0.764 |            3.153 |                       0.600 |
| region           | band                | delta      |             50 |               0.019 |           -0.844 |            0.724 |                       0.360 |
| region           | band                | gamma      |             50 |               0.361 |           -0.968 |            1.438 |                       0.680 |
| region           | band                | high_beta  |             50 |              -0.024 |           -1.020 |            0.690 |                       0.340 |
| region           | band                | low_beta   |             50 |              -0.014 |           -1.005 |            0.697 |                       0.380 |
| region           | band                | theta      |             50 |               0.502 |           -0.444 |            1.631 |                       0.660 |
| region           | region              | central    |             50 |               0.078 |           -1.039 |            1.821 |                       0.460 |
| region           | region              | frontal    |             50 |               0.147 |           -1.217 |            1.054 |                       0.540 |
| region           | region              | occipital  |             50 |               0.091 |           -1.011 |            1.673 |                       0.460 |
| region           | region              | parietal   |             50 |               0.128 |           -1.412 |            1.306 |                       0.480 |
| region           | region              | temporal   |             50 |               0.367 |           -1.035 |            2.290 |                       0.700 |

### Descriptive substitute pairs (native Elastic-Net selection; training data only)

| feature_matrix   |   n_pairs |   same_band |   same_region |   same_channel |   neighbouring_sensors |
|:-----------------|----------:|------------:|--------------:|---------------:|-----------------------:|
| band             |        55 |       0.255 |         1.000 |        nan     |                nan     |
| channel          |      3008 |       0.963 |         0.359 |          0.033 |                  0.249 |
| region           |       895 |       0.899 |         0.085 |        nan     |                nan     |

Neighbouring sensors come from the saved montage adjacency graph (`sensor_adjacency.tsv`, amendment A16). Relative-power features are compositional (sum to 1 per channel), so substitute pairs among them are expected.

Native outputs: Elastic-Net coefficients in standardized and score units per original feature unit (`native_elastic_net_summary_core.tsv`; partition `native.parquet`), readable tree rules with original-unit thresholds (`tree_rules_core.jsonl`).

## 8. H4 compatibility of MLP explanations with the Elastic-Net sampled interval

Definition: for each group, the interval is [min, max] of common grouped-permutation importance over explained Elastic Net models in the *global-performance subset*; **coordinate coverage** = fraction of groups with the MLP value inside; **all-coordinate containment** = every group inside. A featurewise envelope is not a joint region. Reported with cap/performance context.

| feature_matrix   | level   |   evaluable |   median_coverage |   frac_all_containment |   n_en |   n_mlp |
|:-----------------|:--------|------------:|------------------:|-----------------------:|-------:|--------:|
| band             | band    |       1.000 |             0.167 |                  0.000 | 40.000 |  43.000 |
| channel          | band    |       0.958 |             0.167 |                  0.000 | 32.000 |   6.000 |
| channel          | channel |       0.958 |             0.100 |                  0.000 | 32.000 |   6.000 |
| channel          | region  |       0.958 |             0.200 |                  0.005 | 32.000 |   6.000 |
| region           | atomic  |       1.000 |             0.100 |                  0.000 | 30.000 |  16.500 |
| region           | band    |       1.000 |             0.250 |                  0.015 | 30.000 |  16.500 |
| region           | region  |       1.000 |             0.400 |                  0.032 | 30.000 |  16.500 |

## 9. Robustness

### ICA sensitivity: prediction (shared cohort)
| experiment_id            | feature_matrix   | model_class   |   MAE |   RMSE |   MAE_mean_baseline |   MAE_median_baseline |   skill_vs_mean |   skill_vs_median |   n_participants |   spearman_mean |   r2_mean |   n_repeats |   MAE_ci_low |   MAE_ci_high |   skill_mean_ci_low |   skill_mean_ci_high |   skill_median_ci_low |   skill_median_ci_high | ci_method                                              | variant   |
|:-------------------------|:-----------------|:--------------|------:|-------:|--------------------:|----------------------:|----------------:|------------------:|-----------------:|----------------:|----------:|------------:|-------------:|--------------:|--------------------:|---------------------:|----------------------:|-----------------------:|:-------------------------------------------------------|:----------|
| ica_sensitivity_standard | channel          | elastic_net   | 9.658 | 11.920 |              10.144 |                10.077 |           0.048 |             0.042 |              111 |           0.333 |     0.078 |          10 |        8.397 |        10.979 |              -0.014 |                0.103 |                -0.029 |                  0.103 | participant bootstrap, conditional on fitted CV models | standard  |
| ica_sensitivity_ica      | channel          | elastic_net   | 9.698 | 12.006 |              10.144 |                10.077 |           0.044 |             0.038 |              111 |           0.325 |     0.064 |          10 |        8.472 |        10.983 |              -0.019 |                0.100 |                -0.034 |                  0.100 | participant bootstrap, conditional on fitted CV models | ica       |

### ICA sensitivity: stability
| level   |   J_adj |   J_obs |   spearman_mean |   range_width_norm_median |   n_core | variant   |
|:--------|--------:|--------:|----------------:|--------------------------:|---------:|:----------|
| band    |   0.506 |   0.533 |           0.729 |                     0.042 |    0.000 | standard  |
| channel |   0.404 |   0.336 |           0.509 |                     0.004 |    0.000 | standard  |
| region  |   0.378 |   0.388 |           0.559 |                     0.053 |    0.000 | standard  |
| band    |   0.488 |   0.553 |           0.728 |                     0.048 |    0.000 | ica       |
| channel |   0.389 |   0.380 |           0.500 |                     0.004 |    0.000 | ica       |
| region  |   0.410 |   0.430 |           0.646 |                     0.061 |    0.000 | ica       |

### Bootstrap-refit sensitivity (separately labelled; training perturbation)

| model_class   | level   |   J_adj |   n_models |
|:--------------|:--------|--------:|-----------:|
| elastic_net   | band    |   0.315 |     50.000 |
| elastic_net   | channel |   0.102 |     50.000 |
| elastic_net   | region  |   0.121 |     50.000 |
| mlp           | band    |   0.075 |     10.000 |
| mlp           | channel |   0.004 |     10.000 |
| mlp           | region  |   0.016 |     10.000 |
| tree          | band    |   0.087 |      7.000 |
| tree          | channel |   0.010 |      7.000 |
| tree          | region  |   0.004 |      7.000 |

## 11. Deviations from the original implementation guide

# Deviations / amendments relative to `PD_EEG_Implementation_Guide.md`

All amendments were decided **before any real-data result existed** (implementation date 2026-12-04) and are encoded in `configs/core.yaml`
(marked `AMENDMENT`). Reason and consequence are listed so that any claim can be read with them in mind.

| # | Guide text | What was implemented | Why |
|---|---|---|---|
| A1 | Rashomon sets built from the extended library only; bootstrap refits only as a separate sensitivity (11.5) | Each class has a second **"boot" regime** in the *primary* analysis: top-M structural settings x B bootstrap/seed recipes (`library.boot_top_settings`, `boot_recipes_primary`), screened against a **bootstrap-matched reference loss** (min over the boot regime), with membership versus the original L* also stored (`member_vs_full_ref`). The guide's 200-recipe sensitivity (`bootstrap-refits`) is still run separately. | Without it Elastic Net multiplicity was a 1-D regularisation sweep while MLP got 30 random seeds, so H2/H4 compared unequal kinds of diversity. A bootstrap sample sees ~63% unique participants, so its validation loss is biased upward; screening it against the full-data L* measures the resampling penalty, not near-optimality. |
| A2 | Covariates and EEG penalised identically in the matched incremental model | Covariate columns are **penalty-relaxed** (standardised values multiplied by `models.covariate_penalty_relaxation`=10, equivalent to a 10x smaller L1/L2 penalty on them). Missing indicators for covariates only. Main EEG models are EEG-only. | Shrinking age/duration alongside ~1,500 EEG columns handicaps the covariate baseline and inflates EEG's apparent added value. |
| A3 | Weak-signal handling absent | **Weak-signal gate:** a partition whose best inner-CV candidate has skill < `rashomon.weak_signal_min_skill` (0.05) against the inner training-mean baseline is flagged `null_like`; flags carry to every stability/category table and the report. | With weak signal a 5% tolerance admits near-intercept models, giving trivially "stable" empty explanations. |
| A4 | H1 statistic uses the train-mean baseline only | Default `h1_skill(baseline="best_constant")`: skill versus the **better of the train-only mean and median** predictors (MAE-optimal constant is the median). `baseline="mean"` reproduces the guide. | Makes H1 harder to pass by an MAE-suboptimal baseline. Per-model skills vs mean and median are still both reported in the metrics table. |
| A5 | `h1_scope: all_core_prediction_models` (9 procedures), 1,000 shuffles over all 10 repeats | H1 scope = Elastic Net + tree x {channel, region, band} (6 procedures), first `h1_repeats`=1 outer repeat, for **both observed and null** statistics. MLP descriptive only. | 1,000 x 50 partitions x ~300 inner fits (MLP with two-stage early stopping) is infeasible. Scope is fixed *before* results; the null uses exactly the procedure behind the observed statistic. |
| A6 | Explanation null re-runs all classes/matrices with 100 shuffles | `explanation_null_scope`: Elastic Net, channel matrix, first repeat; 100 shuffles (configurable). The same scope is used for the real-label comparison. | Cost (about 1M fits per shuffle at full scale). Claims from the null are restricted to this scope. |
| A7 | Atomic-feature permutation importance for channel models | Atomic permutation is implemented but **off by default** (`explanations.atomic_permutation: false`); native atomic coefficients/impurity are always saved; channel/region/band grouped permutation always computed. Region-trained models still get atomic (region x band) permutation. | ~1,500 groups x 30 repeats x 200 models per partition. |
| A8 | Explanation subset chosen per class-local membership | Subsets are additionally built separately for the **global-performance subset** (`member_type=global`) so H4 does not lose members to the cap. | H4's primary comparison is defined on the common-loss subset. |
| A9 | `baseline_test_mae` appears in the importance schema and also denotes the mean-baseline MAE in 13.2 | Renamed: `model_test_mae` (unpermuted model) vs `mean_baseline_test_mae` (train-mean predictor). | Name collision. |
| A10 | MLP early stopping: "save deep copy of model state, restore best state" then retrain fresh | Only the best epoch **count** is recorded (a restored state is never used because the final model is retrained fresh for that many epochs). | Equivalent; avoids needless deepcopy. |
| A11 | Neighbour graph from verified montage adjacency for substitute analysis | Substitute pairs record same-band / same-region; sensor adjacency graph is **not yet implemented** (TODO in README). | Time. |
| A12 | Categorical covariates fitted on training fold | Category *levels* come from the audited cohort schema (label-blind); imputation values and missing indicators are fitted on training data only. | Keeps column schema stable across folds. |
| A13 | Cross-class global membership computed inside screening | Done in a separate step (`global_membership`) that requires the screening of all classes for the partition; `explain` fails loudly if it is missing. | Lets cluster jobs be per-class. |
| A14 | Primary-grid and extended-library scores cached together | Caches are per partition and per spec id; primary-grid ids differ from library ids so some fits are duplicated. | Simplicity; cost only. |
| A15 | Discontinuities / reference handling not specified for EGI EEGLAB exports | **Recorded 2026-12-04, before any feature or outcome was viewed.** (a) EEGLAB `boundary` and EGI `break cnt` annotations after the first sample are point discontinuities: no epoch (or preliminary bad-channel window) may straddle their onset; their durations are ignored because in ds007526 `break cnt` durations sometimes span the whole file. (b) The reference channel `VREF` (identically zero) and the periocular `EOG1-4` are excluded from the scalp set, so the common-average reference is over the 60 10-10-labelled sites; EOG1-4 are used only by the ICA sensitivity variant. (c) A BIDS dataset is read only through mne-bids (no silent fallback that would drop electrode positions). | Real-data adapter decisions taken from the dataset's own files (see `data/metadata/full/column_mapping.yaml`); recorded so the scalp set and CAR definition are explicit. |
| A16 | "Define sensor neighbors through the verified montage's adjacency graph" (13.4), graph construction unspecified | **Recorded 2026-12-04, before features or any outcome were viewed.** Symmetric k-nearest-neighbour graph (k=4, Euclidean distance between recorded 3-D electrode positions; edge if either sensor is among the other's 4 nearest). Saved as `sensor_adjacency.tsv` (derived dir and `data/metadata/<profile>/`). Used only to annotate substitute pairs (`neighbouring_sensors`). | Deterministic, uses only the dataset's electrode coordinates, never channel numbering; k=4 approximates the immediate ring of a 10-10 layout. |


## 12. Interpretation limits

Predictive associations only; stable explanations are not clinically validated; weak prediction limits any explanation; permutation importance with correlated predictors is not a causal intervention; no claim that clinicians can trust any feature.

## 13. Reproducibility

Run `python -m pd_eeg verify-run --config <config> --run-id full_1bc25b03`; see README.md and HANDOFF.md for commands, seeds and hashes.
