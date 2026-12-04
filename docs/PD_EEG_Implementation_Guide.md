# Implementation guide: Parkinson’s EEG severity prediction and explanation stability

**Project:** Interpretable ML for Predicting Parkinson’s Motor Symptom Severity from EEG: A Rashomon Analysis of Explanation Stability  
**Authors:** Anna Carpenter and August Hao  
**Guide prepared:** December 3, 2026  
**Intended reader:** An AI coding agent or researcher starting with this document and no previous conversation.

This is an implementation specification, not a report of completed experiments. Commands below describe the software to build; they are not claims that that software or any results already exist. Numerical settings identified as defaults are proposed analysis choices, not clinically validated thresholds. Freeze them before viewing predictive results.

The neuroscience-constrained versus data-driven comparison is **optional and disabled by default**. Completing the core project must not depend on extracting peak alpha frequency or an aperiodic exponent.

## 0. Copy-paste instructions for the implementing AI

> Build the research project specified in this document. Implement working Python code, configuration files, tests, a command-line interface, and reproducible reports. Work sequentially through the milestones in Section 22. Finish each milestone’s acceptance checks before moving on. Read the actual dataset metadata before choosing column names, medication state, channel mappings, or a target. Do not fabricate clinical values, filenames, citations, outputs, or successful execution. Use the exact analysis defaults below unless data make one impossible; record every departure in `reports/deviations.md` before evaluating its consequences. Keep the neuroscience-constrained extension disabled unless explicitly enabled. Implement a synthetic demonstration so the entire software workflow can be tested without downloading human EEG. Run real experiments when the data and compute are available. If access or resources prevent an experiment, complete all independent work, leave an executable resume command, and mark the experiment as pending. Do not replace unavailable real data with synthetic results in the research report. Do not ask the user to decide ordinary coding details. Ask only when unresolved dataset semantics or a scientific scope decision cannot be resolved from documentation and this guide.

**Required end product:** a runnable repository, audited participant-level data tables, held-out prediction results, sampled near-optimal model collections, explanation-stability results, figures, and a report that distinguishes completed analyses from pending ones.

## 1. Scientific objective and interpretation

Predict a documented Parkinson’s motor-severity score from resting-state scalp EEG among participants with Parkinson’s disease (PD). Assess whether different models with similar validation error rely on different EEG features.

### Core hypotheses

- **H1:** A model predicts motor severity better than a training-set constant baseline on unseen participants.
- **H2:** Many sampled near-optimal models exist, and their channel-level explanations differ.
- **H3:** Explanations agree more at frequency-band or scalp-region level than at individual-channel level.
- **H4:** Neural-network explanations are compatible with the importance ranges of near-optimal interpretable models, assessed with a common explanation method.

### Optional hypothesis

- **H5:** A small literature-defined biomarker feature set improves explanation stability with comparable or better held-out prediction than unrestricted features.

The study estimates **predictive associations**, not causal disease mechanisms. A stable explanation is not automatically clinically valid. Weak prediction limits the meaning of any explanation, however stable. Negative findings still complete the project.

Treat near-optimal collections as **sampled, cross-validation-screened Rashomon sets**. Do not claim exhaustive enumeration, certified bounds on model-class reliance, or a literal mathematical volume of all good models. Cross-validation scores estimate the performance of candidate training procedures; the refitted models are the corresponding instances used for held-out explanation.

## 2. What has and has not been verified

The primary dataset is **OpenNeuro ds007526**, *PD-EEG: Resting-State & Walking EEG in Parkinson’s Disease* [S1–S3]. The dataset README describes 116 PD participants and 28 healthy controls, approximately four-minute eyes-open sitting recordings, and an EGI acquisition system. It identifies additional clinical tables under `sourcedata/clinical_data`.

These are documentation-level facts, not a completed audit. The usable sample size may be smaller. The earlier proposal’s assumption of only a few dozen participants must not be hard-coded.

The exact clinical column names, score completeness, recording format, effective EEG-channel count, acquisition sampling rate, medication state, electrode coordinates, and source-data processing history have **not** been verified by inspecting the underlying files for this guide. Resolve them in Milestone 1. In particular, do not confuse an acquisition system’s advertised channel count with the number of usable scalp EEG channels.

### Source and version policy

1. Start at `https://openneuro.org/datasets/ds007526/versions/1.0.2` and verify that the requested snapshot exists.
2. Prefer a version-pinned OpenNeuro/DataLad acquisition. Check the actual available tag rather than assuming its spelling.
3. The dataset’s GitHub mirror is `https://github.com/OpenNeuroDatasets/ds007526`. Git metadata alone may contain annex links instead of EEG bytes. Verify that each required raw file can actually be opened.
4. Example acquisition sequence, after installing DataLad and git-annex:

```bash
datalad clone https://github.com/OpenNeuroDatasets/ds007526 data/raw/ds007526
git -C data/raw/ds007526 tag --list
# Check out the tag corresponding to the verified snapshot, if available.
# Then retrieve the selected clinical metadata and resting recordings with datalad get.
```

5. If the desired tag is absent, use the OpenNeuro snapshot’s documented download route. Do not silently label a live S3 prefix or the current Git branch as snapshot 1.0.2.
6. Download root metadata and clinical tables first; select PD rest recordings before downloading large EEG files. Include companion files required by the recording format.
7. Record accession, snapshot, DOI if supplied, repository commit, retrieval date, selected paths, byte sizes, and SHA-256 hashes in `data/metadata/source_manifest.json`.
8. Keep raw data immutable. Do not copy the whole dataset into the source-code repository.

## 3. Scope and experiment inventory

| Experiment ID | Required? | Definition |
| --- | --- | --- |
| `core_prediction` | Yes | Mean and median baselines, covariate ridge, and Elastic Net/tree/MLP using channel, region, and band feature matrices |
| `core_incremental` | Yes, if covariates exist | Matched covariate-only Elastic Net versus covariates plus channel EEG Elastic Net |
| `core_rashomon` | Yes | Candidate screening and explanation spread within each model class and feature matrix |
| `core_grouping` | Yes | Re-explain the same channel-feature models at channel, region, and band levels |
| `core_h4` | Yes | Common-importance comparison of Elastic Net and individual MLP Rashomon candidates |
| `h1_permutations` | Yes for an inferential H1 claim | 1,000 participant-label permutations of the full declared H1 prediction procedure |
| `explanation_null` | Yes for a real-versus-noise explanation claim | Rebuild model sets and explanation summaries under shuffled labels |
| `bootstrap_refits` | Yes as a separately labeled sensitivity analysis | 200 bootstrap training procedures for each selected class in channel-feature analysis |
| `ica_sensitivity` | Yes, or explicitly report why infeasible | Repeat key comparisons after deterministic ICA artifact handling |
| `neuroscience_extension` | **Optional; off** | Literature-defined biomarker set versus unrestricted features using matched Elastic Net models |
| `walking_transfer`, `personalization` | No | Out of scope unless separately enabled after core completion |

Distinguish two questions throughout: changing the features used to **train** a model, and changing the level used to **explain the same fitted model**. Only the latter isolates the effect of explanation grouping for H3.

## 4. Repository and software environment

Use Python 3.11 as the initial compatibility target. Use a project environment, a `pyproject.toml`, and an exact resolved lockfile. Select mutually compatible stable package versions, verify imports and the smoke tests, and then freeze the environment. Do not depend on whatever packages happen to be globally installed.

Required packages: `numpy`, `scipy`, `pandas`, `pyarrow`, `scikit-learn`, `mne`, `mne-bids`, `matplotlib`, `seaborn`, `joblib`, `PyYAML`, `typer` or `argparse`, `pytest`, and `threadpoolctl`. Add the format-specific EEG reader dependency identified during the audit. Add `fooof==1.1.1` only for the optional biomarker extension, or pin a verified compatible alternative and document its API. The developers distinguish stable FOOOF from the changing specparam 2 release-candidate API [S8]. Do not mix their class or attribute names.

Use this structure; a directory tree is described as paths rather than executable code:

| Path | Purpose |
| --- | --- |
| `README.md` | Install, data acquisition, exact run commands, interpretation limits |
| `pyproject.toml`, lockfile | Reproducible software environment |
| `configs/core.yaml` | Frozen core settings |
| `configs/smoke.yaml` | Clearly labeled reduced synthetic/debug settings |
| `configs/neuroscience.yaml` | Optional extension settings, disabled initially |
| `src/pd_eeg/cli.py` | CLI and stage orchestration |
| `src/pd_eeg/config.py` | Config validation, hashes, profile separation |
| `src/pd_eeg/audit.py` | Dataset inventory and clinical joins |
| `src/pd_eeg/preprocess.py` | Label-blind signal cleaning and QC |
| `src/pd_eeg/features.py` | PSD, power features, regional summaries |
| `src/pd_eeg/splits.py` | Participant-level nested partitions |
| `src/pd_eeg/models.py` | Estimators, preprocessing pipelines, seed ensemble |
| `src/pd_eeg/predict.py` | Nested prediction and baselines |
| `src/pd_eeg/rashomon.py` | Candidate libraries, screening, membership |
| `src/pd_eeg/explain.py` | Native and grouped permutation explanations |
| `src/pd_eeg/stability.py` | Agreement, spread, feature categories, H4 |
| `src/pd_eeg/statistics.py` | Participant bootstrap and permutation inference |
| `src/pd_eeg/biomarkers.py` | Optional feature extraction |
| `src/pd_eeg/figures.py`, `report.py` | Figures and result-driven report |
| `src/pd_eeg/synthetic.py` | Reproducible synthetic EEG/features for tests |
| `tests/` | Scientific invariants and smoke tests |
| `data/raw/`, `data/metadata/`, `data/derived/` | Raw, audited metadata, generated features |
| `artifacts/<run_id>/` | Models, scores, memberships, explanations, statistics |
| `reports/`, `figures/` | Human-readable deliverables |

Make functions importable; notebooks may explore saved results but must not be required to execute the study.

### Reproducibility rules

- Master seed: `20261203`. Derive every child seed using `numpy.random.SeedSequence` or a stable cryptographic digest of explicit identifiers. Never use Python’s session-randomized `hash()`.
- Stable identifiers include experiment, representation, class, outer repeat/fold, inner fold, candidate, bootstrap, permutation, and explanation repeat.
- Save all split IDs, candidate definitions, and random seeds. Sort participant IDs and feature names deterministically.
- Use one parallelization layer at a time. Set BLAS thread counts to one per worker to avoid nested oversubscription.
- A run ID must include hashes of analysis configuration, source manifest, feature schema, and software/code version. Record the actual code commit when available.
- Do not reuse models across permutations or preprocessing variants. Label-blind, fixed feature extraction can be reused when its inputs and settings are identical.

## 5. Initial configuration

Implement this as valid YAML, then add resolved source mappings after the audit. Unknown semantics must remain `null` and block dependent real-data stages rather than receiving guessed values.

```yaml
project:
  seed: 20261203
  profile: full
data:
  accession: ds007526
  requested_snapshot: "1.0.2"
  raw_root: data/raw/ds007526
  task: rest
  group_column: null
  pd_group_value: null
  target_column: null
  target_definition: null
  clinical_join_keys: null
  medication_state_column: null
  line_frequency_hz: null
preprocessing:
  target_sfreq_hz: 250
  highpass_hz: 1.0
  lowpass_hz: 45.0
  epoch_seconds: 4.0
  epoch_overlap_seconds: 2.0
  reject_peak_to_peak_volts: 0.000150
  flat_peak_to_peak_volts: 0.0000005
  maximum_bad_channel_fraction: 0.10
  minimum_unique_clean_seconds: 120.0
features:
  representations: [log10_absolute, relative]
  bands:
    delta: [1.0, 4.0]
    theta: [4.0, 8.0]
    alpha: [8.0, 13.0]
    low_beta: [13.0, 20.0]
    high_beta: [20.0, 30.0]
    gamma: [30.0, 45.0]
cv:
  outer_folds: 5
  outer_repeats: 10
  inner_folds: 5
  stratification: target_tertiles
rashomon:
  epsilon_main: 0.05
  epsilon_sweep: [0.025, 0.05, 0.10, 0.15]
  explanation_model_cap: 200
  bootstrap_refits: 200
explanations:
  permutation_repeats: 30
  importance_threshold_fraction_of_baseline_mae: 0.01
  core_frequency: 0.90
statistics:
  bootstrap_replicates: 2000
  h1_label_permutations: 1000
  explanation_label_permutations: 100
  h1_scope: all_core_prediction_models
extensions:
  neuroscience_constrained: false
  walking_transfer: false
  personalization: false
```

The explanation-model cap is a declared computational subsample, not an undisclosed reduction in the Rashomon set. Section 12 defines its use. The 100 explanation-label permutations are separate from the 1,000 H1 permutations. Increasing that count is permitted if prespecified; never imply the full explanation analysis ran on all 1,000 shuffles unless it did.

## 6. Dataset audit and target resolution

### 6.1 Inspect metadata before loading all signals

Read `README*`, `dataset_description.json`, `participants.tsv`, `participants.json`, representative `*_eeg.json`, `*_channels.tsv`, electrode/coordinate-system files, scans/session tables if present, and available clinical data dictionaries. The README identifies `sourcedata/clinical_data/full_UPDRS_data.tsv` and `longitudinal_clinical_data.tsv`; verify their existence and actual structure.

Implement a source adapter that maps documented columns to the canonical schema. Put the mapping, source path, dictionary meaning, and any transformation in `data/metadata/column_mapping.yaml`. Require a unique, documented match. Never choose the target from correlations or model performance.

### 6.2 Target decision algorithm

1. Prefer a documented MDS-UPDRS Part III total measured at the EEG visit and matching the relevant medication state where documented.
2. If there is no total but the complete required item scores exist, compute the total only from the documented instrument scoring rules, including bilateral subitems. Unit-test against any available totals. Do not treat missing items as zero or prorate without an explicit protocol amendment.
3. If only a documented UPDRS Part III total from the older instrument exists, use it only after recording that change. Do not call it MDS-UPDRS or pool instruments as interchangeable.
4. If only a broader total including nonmotor sections exists, stop target selection and request the one necessary scope decision. Do not silently replace motor severity with total disease burden.
5. Never use later follow-up scores to fill a missing concurrent target. Join by participant and visit/session; if timing is ambiguous, flag it as unresolved.
6. Never impute the target. Exclude missing targets from supervised analysis and report the count.

Validate the instrument’s documented range and units. Investigate out-of-range values rather than clipping them. Ensure that each selected EEG recording maps to exactly one clinical assessment. Fail on many-to-many joins.

### 6.3 Participant and recording selection

- Include PD participants only, using documented diagnosis labels. Keep healthy controls out of target prediction, scaling, and feature-selection calculations.
- Select rest recordings from BIDS task metadata, not substring matching alone.
- For multiple visits, use the earliest visit with a concurrent valid target as the primary cross-sectional observation. Do not choose visits by score magnitude or signal-model fit.
- For multiple rest runs within that visit, preprocess runs separately and concatenate the retained epoch-feature rows before taking the participant median. Never create overlapping epochs across run boundaries.
- Record ON/OFF state if available. Do not infer medication state from LEDD, file order, symptom score, or diagnosis. LEDD is dose information, not an ON/OFF indicator.
- Keep age, sex, disease duration, medication state, and optionally documented LEDD as separate metadata. Do not use MoCA, UPDRS subitems, other motor ratings, or identifiers as unplanned EEG predictors.

### 6.4 Required audit outputs

`participants_audit.tsv`, one row per inventoried participant, with at least:

```text
participant_id, diagnosis, selected_visit, rest_file_paths_json,
target_value, target_instrument, target_source_path, target_source_column,
target_visit, medication_state, age_years, sex, disease_duration_years,
raw_duration_seconds, raw_sfreq_hz, raw_channel_count, eeg_channel_count,
montage_source, units_verified, score_timing_verified,
included, exclusion_reason
```

Also save `recordings_audit.tsv`, `clinical_join_report.json`, and `reports/data_audit.md`. Document missingness, sample counts, target distribution, and medication-state coverage. Use structured lists encoded as JSON inside TSV cells when needed; do not serialize Python object representations.

### 6.5 Sample-size branches

- `N >= 30`: 5 outer folds, 10 repeats, 5 inner folds.
- `15 <= N < 30`: 3 outer folds, 10 repeats, 3 inner folds; exploratory framing.
- `N < 15`: finish audit, feature extraction, and synthetic validation; mark comparative real-data modeling as unsupported by this protocol and explain the limitation. Do not present a permutation test as creating missing information.

These are operational rules, not guarantees of adequate statistical power.

## 7. Preprocessing and quality control

Implement `preprocess_recording(recording, config) -> epochs, qc_record`.

All signal processing here is **participant-local and target-blind**, with frozen settings. It may be cached before CV. Any rule learned across participants, such as feature selection or an empirically tuned cleaning threshold, belongs inside training folds or must be fixed in a separate label-blind pilot before outcomes are modeled.

### 7.1 Exact processing order

1. Read the recording and BIDS sidecars with MNE-BIDS when supported [S4]. Preserve bad-channel annotations and discontinuities. If the source format requires a direct MNE reader, load sidecar information explicitly and document that adapter.
2. Verify signal units. MNE operates in volts; confirm conversions from the source format. A microvolt/volt error must fail the QC checks.
3. Identify scalp EEG, EOG, ECG, reference, and other auxiliary channels from metadata. Retain auxiliary signals for artifact detection but exclude them from predictive EEG features and common-average reference.
4. Resolve the actual montage. Prefer supplied coordinates; otherwise use the verified manufacturer cap layout. EGI channel labels such as `E1` are not automatically standard `Fp1` labels. Never rename by channel index or attach an unrelated cap montage.
5. Preserve existing bad spans. At native sampling rate, apply a notch at the documented 50 or 60 Hz line frequency when below Nyquist. Do not guess a country’s mains frequency. If metadata omit it, inspect label-blind spectra and document the resolution; if neither frequency is relevant to the retained passband, record the omission and rationale.
6. Band-pass 1–45 Hz with a fixed MNE zero-phase FIR design, recording actual filter parameters. If native Nyquist cannot support this passband, report the incompatibility; do not pretend resampling creates missing high-frequency content.
7. Resample to 250 Hz using MNE’s antialiasing implementation. A source already at 250 Hz remains at that rate. For a lower-rate compatible source, document any upsampling and the available frequency range.
8. Detect additional persistently unusable channels using preliminary four-second windows. Mark a channel bad if at least 20% of eligible windows have peak-to-peak amplitude below 0.5 microvolts or above 150 microvolts. Combine these with source-provided bad channels. Thresholds are proposed defaults, not physiological standards.
9. Exclude a recording if more than 10% of its scalp EEG channels are bad. Otherwise interpolate bad EEG channels using the verified montage and log them. Do not interpolate auxiliary channels.
10. Apply common-average reference to the retained scalp EEG channels with `projection=False`. Keep auxiliary channels out of the average.
11. Generate exactly 1,000-sample epochs, every 500 samples, at 250 Hz. Use half-open sample intervals `[start, start+1000)` to avoid accidental 1,001-sample windows. Respect bad spans and run boundaries. Do not baseline-correct resting epochs.
12. Reject an epoch if any EEG channel exceeds 150 microvolts peak-to-peak or falls below 0.5 microvolts peak-to-peak. Save the per-epoch reason and retain original time intervals.
13. Compute **unique clean duration** as the measure of the union of retained epoch intervals, separately within each run. Overlapping four-second epochs do not each add four independent seconds. Exclude a participant with fewer than 120 unique clean seconds across selected runs.
14. Require a consistent feature-channel schema. Use source-defined channels and verified interpolation for missing/bad sensors where supported. If cap layouts differ incompatibly, use a documented common scalp-channel set based on acquisition metadata, or stop channel-level comparison until a defensible mapping is available. Do not impute a different anatomical sensor as though it were identical.

### 7.2 QC outputs

Per recording, save: native and processed rates; counts of each channel type; bad and interpolated channels; available montage; filters; retained/rejected epochs; union-duration calculation; and failure reasons. Produce raw-versus-clean PSD and sensor-location plots for at least three deterministic, target-blind examples and all flagged failures.

Log every exclusion. Do not manually rescue recordings based on whether retaining them improves prediction.

### 7.3 ICA sensitivity

Use the same raw inputs and fixed QC policy, inserting ICA after filtering/resampling and persistent-bad-channel removal, before interpolation and final reference. Fit ICA on that participant’s good EEG channels, with a one-Hz high-pass and a fixed seed [S5]. Use a rank-aware component count, FastICA, and `max_iter=1000`.

If genuine EOG channels exist, use the pinned MNE implementation’s EOG detector with a frozen threshold (initial default: z-score threshold 3). Remove only components flagged by the specified detector, log scores and exclusions, then interpolate and reference as above. Do not use a synthetic EOG channel that is actually also an EEG predictor without declaring that sensitivity choice. If no genuine EOG is available, permit a documented frontal proxy only as a separately labeled variant, or mark automatic ICA artifact removal infeasible. If ICA fails to converge, log failure rather than silently retaining an uncleaned recording as “ICA cleaned.”

Re-extract features and rerun channel-feature prediction, near-optimal sets, and channel/region/band explanation summaries. Compare paired results on participants available in both pipelines; also show the variant-specific sample counts. Reuse split memberships restricted to the shared cohort or regenerate a single shared-cohort split plan for both variants. Do not compare different cohorts as though cleaning alone changed the result.

## 8. Feature extraction and anatomical grouping

Implement `extract_epoch_features(epochs) -> epoch_feature_table` and `aggregate_participant_features(...)`.

### 8.1 PSD settings

For each retained epoch and EEG channel, use Welch PSD with [S6]:

```python
psds, freqs = mne.time_frequency.psd_array_welch(
    epoch_data_volts,
    sfreq=250.0,
    fmin=1.0,
    fmax=45.0,
    n_fft=500,
    n_per_seg=500,
    n_overlap=250,
    window="hann",
    average="mean",
    remove_dc=True,
)
```

The nominal grid spacing is 0.5 Hz. PSD units are volts squared per Hz. Explicitly pass these arguments; do not rely on version-dependent defaults.

### 8.2 Power formulas

For each PSD, integrate power over `[1,4]`, `[4,8]`, `[8,13]`, `[13,20]`, `[20,30]`, and `[30,45]` Hz. Use trapezoidal integration, inserting interpolated PSD values at band edges if necessary. Shared boundary points have zero measure, so adjacent trapezoidal integrals partition the total without double-counting finite-width bins.

Let `P_band` be an integrated band power and `P_total` the integral from 1 to 45 Hz.

```text
log_absolute = log10(max(P_band, 1e-30))
relative = P_band / P_total
```

Require finite, nonnegative PSD and positive `P_total`. Flag underflow flooring. Do not log relative power in the primary analysis. Within each epoch/channel, six relative powers should sum to approximately one, subject only to numerical tolerance. Componentwise medians across epochs need not sum to exactly one; do not silently renormalize those participant summaries. Relative-power features originate from compositional data; report that limitation rather than interpreting their coefficients as independent biological effects.

Take the median of each epoch-level feature across all retained epochs from the selected participant visit. This yields exactly **one supervised feature row per participant**. No epoch is ever an independent CV row.

### 8.3 Feature matrices and exact dimensions

| Matrix | Construction | Dimension with C usable EEG channels |
| --- | --- | --- |
| `channel` | Each channel × six bands × two power representations | `12*C` |
| `region` | Within each epoch, median raw PSD over channels in each of five regions; then integrate, transform, and median over epochs | `5*6*2 = 60` |
| `band` | Within each epoch, median raw PSD over all EEG channels; then integrate, transform, and median over epochs | `6*2 = 12` |

The original “six band features” describes one representation; using both absolute and relative power produces twelve. Do not silently discard one or misreport the dimensionality. Do not derive region/band training features by averaging already standardized channel features.

Names: `eeg__<channel_or_region_or_global>__<band>__<logabs_or_rel>`. Keep metadata and targets in separate tables. Save:

- `features_channel.parquet`, `features_region.parquet`, `features_band.parquet`.
- `feature_metadata.tsv`: `feature_id, representation, channel, region, band, units, extraction_version`.
- `participant_index.tsv` and a channel-order file.

### 8.4 Region assignment

These are **scalp-region summaries**, not reconstructed brain sources. Use five disjoint regions: frontal, central, parietal, occipital, temporal.

For verified standard labels, freeze an explicit mapping table. Suggested anchor groups are:

| Region | Standard-name anchors |
| --- | --- |
| Frontal | Fp1, Fpz, Fp2, AF3, AF4, F7, F3, Fz, F4, F8 |
| Central | FC1, FCz, FC2, C3, Cz, C4, CP1, CPz, CP2 |
| Parietal | P3, Pz, P4, P7, P8 |
| Occipital | PO3, POz, PO4, O1, Oz, O2 |
| Temporal | FT7, FT8, T7, T8, TP7, TP8 |

For manufacturer labels, use a verified cap-to-standard mapping if supplied. Otherwise, with verified electrode coordinates, transform both montages into the same head coordinate system, fit a scalp sphere, normalize directions from its center, and assign each sensor to the region of the nearest angular anchor. Save the actual sensor-to-region table, coordinates, distances, and a labeled sensor plot. Never use raw label prefixes like `E` to infer anatomy. Freeze the mapping without seeing target associations.

Require at least one valid channel in each region. If geometry or identity cannot be resolved, mark region-level claims unavailable rather than inventing a map.

## 9. Nested cross-validation and leakage boundaries

Implement `make_nested_splits(participants, y, config) -> split_manifest`.

1. Build an ordered array of unique included participant IDs.
2. Create target-tertile labels with `pandas.qcut(y, q=3, duplicates="drop")`. Do not break score ties using participant order. If a stratum has fewer members than the requested folds, retry with two bins; if still infeasible or the target is constant, use shuffled unstratified KFold and log the branch.
3. For repeat `r`, generate outer shuffled stratified folds using seed derived from `("outer", r)`. Every participant appears in exactly one outer test fold per repeat.
4. Within each outer training set, recompute its target bins and create the inner folds using only those participants.
5. Because the primary table has one row per participant, ordinary stratified folds at this table level are participant-grouped by construction. If a later implementation retains multiple rows per person, replace every split and early-stopping partition with a grouped splitter.
6. Save all train/validation/test participant IDs and source hashes before fitting.

**Boundary rule:** Outer test labels are never used for hyperparameters, candidate membership, thresholds, region definitions, or model-subset selection. Inner validation data may select candidates. Outer test data may evaluate and explain frozen candidates, but nothing discovered there feeds back into the analysis settings.

Reusing fixed participant-local PSDs is allowed. Fitting a global scaler, imputer, variance filter, PCA, or outcome-based selector before CV is not.

## 10. Model pipelines and primary prediction

### 10.1 Common processing

For continuous features: training-fitted median imputation with retained feature identity, then a training-fitted zero-variance filter. Standardize for Elastic Net, ridge, and MLP; scaling for trees is unnecessary. All transformations must be refitted inside every inner and outer training subset.

Use a target-standardization wrapper fitted on the relevant training subset for all learned regressors. Predict back in original score units before MAE or explanation calculations. Standardizing y makes the declared alpha/pruning grids easier to interpret across scoring instruments; it does not permit mixing targets.

For a column missing entirely in a training fold, explicitly drop it for that fit and retain a mapping back to the full schema. Never use held-out values to repair training columns. For native importance plots, map removed features to zero and mark the removal. For held-out permutation, a model that never received a feature has zero reliance on that feature.

For categorical covariates, use training-fitted most-frequent imputation, a missingness indicator, and one-hot encoding with unknown categories ignored. Continuous covariates use median imputation and scaling. Save the exact covariates available. If every requested covariate is absent, mark that baseline unavailable.

### 10.2 Baselines

- `DummyRegressor(strategy="mean")`, fitted only on each training partition. Required for consistency with the proposal.
- `DummyRegressor(strategy="median")`, additionally required because MAE is minimized by a constant median rather than a mean.
- Covariate-only ridge: alpha on `logspace(-4,4,25)`, selected by inner validation MAE.
- Matched incremental-value analysis: covariate-only Elastic Net versus covariates plus channel EEG Elastic Net, with the same tuning grid and splits. Do not infer EEG’s incremental contribution solely by comparing different learner classes.

### 10.3 Fixed tuning budgets

All tuning grids are prespecified. A fit budget refers to base-learner fits per inner split, not just the number of structural settings.

| Model | Settings | Fits per inner split |
| --- | --- | --- |
| Elastic Net | alpha = `logspace(-4,2,12)`; l1_ratio = `[0.1,0.3,0.5,0.7,0.95]` | 60 |
| Tree | max_depth = `[2,3,4,5]`; min_samples_leaf = `[5,8,10]`; ccp_alpha = `[0,0.001,0.01,0.03,0.1]`; max_features = `1.0` | 60 |
| MLP ensemble | widths = `[(16,8),(32,16),(64,32)]`; L2 alpha = `[0.0001,0.001,0.01,0.1]`; five fixed seeds per setting | 60 |

For Elastic Net use `max_iter=20000`, `tol=1e-5`, deterministic cyclic coordinate updates. For trees use squared-error criterion and fixed derived seeds. Log and investigate convergence warnings. Do not quietly treat failed fits as valid.

For the MLP, use `MLPRegressor` with ReLU, Adam, learning rate 0.001, maximum 1,000 epochs, and an explicit early-stopping wrapper. The built-in early-stopping option uses R² [S7]; this guide instead specifies validation **MAE** and prevents scaler fitting on the early-stopping subset:

1. From the current fitting participants, create an 80/20 optimization/early-stopping partition using only that fitting subset and a derived seed. Require at least three stopping participants and eight optimization participants; otherwise use the small-sample fallback below.
2. Fit imputers, filters, X scaler, and y scaler on optimization participants only.
3. Train one epoch at a time using `partial_fit`, `early_stopping=False`, `shuffle=True`, batch size `min(16,n_optimization)`.
4. Evaluate original-score MAE on the stopping subset each epoch. Save a deep copy of the complete model state whenever MAE improves by at least `1e-4` score units. Stop after 30 epochs without improvement. Restore the best state, recording its epoch.
5. Reinitialize and train a fresh pipeline on **all current fitting participants** for exactly that many epochs. This final fit may use their scaler and target moments, but never the inner-validation or outer-test participants.
6. For the small-sample fallback, train for a fixed 200 epochs without early stopping and record its use. The decision uses sample count, not performance.

For MLP tuning, average predictions across the five seeds for each setting and score the ensemble prediction. Do not average five MAEs and call that the ensemble MAE.

The budgets match nominal base-learner counts; actual runtimes and MLP epoch counts differ and must be reported. Early-stopping epoch-selection fits add computational overhead and should be included in runtime records.

### 10.4 Selection and outer prediction

For every model class × feature matrix × outer fold:

1. Generate inner out-of-fold predictions for each setting.
2. Rank by pooled participant MAE across inner validation predictions. Do not average unequal-sized folds without weighting.
3. Break numerical ties within `1e-8` by simpler complexity: shallower tree/larger leaves; smaller MLP/fewer retained inputs; larger regularization for Elastic Net; then deterministic candidate ID.
4. Fit the winning training procedure on the complete outer training set.
5. Predict the outer test set once and save the predictions.

Do not clip predictions to the observed training score range in the primary analysis. Save any instrument-range violations; clipping would be a separate prespecified sensitivity analysis.

Required long-form output `predictions.parquet`:

```text
run_id, experiment_id, preprocessing_variant, feature_matrix, model_class,
repeat, outer_fold, participant_id, y_true, y_pred,
training_mean_prediction, training_median_prediction,
selected_setting_id, train_ids_hash, test_ids_hash
```

The MLP ensemble is the primary predictive model. Individual MLPs are used in the multiplicity analysis below. Label them separately: an ensemble is not interchangeable with one member.

## 11. Construct the sampled Rashomon sets

Implement `screen_candidates(outer_training_data, inner_splits, library) -> scores, memberships`.

### 11.1 Separate candidate libraries from predictive tuning

Extended candidate libraries characterize multiplicity. Their larger budgets do not retroactively change the matched-budget primary predictive comparison.

Within each outer training partition and each feature matrix, screen:

| Class | Extended library |
| --- | --- |
| Elastic Net | Union of the primary grid and `30 log-spaced alphas from 1e-4 to 1e2 × 10 evenly spaced l1_ratios from 0.1 to 0.95`; deduplicate settings |
| Tree | Union of the primary grid and a deterministic uniform sample without replacement of 600 settings from depth `[2,3,4,5]` × leaf `[5,8,10]` × ccp `[0,.001,.01,.03,.1]` × max_features `[.5,.75,1.]` × 10 seeds |
| Individual MLP | 12 width/L2 settings from Section 10 × 30 fixed individual seeds = 360 candidates |

Use the same inner participant splits for every candidate in that outer fold. Every candidate is a documented training recipe with a reproducible ID. Cache duplicate fits from the predictive tuning stage when their full input/settings/seed hashes match.

### 11.2 Exact membership rule

For class c, matrix v, and outer partition o:

```text
L_j = MAE of candidate j's pooled inner out-of-fold predictions
L_star = min_j L_j over successfully evaluated candidates
member(j, epsilon) = finite(L_j) and L_j <= (1 + epsilon) * L_star + 1e-12
```

The same `L_star` defines all epsilon values within this class/matrix/partition. Calculate it independently in every outer training partition. Do not pool outer test performance to set the tolerance.

The epsilon=0.05 set is primary. Also calculate 0.025, 0.10, and 0.15 memberships. If `L_star` is essentially zero, report that the relative tolerance degenerates to exact ties; do not add a new absolute tolerance after inspecting the result.

Keep candidate failures in the log. Report attempted, successful, failed, and retained counts, with acceptance fractions using both attempted and successful denominators. At least the best valid candidate must qualify. If every candidate fails, mark the experiment failed; never manufacture an empty successful result.

**Set-size interpretation:** Counts depend on the search grid and seed duplication. They are not comparable mathematical volumes across model classes. For deterministic learners, report both recipe counts and counts after removing identical fitted functions where exact identity is verifiable. For all classes, additionally report the number of distinct rounded inner-prediction vectors using a declared `1e-6` score-unit precision, as a descriptive diversity diagnostic.

### 11.3 Global-performance subset for cross-class interpretation

Class-local near-optimality does not imply equal performance across classes. Additionally define:

```text
L_global = minimum inner-CV MAE over the union of the three extended libraries
global_member(j, epsilon) = L_j <= (1 + epsilon) * L_global + 1e-12
```

Use this common-loss subset for the main H4 compatibility comparison. Report class-local H4 as secondary. If the global subset contains no MLPs or no Elastic Nets, H4 is not evaluable at that tolerance; do not widen it silently. Report which classes were competitive.

### 11.4 Refit retained candidates

Refit retained recipes on the entire outer training set. Keep the fitted preprocessing with each model. No outer test labels enter this step. Save serialized pipelines, candidate metadata, screening predictions, losses, and epsilon membership before explanation begins.

### 11.5 Bootstrap-refit sensitivity

Do not combine arbitrary bootstrap refits with the primary set and call all of them equally accurate. Keep this sensitivity separate so that training-sample uncertainty and fixed-partition model multiplicity remain distinguishable.

For each outer partition, channel-feature matrix, and class:

1. Freeze that class’s best extended-library structural setting selected on the outer training set. For MLP use its selected width/L2 and reproducibly varying seed.
2. Create 200 bootstrap training recipes. In each inner split, recipe b samples the inner-training participants with replacement and evaluates on the untouched inner-validation participants. All copies of a participant remain exclusively within the training side.
3. Average validation errors by unique validation participant to obtain that recipe’s CV loss. Never split an already-bootstrapped table such that copies leak across train and validation.
4. Screen these recipes against the original class-specific `L_star` tolerance. A bootstrap recipe that fails remains a failed-near-optimality result, not a member by inheritance.
5. Refit accepted recipes on bootstrap samples of the outer training participants and explain on the unchanged outer test participants.
6. For MLP early stopping, split unique source participants into optimization/stopping groups before drawing optimization bootstrap copies, and prevent a source participant from appearing on both sides. If an explicit weighted implementation is used, enforce the same separation.
7. Report bootstrap acceptance and explanation stability separately from the original-library sets. These results are a training-perturbation sensitivity analysis, not confidence intervals automatically attached to every primary number.

## 12. Importance extraction and explanation subsets

### 12.1 Native explanations

For all retained Elastic Nets, record signed and absolute standardized coefficients, then absolute-coefficient shares normalized to sum to one when nonzero. If coefficients are expressed in standardized target units, record the conversion to score units. For trees, save impurity importance and the readable decision rules, with original-unit split thresholds.

Native measures describe each class on its own scale. Do not overlay tree impurity, Elastic Net coefficients, and MLP permutation importance on one numerical axis as though their magnitudes were interchangeable.

### 12.2 Common explanation method

Use **increase in held-out MAE under permutation** for every class [S9, S10]:

```text
delta_r(model, group) = MAE(y_test, predict(X_test with group permuted by pi_r))
                       - MAE(y_test, predict(X_test))
importance = mean_r(delta_r)
```

Positive values mean worse prediction after permutation. Retain signed estimates; negative estimates can occur. Report Monte Carlo SD and SE across the 30 permutations. These quantify permutation randomness conditional on participants/model, not a population confidence interval.

Permute columns in original feature space and pass the result through each frozen preprocessing/model pipeline. Never refit the model after permutation.

Generate the same 30 participant-permutation indices for all models in the same outer test partition, feature matrix, and explanation level. Use a single row permutation for every column within a group. Batching predictions is encouraged if it preserves exact outputs.

### 12.3 Explanation groups

For models trained on channel features, calculate:

- **Atomic feature:** one channel-band-representation column; native and permutation analyses.
- **Channel:** all bands and representations for one physical EEG channel jointly permuted.
- **Region:** all columns belonging to channels in one scalp region jointly permuted.
- **Band:** all channels and both representations for one band jointly permuted.

Joint permutations preserve relationships within the group. They still disrupt relationships between that group and the rest of the data. Correlated predictors may mask reliance or make shuffled examples implausible; permutation importance is not a causal intervention or a complete solution to collinearity.

For region-trained models, explain region-band atomic inputs and grouped regions/bands. For band-trained models, explain six bands with their two representations jointly permuted.

Also compute summed positive native/atomic importances by channel, region, and band as a secondary visualization. Label these **aggregated importances**. Do not call their sums equivalent to joint grouped-permutation importance; interactions and correlation prevent that identity in general.

### 12.4 Computational cap and its consequences

For common permutation explanations, explain every retained model if the largest-epsilon set has at most 200 members per class/partition/matrix. Otherwise choose a deterministic uniform subset:

1. Include the best candidate.
2. Assign every other candidate a fixed random priority, independent of its test performance or explanation.
3. For each epsilon, take the first up to 199 qualifying priorities plus the best. These samples are reproducible but need not be nested across epsilon because newly qualifying candidates can displace others. The full Rashomon membership sets remain nested. Explain the union of the selected subsets once and reuse each candidate's explanation where applicable.
4. Save explained candidate IDs and the full versus explained counts at each epsilon.

Native Elastic Net and tree summaries may still use every fitted member. Common-permutation ranges, H4, and cross-class plots must use the declared explanation subsets and say so. Report a cap sensitivity at 50, 100, and 200 explained members using the same priorities. Increasing the cap after viewing explanations must be documented.

Store per-participant **mean** loss increases across permutation repeats where feasible, rather than all repeated perturbed feature matrices. These enable conditional participant bootstraps without terabytes of redundant data. Save repeat-level global summary moments and the permutation-bank seed for regeneration.

Required importance schema:

```text
run_id, variant, feature_matrix, model_class, repeat, outer_fold,
candidate_id, explanation_level, group_id, method,
importance_mean, permutation_sd, permutation_se,
baseline_test_mae, evaluated_participant_count, explained_subset_id
```

## 13. Stability, importance categories, and substitutes

Compute all within-set metrics separately within each outer partition. Different outer folds represent different training data; do not concatenate their models into one set and interpret all resulting variation as fixed-data multiplicity.

### 13.1 Feature/group summary

For each explained set and group, save signed minimum, median, maximum, 5th/95th percentiles, and range width. Full min–max describes the sampled set; 5th–95th percentiles are not confidence intervals.

For a scale-comparable secondary width, divide by the outer partition’s mean-baseline held-out MAE. If that denominator is zero, mark the normalized metric undefined. Save unnormalized score-unit values regardless.

### 13.2 Define “important” before classifying

For common permutation importance, mark a group important when both conditions hold:

```text
importance_mean >= 0.01 * mean_baseline_test_MAE
importance_mean - 1.645 * permutation_SE > 0
```

This is a prespecified practical threshold plus a Monte Carlo stability check. It is **not** a multiple-testing-corrected hypothesis test or evidence of a clinically meaningful effect. Sweep the practical fraction over `[0, .005, .01, .02]` as a labeled sensitivity.

For native Elastic Net importance, separately report nonzero coefficient frequency using `abs(coef) > 1e-8` in standardized units. For native trees, separately report positive split-use frequency. Do not equate these native definitions with the common permutation threshold.

### 13.3 Categories

For each set, let f be the fraction of explained candidates satisfying the common importance criterion:

- `core`: f >= 0.90.
- `variable`: 0 < f < 0.90.
- `never_detected`: f == 0.
- `unresolved`: insufficient valid explanations or failed measurement.

“Never detected” is the operational equivalent of the proposal’s “never used,” but must not be interpreted as biological irrelevance. Label a variable feature **substitutable** only when the extra evidence below is available; instability alone does not prove substitution.

### 13.4 Substitution analysis

Within outer training data only, compute Spearman correlations between atomic features. Build candidate pairs with absolute correlation >= 0.80. For each pair, tabulate the four across-model selection states and the fraction of models using either versus both. Flag a descriptive substitute pair if:

```text
Pr(either important) >= .50
Pr(both important) <= .25
each individual feature has selection frequency between .10 and .90
```

Save the contingency table; do not assert mechanism from these thresholds. Record whether the pair shares a band, region, or physically neighboring sensors. Define sensor neighbors through the verified montage’s adjacency graph, with the actual graph saved. Do not infer neighbors from consecutive EGI numbers.

### 13.5 Pairwise agreement

- Atomic-feature ranking: mean pairwise top-10 Jaccard if at least ten eligible features exist.
- For pure channel/region/band group vectors, set `k = min(10, max(1, ceil(0.2*d)))`, where d is the group count. Explicitly report d and k.
- Rank by positive part of importance, break positive ties by stable group ID, and include only strictly positive entries. If a vector is entirely nonpositive, its top set is empty and rank agreement is undefined. Do not call two all-zero explanations perfectly stable.
- Jaccard is intersection/union. Empty–empty pairs are undefined; empty–nonempty pairs are zero. Report the fraction of valid pairs and positive groups.
- Compute Spearman correlation on the full signed importance vectors; constant vectors yield undefined values. Never replace undefined correlations with one.
- Use all model pairs up to 20,000; beyond that, sample 20,000 unordered pairs uniformly with a fixed seed. Save the sample definition.

Because group counts differ, raw overlaps are not directly comparable. Simulate 10,000 random independent group rankings using the same d and observed top-set sizes to estimate expected random Jaccard, then report `J_adjusted = (J_observed - J_random)/(1 - J_random)` when defined. Keep the raw overlap too. Grouping can mechanically stabilize explanations; chance adjustment and the label-shuffle reference are both needed for a careful H3 interpretation.

### 13.6 Across-partition reporting

Report distributions of within-partition metrics across the 50 outer partitions, including medians and interquartile ranges. These are descriptive distributions, not 50 independent replicates for a t-test.

For a feature’s overall selection frequency, first compute its frequency within each outer set, then average those frequencies with equal outer-partition weight. Do not let a partition with 200 explained models count 200 times more than one with ten.

Compare H3 with paired within-partition differences in chance-adjusted agreement and normalized spread for the **same fitted channel models**, supplemented by Section 16’s conditional uncertainty and shuffled-label reference. Separately describe whether training on aggregated features changes accuracy or stability.

## 14. H4: place neural-network importance in the interpretable range

Use common grouped-permutation importance and identical held-out participants. Restrict the primary analysis to the global-performance subset from Section 11.3. Evaluate channel, region, and band levels separately.

For each group g, calculate Elastic Net’s sampled interval `[min_EN(g), max_EN(g)]`. For every evaluated individual MLP candidate m, calculate:

```text
coordinate_coverage(m) = mean_g(EN_min[g] <= MLP_importance[m,g] <= EN_max[g])
all_coordinate_containment(m) = all_g(the same condition)
```

Use only a `1e-12` numerical tolerance. Report both the distribution of coordinate coverage and the fraction of MLP vectors whose every coordinate lies inside the intervals. The former must not be mislabeled as the latter.

Additionally report distance outside the intervals, normalized by mean-baseline MAE, and the number of Elastic Net/MLP candidates contributing. If either set is absent, or only one Elastic Net defines a degenerate interval, flag that limitation prominently. Show the 5th–95th-percentile interval comparison as a secondary robustness check.

A featurewise envelope is not a joint confidence region or a convex hull of attainable explanations. A vector can fall inside every marginal interval without matching any single Elastic Net explanation. Containment also becomes easier as more interpretable models are searched. Report cap sensitivity and predictive performance alongside it.

Explain the primary five-seed predictive MLP ensemble separately as a supplementary point; do not inherit membership or importance by averaging its members’ explanations.

## 15. Prediction metrics and repeated-CV aggregation

For participant i, repeat r, and model a, retain original-unit prediction `pred[i,r,a]`.

Primary repeated-CV MAE:

```text
MAE[a] = mean_i(mean_r(abs(y[i] - pred[i,r,a])))
```

Primary RMSE:

```text
RMSE[a] = sqrt(mean_i(mean_r((y[i] - pred[i,r,a])**2)))
```

Skill score is `1 - MAE_model/MAE_mean_baseline`, using baseline predictions from the same outer partitions. Also report skill against the median baseline. Undefined zero-denominator cases remain undefined.

For each repeat separately, pool its one out-of-fold prediction per participant and compute Spearman correlation and R². Report their means and repeat distributions. Do not calculate a significance test treating N×10 repeated outcomes as independent observations.

An optional plot can use the average prediction across repeats per participant, but label it as a repeat-averaged cross-fitted visualization. Its error is not interchangeable with primary repeated-CV error: averaging predictions creates a different procedure.

## 16. Uncertainty and permutation inference

### 16.1 Participant bootstrap for predictive performance

Use 2,000 bootstrap samples of unique participant IDs. For each draw, retain every selected participant’s repeated-CV predictions, baseline predictions, and paired competing-model predictions together. Recompute metrics and differences. Use percentile 95% intervals.

For paired model comparisons, bootstrap the participant-level mean absolute-error differences. Do not apply an ordinary t-test to 50 fold scores. A corrected-resampled t-test is not applied to a participant-error table: those are different analysis units and should not be mixed.

These intervals are **conditional on the existing fitted cross-validation models and split procedure**; they do not fully account for overlapping training sets or the uncertainty of rerunning the entire model search. State that limitation. A full pipeline bootstrap with refitting is an additional, expensive sensitivity, not something to claim from resampling stored predictions alone.

### 16.2 Explanation uncertainty

Where per-participant mean permutation loss increases are saved, resample participant IDs globally, preserving each participant’s appearances across outer repeats and all models’ paired measurements. Within each outer partition, recompute importance means, baseline MAE, ranges, categories, and agreement on the frozen explained candidate collection, then aggregate partition summaries. When only per-participant permutation means were retained, keep the original Monte Carlo SE fixed for category checks and disclose that conditioning; do not claim to have re-estimated permutation uncertainty from those means.

Use 2,000 draws for headline explanation summaries when feasible. Skip/flag a draw-partition combination with no sampled test participants. These are **conditional evaluation-participant intervals**: candidate membership, training models, the permutation donor bank, and group definitions stay fixed. They are not full model-search uncertainty and not an exact bootstrap of newly drawn permutation donors. The Section 11.5 sensitivity supplies a separate view of training perturbations.

### 16.3 H1 participant-label permutation test

Default H1 scope: all nine core EEG prediction procedures (three classes × three feature matrices). Define the statistic:

```text
T_observed = max_a (1 - MAE_a / MAE_mean_baseline)
```

For each of 1,000 shuffles:

1. Permute the target once across unique participants. Keep each person’s EEG and covariates attached to that person. Use the same shuffled target for every model in that permutation.
2. Rebuild target-based strata and nested split manifests using the same split-generation rules and derived split seeds, now based on shuffled y. Do not retain strata derived from the original target.
3. Refit all tuning, target transforms, and models in the declared H1 scope. Recompute train-only mean and median baselines. Reusing label-blind features is allowed; reusing fitted models, selected hyperparameters, or original memberships is not.
4. Compute the maximum skill across the same procedures and save it.

Calculate `p = (1 + count(T_perm >= T_observed))/(1000 + 1)`. This accounts for selecting the best of the prespecified nine procedures within this statistic. Additional unplanned models or feature variants must not enter the headline maximum without entering every permutation too.

This unconditional test asks whether EEG has any predictive association under exchangeable participant labels. It does **not** test EEG’s added value conditional on age, medication, or other covariates. Keep the matched covariate comparison separate. If sites, families, or matched acquisition blocks invalidate unrestricted exchangeability, prespecify a defensible restricted permutation scheme using those documented blocks; do not invent blocks after seeing p-values.

If compute makes the nine-procedure test infeasible, a smaller **prespecified** H1 scope such as channel Elastic Net is a legitimate protocol amendment only when documented before inspecting those results. It changes the claim. Never run a cheaper null and compare it to a more broadly selected observed winner.

### 16.4 Explanation shuffled-label reference

Use 100 separately indexed participant-label shuffles. For each, regenerate target-stratified partitions, rescreen candidate libraries, rebuild sampled sets, and recompute the same explanation metrics with identical library sizes, caps, thresholds, and randomization rules. Run all required classes and feature matrices for the claimed comparisons. Core H3 compares grouped explanations of channel-feature models.

Do not merely attach shuffled labels to the original models. Do not compare a rich real-data search with a much smaller shuffled search and call the difference scientific evidence.

Compare real-label statistics with the shuffled distribution: predictive skill, acceptance fraction, adjusted Jaccard, rank agreement, range width, and core frequency. The noise reference is not a universal “instability floor”: noise can also yield trivially stable all-zero models. Report undefined/zero-reliance rates.

Runtime can be reduced by sharing completed prediction fits between H1 and explanation shuffles only when the targets, splits, settings, seeds, and hashes match exactly. The extended candidate-library fits are still required.

## 17. Optional extension: neuroscience-constrained versus unrestricted

**Default:** `extensions.neuroscience_constrained: false`. Core commands must work without optional spectral-parameterization dependencies or biomarker columns. A failed optional extension cannot block or invalidate a completed core run.

### 17.1 Literature gate

Before enabling, write `reports/biomarker_preregistration.md` with a primary-source reference and exact definition for each feature. Separate evidence from scalp EEG, MEG, and invasive local field potentials. Separate disease-control discrimination, cognitive associations, medication effects, and within-PD motor-severity associations. They are not interchangeable. The initial beta/alpha/aperiodic list is a candidate panel, not a set of established severity biomarkers.

An example primary study on medication, periodic power, and aperiodic EEG features is listed in S11. Use it as a starting point, not blanket support for every proposed feature. Verify additional papers before assigning them a claim. Search prior Rashomon/model-reliance applications before asserting novelty.

### 17.2 Default compact panel, subject to the literature gate

Use three features rather than searching combinations until one works:

| Feature | Prespecified proposed extraction |
| --- | --- |
| Sensorimotor beta | Log10 absolute integrated 13–30 Hz power from the median linear PSD over sensors corresponding to C3, Cz, C4 |
| Posterior peak alpha frequency | Center frequency in 8–13 Hz of the strongest fitted periodic peak in a posterior regional PSD |
| Global aperiodic exponent | Fixed-mode aperiodic exponent from the median linear PSD over all usable scalp EEG channels |

For standard-name sensors use exact verified labels. For manufacturer labels use a verified mapping or the closest distinct sensors in the resolved head-coordinate montage, within 20 angular degrees of each target anchor. Sensorimotor beta requires all three anchors; posterior PSD uses P3, Pz, P4, O1, Oz, O2 and requires at least three distinct mapped sensors. Save the actual sensors and mapping distances. Do not choose channels by target correlation.

### 17.3 Spectral parameterization

Recompute extension PSDs with 1,000-sample Welch windows, `n_fft=1000`, `n_per_seg=1000`, `n_overlap=0`, Hann window, on the same retained four-second epochs. Average linear PSD across epochs, then median across the ROI’s sensors. A four-second window supplies a nominal 0.25-Hz grid; zero padding is not a substitute for this duration.

Initial fixed settings for FOOOF 1.1.1:

```text
fit range: 2–40 Hz
aperiodic_mode: fixed
peak_width_limits: [1, 8] Hz
max_n_peaks: 6
min_peak_height: 0.1 log10-power units
peak_threshold: 2
verbose: false
```

Pass positive **linear** PSD values and frequency values in Hz to the model; it handles log-space internally. Never pass log10 power as if it were linear PSD. Verify the pinned API with a synthetic spectrum of known exponent and peak center.

Accept a fit when finite and its reported R² is at least 0.90; record the fit error too. This is a proposed QC threshold, not a validated biomarker-quality standard. For peak alpha frequency, use the center frequency of the highest-amplitude fitted periodic peak whose center is within 8–13 Hz. No qualifying peak means missing, not zero Hz and not the edge bin. An unreliable exponent fit also becomes missing.

If the literature gate requires a different fixed definition, amend the preregistration before outcome modeling. Do not tune peak or fit-quality thresholds against severity prediction.

### 17.4 Fair feature-set comparison

Use the same included participants, outer/inner splits, Elastic Net grid, covariate handling, and target transformations for:

1. `constrained`: the three biomarker values.
2. `unrestricted`: the original channel features **plus the same three biomarker values**.

Also save the original channel-only model as context, so added feature families are not confused with the effect of restricting them.

Handle missing biomarkers with training-fold median imputation and explicit missingness flags included identically in both sets. Report that three biomarker values can therefore generate more than three model columns. Do not exclude hard-to-fit participants from only one side. If a biomarker is missing for more than 30% of the audited cohort, mark the optional panel infeasible under its preregistered specification; do not silently substitute another feature after observing target relationships.

Run EEG-only comparisons, and—where covariates exist—paired covariates-only, covariates-plus-constrained, and covariates-plus-unrestricted models using the same Elastic Net family. Construct separate sampled sets using identical candidate hyperparameter libraries.

### 17.5 Accuracy and stability claims

Define `D = MAE_constrained - MAE_unrestricted`. Positive D favors unrestricted prediction. Report a paired participant-bootstrap interval.

A claim of “comparable” or “noninferior” prediction requires an acceptable loss margin in the instrument’s score units, justified and written down before analysis. This guide does **not** invent a clinical margin. Without a justified margin, report D and its uncertainty and avoid an equivalence claim.

The feature universes differ. Compare stability for the three shared biomarker definitions directly, and show total reliance allocated to those biomarkers versus other EEG features in the unrestricted model. Aperiodic exponent and peak frequency are not ordinary power-band columns; do not force them into a beta/alpha group to create an artificial shared vector. Group-count-adjusted agreement within each model is descriptive and still affected by the smaller constrained feature universe.

Optional outputs: `optional_feature_set_performance.tsv`, `optional_biomarker_stability.tsv`, missingness/QC summary, and an accuracy-versus-stability figure with uncertainty. Do not count this extension as a required acceptance condition for the core study.

## 18. Output schemas and integrity checks

Every result row must contain `run_id`, experiment ID, relevant configuration hashes, and sufficient keys to identify its split and candidate. Use Parquet for large numeric tables, TSV for small human-auditable tables, and JSON/YAML for manifests. Never use free-form report text as the only record of a number.

| File | Required keys/content |
| --- | --- |
| `run_manifest.json` | Code/environment/data/config hashes, profile, seeds, stage status, timestamps |
| `split_manifest.json` | Every participant ID in every outer and inner partition |
| `candidate_library.jsonl` | Unique candidate ID, class, structural parameters, seed, resampling recipe |
| `candidate_scores.parquet` | Outer partition, matrix, candidate, pooled inner MAE, success/failure |
| `rashomon_membership.parquet` | Candidate, epsilon, class-local/global membership, reference loss |
| `explanation_subset.parquet` | Candidate priorities and evaluated subset at each epsilon |
| `predictions.parquet` | Original-unit outer test predictions and baseline predictions |
| `importances.parquet` | Group importance means, permutation uncertainty, counts |
| `stability.parquet` | Per-partition agreement, spread, valid-pair counts, group count/top-k |
| `feature_categories.tsv` | Within-set frequency, operational category, substitute evidence |
| `h4_coverage.parquet` | Coordinate coverage, all-coordinate containment, interval distance |
| `metrics_summary.tsv` | Primary aggregate metrics, interval method, sample count |
| `permutation_statistics.parquet` | Permutation ID, target hash, statistic, completion/failure |
| `deviations.md` | Every scientific/configuration departure with timing and reason |
| `status.json` | `pending/running/complete/failed/not_applicable` for each stage |

Use unique-key assertions before merges and append operations. Resume must not duplicate prediction rows or silently combine outputs from different preprocessing/configuration versions. A completed stage must validate row counts and required hashes before its status changes to `complete`.

## 19. Figures and final report

Generate vector PDF/SVG plus PNG at 300 dpi for each figure. Use plain white backgrounds, readable labels, consistent class colors, and explicit units. All figure data must also be exported.

Required figures:

1. **Cohort flow:** inventoried, PD, concurrent score, usable rest EEG, QC exclusions, final N.
2. **Prediction:** held-out MAE with conditional participant intervals for each class/matrix, plus mean, median, and covariate baselines.
3. **Predicted versus observed:** cross-fitted participant predictions, labeled if repeat-averaged.
4. **Acceptance versus epsilon:** fractions and counts, separated by class, with library sizes shown.
5. **Importance heatmap:** candidates × features/groups for a representative outer partition; signed common-importance scale. Choose the partition by a fixed rule, such as repeat 0/fold 0, not by visual attractiveness.
6. **Importance ranges:** minimum–maximum and median for the most frequently important groups, with separate native plots where useful.
7. **H3 grouping:** chance-adjusted agreement and range summaries for the same channel models explained by channel, region, and band; real-label and shuffled-label references.
8. **H4 compatibility:** coverage/distance summaries and Elastic Net intervals with MLP points, using the global-performance subset.
9. **Robustness:** epsilon, explanation cap, bootstrap refits, and ICA comparison.
10. **Optional only:** constrained/unrestricted accuracy and stability comparison.

The report must be generated from saved tables and cover: verified dataset/target; exclusions; leakage protections; predictive uncertainty; sampled-set limitations; grouped explanation findings; H4’s exact containment definition; shuffled-label results; deviations; pending work; and reproducibility instructions.

Do not conclude “clinicians can trust feature X” from this study alone. A supported conclusion is narrower: “Within this dataset and tested model collection, band-level reliance was more reproducible than channel-level reliance.” If prediction does not beat baselines, say so before discussing biomarkers.

Do not estimate a required future sample size from this single small dataset as though it were established. An optional participant-subsampling learning curve must tune within every subsample and report substantial uncertainty; extrapolated sample-size requirements remain exploratory.

## 20. Tests that verify scientific behavior

Write tests for these consequential invariants. They should demonstrate failure when leakage or a numerical mistake is introduced, rather than merely checking that a function mirrors itself.

1. **Participant separation:** no participant ID overlaps training, inner validation, early stopping, or outer test in a prohibited way; duplicates from a bootstrap never straddle a boundary.
2. **One supervised row per person:** changing the number of epochs does not increase supervised sample count.
3. **Training-only transformations:** an extreme held-out value does not change training imputation, scaling, variance selection, target moments, or selected setting.
4. **Target-stratification rebuilding:** under label permutation, strata are generated from the shuffled target rather than original tertiles.
5. **Known-frequency signal:** synthetic 10-Hz and 20-Hz signals concentrate power in the intended bands; band integrals approximately sum to the 1–45-Hz integral; relative powers sum to one.
6. **Unit conversion:** a known microvolt sine wave produces the expected variance/power after conversion to volts.
7. **Unique clean duration:** overlapping windows `[0,4]`, `[2,6]`, `[4,8]` provide eight unique seconds, not twelve.
8. **Feature identity:** a dropped or all-missing training feature maps back correctly to the full importance schema.
9. **Rashomon membership:** hand-constructed losses satisfy exact epsilon boundaries and membership is monotone as epsilon grows.
10. **No outer-test selection:** changing only outer test y leaves candidate library, screening scores, memberships, refitted model hashes, and explanation subset IDs unchanged.
11. **Grouped permutation:** every column in a group uses the identical row permutation and unpermuted columns remain intact.
12. **Importance sign:** a synthetic informative feature has positive average MAE-increase importance; negative importances are not erased from saved results.
13. **Aggregation distinction:** a nonlinear example verifies grouped permutation need not equal a sum of atomic permutation importances.
14. **Metric edge cases:** constant target, constant predictions, empty positive top sets, zero baseline error, and singleton/empty candidate sets produce explicit undefined flags where required.
15. **Repeated-CV metrics:** primary mean absolute error is calculated before any prediction averaging; a small hand-worked example distinguishes them.
16. **H4 definition:** a constructed MLP vector with 80% coordinates inside has coordinate coverage .8 but all-coordinate containment false.
17. **Permutation p-value:** hand-worked statistics verify the +1 numerator/denominator correction and maximum-across-models statistic.
18. **Optional isolation:** with the extension off and its dependency absent, every core smoke stage still succeeds.
19. **Resume integrity:** restarting a stage does not duplicate rows or load mismatched cached artifacts.
20. **Optional spectral fit:** when enabled, a synthetic aperiodic-plus-alpha spectrum yields approximately the known exponent and peak center; a peakless spectrum yields missing PAF rather than zero.

For stochastic signal tests, use fixed seeds and scientifically reasonable tolerances, not brittle exact-value assertions. Run a complete synthetic end-to-end smoke workflow and verify the final report identifies all synthetic outputs as synthetic.

## 21. CLI contract, run commands, and resource management

Build this CLI with help text and actionable errors. Each command accepts `--config`, `--run-id`, and where relevant `--resume`, `--outer-repeat`, `--outer-fold`, and `--permutation-id` so jobs can run independently on a cluster.

```bash
python -m pd_eeg doctor
python -m pd_eeg audit --config configs/core.yaml
python -m pd_eeg preprocess --config configs/core.yaml
python -m pd_eeg features --config configs/core.yaml
python -m pd_eeg freeze-protocol --config configs/core.yaml
python -m pd_eeg splits --config configs/core.yaml
python -m pd_eeg predict --config configs/core.yaml --resume
python -m pd_eeg rashomon --config configs/core.yaml --resume
python -m pd_eeg explain --config configs/core.yaml --resume
python -m pd_eeg stability --config configs/core.yaml
python -m pd_eeg bootstrap-refits --config configs/core.yaml --resume
python -m pd_eeg permute-prediction --config configs/core.yaml --resume
python -m pd_eeg permute-explanations --config configs/core.yaml --resume
python -m pd_eeg ica-sensitivity --config configs/core.yaml --resume
python -m pd_eeg figures --config configs/core.yaml
python -m pd_eeg report --config configs/core.yaml
python -m pd_eeg verify-run --config configs/core.yaml
```

`freeze-protocol` verifies resolved target/montage mappings, records the settings and audit hashes, writes the analysis inventory, and prevents silent edits under an existing run ID. It is an automated reproducibility step, not a routine request for user permission.

`doctor` checks dependency versions, format readers, raw-file readability, disk space, source snapshot consistency, and optional dependency isolation. It must not print private environment variables.

Optional commands must require an explicit enable flag/config:

```bash
python -m pd_eeg biomarkers --config configs/neuroscience.yaml
python -m pd_eeg neuroscience-compare --config configs/neuroscience.yaml --resume
```

### Synthetic smoke profile

Provide a self-contained demo such as:

```bash
python -m pd_eeg synthetic-data --output data/synthetic --participants 36 --seed 20261203
python -m pd_eeg run-all --config configs/smoke.yaml
pytest -q
```

The smoke profile uses 3 outer folds, one repeat, 2 inner folds, small grids, 3 importance permutations, 3 bootstrap refits, 3 label shuffles, and at most 5 explained models. Its only purpose is software verification. Give it an unmistakable `synthetic_smoke` experiment ID and output directory. It is never acceptable as the real scientific result.

### Compute planning and graceful partial completion

This full design is computationally substantial. Before launching all jobs, benchmark one complete outer fold, one H1 shuffle, and one explanation shuffle with the intended libraries. Use those measurements to estimate fit counts, wall time, peak memory, prediction batches, and output sizes in `reports/compute_plan.md`. Include the 1,000-fold multiplier for H1 shuffles and the separate 100-shuffle explanation analysis. Do not promise that this automatically fits in eight weeks on a laptop.

Run per-fold/permutation jobs with atomic output writes and completion manifests. A failed candidate is recorded as failed; a failed permutation must be resumed or explicitly remain incomplete. Never drop difficult failed shuffles from the null distribution and still report the intended completed count.

If resources are insufficient, finish validated software, the audit, and all affordable prespecified stages. Leave long stages pending with exact commands and estimated costs. Reducing counts, model scope, or repetitions is a scientific protocol amendment that must be disclosed, not a hidden optimization. Report interim permutation counts only as interim, and do not choose a stopping point because the p-value becomes favorable.

## 22. Implementation milestones and acceptance gates

| Milestone | Work | Acceptance gate |
| --- | --- | --- |
| 0. Scaffold | Environment, package, config validation, CLI, synthetic generator | Installable package; `doctor` and initial tests pass |
| 1. Audit | Version-pinned data inventory, source adapter, clinical joins, target choice, montage resolution | No guessed clinical semantics; one documented target per selected participant; audit report exists |
| 2. EEG and features | Participant-local cleaning, PSD, feature matrices, mapping/QC figures | Unit/spectral/duration tests pass; one row/person; exclusions logged |
| 3. Protocol and splits | Freeze settings, inventory experiments, save nested participant partitions | No overlap; target-tertile fallback tested; full/smoke outputs isolated |
| 4. Prediction | Baselines, three model classes, three matrices, matched covariate comparison | All held-out predictions present; training-only transforms tested; primary metrics reproducible |
| 5. Multiplicity | Candidate libraries, screening, epsilon sweep, refits | Membership ignores test labels; failed counts visible; exact subset IDs saved |
| 6. Explanations | Native/common/grouped importance, categories, substitution, H3/H4 | Common scale across classes; feature universes explicit; undefined cases preserved |
| 7. Robustness | Bootstrap sensitivity, H1 permutations, explanation null, ICA | Actual completed counts reported; incomplete stages remain pending |
| 8. Reporting | Figures, exported figure data, report, run verifier | Every headline number traceable; no synthetic/real mix; limitations and deviations included |
| Optional. Biomarkers | Literature gate, compact panel, matched comparison | Explicitly enabled; missingness and fit QC logged; no unsupported equivalence claim |

Do not leave the user with only a plan when the data and tools permit execution. Conversely, do not claim a run is complete because scripts were written. Use separate status fields for `implemented`, `tested_synthetic`, and `executed_real`.

## 23. Mandatory handoff to the next AI or researcher

Maintain `HANDOFF.md` with:

1. Absolute project root and environment activation command.
2. Current code commit and configuration/run IDs.
3. Dataset version, downloaded subset, verified target and montage mappings.
4. Completed milestones and actual tests run.
5. Real-data experiments completed, failed, running, and pending.
6. Paths to authoritative outputs, not just screenshots or prose summaries.
7. Exact next command and its dependencies, expected runtime, and disk needs.
8. Open scientific decisions, with the evidence already checked.
9. Confirmation that optional neuroscience work is enabled or disabled.

At completion, deliver the repository or repository link, `README.md`, this frozen analysis specification, lockfile, audit/QC report, predictions and metric tables, candidate/set summaries, importance/stability tables, figures and their data, final report, tests, and a concise execution-status summary. Do not include raw EEG in a code bundle unless explicitly requested and appropriate for the data distribution route.

## 24. Sources and required reading

These are primary dataset, methods, or developer sources checked while preparing this guide. The detailed numeric protocol above is a proposed implementation, not a claim that these sources endorse every threshold or grid. Recheck APIs against the environment versions actually locked for implementation.

- **S1. Dataset snapshot:** OpenNeuro ds007526, version 1.0.2 landing page. https://openneuro.org/datasets/ds007526/versions/1.0.2
- **S2. Dataset README and source metadata:** OpenNeuroDatasets/ds007526. https://github.com/OpenNeuroDatasets/ds007526
- **S3. Dataset mirror/catalog:** NEMAR on007526. Use for source discovery and cross-checking; do not mix its version label with an OpenNeuro snapshot. https://nemar.org/dataset/on007526
- **S4. BIDS signal reading and sidecar handling:** MNE-BIDS `read_raw_bids`. https://mne.tools/mne-bids/stable/generated/mne_bids.read_raw_bids.html
- **S5. ICA artifact correction:** MNE-Python tutorial. https://mne.tools/stable/auto_tutorials/preprocessing/40_artifact_correction_ica.html
- **S6. Welch PSD API:** MNE-Python `psd_array_welch`. https://mne.tools/stable/generated/mne.time_frequency.psd_array_welch.html
- **S7. MLP API and built-in stopping behavior:** scikit-learn `MLPRegressor`. https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPRegressor.html
- **S8. Spectral parameterization packages and version distinction:** developer documentation. https://specparam-tools.github.io/
- **S9. Model reliance and Rashomon interpretation:** Fisher, A., Rudin, C., and Dominici, F. (2019). *All Models are Wrong, but Many are Useful: Learning a Variable’s Importance by Studying an Entire Class of Prediction Models Simultaneously*. Journal of Machine Learning Research, 20(177), 1–81. https://jmlr.org/papers/v20/18-760.html
- **S10. Permutation importance and correlated-feature limitations:** scikit-learn developer guide. https://scikit-learn.org/stable/modules/permutation_importance.html
- **S11. Optional biomarker literature starting point:** *Medication-invariant resting aperiodic and periodic neural activity in Parkinson’s disease*. Verify methods and exact claims before using it to preregister a feature. https://pubmed.ncbi.nlm.nih.gov/37937898/

The focused source checks used to prepare this implementation guide are **not** a completed systematic novelty review. The implementing researcher must still document the prior-work search before claiming the application is new.
