# Parkinson's EEG motor-severity prediction and explanation stability (Rashomon analysis)

Implementation of `PD_EEG_Implementation_Guide.md` for *Interpretable ML for Predicting Parkinson's Motor Symptom Severity from EEG: A Rashomon Analysis of Explanation Stability* (Carpenter & Hao).
Dataset: OpenNeuro **ds007526** (PD-EEG resting + walking). Predictive associations only — no causal or clinical-validity claims.

**Honest status in one paragraph (2026-12-04).** All code for every required experiment is written, unit-tested and exercised end-to-end on a **synthetic** dataset
(`python -m pd_eeg run-all --config configs/smoke.yaml`, ~1-2 min, 42 tests passing + 1 optional skipped, verifier OK, Python 3.12). Phase C code gaps closed 2026-12-04 (QC plots, adjacency graph, primary-ensemble summary, native exports, range-violation table, Figure 10). ds007526 snapshot **1.0.2** is downloaded
(PD rest recordings + metadata, SHA-256 verified), all dataset semantics in `configs/core.yaml` are resolved from the dataset's documentation, the real-data **audit**
ran (N=113 PD before QC); **preprocessing and features ran for all 113** (113/113 pass QC), the protocol is **frozen as run `full_1bc25b03`** (commit `6726ed3`)
(re-frozen at commit `3495fe3`) and splits exist (10 x 5 x 5). The compute benchmark is complete (≈ 300 CPU-h for the frozen scope,
`reports/compute_plan.md`). Models and every scientific stage have **not** been run on real data. Where the last session stopped: `HANDOFF.md`.
No scientific result exists yet. Synthetic outputs are labelled SYNTHETIC everywhere and must never be reported.

---
## 1. Quick start (software verification, no human data)
```bash
python -m venv .venv && source .venv/bin/activate           # Python >= 3.11; tested on 3.12.16 (Windows: `conda create -p .venv python=3.12`) and 3.13
pip install -e .                                           # or: pip install -r requirements-lock.txt && pip install -e . --no-deps
pip install fooof==1.1.1                                   # ONLY for the optional biomarker extension / its test
python -m pd_eeg doctor --config configs/smoke.yaml
python -m pd_eeg run-all --config configs/smoke.yaml       # synthetic data -> report (reports/final_report_synthetic_smoke_*.md)
pytest -p no:warnings                                       # 42 tests (+1 skipped without fooof)
```

## 2. Real-data workflow (do in this order)
| Step | Command | Gate / what to check |
|---|---|---|
| 0 | `python -m pd_eeg doctor --config configs/core.yaml` | deps, disk, raw-file readability (git-annex placeholders fail) |
| 1 | `python scripts/download_data_openneuro.py` (no datalad needed; used 2026-12-04) or `bash scripts/download_data.sh` (datalad + git-annex) | snapshot tag 1.0.2 = mirror commit `3644d723`; every PD rest `.set` is verified against its git-annex SHA-256 key |
| 2 | `python -m pd_eeg discover --config configs/core.yaml` → `reports/discover.md` | read README, `participants.json`, clinical data dictionaries |
| 3 | **Edit `configs/core.yaml`**: every `null` under `data:` (see §5) + write `data/metadata/full/column_mapping.yaml` (template: `.example`) | target = documented MDS-UPDRS-III **total, concurrent with EEG** (guide 6.2). Do not pick it by correlations |
| 4 | `python -m pd_eeg audit --config configs/core.yaml` | `reports/data_audit.md`, `participants_audit.tsv`; blockers are listed if config is incomplete |
| 5 | `python scripts/make_source_manifest.py --config configs/core.yaml` | sizes + SHA-256 of fetched files |
| 6 | `python -m pd_eeg preprocess --config configs/core.yaml` (or one job per participant: `scripts/make_job_lists.py` → `jobs/preprocess.txt`) | QC JSONs in `data/metadata/full/qc_standard/` |
| 7 | `python -m pd_eeg features --config configs/core.yaml` then `python -m pd_eeg qc-plots --config configs/core.yaml` | final N; `region_assignment.tsv`, `sensor_adjacency.tsv` and `figures/qc_full_standard/` (raw-vs-clean PSD for the first 3 sorted IDs + all failures; sensor/region map) — **inspect**; fails if a region has no valid channel |
| 8 | `python -m pd_eeg freeze-protocol --config configs/core.yaml` | writes `artifacts/<run_id>/run_manifest.json`; later edits under that run id are refused |
| 9 | `python -m pd_eeg splits --config configs/core.yaml` | N-branch (5x10x5 / 3x10x3 / unsupported) |
| 10 | `python -m pd_eeg benchmark --config configs/core.yaml` | writes `reports/compute_plan.md` (do this before launching everything) |
| 11 | `python scripts/make_job_lists.py --config configs/core.yaml` then `bash scripts/slurm/submit_all.sh configs/core.yaml` | see §3 |
| 12 | `python -m pd_eeg stability --config configs/core.yaml --bootstrap` (+ `ica-sensitivity`, `figures`, `report`, `verify-run`) | `status.json` honestly lists pending work |
Optional extension (disabled): see §6.

## 3. Running on a cluster (no GPU needed — scikit-learn/MNE are CPU-only)
`scripts/make_job_lists.py` writes `jobs/*.txt`, one **independent, resumable** command per line (per matrix×class×repeat×fold, per participant, per permutation chunk).
`scripts/slurm/array.sbatch` runs line `$SLURM_ARRAY_TASK_ID`; `scripts/slurm/submit_all.sh` chains them with dependencies
(predict ∥ baselines → rashomon → explain → bootstrap-refits; H1 permutations ∥; explanation null after rashomon; final stage last).
Edit: the venv activation line in `array.sbatch`, `--mem/--time`, `MAXPAR`. Without a scheduler (incl. Windows): `python scripts/run_jobs_local.py jobs/<stage>.txt -j 12`
(per-job logs in `logs/<stage>/`, failures in `logs/<stage>/summary.json`). Any scheduler/GNU-parallel works with the same lists
(`parallel -j N < jobs/predict.txt`). Re-submitting after a crash is safe: finished partitions are skipped (atomic writes, per-partition files).
One BLAS thread per job is enforced. `explain` needs **all** `rashomon` jobs for that matrix/repeat/fold (global-performance subset) and fails loudly otherwise.
`python -m pd_eeg stability` scans partition files and sets predict/rashomon/explain to `complete` or `pending` (with the missing counts).

**Measured single-core costs** (N=100, p=1536 channel features, full grids, sandbox CPU; indicative only — run `benchmark`):
Elastic Net primary grid 0.3 s / inner split, library 1.1 s; tree primary 1.2 s, library (660 specs) 10.7 s; one 5-seed MLP ensemble spec ≈ 9 s / inner split.
Rough totals: MLP screening ≈ 150–250 CPU-h, EN+tree screening ≈ 10–20 CPU-h, explanations tens of CPU-h, **H1 permutations (EN+tree, 1 repeat, 1000 shuffles) ≈ 1,000 × 15 partitions × ~minutes**, explanation null (EN, channel, 1 repeat, 100 shuffles) ≈ 100 × (3 partitions × ~5–10 min). Re-measure.

## 4. Repository map
`src/pd_eeg/`: `config` (YAML+`extends`, validation, blockers) · `audit` (inventory, join, target, N-branches) · `preprocess` (label-blind cleaning, QC, ICA variant) · `features` (Welch PSD, band power, regions, 3 matrices) ·
`data_stages` (stage drivers) · `splits` (nested participant CV, tertile strata w/ fallbacks) · `models` (train-only preprocessing, EN path solver, tree, MLP w/ MAE early stopping, candidate libraries) ·
`predict` (nested CV, baselines, repeated-CV metrics) · `rashomon` (screening, membership, global subset) · `explain` (subsets, grouped permutation importance, native importances) ·
`stability` / `analysis` (agreement, categories, H4, substitutes) · `statistics` (bootstrap, H1) · `jobs` (orchestration, permutations, aggregation) · `sensitivity` (bootstrap refits, ICA, explanation bootstrap) ·
`biomarkers`, `neuro_compare` (optional) · `figures`, `report`, `verify`, `benchmark`, `synthetic`, `cli`.
Outputs per run: `artifacts/<run_id>/` (`partitions/<exp>/<matrix>__<class>/r<R>_f<F>/…`, `predictions_core.parquet`, `metrics_summary_core.tsv`, `stability_core.parquet`,
`importances_core.parquet`, `feature_categories_core.tsv`, `h4_coverage_core.parquet`, `rashomon_summary_core.parquet`, `h1_result.json`, `explanation_null_comparison.tsv`, `status.json`, `verify_report.json` …), `figures/<run_id>/` (+`data/*.csv`), `reports/final_report_<run_id>.md`.

## 5. Config fields resolved (2026-12-04; justification in `data/metadata/full/column_mapping.yaml`)
Target `participants.tsv:updrs_part_iii` (MDS-UPDRS-III, 0–132); group `group==PD`; join on `participant_id`, no sessions; covariates age, sex, disease duration (months→years);
medication state **undocumented** (null); line frequency 50 Hz; 60 scalp sites (EOG1–4 and VREF excluded); positions from `electrodes.tsv` (`montage_name` null); EOG1–4 for the ICA variant only.
Original guidance kept below for any future dataset version:

`data.group_column`, `data.pd_group_value`, `data.target_column`, `data.target_definition`, `data.target_instrument`, `data.target_range`, `data.clinical_table`, `data.clinical_join_keys`
(`eeg_visit_column`, `medication_state_column`, `covariate_columns.*`, `line_frequency_hz`, `montage_name`, `scalp_channel_pattern`, `eog_channels` should also be resolved/justified).
Specifically for EGI nets: set `scalp_channel_pattern` to exclude face/neck channels (muscle contaminates 30–45 Hz) and make sure a real coordinate file is read, otherwise region assignment fails by design.

## 6. Optional neuroscience-constrained extension (OFF)
Set `extensions.neuroscience_constrained: true`, `pip install fooof==1.1.1`, complete `reports/biomarker_preregistration.md` (template provided), re-run `preprocess`
(stores the 0.25 Hz PSD), then `biomarkers` and `neuroscience-compare`. Core never imports it (tested). No equivalence claim is made without a prespecified margin.

## 7. Deviations from the guide
Sixteen amendments, all decided before any real result (A15 = real-data adapter decisions: discontinuities, scalp set/CAR, no silent BIDS fallback; A16 = sensor adjacency graph = symmetric 4-NN on recorded positions) — see **`reports/deviations.md`** (symmetric bootstrap regime with bias-matched reference, penalty-relaxed covariates, weak-signal gate,
best-constant H1 baseline, reduced H1/null scope for feasibility, atomic permutation off by default, global-subset explanation sampling, …).

---
## 8. PROGRESS / TO-DO (complete list)

### 8.1 Done and tested on synthetic data
Config/validation/hashes/seeds · audit + join + target logic · preprocessing (units check, notch, 1–45 Hz FIR, resample, bad channels, ICA variant, interpolation, CAR, epochs, unique-clean-duration) ·
PSD/feature matrices (12C / 60 / 12) · region assignment (labels + geometry) · nested splits with strata rebuild · EN/tree/MLP pipelines with train-only transforms and MAE early stopping ·
baselines (mean, median, covariate ridge) · matched covariate-vs-EEG incremental comparison · extended libraries + boot regime · epsilon sweep · class-local and global membership ·
capped explained subsets (+cap sensitivity) · native + grouped permutation importance (channel/region/band) · categories, spread, adjusted Jaccard, Spearman, threshold sweep · H4 coverage/containment ·
substitute pairs (native) · participant bootstrap CIs · conditional explanation bootstrap · H1 permutation test · shuffled-label explanation reference · bootstrap-refit sensitivity · ICA sensitivity on shared cohort ·
optional biomarkers + constrained/unrestricted comparison (code; spectral fit tested) · figures 1–9 · result-driven report · verifier · benchmark · CLI · cluster scripts · 26 tests.

### 8.2 Must be done by a person / with the real data (blocking)
1. ✔ (2026-12-04) Acquired ds007526 1.0.2 (116 PD rest recordings + metadata), verified, `doctor` OK, `source_manifest.json` written.
2. ✔ `discover`; config resolved; `column_mapping.yaml` written. **Open:** medication state is undocumented and score timing is implicit (see column_mapping) — stated as limitations.
3. ✔ format (EEGLAB .set via mne-bids), 60 scalp channels, 250 Hz, CapTrak electrodes, 50 Hz verified; full preprocessing 113/113 pass QC (0–6 bad channels, 164–242 s clean);
   features 113 x 720/60/12; `region_assignment.tsv` inspected (frontal 18, central 13, parietal 13, temporal 10, occipital 6; 27 channels by geometry, ≤23° from anchor; no Cz because VREF is the vertex reference).
4a. ✔ `freeze-protocol` → run `full_1bc25b03` (commit `3495fe3`); `splits` → N=113, 10 repeats x 5 folds. ✔ `benchmark`: core 60, H1 143,
   explanation null 75 CPU-h (+ ≈ 20–40 unbenchmarked) — no scope reduction proposed. Local runner: `scripts/run_jobs_local.py jobs/<stage>.txt -j 12`.
4. Run `make_source_manifest.py`, `freeze-protocol`, `benchmark`; review `reports/compute_plan.md`; decide on any scope reduction **before** looking at results (then amend `deviations.md`).
5. ✔ **Phase E done 2026-12-06** (Duke CS SLURM): all stages complete, `verify-run` 31/31 PASS on the cluster and locally. ✔ Phase F: `reports/interpretation_full_1bc25b03.md` (read with the generated `final_report_full_1bc25b03.md`), `reports/prior_work_search.md`. **Pending:** Elastic Net and tree conditional explanation bootstraps (overwritten by a file-name collision), so run `python scripts/recover_explanation_bootstrap.py` on the cluster, copy back `explanation_bootstrap_core_*.tsv` and fill section 3 of the interpretation.
6. Document the prior-work search (Rashomon / model-reliance in EEG) before claiming novelty. (Context found while checking: ds007526 was already used for PD-subtype microstate work — cite it.)
7. Optional: write the biomarker preregistration and run the extension.

### 8.3 Known code gaps (not implemented / to improve)
1. ✔ Real-data audit and reader tested on ds007526 (fixes: covariate units, POSIX paths, discontinuity annotations, no silent BIDS fallback, clinical fields kept out of preprocessing logs; regression tests in `tests/test_real_data_adapters.py`). ICA with the real EOG channels is still untested.
2. ✔ QC plots (`qc-plots`, `src/pd_eeg/qc_plots.py`): raw-vs-clean PSD for the first 3 sorted passing IDs + every failure; sensor/region map with adjacency edges. Fixed a latent bug: the raw QC PSD unpacked `psd_array_welch` as (freqs, psds) — QC-only, features were unaffected.
3. ✔ Sensor adjacency graph (`features.sensor_adjacency`, A16) saved to the derived dir and `data/metadata/<profile>/sensor_adjacency_<variant>.tsv`; substitute pairs carry `same_channel` and `neighbouring_sensors` (NaN when not channel-level).
4. ✔ Primary-MLP-ensemble supplementary outputs: `primary_ensemble_importance[_summary]_core.tsv`, `figS1_primary_mlp_ensemble`, report section; still excluded from set statistics.
5. ✔ Native outputs: `native.parquet` now has signed/absolute standardized EN coefficients, absolute shares, `x_sd`, `x_mean`, `coef_score_units` (score points per original feature unit); tree rules with original-unit thresholds in partition `tree_rules.jsonl` and run-level `tree_rules_core.jsonl`; per-partition EN summary `native_elastic_net_summary_core.tsv`.
6. ✔ `range_violations_core.tsv` (+ report table); predictions remain unclipped.
7. ✔ Figure 10 (optional extension) drawn when its tables exist (skipped otherwise). Figure 8 is skipped when H4 is not evaluable (e.g., no MLP in the global-performance subset) — by design.
8. Optional participant-subsampling learning curve (guide 19) **not implemented** (optional; would need tuning inside every subsample).
9. ✔ Lockfile regenerated under Python 3.12.16 (Windows). Regenerate on the cluster if its Python differs; 3.11 still not verified.
10. Resume caches are keyed by candidate id, split tag and y-hash via the partition directory, but only `freeze-protocol` guards against changed features under the same run id: never reuse a run id after changing data/code.
11. ✔ Git repository initialised (branch `main`); commit before every `freeze-protocol`.
12. ICA: `eog_zscore: 3.0` is only attainable with enough components (a warning is logged when < 12); convergence test uses `n_iter_` heuristically; frontal-proxy EOG variant not implemented (ICA marked infeasible if no genuine EOG).
13. MLP early stopping can select 1–5 epochs when the stopping MAE is noisy/flat (observed on weak-signal synthetic features). Distribution of selected epochs is saved (`selected.json`, `Model.info`) — review it; consider `min_delta`/patience only as a documented pre-result amendment.
14. Window/PSD edge handling relies on MNE Welch with `n_fft=500` (nominal 0.5 Hz grid); bands integrate with interpolated edges (tested).
15. Region-level adjusted Jaccard has d=5 → k=1 (top-1 agreement). Report with that caveat (already in the report text).
16. Explanation bootstrap holds Monte-Carlo SE fixed and uses a reduced random-Jaccard simulation count (≤2000) for speed.
17. `full` profile H1/null scopes are the amended reduced ones (A5/A6); extending to all nine procedures / all classes only needs config edits + compute.

### 8.4 Experiment status (real data)
| Experiment | Code | Synthetic-tested | Real executed |
|---|---|---|---|
| core_prediction, core_incremental | ✔ | ✔ | ✘ pending |
| core_rashomon, core_grouping, core_h4 | ✔ | ✔ (H4 not evaluable in tiny smoke) | ✘ pending |
| h1_permutations (amended scope) | ✔ | ✔ (3 shuffles) | ✘ pending |
| explanation_null (amended scope) | ✔ | ✔ (3 shuffles) | ✘ pending |
| bootstrap_refits | ✔ | ✔ | ✘ pending |
| ica_sensitivity | ✔ | ✔ | ✘ pending |
| neuroscience_extension (optional, off) | ✔ | spectral-fit test only | ✘ off |
| walking_transfer, personalization | out of scope | – | – |
