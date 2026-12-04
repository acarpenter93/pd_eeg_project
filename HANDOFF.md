# HANDOFF (update after every working session)
Last session: 2026-12-04, ended 15:05 EST **in the middle of Phase D** (Phases A, B, C done).

## WHERE WE STOPPED
- Done in Phase D: full preprocessing (113/113 pass QC), features, QC plots, region/adjacency inspection, `freeze-protocol`, `splits`.
- **Stopped at:** `python -m pd_eeg benchmark --config configs/core.yaml`, interrupted on purpose during band/MLP screening.
  Partial single-partition timings are in `reports/compute_plan.md` (marked INTERIM): predict+screen ≈ 30 min per outer partition
  single-core, so ≈ 25 CPU-h for all 50 partitions (≈ 80% MLP screening). `explain`, H1 shuffle and explanation-null shuffle costs
  are **not measured yet**. No scope reduction proposed yet. No predictive performance has been viewed.
- **Resume with:** `.venv/python.exe -m pd_eeg benchmark --config configs/core.yaml` (≈ 1 h+, single core; clears its own scratch),
  read `reports/compute_plan.md`, then decide/propose any scope reduction (README §8.2 item 4) BEFORE Phase E.

## State
1. Project root: the directory containing this file. Environment: conda Python 3.12.16 at `./.venv`
   (Windows: `.venv/python.exe`; Linux/cluster: recreate per README §1 and `pip install -r requirements-lock.txt && pip install -e . --no-deps`).
2. Code commit: `9e1c7ad` (branch `main`) = the commit recorded in the frozen run manifest.
   **Frozen run: `full_1bc25b03`** (config hash `1bc25b03…`, frozen 2026-12-04T15:05:28; contains only `run_manifest.json`, `split_manifest.json`, `status.json`).
   It was re-frozen once at 15:05 after a benchmark-only code fix (`full_1bc25b03` had no results; old copy deleted). Any further change to
   code, config, data or features → commit and use a new `--run-id`.
3. Dataset: ds007526 snapshot **1.0.2** (mirror commit `3644d723a59035e0f12bb31eba93fb53e5e4cad6`) in `data/raw/ds007526`
   (116 PD rest `.set` + sidecars + metadata; SHA-256 verified vs git-annex keys); git mirror for provenance in `data/raw/ds007526_git`.
   Manifest: `data/metadata/full/source_manifest.json`. Semantics resolved: `configs/core.yaml` + `data/metadata/full/column_mapping.yaml`.
4. Cohort: 144 inventoried, 116 PD, 113 included (3 missing target), **113/113 pass preprocessing QC** (0–6 bad channels, 164–242 s clean);
   final N = 113 → 5 outer folds x 10 repeats x 5 inner folds. Features: channel 113x720, region 113x60, band 113x12 (no NaN).
   Region assignment: frontal 18, central 13, parietal 13, temporal 10, occipital 6 (27 channels by geometry, ≤23°). Adjacency: 141 edges, degree 4–7.
   QC figures: `figures/qc_full_standard/` (raw-vs-clean PSD sub-029/030/031; sensor_regions). Note: no Cz channel (VREF = vertex reference).
5. Milestones (guide §22): 0 ✔ · 1 audit ✔ real · 2 EEG+features ✔ real · 3 protocol+splits ✔ real · 4–8 code ✔, real ✘ · optional biomarkers off.
   Tests: `pytest -p no:warnings` → 41 passed, 1 skipped (fooof absent). Synthetic `run-all` + `verify-run` OK on 3.12.
   Remaining optional code gap: participant-subsampling learning curve (not implemented).
6. Real experiments: none completed, none running. No real scientific result exists. `artifacts/synthetic_smoke_*/` = software tests only.
7. Bugs fixed this session on real data (all with regression tests): covariate units; POSIX paths; discontinuity annotations; silent BIDS
   fallback; clinical fields in logs; source-manifest commit; raw QC PSD unpacking; **NaN VREF position breaking all interpolation
   (had caused 29 spurious QC failures)**; benchmark scratch path.
8. Next commands after the benchmark (Phase E): `python scripts/make_job_lists.py --config configs/core.yaml`; locally `parallel -j N < jobs/<stage>.txt`
   or edit `scripts/slurm/array.sbatch` + `submit_all.sh` for the cluster (README §3).
9. Open scientific decisions for the PI:
   - Medication state at the UPDRS-III assessment is **undocumented**; score timing relative to EEG is implicit. Proceeding with these as stated limitations unless told otherwise.
   - EOG1–4 (periocular net electrodes, typed EEG by the dataset) are declared EOG for the ICA sensitivity variant only.
   - Inferior 10-10 sites (F9/F10, T9/T10, TP9/TP10, P9/P10) are kept in the scalp set.
   - Amendments A15 (adapter decisions) and A16 (4-NN sensor adjacency) recorded before results.
   - Still open: H1/null scope amendments A5/A6 vs measured costs; whether to run locally (20 cores) or on a cluster (details needed); non-inferiority margin (optional).
10. Optional neuroscience extension: **disabled**.
