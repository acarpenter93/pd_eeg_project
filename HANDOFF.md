# HANDOFF (update after every working session)
Last session: 2026-12-04 (Phases A and B of the takeover prompt).

1. Project root: the directory containing this file. Environment: conda Python 3.12.16 at `./.venv`
   (Windows: `.venv/python.exe`; Linux/cluster: recreate per README §1 and `pip install -r requirements-lock.txt && pip install -e . --no-deps`).
2. Code commit: see `git log -1` (branch `main`); the commit closing this session is "Phase B: real-data adapters ...".
   Config hash for `configs/core.yaml`: `python -m pd_eeg doctor --config configs/core.yaml` (was `a194e2c54993` before A15 text-only edits; re-check). Run id = `full_<confighash8>`. **No run frozen yet.**
3. Dataset: ds007526 snapshot **1.0.2** (mirror commit `3644d723a59035e0f12bb31eba93fb53e5e4cad6`) in `data/raw/ds007526`
   (116 PD rest `.set` + sidecars + metadata; SHA-256 verified vs git-annex keys); git mirror for provenance in `data/raw/ds007526_git`.
   Manifest: `data/metadata/full/source_manifest.json`. Semantics resolved: `configs/core.yaml` + `data/metadata/full/column_mapping.yaml`.
4. Audit: 144 inventoried, 116 PD, **113 included pre-QC** (3 missing target), 0 join issues, 0 missing covariates; branch 5x10x5.
   Preprocessing piloted on 3 participants (60 ch, 105–114 epochs, 222–234 s clean, ~3 s each). Full preprocess NOT run.
5. Milestones (guide §22): 0 scaffold ✔ · 1 audit ✔ (real) · 2 EEG+features (code ✔, real preprocessing pilot only, QC plots missing) · 3–8 code ✔, real ✘ · optional biomarkers off.
   Tests: `pytest -p no:warnings` → 30 passed, 1 skipped (fooof absent). Synthetic `run-all` + `verify-run` OK on 3.12.
6. Real experiments: none completed, none running. Authoritative outputs: none real. `artifacts/synthetic_smoke_*/` are software tests only (never cite).
7. Next commands (Phase C, then D):
   - implement QC plots, adjacency graph, PRIMARY_ENSEMBLE summary, native exports, range-violation table (README §8.3 items 2–6) + tests;
   - `python -m pd_eeg preprocess --config configs/core.yaml` → `python -m pd_eeg features --config configs/core.yaml` → inspect `data/derived/full/standard/region_assignment.tsv`;
   - commit → `freeze-protocol` → `splits` → `benchmark` → propose any scope reduction before running.
8. Open scientific decisions for the PI:
   - Medication state at the UPDRS-III assessment is **undocumented**; score timing relative to EEG is implicit (one cross-sectional row per participant). Proceeding with these stated as limitations unless told otherwise.
   - EOG1–4 (periocular net electrodes, typed EEG by the dataset) are declared EOG for the ICA sensitivity variant only.
   - Inferior 10-10 sites (F9/F10, T9/T10, TP9/TP10, P9/P10) are kept in the scalp set.
   - Earlier open items still stand: H1/null scope amendments A5/A6, non-inferiority margin (optional), cluster details.
9. Optional neuroscience extension: **disabled**.
