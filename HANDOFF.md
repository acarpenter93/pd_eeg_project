# HANDOFF (update after every working session)
1. Project root: the directory containing this file. Activate: `source .venv/bin/activate` (create per README §1).
2. Code commit: none yet (`git init` first). Config hash for `configs/core.yaml`: run `python -m pd_eeg doctor --config configs/core.yaml`. Run id = `full_<confighash8>`.
3. Dataset: **not downloaded**. Version, subset, target and montage mappings: **unresolved** (all `null` in `configs/core.yaml`).
4. Milestones (guide §22): 0 scaffold ✔ · 1 audit (code ✔, real run ✘) · 2 EEG+features (code ✔, QC plots missing) · 3 protocol+splits ✔ · 4 prediction ✔ · 5 multiplicity ✔ · 6 explanations ✔ · 7 robustness ✔ (code) · 8 reporting ✔ · optional biomarkers (code ✔, off).
   Tests run: `pytest` → 26 passed (sandbox); synthetic `run-all` verify OK.
5. Real experiments: none completed, none running. All pending.
6. Authoritative outputs for synthetic run only: `artifacts/synthetic_smoke_*/` (never cite).
7. Next command: `python -m pd_eeg discover --config configs/core.yaml` (after `bash scripts/download_data.sh`). Then README §2.
8. Open scientific decisions: target column/instrument/medication state; scalp channel set for EGI; line frequency; whether H1/null scope amendments (reports/deviations.md A5/A6) are acceptable; non-inferiority margin (optional).
9. Optional neuroscience extension: **disabled**.
