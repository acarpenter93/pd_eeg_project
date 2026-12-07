# HANDOFF (update after every working session)
Last session: 2026-12-06 (Phases A–F done, including per-class explanation bootstrap recovery; nothing pending except PI decisions).

## WHERE WE STOPPED
- **2026-12-06, current state:** Phase E complete (verify-run 31/31 on the cluster and locally). Phase F written: `reports/interpretation_full_1bc25b03.md`
  + `reports/prior_work_search.md`. Headline: no EEG model beats both mean and median baselines (CI); H1 p = 0.004 (narrow sense); covariates beat EEG;
  no incremental EEG value; explanation stability no higher than under shuffled labels; H4 not supported.
  **Done (evening):** `scripts/recover_explanation_bootstrap.py` ran on the cluster (job `pd_expboot`, finished 19:13 EST); MLP reproduced the original
  byte for byte; `explanation_bootstrap_core_{elastic_net,tree,mlp}.tsv` copied to `artifacts/full_1bc25b03/` (hashes in interpretation section 6);
  EN/tree H3 values filled in interpretation section 3 (band > channel in all classes; region vs channel ≈ 0). `~/pd_eeg_bundle` on the cluster can now be deleted to free quota.
  Open for the PI: medication/timing limitations; EOG/inferior-site defaults; whether to fix the code defects (interpretation section 7) under a new run id.
- **LAUNCHED 2026-12-05** on Duke CS SLURM, partition `compsci`, run `full_1bc25b03`, project dir on the cluster `~/pd_eeg_bundle/pd_eeg_project`
  (venv `.venv` there; cluster_setup.sh checks + tests passed). Job ids: predict 14072601, baselines 14072602, rashomon 14072603, explain 14072604,
  bootstrap 14072605, h1 14072606, expnull 14072607, final 14072608 (array of 5: stability --bootstrap, ica-sensitivity, figures, report, verify-run).
  Monitor: `squeue -u $USER`; failures: `grep -l Traceback logs/slurm/*.out` (re-running submit_all.sh is safe; finished partitions skip).
  **Next:** when `final` is done and verify-run passes, copy `artifacts/full_1bc25b03`, `figures/`, `reports/` back to this laptop, then Phase F.
- **Phase D complete. PI chose the Duke CS SLURM cluster (login.cs.duke.edu) for Phase E.** Cluster scripts: `scripts/slurm/array.sbatch`,
  `submit_all.sh`, `scripts/make_cluster_bundle.sh`, `scripts/cluster_setup.sh` (scripts only; `src/` identical to frozen commit `3495fe3`).
- **Bundle built** (local, gitignored) in `bundle/`: `pd_eeg_code.bundle`, `pd_eeg_data.tar` (2.2 GB), `SHA256SUMS` (checksums of the current build).
  Rebuild if any commit is added: `RUN_ID=full_1bc25b03 bash scripts/make_cluster_bundle.sh`.
- **Host-key check (2026-12-05):** the changed key is probably real, but Duke has not officially confirmed it. `ssh-keyscan` from this laptop gives the same ED25519
  key the PI saw (`SHA256:ULMxJovBYeZG4MIJdpHnWxKHBXQEUf6c1ebFfyuQDRU`), identical on both login IPs (152.3.143.33/.34). RSA `SHA256:i6e9lg+8hbmTXJ7bCinJZS8F50IahSvhHkNlgJwcUlM`,
  ECDSA `SHA256:CIwxzMOshBfSQX8dSr8wYCXU6lr81GuyB7A0HSQtOPw`. Duke publishes no fingerprints; confirm with CS Lab Staff if in doubt.
- **Must be done by the PI (needs NetID password + Duo; Duke CS policy bans AI coding agents on login nodes):**
  1. `ssh-keygen -R login.cs.duke.edu` on the machine with the stale entry, then `ssh <netid>@login.cs.duke.edu` and accept only the ED25519 fingerprint above.
  2. Copy the bundle to the cluster: `scp bundle/* <netid>@login.cs.duke.edu:~/pd_eeg_bundle/`. Check quota first; ~2.5 GB is needed.
  3. On the cluster, run `cd ~/pd_eeg_bundle && git clone -q pd_eeg_code.bundle pd_eeg_project && bash pd_eeg_project/scripts/cluster_setup.sh`.
     It checks the checksums, builds the venv, runs the tests and makes the job lists (`--perm-chunk 2`), then prints the partitions.
  4. Run `cd ~/pd_eeg_bundle/pd_eeg_project && PD_EEG_VENV=$PWD/.venv SLURM_PARTITION=<cpu partition> bash scripts/slurm/submit_all.sh configs/core.yaml`.
  5. After the `final` array completes, check with `verify-run` (README §3), then copy `artifacts/full_1bc25b03`, `figures/` and `reports/` back.
- Full benchmark done (`reports/compute_plan.md`): core ≈ 60 CPU-h, H1 (1,000) ≈ 143 CPU-h, explanation null (100) ≈ 75 CPU-h,
  refits/baselines/ICA ≈ 20–40 (est.) → **≈ 300 CPU-h**. No scope reduction proposed. No predictive performance has been viewed.
- Job lists exist (`jobs/*.txt`, regenerate with `python scripts/make_job_lists.py --config configs/core.yaml`).
- **Resume (local):** run in dependency order with `scripts/run_jobs_local.py` (README §3):
  `predict` + `predict_baselines` → `rashomon` → `explain` → `bootstrap_refits`; `permute_prediction` after predict; `permute_explanations` after rashomon; then `final`.
  e.g. `.venv/python.exe scripts/run_jobs_local.py jobs/predict.txt -j 12`.
  **Resume (cluster):** copy repo + `data/derived` + `artifacts/full_1bc25b03`, recreate env from `requirements-lock.txt`, edit `scripts/slurm/array.sbatch`, `bash scripts/slurm/submit_all.sh configs/core.yaml`.

## State
1. Project root: the directory containing this file. Environment: conda Python 3.12.16 at `./.venv`
   (Windows: `.venv/python.exe`; Linux/cluster: recreate per README §1 and `pip install -r requirements-lock.txt && pip install -e . --no-deps`).
2. Code commit: `3495fe3` (branch `main`) = the commit recorded in the frozen run manifest.
   **Frozen run: `full_1bc25b03`** (config hash `1bc25b03…`, frozen 2026-12-05T12:08:15; contains only `run_manifest.json`, `split_manifest.json`, `status.json`).
   Re-frozen twice under the same id after non-scientific code fixes (benchmark scratch path; locked status writes / local runner) while it held
   no results. From now on any change to code, config, data or features → commit and use a new `--run-id`.
3. Dataset: ds007526 snapshot **1.0.2** (mirror commit `3644d723a59035e0f12bb31eba93fb53e5e4cad6`) in `data/raw/ds007526`
   (116 PD rest `.set` + sidecars + metadata; SHA-256 verified vs git-annex keys); git mirror for provenance in `data/raw/ds007526_git`.
   Manifest: `data/metadata/full/source_manifest.json`. Semantics resolved: `configs/core.yaml` + `data/metadata/full/column_mapping.yaml`.
4. Cohort: 144 inventoried, 116 PD, 113 included (3 missing target), **113/113 pass preprocessing QC** (0–6 bad channels, 164–242 s clean);
   final N = 113 → 5 outer folds x 10 repeats x 5 inner folds. Features: channel 113x720, region 113x60, band 113x12 (no NaN).
   Region assignment: frontal 18, central 13, parietal 13, temporal 10, occipital 6 (27 channels by geometry, ≤23°). Adjacency: 141 edges, degree 4–7.
   QC figures: `figures/qc_full_standard/` (raw-vs-clean PSD sub-029/030/031; sensor_regions). Note: no Cz channel (VREF = vertex reference).
5. Milestones (guide §22): 0 ✔ · 1 audit ✔ real · 2 EEG+features ✔ real · 3 protocol+splits ✔ real · 4–8 code ✔, real ✘ · optional biomarkers off.
   Tests: `pytest -p no:warnings` → 42 passed, 1 skipped (fooof absent). Synthetic `run-all` + `verify-run` OK on 3.12.
   Remaining optional code gap: participant-subsampling learning curve (not implemented).
6. Real experiments: none completed, none running. No real scientific result exists. `artifacts/synthetic_smoke_*/` = software tests only.
7. Bugs fixed this session on real data (all with regression tests): covariate units; POSIX paths; discontinuity annotations; silent BIDS
   fallback; clinical fields in logs; source-manifest commit; raw QC PSD unpacking; **NaN VREF position breaking all interpolation
   (had caused 29 spurious QC failures)**; benchmark scratch path; unlocked concurrent status.json writes (+ Windows replace retry); job-list counts not printed.
8. Next commands after the benchmark (Phase E): `python scripts/make_job_lists.py --config configs/core.yaml`; locally `parallel -j N < jobs/<stage>.txt`
   or edit `scripts/slurm/array.sbatch` + `submit_all.sh` for the cluster (README §3).
9. Open scientific decisions for the PI:
   - Medication state at the UPDRS-III assessment is **undocumented**; score timing relative to EEG is implicit. Proceeding with these as stated limitations unless told otherwise.
   - EOG1–4 (periocular net electrodes, typed EEG by the dataset) are declared EOG for the ICA sensitivity variant only.
   - Inferior 10-10 sites (F9/F10, T9/T10, TP9/TP10, P9/P10) are kept in the scalp set.
   - Amendments A15 (adapter decisions) and A16 (4-NN sensor adjacency) recorded before results.
   - Phase E venue decided: Duke CS SLURM cluster (see WHERE WE STOPPED).
   - A5/A6 reduced scopes stay as frozen (affordable). Non-inferiority margin (optional extension only).
10. Optional neuroscience extension: **disabled**.

## Cluster incidents (Phase E)
- 2026-12-05 16:43 EST: rashomon task 203 (`--matrix region --model-class tree --outer-repeat 0 --outer-fold 2`) failed in `Status.__init__`
  with `OSError: [Errno 116] Stale file handle`. Cause: the unlocked read of `status.json` at start-up raced with another job's atomic
  rename on NFS. It failed before any computation, so the same command was resubmitted with no code change. Dependents were re-pointed with
  `scontrol update JobId=<explain|expnull> Dependency=afterany:14072603,afterok:<retry id>`.
  The same glitch can recur in any stage; the remedy is the same. For a future run id: lock or retry the status read
  in `Status.__init__`/`get` (do not change the code under the current frozen run).
- Environment: `cluster_setup.sh` found no python3.12/3.11 on the login node and built the venv with the system **Python 3.14**
  (`/usr/lib/python3.14`); the packages are the pinned versions from `requirements-lock.txt` and the tests passed. Frozen-protocol Python was 3.12.16 (laptop).
  Report this as an environment difference (no scientific setting changed).
- 2026-12-05 17:16 EST: explain tasks 312, 314, 389 (band EN r2f1, band EN r2f3, band tree r7f3) failed at start-up with the same
  `Stale file handle` (4–5 s, no computation). Bootstrap (14072605) and final (14072608) went to DependencyNeverSatisfied. On 2026-12-06 they
  were resubmitted unchanged as one array; bootstrap/final were re-pointed to `afterany:14072604,afterok:<retry>` (final also keeps afterok on 14072605/06/07/02).
  All other tasks of predict, baselines, rashomon, explain, h1 and expnull were COMPLETED per `sacct`.
- 2026-12-06: Duke CS home quota (100 GB) reached 95.6%. Project uses ~13 GB (artifacts 7.4 GB after the explain/h1/expnull stages); the rest is unrelated.
  Freed space by removing the already-extracted, checksum-verified `~/pd_eeg_bundle/pd_eeg_data.tar` (the original stays in `bundle/` on the laptop).
- 2026-12-06: explain retry array = 14103979 (completed; bootstrap 14072605 then started). Re-pointing final with old completed job ids
  was refused ("Job dependency problem": purged records), so final 14072608 now depends on `afterok:14072605` only.
  Predict, baselines, h1 and expnull were already COMPLETED per sacct. Suggested removing `~/.cache/pip` (3.9 GB) for quota headroom.
- 2026-12-06: **bootstrap_refits: 22/150 tasks FAILED in the stage-wide `jobs.aggregate` step** (FileNotFoundError on `<file>.tmp` →
  `feature_categories_/importances_/native_elastic_net_summary_bootstrap_refits.*`). Cause (code defect, not NFS): `bootstrap_refits_stage`
  aggregates after every task, and `write_tsv`/`write_parquet` use a fixed `<path>.tmp` name, so concurrent tasks clobber each other's temp files.
  Per-partition work (rashomon + explain, separate dirs) finished before the crash. The task-level aggregate files may also be partial (built before all
  partitions existed). Remedy, existing frozen code with no change: confirm 150 `importances.parquet`; delete stray `*.tmp`; run the unfiltered
  `python -m pd_eeg bootstrap-refits --config configs/core.yaml` ONCE (all partitions skip, so it aggregates once over all 150, as run-all does);
  final 14072608 re-pointed to that job. **For a future run id:** use unique temp names in `write_tsv`/`write_parquet` (mkstemp, as `atomic_write_bytes` does)
  and add a separate collect step instead of aggregating inside each array task.
- Quota on 2026-12-06: 93.7 GB of 100 GB. `/xtmp` (20 TB) is available on Duke CS if more room is needed for future runs.
- 2026-12-06: 150/150 bootstrap `importances.parquet` confirmed; `~/.cache/pip` and stray `*.tmp` removed. Collect job 14107227
  (`jobs/bootstrap_collect.txt`, cluster-only file) running; final 14072608 depends on `afterok:14107227`. Final logs: `logs/slurm/pd_final_14072608_<1..5>.out`.
- 2026-12-06: final array: stability (44 min), ica-sensitivity (3 h 31 min), figures, report COMPLETED; **verify-run FAILED 2/31**: `stage audit complete`
  and `stage features_standard complete`. Cause: bookkeeping. Audit/features were run on the laptop before the final freeze, so their status went to an
  earlier run's status.json; the frozen run's status held only freeze_protocol and splits. Cohort and feature-schema hash checks PASSED.
  Remedy: re-executed `audit` and `features --variant standard` on the cluster (job `pd_statusfix`) with sha256 before and after. Result: **not
  byte-identical**. 7 TSVs differ only by line endings (laptop CRLF vs cluster LF; LF-normalised hashes match exactly). `region_assignment.tsv`: same
  channel→region assignments, `angle_deg` max |diff| 9.9e-14. `features_channel.parquet`: 1 of 81,360 values differs by 1.8e-15 (1 ulp, rel 1.5e-16),
  i.e. cross-platform (Windows/py3.12 vs Linux/py3.14) floating point. `features_band`/`features_region` are byte-identical.
  **Originals (the files the analysis used) restored** from the laptop (`bundle/restore_originals.tar`, sha256 78448d62…); `sha256sum -c` against the
  pre-rerun hashes gives 16/16 OK. status.json now holds genuine audit/features_standard entries from that re-execution. verify-run resubmitted (14115933).
  Report this as a reproducibility check, not an amendment (no scientific setting or analysed input changed).
- 2026-12-06: **verify-run (job 14115933): 31/31 PASS, 0 FAIL. Phase E complete.** Results are packed on the cluster as `~/pd_eeg_results.tar.gz`
  (artifacts without `partitions/`, figures, reports, logs, data/metadata/full, jobs). Full 10 GB artifacts incl. partitions remain on the cluster.
  Next: copy to `C:\Users\acarp\Downloads\cluster_results\`, check sha256, extract to a staging dir, merge, re-run verify-run locally, then Phase F.
- 2026-12-06: results copied back (`pd_eeg_results.tar.gz`, 99 MB, sha256 39f07be0… verified), staged in `C:\Users\acarp\Downloads\cluster_results\staging`
  and merged: artifacts/full_1bc25b03 (55 entries, no partitions), figures/full_1bc25b03, reports/final_report_full_1bc25b03.md, ICA metadata,
  cluster logs + job lists in `logs/cluster/`. Run/split manifests and all standard metadata identical to local. **Local verify-run: 31/31 PASS.**
  `reports/data_audit.md` replaced: the tracked copy was the SYNTHETIC audit from the original handoff tarball; it is now the real (full) audit.
  (The audit writes this file whatever the profile, so a synthetic run would overwrite it again. Fix under a future run id.)
