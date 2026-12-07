# Phase F interpretation: run `full_1bc25b03`

Written 2026-12-06 from the verified outputs of run `full_1bc25b03`. The generated tables are in
`reports/final_report_full_1bc25b03.md` and `artifacts/full_1bc25b03/`; figures are in `figures/full_1bc25b03/`.
This document adds no new model fitting. Two section 7 tables (null_like split, MLP band counts) are new summaries of saved outputs.
It corrects three statements in the generated report (section 7) and follows the reporting rules of the project brief.
Dataset: OpenNeuro ds007526 v1.0.2, PD participants only, N = 113 after audit and QC.
Target: MDS-UPDRS Part III total from participants.tsv.
Splits: 10 repeats × 5 outer folds × 5 inner folds, participant level.

## 1. Prediction: no EEG model beats both constant baselines

**No EEG-only model beats both the training-mean and training-median baselines with a conditional bootstrap CI excluding 0.**
So, by the prespecified rule, the explanation-stability results in sections 3–5 are **uninformative about EEG–severity structure**.
They are reported for completeness.

| model (EEG only) | MAE (UPDRS-III points) | skill vs mean [95% CI] | skill vs median [95% CI] |
|---|---|---|---|
| region / Elastic Net | 9.54 | 0.061 [−0.004, 0.119] | 0.054 [−0.018, 0.119] |
| band / Elastic Net | 9.60 | 0.055 [0.002, 0.103] | 0.048 [−0.009, 0.103] |
| band / MLP | 9.50 | 0.065 [−0.004, 0.129] | 0.058 [−0.016, 0.124] |
| channel / Elastic Net | 9.85 | 0.031 [−0.031, 0.086] | 0.024 [−0.046, 0.086] |
| all 3 tree models, channel & region MLP | 9.70–10.75 | −0.057 to 0.045 | all CIs include 0 |
| *training-mean baseline* | 10.16 | 0 | |

- Band Elastic Net's CI against the mean baseline just excludes 0 (lower bound 0.002), but its CI against the median baseline does not (−0.009).
  The rule requires both, and with 9 EEG procedures one marginal interval is expected by chance.
- The best EEG models reduce MAE by about 0.5–0.6 points over a constant on a 0–132 scale.
- **Covariates only** (age, sex, disease duration; ridge) do better than any EEG model: skill 0.089 [0.015, 0.158] vs mean and 0.082 [0.001, 0.154] vs median.
  This is the only procedure whose CIs exclude 0 against both baselines.
- **EEG adds nothing measurable over covariates.** The matched Elastic-Net MAE difference (covariates − covariates+channel EEG) is −0.010 [−0.398, 0.378].
- **H1 (participant-label permutation test, amendments A4/A5):**
  - T_obs = 0.0635, the best skill vs the better constant, for region Elastic Net on repeat 0.
  - p = 0.004 (1000/1000 permutations completed).
  - So the full pipeline finds more label association than it finds under shuffled labels, and **H1 is supported in the narrow sense tested**.
  - This does not conflict with the CIs above. The permutation test asks whether the association exceeds what shuffled data produce, where
    tuned models usually score *below* a constant (null T: median −0.008, 83% below 0, 3/1000 ≥ T_obs). The CIs ask whether the gain over a constant is clearly positive, and it is small and uncertain.
  - H1 is unconditional on covariates. Given the covariate results, the EEG association may overlap with age or disease duration.
- Instrument range: 4 of 13,560 held-out predictions fall below 0 (min −16.3 for channel+covariates); none exceed 132.

## 2. H2: many near-optimal models exist, and their channel-level explanations differ

This is supported descriptively, but it is uninformative here per section 1.
- At ε = 0.05 the sampled sets retained, per partition (median):
  - channel matrix: 42/356 Elastic Net, 8/660 tree, 6/360 MLP candidates;
  - band matrix: 156/356 Elastic Net.
- Channel-level top-10 agreement is low. Chance-adjusted Jaccard (J_adj) median: Elastic Net 0.37, tree 0.32, MLP 0.005.
  No channel was "core" (important in every model) in any class.
- **Weak-signal gate.** 93 of 450 partitions are `null_like` (best inner skill < 0.05). By class:
  - band Elastic Net 22/50;
  - region and channel tree 14/50 and 13/50;
  - MLP 0–7/50.
- Agreement in `null_like` partitions is about the same as in the others. For example, channel-model Elastic Net at channel level has J_adj 0.293 (null-like) vs 0.276.
  So agreement does not track signal.

## 3. H3: band-level agreement is higher than channel-level, but not more than under shuffled labels

Same fitted channel-trained models. Medians over the 50 outer partitions are descriptive, not independent replicates.
Region level has d = 5 groups and k = 1, so **region "agreement" is top-1 agreement**.

| channel-trained class | raw J (band / region / channel) | chance-adjusted J_adj (band / region / channel) |
|---|---|---|
| Elastic Net | 0.60 / 0.41 / 0.38 | 0.56 / 0.40 / 0.37 |
| tree | 0.63 / 0.38 / 0.33 | 0.56 / 0.24 / 0.32 |
| MLP | 0.32 / 0.17 / 0.10 | 0.14 / −0.01 / 0.005 |

- **Shuffled-label reference** (amendment A6: Elastic Net, channel matrix, repeat 0, 100/100 shuffles):
  - Real J_adj medians are band 0.565, region 0.511, channel 0.376.
  - The null medians are band 0.605 [5–95%: 0.436–0.817], region 0.695 [0.396–0.891], channel 0.458 [0.352–0.620].
  - **Real explanations are no more stable than explanations of models fitted to shuffled labels.** All real values lie inside the null 5–95% range, below the null median.
  - Undefined null rate: 3–6%.
- **Conditional evaluation-participant bootstrap** (frozen sets, donors and groups; not full model-search uncertainty):
  - The table in the generated report is **for the MLP only**; see section 7. Per-class values were recovered
    (section 6; 2000 draws each; same frozen code and seeds; the MLP rerun reproduced the original file byte for byte).

    | channel-trained class | J_adj band − channel | J_adj region − channel |
    |---|---|---|
    | Elastic Net | 0.186 [0.088, 0.227] | 0.034 [−0.007, 0.221] |
    | tree | 0.238 [0.100, 0.295] | −0.075 [−0.075, 0.172] |
    | MLP | 0.139 [0.053, 0.147] | −0.010 [−0.034, 0.059] |

  - Band > channel holds in all three classes with intervals excluding 0. Region vs channel is not distinguishable from 0 in any class.
  - The intervals are asymmetric, and several point estimates (medians over partitions) sit at an interval edge. Read them as conditional
    resampling ranges of these frozen sets, not as calibrated confidence intervals.
  - These intervals say nothing about whether band-level agreement exceeds the shuffled-label reference above, which it does not.
- **Supported statement (narrow):** within this dataset and this tested model collection, band-level reliance agreed more across near-optimal
  models than channel-level reliance. Because the shuffled-label reference shows the same or higher agreement, this pattern reflects the
  feature grouping and model families, **not** EEG–severity structure.

## 4. H4: MLP explanations mostly fall outside the Elastic-Net sampled envelope

Global-performance subset. Coordinate coverage and all-coordinate containment are reported separately. A featurewise envelope is not a joint region.

| matrix / level | evaluable partitions | median coordinate coverage | all-coordinate containment | median n EN / n MLP |
|---|---|---|---|---|
| channel / channel | 95.8% | 0.10 | 0.0% | 32 / 6 |
| channel / band | 95.8% | 0.17 | 0.0% | 32 / 6 |
| channel / region | 95.8% | 0.20 | 0.5% | 32 / 6 |
| region / region | 100% | 0.40 | 3.2% | 30 / 16.5 |
| region / band | 100% | 0.25 | 1.5% | 30 / 16.5 |
| band / band | 100% | 0.17 | 0.0% | 40 / 43 |

- 4.2% of channel-matrix partitions are **not evaluable**: either there was no MLP in the global-performance subset or no Elastic Net interval.
- H4 is **not supported**. Most MLP grouped importances lie outside the Elastic-Net min–max range on most coordinates.
- Given section 1, this reflects differences between model families on near-null data, not a validated disagreement about EEG biology.

## 5. Robustness

- **ICA sensitivity** (channel Elastic Net; 111 shared participants, one split plan):
  - Standard cleaning: skill vs mean 0.048 [−0.014, 0.103]. ICA cleaning: 0.044 [−0.019, 0.100].
  - Stability is similar: J_adj at channel level 0.404 vs 0.389; band 0.506 vs 0.488.
  - Artifact handling does not change the conclusions.
- **Bootstrap-refit sensitivity** (separately labelled training perturbation; 200 recipes, channel matrix):
  - Agreement falls further. Elastic Net J_adj: band 0.315, region 0.121, channel 0.102. MLP and tree: ≤ 0.09.
  - Explanations are sensitive to which participants are in the training set.

## 6. Status (implemented / tested_synthetic / executed_real)

| component | implemented | tested_synthetic | executed_real |
|---|---|---|---|
| audit, preprocessing, QC, features | yes | yes | yes (113/113 QC pass) |
| prediction, baselines, incremental value | yes | yes | yes (600/600 partitions) |
| Rashomon screening, explanations | yes | yes | yes (450/450 each) |
| H1 permutations (A5 scope) | yes | yes | yes (1000/1000) |
| explanation null (A6 scope) | yes | yes | yes (100/100) |
| bootstrap refits | yes | yes | yes (150/150) |
| ICA sensitivity | yes | yes | yes (111 shared) |
| conditional explanation bootstrap | yes | yes | yes: MLP from the original run; Elastic Net and tree recovered (file-name collision, see below) |
| figures 1–9, S1 | yes | yes | yes (fig10 skipped: belongs to the optional extension, OFF) |
| participant-subsampling learning curve | **no** | no | no (optional) |
| optional neuroscience extension (H5) | yes | partly (fooof absent) | **OFF** (not approved) |

`verify-run`: 31/31 PASS on the cluster and again locally after copy-back.

**Per-class explanation bootstrap recovery (done 2026-12-06, cluster job `pd_expboot`, frozen `src/`).**
`stability --bootstrap` wrote every class to the same file, so only MLP survived. `scripts/recover_explanation_bootstrap.py` re-ran the identical
prespecified computation per class. The log ended `last class mlp reproduces the original file byte for byte: True`.
The recovered files are not covered by `verify-run`. Their SHA-256 hashes (`artifacts/` is not in git):
- `explanation_bootstrap_core_elastic_net.tsv` 32095715317d4fa64610d13f3a404b1590ce6b5e4a5a407b0c1cdbf1406c2d64
- `explanation_bootstrap_core_tree.tsv` adaec8901ff84843dfcaa76f954f93513b2714dbc4c5fe61c398c6f75e3b254c
- `explanation_bootstrap_core_mlp.tsv` 3d3b5db6e8633df0523df5195bef3557bc63a05112aa7887795696080062ec7b (= original `explanation_bootstrap_core.tsv`)

To reproduce (on a machine holding `artifacts/full_1bc25b03/partitions/`): `python scripts/recover_explanation_bootstrap.py`.

## 7. Corrections to the generated report (`final_report_full_1bc25b03.md`)

1. Section 4 says "No EEG model is distinguishable from the training-mean baseline (95% CI includes 0)". The code checks only the model with the best point estimate.
   Band Elastic Net's CI vs mean excludes 0 (0.002); its CI vs median does not. The conclusion under the brief's both-baselines rule is unchanged (section 1).
2. Section 7, "Conditional evaluation-participant bootstrap": the table is unlabelled. It is the **MLP** result. `stability --bootstrap` loops over classes,
   and each class overwrites `explanation_bootstrap_core.tsv`.
3. Section 11, deviation A11 still says the sensor adjacency graph is "not yet implemented". It was implemented before results under **A16** (4-NN graph).

The code defects behind these points must be fixed under a new run id, not under this frozen run.
The remaining defects (also in HANDOFF.md) are:
- the bootstrap output name ignores the class;
- `aggregate` runs inside each array task with fixed `.tmp` names;
- the unlocked `status.json` read is exposed to NFS stale-handle races;
- `reports/data_audit.md` is written regardless of profile;
- `test_status_concurrent_writers_lose_nothing` is flaky on Windows in the full suite.

## 8. Deviations, environment and incidents

- Amendments A1–A16 (`reports/deviations.md`). **No amendment was added after results existed.**
- Environment: the protocol was frozen on Windows / Python 3.12.16; the cluster ran Linux / Python 3.14 with the same pinned packages (`requirements-lock.txt`).
  A cross-platform re-execution of audit and features reproduced the analysed inputs:
  - text tables differ only in line endings;
  - 1 of 81,360 channel-feature values differs, by 1.8e-15;
  - the analysed originals were restored (sha256 verified).
- Cluster incidents:
  - 4 start-up failures from NFS stale file handles, rerun unchanged;
  - 22 bootstrap-refit aggregate collisions, resolved by one serial collect;
  - a status-bookkeeping gap in verify-run, resolved by re-executing audit/features.
  All are logged in HANDOFF.md, and none changed a scientific setting.

## 9. Limitations

- Medication state at the UPDRS-III assessment is undocumented, and timing relative to the EEG is implicit.
- Single site, N = 113, one eyes-open rest recording per participant.
- EOG1–4 were used only for the ICA variant. Inferior 10-10 sites were kept.
- Intervals are conditional on fitted CV models or frozen explained sets. They are not full model-search uncertainty and not independent-replicate tests.
- Predictive associations only. Permutation importance with correlated, compositional relative-power features is not a causal intervention.
- Nothing here supports any claim that clinicians can trust a specific EEG feature. No sample-size extrapolation is made.
- Novelty: see `reports/prior_work_search.md`. A limited search found no direct precedent, which is not evidence of novelty.
  The prior use of ds007526 by Nobukawa & Watanabe (medRxiv 2026) must be cited.

## 10. Reproduction

```
python -m pd_eeg verify-run --config configs/core.yaml            # run full_1bc25b03; frozen commit 3495fe3
python -m pd_eeg report --config configs/core.yaml                # regenerates final_report_full_1bc25b03.md from artifacts
```
For the full pipeline, see README §2–3: make_job_lists.py --perm-chunk 2, then submit_all.sh, then the collect step for bootstrap refits, then the final array.
