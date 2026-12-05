#!/usr/bin/env python
"""Write one-command-per-line job lists (jobs/<stage>.txt) for a cluster array / GNU parallel.

Usage: python scripts/make_job_lists.py --config configs/core.yaml [--perm-chunk 10]
Run AFTER `audit`, `preprocess`, `features`, `freeze-protocol`, `splits` (N must be known). Every line is an independent,
resumable command; re-running a line after a crash is safe (completed partitions are skipped)."""
import argparse
import itertools
from pathlib import Path

import pandas as pd

from pd_eeg.audit import sample_branch
from pd_eeg.config import derived_dir, load_config, metadata_dir

p = argparse.ArgumentParser()
p.add_argument("--config", default="configs/core.yaml")
p.add_argument("--perm-chunk", type=int, default=10, help="permutations per job")
a = p.parse_args()
cfg = load_config(a.config)
C = f"--config {a.config}"
out = Path("jobs"); out.mkdir(exist_ok=True)
py = "python -m pd_eeg"
def W(name, lines):
    (out / f"{name}.txt").write_text("\n".join(lines) + "\n")
    print(f"jobs/{name}.txt: {len(lines)} jobs")

audit = pd.read_csv(metadata_dir(cfg) / "participants_audit.tsv", sep="\t")
W("preprocess", [f"{py} preprocess {C} --participant {pid}" for pid in audit[audit.included.astype(bool)].participant_id])
n = len(pd.read_csv(derived_dir(cfg) / "participants.tsv", sep="\t"))
cv = sample_branch(n, cfg)
R, F = cv["outer_repeats"], cv["outer_folds"]
mats, classes = cfg["models"]["matrices"], cfg["models"]["classes"]
cells = list(itertools.product(mats, classes, range(R), range(F)))
fl = lambda m, c, r, f: f"--matrix {m} --model-class {c} --outer-repeat {r} --outer-fold {f}"
W("predict", [f"{py} predict {C} {fl(*x)}" for x in cells])
W("predict_baselines", [f"{py} predict {C} --baselines-only --outer-repeat {r} --outer-fold {f}" for r in range(R) for f in range(F)])
W("rashomon", [f"{py} rashomon {C} {fl(*x)}" for x in cells])
W("explain", [f"{py} explain {C} {fl(*x)}" for x in cells])   # run only after ALL rashomon jobs (needs global membership)
W("bootstrap_refits", [f"{py} bootstrap-refits {C} --matrix channel --model-class {c} --outer-repeat {r} --outer-fold {f}"
                       for c, r, f in itertools.product(classes, range(R), range(F))])
ch = a.perm_chunk
for name, key, cmd in [("permute_prediction", "h1_label_permutations", "permute-prediction"),
                       ("permute_explanations", "explanation_label_permutations", "permute-explanations")]:
    tot = cfg["statistics"][key]
    W(name, [f"{py} {cmd} {C} --permutation-start {s} --permutation-end {min(s + ch, tot)}" for s in range(0, tot, ch)])
W("final", [f"{py} stability {C} --bootstrap", f"{py} ica-sensitivity {C}", f"{py} figures {C}", f"{py} report {C}", f"{py} verify-run {C}"])
