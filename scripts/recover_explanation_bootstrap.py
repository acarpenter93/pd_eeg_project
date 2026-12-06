"""Recover the per-class conditional explanation bootstraps of run full_1bc25b03 (frozen src/, unchanged).

`stability --bootstrap` calls `explanation_bootstrap` once per model class, but every call writes the same file
`explanation_bootstrap_<exp>.tsv`, so only the last class in `models.classes` (mlp) survived. This re-executes the
identical prespecified computation per class (seeds are derived from the class name, so results are deterministic),
keeps a per-class copy, and checks that the last class reproduces the original file byte for byte.
Run from the project root on the machine holding `artifacts/<run_id>/partitions/`:
    python scripts/recover_explanation_bootstrap.py
"""
import shutil

from pd_eeg.cli import get_ctx_man
from pd_eeg.config import default_run_id, load_config, run_dir
from pd_eeg.sensitivity import explanation_bootstrap
from pd_eeg.utils import file_sha256, set_blas_threads

cfg = load_config("configs/core.yaml")
set_blas_threads(1)
rd = run_dir(cfg, default_run_id(cfg))
out = rd / "explanation_bootstrap_core.tsv"
orig = file_sha256(out)
ctx, _ = get_ctx_man(cfg)
for cls in cfg["models"]["classes"]:
    explanation_bootstrap(cfg, ctx, rd, B=None, cls=cls)
    shutil.copyfile(out, rd / f"explanation_bootstrap_core_{cls}.tsv")
    print("written", cls, flush=True)
print("last class", cls, "reproduces the original file byte for byte:", file_sha256(out) == orig)
