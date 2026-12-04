"""OPTIONAL extension: constrained (3 biomarkers) vs unrestricted (channel features + same 3 biomarkers), matched Elastic Net."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import jobs
from .biomarkers import compute_biomarkers, feasibility
from .config import derived_dir
from .context import load_context
from .predict import per_participant_errors, repeated_cv_metrics
from .statistics import paired_difference_ci
from .utils import derive_seed, write_tsv

EXP = "neuroscience_extension"


def neuroscience_compare(cfg, run_dir, run_id, margin: float | None = None):
    if not cfg["extensions"]["neuroscience_constrained"]:
        raise RuntimeError("extension disabled: set extensions.neuroscience_constrained: true and write reports/biomarker_preregistration.md")
    if not Path("reports/biomarker_preregistration.md").exists():
        raise RuntimeError("literature gate not satisfied: reports/biomarker_preregistration.md missing")
    d = derived_dir(cfg, "standard")
    bio = pd.read_csv(d / "biomarkers.tsv", sep="\t") if (d / "biomarkers.tsv").exists() else compute_biomarkers(cfg)
    bad = feasibility(bio)
    if bad:
        return dict(status="infeasible", reason=f">30% missing under preregistered specification: {bad}")
    ctx = load_context(cfg)
    bio = bio.set_index("participant_id").loc[ctx.ids]
    bcols = list(bio.columns)
    Xc, nm = ctx.mats["channel"]
    ctx.extras["constrained"] = (bio.to_numpy(float), bcols)
    ctx.extras["unrestricted"] = (np.hstack([Xc, bio.to_numpy(float)]), nm + bcols)
    man = jobs.get_manifest(cfg, ctx)
    flt = dict(matrices=["constrained", "unrestricted"], classes=["elastic_net"], no_extra=True)
    jobs.run_predict(cfg, ctx, man, run_dir, run_id, exp=EXP, **flt)
    flt2 = dict(matrices=["constrained", "unrestricted"], classes=["elastic_net"])
    jobs.run_rashomon(cfg, ctx, man, run_dir, exp=EXP, **flt2)
    jobs.run_explain(cfg, ctx, man, run_dir, run_id, exp=EXP, classes_for_global=["elastic_net"], **flt2)
    if ctx.cov is not None:  # paired covariate models
        covm = ["constrained_cov", "unrestricted_cov"]
        jobs.run_predict(cfg, ctx, man, run_dir, run_id, exp=EXP, matrices=covm, classes=["elastic_net"], no_extra=True)
    out = jobs.aggregate(cfg, ctx, man, run_dir, run_id, exp=EXP)
    P = pd.read_parquet(Path(run_dir) / f"predictions_{EXP}.parquet")
    core = pd.read_parquet(Path(run_dir) / "predictions_core.parquet")
    ch = core[(core.feature_matrix == "channel") & (core.model_class == "elastic_net")]
    allp = pd.concat([P, ch.assign(feature_matrix="channel_only_context")])
    rows = []
    for m, g in allp.groupby("feature_matrix"):
        rows.append(dict(feature_set=m, **repeated_cv_metrics(g)))
    write_tsv(pd.DataFrame(rows), Path(run_dir) / "optional_feature_set_performance.tsv")
    ec = per_participant_errors(P[P.feature_matrix == "constrained"]).ae
    eu = per_participant_errors(P[P.feature_matrix == "unrestricted"]).ae
    D = paired_difference_ci(ec, eu, cfg["statistics"]["bootstrap_replicates"], derive_seed(cfg["project"]["seed"], "neuroD"))
    D["definition"] = "D = MAE_constrained - MAE_unrestricted; positive favours unrestricted"
    D["noninferiority_margin"] = margin
    D["equivalence_claim"] = ("supported only if CI upper bound < margin" if margin is not None
                              else "NO margin prespecified -> report D and CI only; no 'comparable' claim")
    write_tsv(pd.DataFrame([D]), Path(run_dir) / "optional_D_constrained_vs_unrestricted.tsv")
    imp = pd.read_parquet(Path(run_dir) / f"importances_{EXP}.parquet")
    st = imp[imp.explanation_level == "biomarker"].groupby(["feature_matrix", "group_id"]).importance_mean.agg(["median", "min", "max"]).reset_index()
    write_tsv(st, Path(run_dir) / "optional_biomarker_stability.tsv")
    return dict(status="complete", D=D)
